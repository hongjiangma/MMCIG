import torch
import torch.nn as nn
from torch.nn import Linear
try:
    from torch_geometric.utils import scatter
except ImportError:  # PyG <= 2.0 compatibility
    from torch_scatter import scatter

from dataset_MMCIG import _ensure_hier_fields
from layers import (
    CoarseEdgeEncoder,
    DirectionalAtomPairAffinity,
    DirectionalBiasCorrection,
    EdgeEmbedding,
    ExpNormalSmearing,
    FC,
    HierarchicalInteractionBlock,
    InteractionLayer,
    NeighborEmbedding,
    PairTransformerFusion,
    PredictionFusionGate,
)

class MMCIG(nn.Module):
    def __init__(
        self,
        node_dim,
        hidden_dim,
        coarse_node_dim=None,
        layer_num=4,
        cutoff_intra=5.0,
        cutoff_inter=5.0,
        num_dist_rbf_intra=32,
        num_dist_rbf_inter=32,
        num_heads=8,
    ):
        super().__init__()
        coarse_node_dim = coarse_node_dim if coarse_node_dim is not None else node_dim + 3
        self.hidden_dim = hidden_dim
        self.cutoff_intra = cutoff_intra
        self.cutoff_inter = cutoff_inter

        self.rbf_dist_l = ExpNormalSmearing(cutoff_intra, num_dist_rbf_intra)
        self.rbf_dist_p = ExpNormalSmearing(cutoff_intra, num_dist_rbf_intra)
        self.rbf_dist_l2p = ExpNormalSmearing(cutoff_inter, num_dist_rbf_inter)
        self.rbf_dist_p2l = ExpNormalSmearing(cutoff_inter, num_dist_rbf_inter)

        self.node_embedding_l = NeighborEmbedding(
            node_dim,
            hidden_dim,
            num_dist_rbf_intra,
            num_dist_rbf_inter,
            cutoff_intra,
            cutoff_inter,
        )
        self.node_embedding_p = NeighborEmbedding(
            node_dim,
            hidden_dim,
            num_dist_rbf_intra,
            num_dist_rbf_inter,
            cutoff_intra,
            cutoff_inter,
        )

        self.edge_embedding_l = EdgeEmbedding(num_dist_rbf_intra, hidden_dim, edge_type="intra")
        self.edge_embedding_p = EdgeEmbedding(
            num_dist_rbf_intra,
            hidden_dim,
            edge_type="intra",
            num_edge_types=2,
        )
        self.edge_embedding_l2p = EdgeEmbedding(num_dist_rbf_inter, hidden_dim, edge_type="inter")
        self.edge_embedding_p2l = EdgeEmbedding(num_dist_rbf_inter, hidden_dim, edge_type="inter")

        conv_kwargs = dict(
            hidden_channels=hidden_dim,
            cutoff_intra=cutoff_intra,
            cutoff_inter=cutoff_inter,
            num_res_layers=3,
            num_heads=num_heads,
            act=nn.SiLU(),
            attn_act=nn.SiLU(),
            with_update_edge=True,
            with_reslayer=True,
            inter_att=True,
            intra_att=False,
        )
        self.interaction_blocks = nn.ModuleList(
            [
                HierarchicalInteractionBlock(
                    fine_block=InteractionLayer(**conv_kwargs),
                    hidden_dim=hidden_dim,
                    coarse_num_heads=max(1, num_heads // 2),
                    dropout=0.1,
                )
                for _ in range(layer_num)
            ]
        )

        self.lin_coarse = nn.Sequential(Linear(coarse_node_dim, hidden_dim), nn.SiLU())
        self.coarse_edge_encoder = CoarseEdgeEncoder(edge_dim=7, hidden_dim=hidden_dim)
        self.coarse_to_fusion = nn.Sequential(Linear(hidden_dim, hidden_dim * 2), nn.SiLU())
        self.fusion_transformer = PairTransformerFusion(
            d_model=hidden_dim * 2,
            num_heads=num_heads,
            num_layers=3,
            dropout=0.1,
        )

        self.fusion_pred = FC(hidden_dim * 2, hidden_dim, 2, 0.1, 1)
        self.prediction_fusion = PredictionFusionGate(hidden_dim * 2)

        self.inter_atompairs_lp = DirectionalAtomPairAffinity(hidden_dim)
        self.inter_atompairs_pl = DirectionalAtomPairAffinity(hidden_dim)
        self.bias_ligandpocket = DirectionalBiasCorrection(hidden_dim)
        self.bias_pocketligand = DirectionalBiasCorrection(hidden_dim)

    @staticmethod
    def _coarse_batch_and_index(atom_to_coarse, fine_batch, num_coarse):
        if fine_batch.numel() == 0:
            return atom_to_coarse, torch.zeros((0,), dtype=torch.long, device=atom_to_coarse.device)

        num_graphs = int(fine_batch.max().item()) + 1
        device = fine_batch.device
        coarse_counts = torch.zeros((num_graphs,), dtype=torch.long, device=device)

        for gid in range(num_graphs):
            mask = fine_batch == gid
            if mask.any():
                coarse_counts[gid] = int(atom_to_coarse[mask].max().item()) + 1

        offsets = torch.zeros_like(coarse_counts)
        if num_graphs > 1:
            offsets[1:] = torch.cumsum(coarse_counts, dim=0)[:-1]

        atom_to_coarse_global = atom_to_coarse + offsets[fine_batch]
        coarse_batch = torch.repeat_interleave(torch.arange(num_graphs, device=device), coarse_counts)

        if coarse_batch.numel() != num_coarse:
            coarse_batch = torch.zeros((num_coarse,), dtype=torch.long, device=device)
            atom_to_coarse_global = atom_to_coarse.clamp(min=0, max=max(num_coarse - 1, 0))

        return atom_to_coarse_global, coarse_batch

    @staticmethod
    def _global_to_local_edges(edge_index, src_local, dst_local):
        if edge_index.numel() == 0:
            return edge_index.new_empty((2, 0))
        src = src_local[edge_index[0]]
        dst = dst_local[edge_index[1]]
        valid = (src >= 0) & (dst >= 0)
        if not bool(valid.all()):
            src = src[valid]
            dst = dst[valid]
        if src.numel() == 0:
            return edge_index.new_empty((2, 0))
        return torch.stack([src, dst], dim=0)

    def _build_fine_relations(self, data):
        split = data.split.long()
        num_nodes = split.size(0)
        device = split.device

        ligand_ids = torch.where(split == 0)[0]
        pocket_ids = torch.where(split == 1)[0]

        ligand_local = torch.full((num_nodes,), -1, dtype=torch.long, device=device)
        pocket_local = torch.full((num_nodes,), -1, dtype=torch.long, device=device)
        ligand_local[ligand_ids] = torch.arange(ligand_ids.numel(), device=device)
        pocket_local[pocket_ids] = torch.arange(pocket_ids.numel(), device=device)

        if hasattr(data, "intra_l_edge_index") and hasattr(data, "intra_p_edge_index"):
            intra_l_edge_index = data.intra_l_edge_index.long()
            intra_p_edge_index = data.intra_p_edge_index.long()
            intra_l_global = torch.stack([ligand_ids[intra_l_edge_index[0]], ligand_ids[intra_l_edge_index[1]]], dim=0) if intra_l_edge_index.numel() > 0 else intra_l_edge_index.new_empty((2, 0))
            intra_p_global = torch.stack([pocket_ids[intra_p_edge_index[0]], pocket_ids[intra_p_edge_index[1]]], dim=0) if intra_p_edge_index.numel() > 0 else intra_p_edge_index.new_empty((2, 0))
        else:
            intra_edge_index = data.edge_index_intra.long()
            if intra_edge_index.numel() == 0:
                intra_l_global = intra_edge_index.new_empty((2, 0))
                intra_p_global = intra_edge_index.new_empty((2, 0))
            else:
                intra_src, intra_dst = intra_edge_index
                intra_l_mask = (split[intra_src] == 0) & (split[intra_dst] == 0)
                intra_p_mask = (split[intra_src] == 1) & (split[intra_dst] == 1)
                intra_l_global = intra_edge_index[:, intra_l_mask]
                intra_p_global = intra_edge_index[:, intra_p_mask]
            intra_l_edge_index = self._global_to_local_edges(intra_l_global, ligand_local, ligand_local)
            intra_p_edge_index = self._global_to_local_edges(intra_p_global, pocket_local, pocket_local)

        if hasattr(data, "inter_l2p_edge_index") and hasattr(data, "inter_p2l_edge_index"):
            inter_l2p_edge_index = data.inter_l2p_edge_index.long()
            inter_p2l_edge_index = data.inter_p2l_edge_index.long()
            inter_l2p_global = torch.stack([ligand_ids[inter_l2p_edge_index[0]], pocket_ids[inter_l2p_edge_index[1]]], dim=0) if inter_l2p_edge_index.numel() > 0 else inter_l2p_edge_index.new_empty((2, 0))
            inter_p2l_global = torch.stack([pocket_ids[inter_p2l_edge_index[0]], ligand_ids[inter_p2l_edge_index[1]]], dim=0) if inter_p2l_edge_index.numel() > 0 else inter_p2l_edge_index.new_empty((2, 0))
        elif hasattr(data, "edge_index_l2p") and hasattr(data, "edge_index_p2l"):
            inter_l2p_global = data.edge_index_l2p.long()
            inter_p2l_global = data.edge_index_p2l.long()
            inter_l2p_edge_index = self._global_to_local_edges(inter_l2p_global, ligand_local, pocket_local)
            inter_p2l_edge_index = self._global_to_local_edges(inter_p2l_global, pocket_local, ligand_local)
        else:
            inter_edge_index = data.edge_index_inter.long()
            if inter_edge_index.numel() == 0:
                inter_l2p_global = inter_edge_index.new_empty((2, 0))
                inter_p2l_global = inter_edge_index.new_empty((2, 0))
            else:
                inter_src, inter_dst = inter_edge_index
                inter_l2p_mask = (split[inter_src] == 0) & (split[inter_dst] == 1)
                inter_p2l_mask = (split[inter_src] == 1) & (split[inter_dst] == 0)
                inter_l2p_global = inter_edge_index[:, inter_l2p_mask]
                inter_p2l_global = inter_edge_index[:, inter_p2l_mask]
            inter_l2p_edge_index = self._global_to_local_edges(inter_l2p_global, ligand_local, pocket_local)
            inter_p2l_edge_index = self._global_to_local_edges(inter_p2l_global, pocket_local, ligand_local)

        return {
            "ligand_ids": ligand_ids,
            "pocket_ids": pocket_ids,
            "intra_l_edge_index": intra_l_edge_index,
            "intra_p_edge_index": intra_p_edge_index,
            "inter_l2p_edge_index": inter_l2p_edge_index,
            "inter_p2l_edge_index": inter_p2l_edge_index,
            "intra_l_global_edge_index": intra_l_global,
            "intra_p_global_edge_index": intra_p_global,
            "inter_l2p_global_edge_index": inter_l2p_global,
            "inter_p2l_global_edge_index": inter_p2l_global,
        }

    @staticmethod
    def _compute_dist(edge_index, pos_src, pos_tgt):
        if edge_index.numel() == 0:
            return pos_src.new_zeros((0,))
        j, i = edge_index
        return (pos_tgt[i] - pos_src[j]).pow(2).sum(dim=-1).sqrt()

    def get_conv_kwargs(self, data):
        rel = self._build_fine_relations(data)

        if hasattr(data, "ligand_x") and hasattr(data, "pocket_x"):
            f_l = data.ligand_x
            f_p = data.pocket_x
            pos_l = data.ligand_pos
            pos_p = data.pocket_pos
        else:
            f_l = data.x[rel["ligand_ids"]]
            f_p = data.x[rel["pocket_ids"]]
            pos_l = data.pos[rel["ligand_ids"]]
            pos_p = data.pos[rel["pocket_ids"]]

        edge_index_l = rel["intra_l_edge_index"]
        edge_index_p = rel["intra_p_edge_index"]
        edge_index_l2p = rel["inter_l2p_edge_index"]
        edge_index_p2l = rel["inter_p2l_edge_index"]
        if hasattr(data, "intra_p_edge_type"):
            intra_p_edge_type = data.intra_p_edge_type.long()
        else:
            intra_p_edge_type = torch.zeros(
                edge_index_p.size(1),
                dtype=torch.long,
                device=edge_index_p.device,
            )

        dist_l = self._compute_dist(edge_index_l, pos_l, pos_l)
        dist_p = self._compute_dist(edge_index_p, pos_p, pos_p)
        dist_l2p = self._compute_dist(edge_index_l2p, pos_l, pos_p)
        dist_p2l = self._compute_dist(edge_index_p2l, pos_p, pos_l)

        rbf_l = self.rbf_dist_l(dist_l)
        rbf_p = self.rbf_dist_p(dist_p)
        rbf_l2p = self.rbf_dist_l2p(dist_l2p)
        rbf_p2l = self.rbf_dist_p2l(dist_p2l)

        x_l = self.node_embedding_l(
            f_p,
            f_l,
            edge_index_l,
            edge_index_p2l,
            dist_l,
            dist_p2l,
            rbf_l,
            rbf_p2l,
        )
        x_p = self.node_embedding_p(
            f_l,
            f_p,
            edge_index_p,
            edge_index_l2p,
            dist_p,
            dist_l2p,
            rbf_p,
            rbf_l2p,
        )

        edge_attr_l = self.edge_embedding_l(edge_index_l, rbf_l, x_l, x_l)
        edge_attr_p = self.edge_embedding_p(
            edge_index_p,
            rbf_p,
            x_p,
            x_p,
            edge_type=intra_p_edge_type,
        )
        edge_attr_l2p = self.edge_embedding_l2p(edge_index_l2p, rbf_l2p, x_l, x_p)
        edge_attr_p2l = self.edge_embedding_p2l(edge_index_p2l, rbf_p2l, x_p, x_l)

        conv_func_kwargs = dict(
            edge_index={
                "l": edge_index_l,
                "p": edge_index_p,
                "l2p": edge_index_l2p,
                "p2l": edge_index_p2l,
            },
            dist={
                "l": dist_l,
                "p": dist_p,
                "l2p": dist_l2p,
                "p2l": dist_p2l,
            },
        )

        return rel, x_l, x_p, edge_attr_l, edge_attr_p, edge_attr_l2p, edge_attr_p2l, conv_func_kwargs

    def _pool_mean(self, x, batch, num_graphs):
        if num_graphs == 0:
            return x.new_zeros((0, x.size(-1)))
        if x.numel() == 0:
            return x.new_zeros((num_graphs, x.size(-1)))
        return scatter(x, batch, dim=0, dim_size=num_graphs, reduce="mean")

    def forward(self, data, return_components=False):
        if (
            not hasattr(data, "coarse_x")
            or not hasattr(data, "atom_to_coarse")
            or not hasattr(data, "coarse_edge_index")
            or not hasattr(data, "coarse_edge_attr")
        ):
            data = _ensure_hier_fields(data)

        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0

        rel, x_l, x_p, edge_attr_l, edge_attr_p, edge_attr_l2p, edge_attr_p2l, conv_kwargs = self.get_conv_kwargs(data)

        use_prebuilt_batch = False
        if hasattr(data, "ligand_batch") and hasattr(data, "pocket_batch"):
            if num_graphs <= 1:
                use_prebuilt_batch = True
            elif data.ligand_batch.numel() > 0 and data.pocket_batch.numel() > 0:
                l_graphs = int(data.ligand_batch.max().item()) + 1
                p_graphs = int(data.pocket_batch.max().item()) + 1
                use_prebuilt_batch = (l_graphs == num_graphs) and (p_graphs == num_graphs)

        if use_prebuilt_batch:
            batch_l = data.ligand_batch
            batch_p = data.pocket_batch
        else:
            batch_l = batch[rel["ligand_ids"]]
            batch_p = batch[rel["pocket_ids"]]

        coarse_x = self.lin_coarse(data.coarse_x)
        atom_to_coarse = data.atom_to_coarse.long()
        atom_to_coarse_global, coarse_batch = self._coarse_batch_and_index(
            atom_to_coarse=atom_to_coarse,
            fine_batch=batch,
            num_coarse=coarse_x.size(0),
        )
        coarse_edge_index = data.coarse_edge_index.long()
        coarse_edge_attr = self.coarse_edge_encoder(data.coarse_edge_attr.float())

        if coarse_edge_index.numel() == 0 and coarse_x.size(0) > 0:
            idx = torch.arange(coarse_x.size(0), device=coarse_x.device, dtype=torch.long)
            coarse_edge_index = torch.stack([idx, idx], dim=0)
            coarse_edge_attr = coarse_x.new_zeros((coarse_x.size(0), self.hidden_dim))

        fine_x = data.x.new_zeros((data.x.size(0), self.hidden_dim))
        coarse_context = data.x.new_zeros((data.x.size(0), self.hidden_dim))
        for interaction_block in self.interaction_blocks:
            (
                x_l,
                x_p,
                edge_attr_l,
                edge_attr_p,
                edge_attr_l2p,
                edge_attr_p2l,
                coarse_x,
                coarse_edge_attr,
                fine_x,
                coarse_context,
            ) = interaction_block(
                x_l,
                x_p,
                edge_attr_l,
                edge_attr_p,
                edge_attr_l2p,
                edge_attr_p2l,
                batch_l,
                batch_p,
                edge_index=conv_kwargs["edge_index"],
                dist=conv_kwargs["dist"],
                rel=rel,
                num_nodes=data.x.size(0),
                x_c=coarse_x,
                coarse_edge_index=coarse_edge_index,
                coarse_edge_attr=coarse_edge_attr,
                coarse_batch=coarse_batch,
                atom_to_coarse_global=atom_to_coarse_global,
            )

        pred_lp = self.inter_atompairs_lp(
            fine_x,
            rel["inter_l2p_global_edge_index"],
            edge_attr_l2p,
            batch,
            num_graphs,
        ) - self.bias_ligandpocket(
            fine_x,
            rel["inter_l2p_global_edge_index"],
            edge_attr_l2p,
            batch,
            num_graphs,
        )
        pred_pl = self.inter_atompairs_pl(
            fine_x,
            rel["inter_p2l_global_edge_index"],
            edge_attr_p2l,
            batch,
            num_graphs,
        ) - self.bias_pocketligand(
            fine_x,
            rel["inter_p2l_global_edge_index"],
            edge_attr_p2l,
            batch,
            num_graphs,
        )
        pred_pair = 0.5 * (pred_lp + pred_pl)

        h_l = self._pool_mean(x_l, batch_l, num_graphs)
        h_p = self._pool_mean(x_p, batch_p, num_graphs)
        h_fine = torch.cat([h_l, h_p], dim=-1)

        h_coarse = self._pool_mean(coarse_x, coarse_batch, num_graphs)
        h_coarse = self.coarse_to_fusion(h_coarse)

        fusion_tokens = torch.stack([h_fine, h_coarse], dim=1)
        fusion_tokens = self.fusion_transformer(fusion_tokens)
        h_graph = fusion_tokens.mean(dim=1)

        pred_graph = self.fusion_pred(h_graph).view(-1)

        pred, _ = self.prediction_fusion(h_fine, h_coarse, pred_pair, pred_graph)
        if return_components:
            return (
                pred.view(-1),
                pred_graph.view(-1),
                pred_lp.view(-1),
                pred_pl.view(-1),
            )
        return pred.view(-1)


