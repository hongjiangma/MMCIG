import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear
from torch_geometric.nn import GraphNorm
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import softmax, to_dense_batch
try:
    from torch_geometric.utils import scatter
except ImportError:  # PyG <= 2.0 compatibility
    from torch_scatter import scatter


class BatchTransformerEncoder(nn.Module):
    """Transformer encoder for variable-size batched graphs."""

    def __init__(self, hidden_dim, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, batch):
        if x.numel() == 0:
            return x

        dense_x, mask = to_dense_batch(x, batch)
        out = self.encoder(dense_x, src_key_padding_mask=~mask)
        out = self.norm(out + dense_x)
        return out[mask]


class PairTransformerFusion(nn.Module):
    """
    Fuse fine/coarse graph-level features:
    first concatenate fine features, then run 3-layer Transformer over [fine, coarse] tokens.
    """

    def __init__(self, d_model, num_heads=8, num_layers=3, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens):
        out = self.encoder(tokens)
        out = self.norm(out + tokens)
        return out


class CosineCutoff(nn.Module):
    def __init__(self, cutoff):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, distances):
        cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff) + 1.0)
        cutoffs = cutoffs * (distances < self.cutoff).float()
        return cutoffs


class ExpNormalSmearing(nn.Module):
    def __init__(self, cutoff=5.0, num_rbf=32):
        super().__init__()
        self.cutoff = cutoff
        self.num_rbf = num_rbf
        self.cutoff_fn = CosineCutoff(cutoff)
        self.alpha = 5.0 / cutoff
        means, betas = self._initial_params()
        self.register_buffer("means", means)
        self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = torch.exp(torch.scalar_tensor(-self.cutoff))
        means = torch.linspace(start_value, 1, self.num_rbf)
        betas = torch.tensor([(2 / self.num_rbf * (1 - start_value)) ** -2] * self.num_rbf)
        return means, betas

    def forward(self, dist):
        dist = dist.unsqueeze(-1)
        return self.cutoff_fn(dist) * torch.exp(-self.betas * (torch.exp(self.alpha * (-dist)) - self.means) ** 2)


class NeighborEmbedding(MessagePassing):
    """
    MMCIG node initialization with intra + inter neighbor aggregation (distance-RBF only).
    """

    def __init__(self, input_channels, hidden_channels, num_dist_rbf_intra, num_dist_rbf_inter, cutoff_intra, cutoff_inter):
        super().__init__(aggr="add")
        self.lin_t = nn.Sequential(nn.Linear(input_channels, hidden_channels), nn.SiLU())

        self.s_proj = nn.Linear(input_channels, hidden_channels)
        self.t_proj = nn.Linear(input_channels, hidden_channels)

        self.dist_t_proj = nn.Linear(num_dist_rbf_intra, hidden_channels)
        self.dist_s2t_proj = nn.Linear(num_dist_rbf_inter, hidden_channels)
        self.trans_inter = nn.Linear(hidden_channels, hidden_channels)
        self.combine = nn.Linear(hidden_channels * 3, hidden_channels)

        self.cutoff_intra = CosineCutoff(cutoff_intra)
        self.cutoff_inter = CosineCutoff(cutoff_inter)

    def forward(self, x_s, x_t, edge_index_t, edge_index_s2t, dist_t, dist_s2t, rbf_dist_t, rbf_dist_s2t):
        x = self.lin_t(x_t)

        if edge_index_t.numel() == 0:
            x_neighbors_t = x.new_zeros((x_t.size(0), x.size(-1)))
        else:
            c_t = self.cutoff_intra(dist_t)
            w_t = self.dist_t_proj(rbf_dist_t) * c_t.view(-1, 1)
            x_neighbors_t = self.propagate(edge_index_t, x=self.t_proj(x_t), w=w_t, size=None)

        if edge_index_s2t.numel() == 0:
            x_neighbors_s2t = x.new_zeros((x_t.size(0), x.size(-1)))
        else:
            c_s2t = self.cutoff_inter(dist_s2t)
            w_s2t = self.dist_s2t_proj(rbf_dist_s2t) * c_s2t.view(-1, 1)
            x_neighbors_s2t = self.propagate(
                edge_index_s2t,
                x=self.s_proj(x_s),
                w=w_s2t,
                size=(x_s.size(0), x_t.size(0)),
            )
            x_neighbors_s2t = self.trans_inter(x_neighbors_s2t)

        out = self.combine(torch.cat([x, x_neighbors_t, x_neighbors_s2t], dim=1))
        return out

    def message(self, x_j, w):
        return x_j * w


class EdgeEmbedding(MessagePassing):
    """MMCIG edge initialization with distance RBF and endpoint features."""

    def __init__(self, num_rbf, hidden_channels, edge_type="intra", num_edge_types=0):
        super().__init__(aggr=None)
        self.rbf_proj = nn.Linear(num_rbf, hidden_channels)
        self.edge_type_emb = nn.Embedding(num_edge_types, hidden_channels) if num_edge_types > 0 else None
        if edge_type == "inter":
            self.cat_proj = nn.Linear(hidden_channels * 2, hidden_channels)
        else:
            self.cat_proj = None

    def forward(self, edge_index, dist_rbf, x_s, x_t, edge_type=None):
        if edge_index.numel() == 0:
            return x_s.new_zeros((0, x_s.size(-1)))
        if edge_type is None:
            edge_type = edge_index.new_zeros(edge_index.size(1))
        return self.propagate(edge_index, x_s=x_s, x_t=x_t, rbf=dist_rbf, edge_type=edge_type)

    def message(self, x_s_j, x_t_i, rbf, edge_type=None):
        rbf = self.rbf_proj(rbf)
        if self.edge_type_emb is not None and edge_type is not None:
            rbf = rbf + self.edge_type_emb(edge_type.long())
        if self.cat_proj is not None:
            return self.cat_proj(torch.cat([x_s_j * rbf, x_t_i * rbf], dim=1))
        return (x_s_j + x_t_i) * rbf

    def aggregate(self, features, index):
        return features

class BaseConv(MessagePassing):
    def __init__(self, hidden_channels, with_update_edge=True, act=nn.SiLU(), aggr="add", node_dim=0):
        super().__init__(aggr=aggr, node_dim=node_dim)
        self.hidden_channels = hidden_channels
        self.with_update_edge = with_update_edge
        self.act = act

        if with_update_edge:
            self.f_proj = nn.Linear(hidden_channels, hidden_channels * 3)
            self.cat_f_proj = nn.Linear(hidden_channels * 2, hidden_channels)

    def edge_update(self, f_ji, x_j, x_i):
        if not self.with_update_edge:
            return f_ji
        f1, f2, f3 = torch.split(self.act(self.f_proj(f_ji)), self.hidden_channels, dim=1)
        return f1 + self.act(self.cat_f_proj(torch.cat([f2 * x_j, f3 * x_i], dim=1)))


class ConvLayer(BaseConv):
    """MMCIG relation-aware convolution layer without spherical/torsion embeddings."""

    def __init__(self, hidden_channels, cutoff=8.0, act=nn.SiLU(), conv_type="intra", **kwargs):
        super().__init__(hidden_channels, act=act, **kwargs)
        self.conv_type = conv_type
        self.node_proj = nn.Linear(hidden_channels, hidden_channels)
        self.dv_proj = nn.Linear(hidden_channels, hidden_channels)
        if conv_type == "intra":
            self.final_proj = nn.Linear(hidden_channels, hidden_channels)
        else:
            self.final_proj = nn.Linear(hidden_channels * 2, hidden_channels)
        self.cutoff = CosineCutoff(cutoff)

    def forward(self, x_s, x_t, edge_index, edge_attr, dist):
        if edge_index.numel() == 0:
            if self.conv_type == "intra":
                out = self.act(self.final_proj(x_t))
            else:
                out = self.act(self.final_proj(torch.cat([x_t, torch.zeros_like(x_t)], dim=1)))
            return out, edge_attr

        msg = self.propagate(
            edge_index,
            v=self.node_proj(x_s),
            f_ji=edge_attr,
            r_ji=dist,
            size=(x_s.size(0), x_t.size(0)),
        )
        new_edge_attr = self.edge_updater(
            edge_index,
            f_ji=edge_attr,
            x=(x_s, x_t),
            size=(x_s.size(0), x_t.size(0)),
        )

        if self.conv_type == "intra":
            out = self.act(self.final_proj(x_t + msg))
        else:
            out = self.act(self.final_proj(torch.cat([x_t, msg], dim=1)))
        return out, new_edge_attr

    def message(self, v_j, f_ji, r_ji):
        dv = self.act(self.dv_proj(f_ji)) * self.cutoff(r_ji).view(-1, 1)
        return v_j * dv


class ConvLayerAtt(BaseConv):
    """MMCIG relation-aware attention convolution layer without spherical/torsion embeddings."""

    def __init__(self, hidden_channels, num_heads, cutoff=5.0, act=nn.SiLU(), attn_act=nn.SiLU(), conv_type="intra", **kwargs):
        super().__init__(hidden_channels, act=act, **kwargs)
        if hidden_channels % num_heads != 0:
            raise ValueError("hidden_channels must be divisible by num_heads.")
        self.conv_type = conv_type
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.attn_act = attn_act

        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels)
        self.dk_proj = nn.Linear(hidden_channels, hidden_channels)
        self.dv_proj = nn.Linear(hidden_channels, hidden_channels)
        self.o_att = nn.Linear(hidden_channels, hidden_channels)

        if conv_type == "intra":
            self.final_proj = nn.Linear(hidden_channels, hidden_channels)
        else:
            self.final_proj = nn.Linear(hidden_channels * 2, hidden_channels)
        self.cutoff = CosineCutoff(cutoff)

    def forward(self, x_s, x_t, edge_index, edge_attr, dist):
        if edge_index.numel() == 0:
            if self.conv_type == "intra":
                out = self.attn_act(self.final_proj(x_t))
            else:
                out = self.attn_act(self.final_proj(torch.cat([x_t, torch.zeros_like(x_t)], dim=1)))
            return out, edge_attr

        q = self.q_proj(x_t).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x_s).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(x_s).reshape(-1, self.num_heads, self.head_dim)
        dk = self.attn_act(self.dk_proj(edge_attr)).reshape(-1, self.num_heads, self.head_dim)
        dv = self.attn_act(self.dv_proj(edge_attr)).reshape(-1, self.num_heads, self.head_dim)

        msg = self.propagate(
            edge_index,
            q=q,
            k=k,
            v=v,
            dk=dk,
            dv=dv,
            r_ji=dist,
            size=(x_s.size(0), x_t.size(0)),
        )
        msg = msg.reshape(-1, self.hidden_channels)
        msg = self.attn_act(self.o_att(msg))

        new_edge_attr = self.edge_updater(
            edge_index,
            f_ji=edge_attr,
            x=(x_s, x_t),
            size=(x_s.size(0), x_t.size(0)),
        )

        if self.conv_type == "intra":
            out = self.attn_act(self.final_proj(x_t + msg))
        else:
            out = self.attn_act(self.final_proj(torch.cat([x_t, msg], dim=1)))
        return out, new_edge_attr

    def message(self, q_i, k_j, v_j, dk, dv, r_ji):
        attn = (q_i * k_j * dk).sum(dim=-1) / math.sqrt(self.head_dim)
        attn = self.attn_act(attn) * self.cutoff(r_ji).unsqueeze(1)
        return v_j * dv * attn.unsqueeze(2)


class HeteConv(nn.Module):
    def __init__(
        self,
        hidden_channels=256,
        cutoff_intra=6.0,
        cutoff_inter=6.0,
        num_res_layers=3,
        num_heads=8,
        act=nn.SiLU(),
        attn_act=nn.SiLU(),
        with_update_edge=True,
        with_reslayer=True,
        inter_att=True,
        intra_att=False,
    ):
        super().__init__()

        intra_conv_kwargs = dict(
            hidden_channels=hidden_channels,
            cutoff=cutoff_intra,
            act=act,
            with_update_edge=with_update_edge,
            conv_type="intra",
        )
        inter_conv_kwargs = dict(
            hidden_channels=hidden_channels,
            cutoff=cutoff_inter,
            act=act,
            with_update_edge=with_update_edge,
            conv_type="inter",
        )

        intra_conv_cls = ConvLayerAtt if intra_att else ConvLayer
        inter_conv_cls = ConvLayerAtt if inter_att else ConvLayer

        if intra_att:
            intra_conv_kwargs["num_heads"] = num_heads
            intra_conv_kwargs["attn_act"] = attn_act
        if inter_att:
            inter_conv_kwargs["num_heads"] = num_heads
            inter_conv_kwargs["attn_act"] = attn_act

        self.conv_t = intra_conv_cls(**intra_conv_kwargs)
        self.conv_s2t = inter_conv_cls(**inter_conv_kwargs)

        self.cat_proj = nn.Linear(hidden_channels * 2, hidden_channels)
        self.with_reslayer = with_reslayer
        self.act = act
        if with_reslayer:
            self.lins = nn.ModuleList([nn.Linear(hidden_channels, hidden_channels) for _ in range(num_res_layers)])
        self.gn = GraphNorm(hidden_channels)

    def forward(
        self,
        x_s,
        x_t,
        edge_attr_t,
        edge_attr_s2t,
        edge_index_t,
        edge_index_s2t,
        dist_t,
        dist_s2t,
        batch,
    ):
        h_t_homo, edge_attr_t = self.conv_t(
            x_s=x_t,
            x_t=x_t,
            edge_index=edge_index_t,
            edge_attr=edge_attr_t,
            dist=dist_t,
        )

        h_t_hete, edge_attr_s2t = self.conv_s2t(
            x_s=x_s,
            x_t=x_t,
            edge_index=edge_index_s2t,
            edge_attr=edge_attr_s2t,
            dist=dist_s2t,
        )

        h_t = torch.cat([h_t_homo, h_t_hete], dim=1)
        h_t = self.act(self.cat_proj(h_t))
        x_t = x_t + h_t

        if self.with_reslayer:
            for lin in self.lins:
                x_t = self.act(lin(x_t)) + x_t

        x_t = self.gn(x_t, batch)
        return x_t, edge_attr_t, edge_attr_s2t


class InteractionLayer(nn.Module):
    """MMCIG fine-grained interaction pattern: ligand/pocket dual channels in parallel."""

    def __init__(self, **kwargs):
        super().__init__()
        self.hete_conv_l = HeteConv(**kwargs)
        self.hete_conv_p = HeteConv(**kwargs)

    def forward(
        self,
        x_l,
        x_p,
        edge_attr_l,
        edge_attr_p,
        edge_attr_l2p,
        edge_attr_p2l,
        batch_l,
        batch_p,
        edge_index,
        dist,
    ):
        h_l, edge_attr_l, edge_attr_p2l = self.hete_conv_l(
            x_p,
            x_l,
            edge_attr_l,
            edge_attr_p2l,
            edge_index["l"],
            edge_index["p2l"],
            dist["l"],
            dist["p2l"],
            batch_l,
        )

        h_p, edge_attr_p, edge_attr_l2p = self.hete_conv_p(
            x_l,
            x_p,
            edge_attr_p,
            edge_attr_l2p,
            edge_index["p"],
            edge_index["l2p"],
            dist["p"],
            dist["l2p"],
            batch_p,
        )

        return h_l, h_p, edge_attr_l, edge_attr_p, edge_attr_l2p, edge_attr_p2l


class FineToCoarseAggregator(nn.Module):
    """Attention-style atom-to-coarse pooling conditioned on current coarse state."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.fine_proj = nn.Linear(hidden_dim, hidden_dim)
        self.coarse_proj = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, fine_x, atom_to_coarse, coarse_x):
        if fine_x.numel() == 0 or coarse_x.numel() == 0:
            return coarse_x, coarse_x.new_zeros((coarse_x.size(0), coarse_x.size(-1)))

        parent_x = coarse_x[atom_to_coarse]
        attn_logits = self.score(
            self.fine_proj(fine_x) + self.coarse_proj(parent_x)
        ).view(-1)
        alpha = softmax(attn_logits, atom_to_coarse, num_nodes=coarse_x.size(0))
        pooled = scatter(
            alpha.unsqueeze(-1) * self.value_proj(fine_x),
            atom_to_coarse,
            dim=0,
            dim_size=coarse_x.size(0),
            reduce="sum",
        )
        fused = torch.cat([coarse_x, pooled], dim=-1)
        coarse_x = self.norm(coarse_x + self.gate(fused) * self.update(fused))
        return coarse_x, pooled


class CoarseEdgeEncoder(nn.Module):
    def __init__(self, edge_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

    def forward(self, edge_attr):
        if edge_attr.numel() == 0:
            return edge_attr.new_zeros((0, self.net[0].out_features))
        return self.net(edge_attr)


class CoarseEdgeAwareConv(MessagePassing):
    def __init__(self, hidden_dim):
        super().__init__(aggr="add")
        self.src_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dst_proj = nn.Linear(hidden_dim, hidden_dim)
        self.msg_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        if x.numel() == 0 or edge_index.numel() == 0:
            return x
        msg = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        out = self.out_proj(torch.cat([x, msg], dim=-1))
        return self.norm(x + out)

    def message(self, x_j, x_i, edge_attr):
        raw = torch.cat([self.src_proj(x_j), self.dst_proj(x_i), edge_attr], dim=-1)
        return self.msg_proj(raw) * self.edge_gate(edge_attr)


class CoarseInteractionLayer(nn.Module):
    """Edge-aware coarse graph update followed by graph-wise transformer mixing."""

    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.edge_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.local_conv = CoarseEdgeAwareConv(hidden_dim)
        self.global_transformer = BatchTransformerEncoder(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=1,
            dropout=dropout,
        )
        self.node_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        if x.numel() == 0:
            return x, edge_attr

        if edge_index.numel() > 0 and edge_attr.numel() > 0:
            src, dst = edge_index
            edge_delta = self.edge_update(torch.cat([x[src], x[dst], edge_attr], dim=-1))
            edge_attr = self.edge_norm(edge_attr + edge_delta)
            local_x = self.local_conv(x, edge_index, edge_attr)
        else:
            local_x = x

        global_x = self.global_transformer(local_x, batch)
        x = self.node_norm(local_x + global_x)
        return x, edge_attr


class CoarseToFineBroadcast(nn.Module):
    """Broadcast parent coarse context back to each atom through gated residual update."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.parent_proj = nn.Linear(hidden_dim, hidden_dim)
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, fine_x, coarse_x, atom_to_coarse):
        if fine_x.numel() == 0 or coarse_x.numel() == 0:
            return fine_x, fine_x.new_zeros((fine_x.size(0), fine_x.size(-1)))

        parent_x = self.parent_proj(coarse_x[atom_to_coarse])
        fused = torch.cat([fine_x, parent_x], dim=-1)
        msg = self.gate(fused) * parent_x
        fine_x = self.norm(fine_x + self.update(torch.cat([fine_x, msg], dim=-1)))
        return fine_x, msg


class HierarchicalInteractionBlock(nn.Module):
    """One fine->coarse->fine co-evolution block."""

    def __init__(self, fine_block, hidden_dim, coarse_num_heads=4, dropout=0.1):
        super().__init__()
        self.fine_block = fine_block
        self.fine_to_coarse = FineToCoarseAggregator(hidden_dim)
        self.coarse_block = CoarseInteractionLayer(hidden_dim, num_heads=coarse_num_heads, dropout=dropout)
        self.coarse_to_fine = CoarseToFineBroadcast(hidden_dim)

    def forward(
        self,
        x_l,
        x_p,
        edge_attr_l,
        edge_attr_p,
        edge_attr_l2p,
        edge_attr_p2l,
        batch_l,
        batch_p,
        edge_index,
        dist,
        rel,
        num_nodes,
        x_c,
        coarse_edge_index,
        coarse_edge_attr,
        coarse_batch,
        atom_to_coarse_global,
    ):
        x_l, x_p, edge_attr_l, edge_attr_p, edge_attr_l2p, edge_attr_p2l = self.fine_block(
            x_l,
            x_p,
            edge_attr_l,
            edge_attr_p,
            edge_attr_l2p,
            edge_attr_p2l,
            batch_l,
            batch_p,
            edge_index=edge_index,
            dist=dist,
        )

        fine_x = x_l.new_zeros((num_nodes, x_l.size(-1)))
        fine_x[rel["ligand_ids"]] = x_l
        fine_x[rel["pocket_ids"]] = x_p

        x_c, _ = self.fine_to_coarse(fine_x, atom_to_coarse_global, x_c)
        x_c, coarse_edge_attr = self.coarse_block(x_c, coarse_edge_index, coarse_edge_attr, coarse_batch)
        fine_x, coarse_context = self.coarse_to_fine(fine_x, x_c, atom_to_coarse_global)

        x_l = fine_x[rel["ligand_ids"]]
        x_p = fine_x[rel["pocket_ids"]]
        return (
            x_l,
            x_p,
            edge_attr_l,
            edge_attr_p,
            edge_attr_l2p,
            edge_attr_p2l,
            x_c,
            coarse_edge_attr,
            fine_x,
            coarse_context,
        )


class PredictionFusionGate(nn.Module):
    """Learn the trade-off between fine pair prediction and graph-level multi-granularity prediction."""

    def __init__(self, graph_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(graph_dim * 2 + 2, graph_dim),
            nn.SiLU(),
            nn.Linear(graph_dim, 1),
        )

    def forward(self, h_fine, h_coarse, pred_pair, pred_graph):
        features = torch.cat([h_fine, h_coarse, pred_pair.unsqueeze(-1), pred_graph.unsqueeze(-1)], dim=-1)
        alpha = torch.sigmoid(self.net(features)).view(-1)
        pred = alpha * pred_pair + (1.0 - alpha) * pred_graph
        return pred, alpha


class DirectionalAtomPairAffinity(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.prj_src = Linear(hidden_dim, hidden_dim)
        self.prj_dst = Linear(hidden_dim, hidden_dim)
        self.prj_edge = Linear(hidden_dim, hidden_dim)
        self.fc = Linear(hidden_dim, 1)

    def forward(self, x, edge_index, edge_attr, batch, num_graphs):
        if num_graphs == 0:
            return x.new_zeros((0,))
        if edge_index.numel() == 0:
            return x.new_zeros((num_graphs,))

        src, dst = edge_index
        pair_feat = self.prj_src(x[src]) * self.prj_dst(x[dst]) * self.prj_edge(edge_attr)
        score = self.fc(pair_feat).view(-1)
        return scatter(score, batch[src], dim=0, dim_size=num_graphs, reduce="sum")


class DirectionalBiasCorrection(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.prj_src = Linear(hidden_dim, hidden_dim)
        self.prj_dst = Linear(hidden_dim, hidden_dim)
        self.prj_edge = Linear(hidden_dim, hidden_dim)

        self.w_src = Linear(hidden_dim, hidden_dim)
        self.w_dst = Linear(hidden_dim, hidden_dim)
        self.w_edge = Linear(hidden_dim, hidden_dim)

        self.lin_att = nn.Sequential(nn.PReLU(), Linear(hidden_dim, 1))
        self.fc = FC(hidden_dim, hidden_dim, 2, 0.1, 1)

    def forward(self, x, edge_index, edge_attr, batch, num_graphs):
        if num_graphs == 0:
            return x.new_zeros((0,))
        if edge_index.numel() == 0:
            return x.new_zeros((num_graphs,))

        src, dst = edge_index
        att_feat = self.prj_src(x[src]) + self.prj_dst(x[dst]) + self.prj_edge(edge_attr)
        att_logits = self.lin_att(att_feat).view(-1)
        alpha = softmax(att_logits, dst, num_nodes=x.size(0))

        score_feat = self.w_src(x[src]) * self.w_dst(x[dst]) * self.w_edge(edge_attr)
        pooled = scatter(alpha.unsqueeze(-1) * score_feat, batch[src], dim=0, dim_size=num_graphs, reduce="sum")
        return self.fc(pooled).view(-1)


class FC(nn.Module):
    def __init__(self, d_graph_layer, d_FC_layer, n_FC_layer, dropout, n_tasks):
        super().__init__()
        self.d_graph_layer = d_graph_layer
        self.d_FC_layer = d_FC_layer
        self.n_FC_layer = n_FC_layer
        self.dropout = dropout
        self.predict = nn.ModuleList()
        for j in range(self.n_FC_layer):
            if j == 0:
                self.predict.append(nn.Linear(self.d_graph_layer, self.d_FC_layer))
                self.predict.append(nn.Dropout(self.dropout))
                self.predict.append(nn.LeakyReLU())
                self.predict.append(nn.BatchNorm1d(d_FC_layer))
            if j == self.n_FC_layer - 1:
                self.predict.append(nn.Linear(self.d_FC_layer, n_tasks))
            else:
                self.predict.append(nn.Linear(self.d_FC_layer, self.d_FC_layer))
                self.predict.append(nn.Dropout(self.dropout))
                self.predict.append(nn.LeakyReLU())
                self.predict.append(nn.BatchNorm1d(d_FC_layer))

    def forward(self, h):
        for layer in self.predict:
            h = layer(h)
        return h
