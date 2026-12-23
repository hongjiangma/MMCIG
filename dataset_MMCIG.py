# %%
import argparse
import math
import multiprocessing
import os
import pickle
import warnings
from itertools import repeat

import networkx as nx
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import BRICS
from scipy.spatial import distance_matrix
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

RDLogger.DisableLog("rdApp.*")
np.set_printoptions(threshold=np.inf)
warnings.filterwarnings("ignore")


ATOM_SYMBOLS = ("C", "N", "O", "S", "F", "P", "Cl", "Br", "I")
RESIDUE_TYPES = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
)
ATOM_ROLES = ("N", "CA", "C", "O", "CB", "sidechain-other")
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
POSITIVE_RESIDUES = {"LYS", "ARG", "HIS"}
NEGATIVE_RESIDUES = {"ASP", "GLU"}
AROMATIC_RESIDUES = {"PHE", "TYR", "TRP", "HIS"}
HYDROPHOBIC_RESIDUES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "TYR", "PRO"}
DONOR_RESIDUE_ATOMS = {
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TRP": {"NE1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
}
ACCEPTOR_RESIDUE_ATOMS = {
    "ASN": {"OD1"},
    "ASP": {"OD1", "OD2"},
    "GLN": {"OE1"},
    "GLU": {"OE1", "OE2"},
    "HIS": {"ND1", "NE2"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
    "MET": {"SD"},
}
BASE_ATOM_FEAT_DIM = len(ATOM_SYMBOLS) + 1 + 7 + 7 + 5 + 1 + 5
PROTEIN_CONTEXT_DIM = len(RESIDUE_TYPES) + len(ATOM_ROLES) + 2 + 6
NODE_FEATURE_DIM = BASE_ATOM_FEAT_DIM + PROTEIN_CONTEXT_DIM
GRAPH_TYPE_DEFAULT = "Graph_MMCIG"
GRAPH_TYPE_V2 = "Graph_MMCIG_V2"
PROTEIN_BOND_EDGE_TYPE = 0
PROTEIN_SPATIAL_EDGE_TYPE = 1


def _distance_tag(distance):
    if float(distance).is_integer():
        return str(int(distance))
    return str(distance)


class PLIData(Data):
    """
    Custom Data object that keeps coarse-level edge indexing correct after batching.
    """

    def __inc__(self, key, value, *args, **kwargs):
        if key == "coarse_edge_index":
            return self.coarse_x.size(0)
        if key == "atom_to_coarse":
            # atom_to_coarse stores graph-local coarse ids, so no offset on batch cat.
            return 0
        if key == "intra_l_edge_index":
            return self.ligand_x.size(0)
        if key == "intra_p_edge_index":
            return self.pocket_x.size(0)
        if key == "intra_p_bond_edge_index":
            return self.pocket_x.size(0)
        if key == "inter_l2p_edge_index":
            return torch.tensor([[self.ligand_x.size(0)], [self.pocket_x.size(0)]], dtype=torch.long, device=value.device)
        if key == "inter_p2l_edge_index":
            return torch.tensor([[self.pocket_x.size(0)], [self.ligand_x.size(0)]], dtype=torch.long, device=value.device)
        return super().__inc__(key, value, *args, **kwargs)


def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def _normalize_residue_name(residue_name):
    residue_name = (residue_name or "").strip().upper()
    return residue_name if residue_name in RESIDUE_TYPES[:-1] else "UNK"


def _normalize_atom_name(atom):
    info = atom.GetPDBResidueInfo()
    if info is None:
        return ""
    return info.GetName().strip().upper()


def _atom_role(atom_name):
    if atom_name == "N":
        return "N"
    if atom_name == "CA":
        return "CA"
    if atom_name == "C":
        return "C"
    if atom_name in {"O", "OXT"}:
        return "O"
    if atom_name == "CB":
        return "CB"
    return "sidechain-other"


def _base_atom_features(atom, explicit_H=True):
    results = one_of_k_encoding_unk(atom.GetSymbol(), list(ATOM_SYMBOLS) + ["Unknown"]) + one_of_k_encoding_unk(
            atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6]
        ) + one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6]) + one_of_k_encoding_unk(
            atom.GetHybridization(),
            [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
            ],
        ) + [
            atom.GetIsAromatic()
        ]

    if explicit_H:
        results += one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])

    return np.array(results, dtype=np.float32)


def _protein_donor_acceptor_flags(atom, residue_name, atom_name):
    donor = 0.0
    acceptor = 0.0

    if atom_name == "N" and residue_name != "PRO":
        donor = 1.0
    if atom_name in {"O", "OXT"}:
        acceptor = 1.0

    if atom_name in DONOR_RESIDUE_ATOMS.get(residue_name, set()):
        donor = 1.0
    if atom_name in ACCEPTOR_RESIDUE_ATOMS.get(residue_name, set()):
        acceptor = 1.0

    if residue_name == "UNK":
        atomic_num = atom.GetAtomicNum()
        if atomic_num in {7, 8, 16} and atom.GetFormalCharge() >= 0:
            donor = 1.0
        if atomic_num in {7, 8, 16} and atom.GetFormalCharge() <= 0:
            acceptor = 1.0

    return donor, acceptor


def _protein_context_features(atom):
    info = atom.GetPDBResidueInfo()
    residue_name = _normalize_residue_name(info.GetResidueName() if info is not None else "UNK")
    atom_name = _normalize_atom_name(atom)
    atom_role = _atom_role(atom_name)
    is_backbone = float(atom_name in BACKBONE_ATOMS)
    is_sidechain = 1.0 - is_backbone
    donor, acceptor = _protein_donor_acceptor_flags(atom, residue_name, atom_name)

    context = (
        one_of_k_encoding_unk(residue_name, list(RESIDUE_TYPES))
        + one_of_k_encoding_unk(atom_role, list(ATOM_ROLES))
        + [
            is_backbone,
            is_sidechain,
            float(residue_name in POSITIVE_RESIDUES),
            float(residue_name in NEGATIVE_RESIDUES),
            float(residue_name in AROMATIC_RESIDUES),
            float(residue_name in HYDROPHOBIC_RESIDUES),
            donor,
            acceptor,
        ]
    )
    return np.array(context, dtype=np.float32)


def ligand_atom_features(atom):
    return np.concatenate(
        [
            _base_atom_features(atom),
            np.zeros(PROTEIN_CONTEXT_DIM, dtype=np.float32),
        ],
        axis=0,
    )


def pocket_atom_features(atom):
    return np.concatenate(
        [
            _base_atom_features(atom),
            _protein_context_features(atom),
        ],
        axis=0,
    )


def atom_features(mol, graph, feature_fn):
    for atom in mol.GetAtoms():
        atom_feats = feature_fn(atom)
        if atom_feats.shape[0] != NODE_FEATURE_DIM:
            raise ValueError(
                f"Unexpected atom feature dim {atom_feats.shape[0]}, expected {NODE_FEATURE_DIM}."
            )
        graph.add_node(atom.GetIdx(), feats=torch.from_numpy(atom_feats))


def _edges_to_tensor(edges):
    if len(edges) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def _tensor_to_edge_pairs(edge_index):
    if edge_index.numel() == 0:
        return []
    src, dst = edge_index
    return [(int(u), int(v)) for u, v in zip(src.tolist(), dst.tolist())]


def _to_undirected_edge_pairs(edge_pairs):
    return {tuple(sorted((u, v))) for u, v in edge_pairs if u != v}


def get_bond_edge_index(mol):
    edges = set()
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        if i == j:
            continue
        edges.add((i, j))
        edges.add((j, i))
    return _edges_to_tensor(sorted(edges))


def get_spatial_edge_index(pos, radius=5.0, topk=None, exclude_undirected_edges=None):
    atom_num = len(pos)
    if atom_num == 0:
        return torch.empty((2, 0), dtype=torch.long)

    use_radius = radius is not None and float(radius) > 0
    use_topk = topk is not None and int(topk) > 0
    if not use_radius and not use_topk:
        return torch.empty((2, 0), dtype=torch.long)

    exclude_undirected_edges = exclude_undirected_edges or set()
    dis_matrix = distance_matrix(pos, pos)
    np.fill_diagonal(dis_matrix, np.inf)

    spatial_edges = set()
    for src in range(atom_num):
        dst_ids = np.where(np.isfinite(dis_matrix[src]))[0]
        if use_radius:
            dst_ids = dst_ids[dis_matrix[src, dst_ids] <= float(radius)]
        if dst_ids.size == 0:
            continue

        sorted_order = np.argsort(dis_matrix[src, dst_ids], kind="stable")
        dst_ids = dst_ids[sorted_order]
        if use_topk:
            dst_ids = dst_ids[: int(topk)]

        for dst in dst_ids.tolist():
            if src == dst:
                continue
            if tuple(sorted((src, dst))) in exclude_undirected_edges:
                continue
            spatial_edges.add((int(src), int(dst)))

    return _edges_to_tensor(sorted(spatial_edges))


def merge_protein_edge_index(bond_edge_index, spatial_edge_index):
    bond_edges = _tensor_to_edge_pairs(bond_edge_index)
    spatial_edges = _tensor_to_edge_pairs(spatial_edge_index)
    bond_edge_set = set(bond_edges)

    merged_edges = list(bond_edges)
    edge_types = [PROTEIN_BOND_EDGE_TYPE] * len(bond_edges)
    for edge in spatial_edges:
        if edge in bond_edge_set:
            continue
        merged_edges.append(edge)
        edge_types.append(PROTEIN_SPATIAL_EDGE_TYPE)

    return _edges_to_tensor(merged_edges), torch.tensor(edge_types, dtype=torch.long)


def _graph_variant_suffix(use_protein_spatial_edges, protein_spatial_radius, protein_spatial_topk, coarse_use_protein_spatial):
    if not use_protein_spatial_edges and not coarse_use_protein_spatial:
        return ""

    parts = []
    if use_protein_spatial_edges:
        parts.append(f"psr{_distance_tag(protein_spatial_radius)}")
        parts.append(f"k{int(protein_spatial_topk)}" if protein_spatial_topk else "kall")
    else:
        parts.append("nospatial")
    parts.append("csp" if coarse_use_protein_spatial else "cbond")
    return "_" + "_".join(parts)



def mol2graph(mol, feature_fn):
    graph = nx.Graph()
    atom_features(mol, graph, feature_fn)
    x = torch.stack([feats["feats"] for _, feats in graph.nodes(data=True)])
    edge_index = get_bond_edge_index(mol)
    return x, edge_index


def pocket_mol2graph(
    pocket,
    protein_spatial_radius=5.0,
    protein_spatial_topk=None,
    use_protein_spatial_edges=True,
):
    x, bond_edge_index = mol2graph(pocket, pocket_atom_features)
    spatial_edge_index = torch.empty((2, 0), dtype=torch.long)
    if use_protein_spatial_edges:
        spatial_edge_index = get_spatial_edge_index(
            pocket.GetConformers()[0].GetPositions(),
            radius=protein_spatial_radius,
            topk=protein_spatial_topk,
            exclude_undirected_edges=_to_undirected_edge_pairs(_tensor_to_edge_pairs(bond_edge_index)),
        )

    merged_edge_index, edge_type = merge_protein_edge_index(bond_edge_index, spatial_edge_index)
    return x, bond_edge_index, spatial_edge_index, merged_edge_index, edge_type


def inter_graph(ligand, pocket, dis_threshold=5.0):
    atom_num_l = ligand.GetNumAtoms()
    pos_l = ligand.GetConformers()[0].GetPositions()
    pos_p = pocket.GetConformers()[0].GetPositions()

    dis_matrix = distance_matrix(pos_l, pos_p)
    node_idx = np.where(dis_matrix < dis_threshold)
    edges_l2p_local = [(int(i), int(j)) for i, j in zip(node_idx[0], node_idx[1])]
    edges_p2l_local = [(dst, src) for src, dst in edges_l2p_local]
    edges_l2p_global = [(src, dst + atom_num_l) for src, dst in edges_l2p_local]
    edges_p2l_global = [(src + atom_num_l, dst) for src, dst in edges_p2l_local]
    directed_edges = edges_l2p_global + edges_p2l_global
    return (
        _edges_to_tensor(directed_edges),
        _edges_to_tensor(edges_l2p_global),
        _edges_to_tensor(edges_p2l_global),
        _edges_to_tensor(edges_l2p_local),
        _edges_to_tensor(edges_p2l_local),
    )


def build_ligand_fragment_ids(ligand):
    """
    Build ligand coarse ids from BRICS fragments.
    """
    atom_num = ligand.GetNumAtoms()
    if atom_num == 0:
        return torch.empty((0,), dtype=torch.long), 0

    try:
        bond_ids = []
        for (a, b), _ in BRICS.FindBRICSBonds(ligand):
            bond = ligand.GetBondBetweenAtoms(int(a), int(b))
            if bond is not None:
                bond_ids.append(bond.GetIdx())

        if len(bond_ids) > 0:
            frag_mol = Chem.FragmentOnBonds(ligand, bond_ids, addDummies=False)
            frags = Chem.GetMolFrags(frag_mol, asMols=False, sanitizeFrags=False)
        else:
            frags = Chem.GetMolFrags(ligand, asMols=False, sanitizeFrags=False)
    except Exception:
        frags = [tuple(range(atom_num))]

    atom_to_frag = torch.zeros((atom_num,), dtype=torch.long)
    for frag_id, atom_ids in enumerate(frags):
        atom_to_frag[list(atom_ids)] = frag_id

    return atom_to_frag, len(frags)


def build_protein_residue_ids(pocket):
    """
    Build protein coarse ids from PDB residue metadata.
    """
    atom_num = pocket.GetNumAtoms()
    atom_to_residue = torch.zeros((atom_num,), dtype=torch.long)
    residue_map = {}

    for atom in pocket.GetAtoms():
        ridx = atom.GetIdx()
        info = atom.GetPDBResidueInfo()
        if info is None:
            key = ("UNK", "", ridx, "")
        else:
            key = (
                info.GetResidueName().strip(),
                info.GetChainId().strip(),
                int(info.GetResidueNumber()),
                info.GetInsertionCode().strip(),
            )

        if key not in residue_map:
            residue_map[key] = len(residue_map)
        atom_to_residue[ridx] = residue_map[key]

    return atom_to_residue, len(residue_map)


def build_coarse_graph(
    x,
    pos,
    edge_index_intra,
    edge_index_inter,
    atom_to_coarse,
    num_ligand_coarse,
    coarse_dis_threshold=8.0,
):
    """
    Construct coarse node features/positions/edges from atom assignments.
    """
    num_coarse = int(atom_to_coarse.max().item()) + 1 if atom_to_coarse.numel() > 0 else 0
    feat_dim = x.size(-1)

    coarse_x = torch.zeros((num_coarse, feat_dim + 3), dtype=torch.float32)
    coarse_pos = torch.zeros((num_coarse, 3), dtype=torch.float32)
    coarse_members = []
    coarse_sizes = torch.zeros((num_coarse,), dtype=torch.float32)

    for coarse_id in range(num_coarse):
        atom_ids = torch.where(atom_to_coarse == coarse_id)[0]
        coarse_members.append(atom_ids)
        if atom_ids.numel() == 0:
            continue

        coarse_x[coarse_id, :feat_dim] = x[atom_ids].mean(dim=0)
        coarse_pos[coarse_id] = pos[atom_ids].mean(dim=0)
        coarse_sizes[coarse_id] = float(atom_ids.numel())

        is_ligand = float(coarse_id < num_ligand_coarse)
        coarse_x[coarse_id, feat_dim] = is_ligand
        coarse_x[coarse_id, feat_dim + 1] = 1.0 - is_ligand
        coarse_x[coarse_id, feat_dim + 2] = float(atom_ids.numel()) / 10.0

    coarse_edges = set()
    contact_counter = {}

    def _add_coarse_edges_from_fine(edge_index):
        if edge_index.numel() == 0:
            return
        src, dst = edge_index
        for u, v in zip(src.tolist(), dst.tolist()):
            cu = int(atom_to_coarse[u])
            cv = int(atom_to_coarse[v])
            if cu != cv:
                coarse_edges.add((cu, cv))
                key = (cu, cv)
                contact_counter[key] = contact_counter.get(key, 0) + 1

    _add_coarse_edges_from_fine(edge_index_intra)
    _add_coarse_edges_from_fine(edge_index_inter)

    if num_coarse > 1:
        cdist = distance_matrix(coarse_pos.numpy(), coarse_pos.numpy())
        ii, jj = np.where((cdist < coarse_dis_threshold) & (cdist > 0))
        for i, j in zip(ii, jj):
            coarse_edges.add((int(i), int(j)))

    for i in range(num_coarse):
        coarse_edges.add((i, i))

    coarse_edges = sorted(coarse_edges)
    coarse_edge_index = _edges_to_tensor(coarse_edges)

    coarse_edge_attr = torch.zeros((len(coarse_edges), 7), dtype=torch.float32)
    threshold_scale = max(float(coarse_dis_threshold), 1.0)
    for edge_id, (src, dst) in enumerate(coarse_edges):
        src_atoms = coarse_members[src]
        dst_atoms = coarse_members[dst]

        centroid_dist = torch.norm(coarse_pos[dst] - coarse_pos[src], p=2).item()
        if src == dst or src_atoms.numel() == 0 or dst_atoms.numel() == 0:
            min_atom_dist = 0.0
        else:
            min_atom_dist = torch.cdist(pos[src_atoms], pos[dst_atoms], p=2).min().item()

        contact_count = float(contact_counter.get((src, dst), 0))
        denom = max(math.sqrt(float(coarse_sizes[src] * coarse_sizes[dst])), 1.0)
        src_is_ligand = float(src < num_ligand_coarse)
        dst_is_ligand = float(dst < num_ligand_coarse)
        is_cross = float(src_is_ligand != dst_is_ligand)

        coarse_edge_attr[edge_id] = torch.tensor(
            [
                centroid_dist / threshold_scale,
                min_atom_dist / threshold_scale,
                contact_count / 10.0,
                contact_count / denom,
                src_is_ligand,
                dst_is_ligand,
                is_cross,
            ],
            dtype=torch.float32,
        )

    return coarse_x, coarse_pos, coarse_edge_index, coarse_edge_attr


def _ensure_hier_fields(data):
    """
    Backward compatibility for old graph files that do not contain coarse fields.
    """
    required_keys = ("coarse_x", "coarse_pos", "coarse_edge_index", "coarse_edge_attr", "atom_to_coarse")
    split = data.split.long()
    ligand_ids = torch.where(split == 0)[0]
    pocket_ids = torch.where(split == 1)[0]

    if not hasattr(data, "ligand_x"):
        data.ligand_x = data.x[ligand_ids]
    if not hasattr(data, "pocket_x"):
        data.pocket_x = data.x[pocket_ids]
    if not hasattr(data, "ligand_pos"):
        data.ligand_pos = data.pos[ligand_ids]
    if not hasattr(data, "pocket_pos"):
        data.pocket_pos = data.pos[pocket_ids]
    if not hasattr(data, "ligand_batch"):
        data.ligand_batch = torch.zeros(data.ligand_x.size(0), dtype=torch.long, device=data.x.device)
    if not hasattr(data, "pocket_batch"):
        data.pocket_batch = torch.zeros(data.pocket_x.size(0), dtype=torch.long, device=data.x.device)

    ligand_local = torch.full((split.size(0),), -1, dtype=torch.long, device=data.x.device)
    pocket_local = torch.full((split.size(0),), -1, dtype=torch.long, device=data.x.device)
    ligand_local[ligand_ids] = torch.arange(ligand_ids.numel(), device=data.x.device)
    pocket_local[pocket_ids] = torch.arange(pocket_ids.numel(), device=data.x.device)

    directional_ok = hasattr(data, "edge_index_l2p") and hasattr(data, "edge_index_p2l")
    if not directional_ok:
        inter_edge_index = data.edge_index_inter.long()
        if inter_edge_index.numel() == 0:
            data.edge_index_l2p = inter_edge_index.new_empty((2, 0))
            data.edge_index_p2l = inter_edge_index.new_empty((2, 0))
        else:
            src, dst = inter_edge_index
            l2p_mask = (split[src] == 0) & (split[dst] == 1)
            p2l_mask = (split[src] == 1) & (split[dst] == 0)
            data.edge_index_l2p = inter_edge_index[:, l2p_mask]
            data.edge_index_p2l = inter_edge_index[:, p2l_mask]

    if not hasattr(data, "intra_l_edge_index") or not hasattr(data, "intra_p_edge_index"):
        intra_edge_index = data.edge_index_intra.long()
        if intra_edge_index.numel() == 0:
            data.intra_l_edge_index = intra_edge_index.new_empty((2, 0))
            data.intra_p_edge_index = intra_edge_index.new_empty((2, 0))
        else:
            src, dst = intra_edge_index
            l_mask = (split[src] == 0) & (split[dst] == 0)
            p_mask = (split[src] == 1) & (split[dst] == 1)
            intra_l_global = intra_edge_index[:, l_mask]
            intra_p_global = intra_edge_index[:, p_mask]
            data.intra_l_edge_index = torch.stack(
                [ligand_local[intra_l_global[0]], ligand_local[intra_l_global[1]]], dim=0
            ) if intra_l_global.numel() > 0 else intra_edge_index.new_empty((2, 0))
            data.intra_p_edge_index = torch.stack(
                [pocket_local[intra_p_global[0]], pocket_local[intra_p_global[1]]], dim=0
            ) if intra_p_global.numel() > 0 else intra_edge_index.new_empty((2, 0))

    if not hasattr(data, "intra_p_bond_edge_index"):
        data.intra_p_bond_edge_index = data.intra_p_edge_index.clone()

    if not hasattr(data, "intra_p_edge_type"):
        data.intra_p_edge_type = torch.zeros(
            data.intra_p_edge_index.size(1),
            dtype=torch.long,
            device=data.intra_p_edge_index.device,
        )

    if not hasattr(data, "inter_l2p_edge_index") or not hasattr(data, "inter_p2l_edge_index"):
        if data.edge_index_l2p.numel() == 0:
            data.inter_l2p_edge_index = data.edge_index_l2p.new_empty((2, 0))
        else:
            data.inter_l2p_edge_index = torch.stack(
                [ligand_local[data.edge_index_l2p[0]], pocket_local[data.edge_index_l2p[1]]], dim=0
            )
        if data.edge_index_p2l.numel() == 0:
            data.inter_p2l_edge_index = data.edge_index_p2l.new_empty((2, 0))
        else:
            data.inter_p2l_edge_index = torch.stack(
                [pocket_local[data.edge_index_p2l[0]], ligand_local[data.edge_index_p2l[1]]], dim=0
            )

    if all(hasattr(data, key) for key in required_keys):
        return data

    ligand_mask = split == 0
    protein_mask = split == 1

    if hasattr(data, "atom_to_coarse"):
        atom_to_coarse = data.atom_to_coarse.long()
        num_ligand_coarse = int(atom_to_coarse[ligand_mask].max().item()) + 1 if ligand_mask.any() else 0
    else:
        atom_to_coarse = torch.zeros_like(split)
        num_ligand_coarse = 1 if ligand_mask.any() else 0
        if ligand_mask.any() and protein_mask.any():
            atom_to_coarse[protein_mask] = 1
        elif protein_mask.any():
            atom_to_coarse[protein_mask] = 0

    coarse_x, coarse_pos, coarse_edge_index, coarse_edge_attr = build_coarse_graph(
        x=data.x,
        pos=data.pos,
        edge_index_intra=data.edge_index_intra,
        edge_index_inter=data.edge_index_inter,
        atom_to_coarse=atom_to_coarse,
        num_ligand_coarse=num_ligand_coarse,
    )

    data.atom_to_coarse = atom_to_coarse
    data.coarse_x = coarse_x
    data.coarse_pos = coarse_pos
    data.coarse_edge_index = coarse_edge_index
    data.coarse_edge_attr = coarse_edge_attr
    return data


# %%
def mols2graphs(
    complex_path,
    label,
    save_path,
    dis_threshold=5.0,
    coarse_dis_threshold=8.0,
    protein_spatial_radius=5.0,
    protein_spatial_topk=None,
    use_protein_spatial_edges=True,
    coarse_use_protein_spatial=False,
):
    with open(complex_path, "rb") as f:
        ligand, pocket = pickle.load(f)

    atom_num_l = ligand.GetNumAtoms()
    atom_num_p = pocket.GetNumAtoms()

    pos_l = torch.FloatTensor(ligand.GetConformers()[0].GetPositions())
    pos_p = torch.FloatTensor(pocket.GetConformers()[0].GetPositions())

    x_l, edge_index_l = mol2graph(ligand, ligand_atom_features)
    (
        x_p,
        intra_p_bond_edge_index,
        intra_p_spatial_edge_index,
        intra_p_edge_index,
        intra_p_edge_type,
    ) = pocket_mol2graph(
        pocket,
        protein_spatial_radius=protein_spatial_radius,
        protein_spatial_topk=protein_spatial_topk,
        use_protein_spatial_edges=use_protein_spatial_edges,
    )

    x = torch.cat([x_l, x_p], dim=0)
    pos = torch.cat([pos_l, pos_p], dim=0)

    edge_index_intra = torch.cat([edge_index_l, intra_p_bond_edge_index + atom_num_l], dim=-1)
    coarse_edge_index_intra = edge_index_intra
    if coarse_use_protein_spatial:
        coarse_edge_index_intra = torch.cat([edge_index_l, intra_p_edge_index + atom_num_l], dim=-1)
    edge_index_inter, edge_index_l2p, edge_index_p2l, inter_l2p_edge_index, inter_p2l_edge_index = inter_graph(
        ligand, pocket, dis_threshold=dis_threshold
    )
    y = torch.FloatTensor([label])
    split = torch.cat([torch.zeros((atom_num_l,)), torch.ones((atom_num_p,))], dim=0)

    lig_atom_to_frag, num_lig_frag = build_ligand_fragment_ids(ligand)
    pocket_atom_to_res, num_pocket_res = build_protein_residue_ids(pocket)
    atom_to_coarse = torch.cat([lig_atom_to_frag, pocket_atom_to_res + num_lig_frag], dim=0)

    coarse_x, coarse_pos, coarse_edge_index, coarse_edge_attr = build_coarse_graph(
        x=x,
        pos=pos,
        edge_index_intra=coarse_edge_index_intra,
        edge_index_inter=edge_index_inter,
        atom_to_coarse=atom_to_coarse,
        num_ligand_coarse=num_lig_frag,
        coarse_dis_threshold=coarse_dis_threshold,
    )

    data = PLIData(
        x=x,
        edge_index_intra=edge_index_intra,
        edge_index_inter=edge_index_inter,
        edge_index_l2p=edge_index_l2p,
        edge_index_p2l=edge_index_p2l,
        intra_l_edge_index=edge_index_l,
        intra_p_edge_index=intra_p_edge_index,
        intra_p_bond_edge_index=intra_p_bond_edge_index,
        intra_p_edge_type=intra_p_edge_type,
        inter_l2p_edge_index=inter_l2p_edge_index,
        inter_p2l_edge_index=inter_p2l_edge_index,
        ligand_x=x_l,
        pocket_x=x_p,
        ligand_pos=pos_l,
        pocket_pos=pos_p,
        ligand_batch=torch.zeros(atom_num_l, dtype=torch.long),
        pocket_batch=torch.zeros(atom_num_p, dtype=torch.long),
        y=y,
        pos=pos,
        split=split,
        atom_to_coarse=atom_to_coarse,
        coarse_x=coarse_x,
        coarse_pos=coarse_pos,
        coarse_edge_index=coarse_edge_index,
        coarse_edge_attr=coarse_edge_attr,
    )

    torch.save(data, save_path)


# %%
class PLIDataLoader(DataLoader):
    def __init__(self, data, **kwargs):
        super().__init__(data, collate_fn=data.collate_fn, **kwargs)


class GraphDataset(Dataset):
    """
    This class is used for generating graph objects using multi process.
    """

    def __init__(
        self,
        data_dir,
        data_df,
        dis_threshold=5,
        graph_type=GRAPH_TYPE_DEFAULT,
        num_process=8,
        create=False,
        coarse_dis_threshold=8.0,
        protein_spatial_radius=5.0,
        protein_spatial_topk=None,
        use_protein_spatial_edges=True,
        coarse_use_protein_spatial=False,
    ):
        self.data_dir = data_dir
        self.data_df = data_df
        self.dis_threshold = dis_threshold
        self.graph_type = graph_type
        self.create = create
        self.graph_paths = None
        self.complex_ids = None
        self.num_process = num_process
        self.coarse_dis_threshold = coarse_dis_threshold
        self.protein_spatial_radius = protein_spatial_radius
        self.protein_spatial_topk = protein_spatial_topk
        self.use_protein_spatial_edges = use_protein_spatial_edges
        self.coarse_use_protein_spatial = coarse_use_protein_spatial
        self._pre_process()

    def _pre_process(self):
        data_dir = self.data_dir
        data_df = self.data_df
        graph_type = self.graph_type
        dist_tag = _distance_tag(self.dis_threshold)
        variant_tag = _graph_variant_suffix(
            self.use_protein_spatial_edges,
            self.protein_spatial_radius,
            self.protein_spatial_topk,
            self.coarse_use_protein_spatial,
        )
        dis_thresholds = repeat(self.dis_threshold, len(data_df))
        coarse_dis_thresholds = repeat(self.coarse_dis_threshold, len(data_df))
        protein_spatial_radii = repeat(self.protein_spatial_radius, len(data_df))
        protein_spatial_topks = repeat(self.protein_spatial_topk, len(data_df))
        protein_spatial_flags = repeat(self.use_protein_spatial_edges, len(data_df))
        coarse_spatial_flags = repeat(self.coarse_use_protein_spatial, len(data_df))

        complex_path_list = []
        complex_id_list = []
        pka_list = []
        graph_path_list = []

        for _, row in data_df.iterrows():
            cid, pka = row["pdbid"], float(row["-logKd/Ki"])
            complex_dir = os.path.join(data_dir, cid)
            graph_path = os.path.join(complex_dir, f"{graph_type}-{cid}_{dist_tag}A{variant_tag}.pyg")
            complex_path = os.path.join(complex_dir, f"{cid}_{dist_tag}A.rdkit")

            complex_path_list.append(complex_path)
            complex_id_list.append(cid)
            pka_list.append(pka)
            graph_path_list.append(graph_path)

        if self.create:
            print("Generate complex graph...")
            pool = multiprocessing.Pool(self.num_process)
            pool.starmap(
                mols2graphs,
                zip(
                    complex_path_list,
                    pka_list,
                    graph_path_list,
                    dis_thresholds,
                    coarse_dis_thresholds,
                    protein_spatial_radii,
                    protein_spatial_topks,
                    protein_spatial_flags,
                    coarse_spatial_flags,
                ),
            )
            pool.close()
            pool.join()

        self.graph_paths = graph_path_list
        self.complex_paths = complex_path_list
        self.labels = pka_list
        self.complex_ids = complex_id_list


    def __getitem__(self, idx):
        if not os.path.exists(self.graph_paths[idx]):
            raise FileNotFoundError(
                f"Graph cache not found: {self.graph_paths[idx]}. "
                "If you switched to the V2 pocket graph, rebuild caches with create=True."
            )
        try:
            data = torch.load(self.graph_paths[idx], weights_only=False)
        except TypeError:  # PyTorch < 2.0
            data = torch.load(self.graph_paths[idx])
        if not isinstance(data, PLIData):
            data = PLIData.from_dict(data.to_dict())
        data = _ensure_hier_fields(data)
        return data

    def collate_fn(self, batch):
        return Batch.from_data_list(batch)

    def __len__(self):
        return len(self.data_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or inspect MMCIG graph caches for one dataset split.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--split", required=True, help="Directory name under data_root, e.g. train or test_2019.")
    parser.add_argument("--csv_name", required=True, help="CSV file name under data_root, e.g. train.csv.")
    parser.add_argument("--create", action="store_true", help="Generate graph cache files from existing .rdkit complexes.")
    parser.add_argument("--num_process", type=int, default=8)
    parser.add_argument("--dis_threshold", type=float, default=5.0)
    parser.add_argument("--coarse_dis_threshold", type=float, default=8.0)
    args = parser.parse_args()

    split_dir = os.path.join(args.data_root, args.split)
    split_df = pd.read_csv(os.path.join(args.data_root, args.csv_name))
    dataset = GraphDataset(
        split_dir,
        split_df,
        graph_type=GRAPH_TYPE_V2,
        dis_threshold=args.dis_threshold,
        coarse_dis_threshold=args.coarse_dis_threshold,
        protein_spatial_radius=5.0,
        use_protein_spatial_edges=True,
        create=args.create,
        num_process=args.num_process,
    )
    print(f"MMCIG dataset ready: {len(dataset)} complexes")

# %%
