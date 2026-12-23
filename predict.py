"""Evaluate a trained MMCIG checkpoint on validation/test splits."""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error

from MMCIG import MMCIG
from dataset_MMCIG import GRAPH_TYPE_V2, GraphDataset, NODE_FEATURE_DIM, PLIDataLoader
from utils import load_model_dict


SPLIT_LAYOUT = {
    "valid": ("valid", "valid.csv"),
    "test2013": ("test_2013", "test2013.csv"),
    "test2016": ("test_2016", "test2016.csv"),
    "test2019": ("test_2019", "test2019.csv"),
}


def evaluate(model, dataloader, device):
    model.eval()
    pred_list, label_list = [], []

    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            pred = model(data).view(-1)
            label = data.y.view(-1)
            pred_list.append(pred.detach().cpu().numpy())
            label_list.append(label.detach().cpu().numpy())

    if not pred_list:
        raise RuntimeError("The selected dataset is empty.")

    pred = np.concatenate(pred_list, axis=0)
    label = np.concatenate(label_list, axis=0)
    rmse = float(np.sqrt(mean_squared_error(label, pred)))
    pearson = float(np.corrcoef(pred, label)[0, 1]) if len(pred) > 1 else float("nan")
    return rmse, pearson


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an MMCIG checkpoint.")
    parser.add_argument("--checkpoint", required=True, default="./model/MMCIG_run1_best.pt", help="Path to an MMCIG .pt state_dict checkpoint.")
    parser.add_argument("--data_root", default="../../../DataSet/predataset", help="Prepared dataset root.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["valid", "test2013", "test2016", "test2019"],
        choices=list(SPLIT_LAYOUT),
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--graph_type", default=GRAPH_TYPE_V2)
    parser.add_argument("--dis_threshold", type=float, default=5.0)
    parser.add_argument("--coarse_dis_threshold", type=float, default=8.0)
    parser.add_argument("--protein_spatial_radius", type=float, default=5.0)
    parser.add_argument("--protein_spatial_topk", type=int, default=None)
    parser.add_argument("--no_protein_spatial_edges", action="store_true")
    parser.add_argument("--coarse_use_protein_spatial", action="store_true")
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--layer_num", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_dist_rbf_intra", type=int, default=32)
    parser.add_argument("--num_dist_rbf_inter", type=int, default=32)
    parser.add_argument("--cutoff_intra", type=float, default=5.0)
    parser.add_argument("--cutoff_inter", type=float, default=5.0)
    parser.add_argument("--device", default=None, help="e.g. cuda:0 or cpu. Defaults to CUDA if available.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

    model = MMCIG(
        NODE_FEATURE_DIM,
        args.hidden_dim,
        layer_num=args.layer_num,
        cutoff_intra=args.cutoff_intra,
        cutoff_inter=args.cutoff_inter,
        num_dist_rbf_intra=args.num_dist_rbf_intra,
        num_dist_rbf_inter=args.num_dist_rbf_inter,
        num_heads=args.num_heads,
    ).to(device)
    load_model_dict(model, args.checkpoint, map_location=device)

    graph_kwargs = dict(
        dis_threshold=args.dis_threshold,
        graph_type=args.graph_type,
        create=False,
        coarse_dis_threshold=args.coarse_dis_threshold,
        protein_spatial_radius=args.protein_spatial_radius,
        protein_spatial_topk=args.protein_spatial_topk,
        use_protein_spatial_edges=not args.no_protein_spatial_edges,
        coarse_use_protein_spatial=args.coarse_use_protein_spatial,
    )

    for split_name in args.splits:
        dir_name, csv_name = SPLIT_LAYOUT[split_name]
        data_dir = os.path.join(args.data_root, dir_name)
        csv_path = os.path.join(args.data_root, csv_name)
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        df = pd.read_csv(csv_path)
        dataset = GraphDataset(data_dir, df, **graph_kwargs)
        loader = PLIDataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        rmse, pearson = evaluate(model, loader, device)
        print(f"{split_name}: RMSE={rmse:.4f}, Pearson R={pearson:.4f}")


if __name__ == "__main__":
    main()
