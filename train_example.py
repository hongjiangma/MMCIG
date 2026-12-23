"""Small MMCIG training example using the bundled toy complexes."""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error

from MMCIG import MMCIG
from dataset_MMCIG import GRAPH_TYPE_V2, GraphDataset, NODE_FEATURE_DIM, PLIDataLoader
from preprocessing import generate_complex


def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            preds.append(model(data).view(-1).cpu().numpy())
            labels.append(data.y.view(-1).cpu().numpy())
    pred = np.concatenate(preds)
    label = np.concatenate(labels)
    rmse = float(np.sqrt(mean_squared_error(label, pred)))
    pearson = float(np.corrcoef(pred, label)[0, 1]) if len(pred) > 1 else float("nan")
    return rmse, pearson


def parse_args():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Run a small MMCIG training smoke test.")
    parser.add_argument("--data_root", default=os.path.join(script_dir, "data"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--save_checkpoint", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    toy_dir = os.path.join(args.data_root, "toy_set")
    csv_path = os.path.join(args.data_root, "toy_examples.csv")
    if not os.path.isdir(toy_dir) or not os.path.isfile(csv_path):
        raise FileNotFoundError("Bundled toy data were not found under data/toy_set and data/toy_examples.csv.")

    toy_df = pd.read_csv(csv_path)

    # The bundled toy set already contains <pdbid>_pocket.pdb and ligand SDF files,
    # so PyMOL/OpenBabel are not required for this smoke test.
    generate_complex(
        data_dir=toy_dir,
        data_df=toy_df,
        distance=5.0,
        input_ligand_format="sdf",
        overwrite=False,
    )

    shuffled = toy_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    split_idx = max(2, int(0.9 * len(shuffled)))
    train_df = shuffled.iloc[:split_idx].reset_index(drop=True)
    valid_df = shuffled.iloc[split_idx:].reset_index(drop=True)

    dataset_kwargs = dict(
        dis_threshold=5.0,
        graph_type=GRAPH_TYPE_V2,
        create=False,
        coarse_dis_threshold=8.0,
        protein_spatial_radius=5.0,
        protein_spatial_topk=None,
        use_protein_spatial_edges=True,
        coarse_use_protein_spatial=False,
    )

    # Build graph caches automatically on first run.
    probe = GraphDataset(toy_dir, toy_df, **dataset_kwargs)
    if any(not os.path.exists(path) for path in probe.graph_paths):
        create_kwargs = dict(dataset_kwargs)
        create_kwargs["create"] = True
        GraphDataset(toy_dir, toy_df, **create_kwargs)

    train_set = GraphDataset(toy_dir, train_df, **dataset_kwargs)
    valid_set = GraphDataset(toy_dir, valid_df, **dataset_kwargs)
    train_loader = PLIDataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    valid_loader = PLIDataLoader(valid_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = MMCIG(NODE_FEATURE_DIM, args.hidden_dim, layer_num=4, num_heads=8).to(device)
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-6)
    criterion = nn.MSELoss()

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for data in train_loader:
            data = data.to(device)
            label = data.y.view(-1)
            pred, pred_graph, pred_lp, pred_pl = model(data, return_components=True)
            loss = (
                criterion(pred.view(-1), label)
                + 0.5 * criterion(pred_graph.view(-1), label)
                + 0.25 * criterion(pred_lp.view(-1), label)
                + 0.25 * criterion(pred_pl.view(-1), label)
                + 0.05 * criterion(pred_lp.view(-1), pred_pl.view(-1))
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        valid_rmse, valid_r = evaluate(model, valid_loader, device)
        print(
            f"epoch={epoch:03d} train_loss={np.mean(losses):.4f} "
            f"valid_rmse={valid_rmse:.4f} valid_r={valid_r:.4f}"
        )

    if args.save_checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint)), exist_ok=True)
        torch.save(model.state_dict(), args.save_checkpoint)
        print(f"Saved checkpoint: {args.save_checkpoint}")


if __name__ == "__main__":
    main()
