import argparse
import json
import os
from collections import defaultdict
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

from MMCIG import MMCIG
from dataset_MMCIG import GRAPH_TYPE_V2, GraphDataset, NODE_FEATURE_DIM, PLIDataLoader
from log.train_logger import TrainLogger
from utils import AverageMeter, BestMeter, save_model_dict


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_mmcig_defaults():
    defaults = {
        "save_dir": "./model",
        "graph_type": GRAPH_TYPE_V2,
        "repeat": 3,
        "epochs": 800,
        "batch_size": 128,
        "early_stop_epoch": 100,
        "dis_threshold": 5.0,
        "coarse_dis_threshold": 8.0,
        "protein_spatial_radius": 5.0,
        "protein_spatial_topk": None,
        "use_protein_spatial_edges": True,
        "coarse_use_protein_spatial": False,
        "save_model": True,
        "create": False,
        "mark": None,
        "hidden_dim": 256,
        "layer_num": 4,
        "num_heads": 8,
        "num_dist_rbf_intra": 32,
        "num_dist_rbf_inter": 32,
        "cutoff_intra": 5.0,
        "cutoff_inter": 5.0,
        "lr": 5e-4,
        "weight_decay": 1e-6,
        "num_workers": 4,
    }

    config_path = os.path.join(SCRIPT_DIR, "config", "TrainConfig_MMCIG.json")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_args = json.load(f).get("train", {})
    except Exception:
        return defaults

    defaults.update(
        {
            "save_dir": config_args.get("save_dir", defaults["save_dir"]),
            "graph_type": config_args.get("graph_type", defaults["graph_type"]),
            "repeat": config_args.get("repeat", defaults["repeat"]),
            "epochs": config_args.get("epochs", defaults["epochs"]),
            "batch_size": config_args.get("batch_size", defaults["batch_size"]),
            "early_stop_epoch": config_args.get("early_stop_epoch", defaults["early_stop_epoch"]),
            "dis_threshold": config_args.get("dis_threshold", defaults["dis_threshold"]),
            "coarse_dis_threshold": config_args.get(
                "coarse_dis_threshold", defaults["coarse_dis_threshold"]
            ),
            "protein_spatial_radius": config_args.get(
                "protein_spatial_radius", defaults["protein_spatial_radius"]
            ),
            "protein_spatial_topk": config_args.get(
                "protein_spatial_topk", defaults["protein_spatial_topk"]
            ),
            "use_protein_spatial_edges": config_args.get(
                "use_protein_spatial_edges", defaults["use_protein_spatial_edges"]
            ),
            "coarse_use_protein_spatial": config_args.get(
                "coarse_use_protein_spatial", defaults["coarse_use_protein_spatial"]
            ),
            "save_model": config_args.get("save_model", defaults["save_model"]),
            "create": config_args.get("create", defaults["create"]),
            "mark": config_args.get("mark", defaults["mark"]),
            "hidden_dim": config_args.get("hidden_dim", defaults["hidden_dim"]),
            "layer_num": config_args.get("layer_num", defaults["layer_num"]),
            "num_heads": config_args.get("num_heads", defaults["num_heads"]),
            "num_dist_rbf_intra": config_args.get("num_dist_rbf_intra", defaults["num_dist_rbf_intra"]),
            "num_dist_rbf_inter": config_args.get("num_dist_rbf_inter", defaults["num_dist_rbf_inter"]),
            "cutoff_intra": config_args.get("cutoff_intra", defaults["cutoff_intra"]),
            "cutoff_inter": config_args.get("cutoff_inter", defaults["cutoff_inter"]),
            "lr": config_args.get("lr", defaults["lr"]),
            "weight_decay": config_args.get("weight_decay", defaults["weight_decay"]),
            "num_workers": config_args.get("num_workers", defaults["num_workers"]),
        }
    )
    return defaults


def parse_args():
    mmcig_defaults = load_mmcig_defaults()
    parser = argparse.ArgumentParser(
        description="Train MMCIG with the provided cold-start split files and MMCIG hyperparameters."
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=SCRIPT_DIR,
        help="Root directory containing cold_start_data and graph folders. Defaults to the script directory.",
    )
    parser.add_argument("--save_dir", type=str, default=mmcig_defaults["save_dir"])
    parser.add_argument("--graph_data_dir", type=str, default=None)
    parser.add_argument("--cold_start_dir", type=str, default="cold_start_data")
    parser.add_argument(
        "--split_type",
        type=str,
        default="random",
        choices=["sequence_identity", "random", "scaffold"],
        help="Cold-start split protocol.",
    )
    parser.add_argument("--train_name", type=str, default="train")
    parser.add_argument("--valid_name", type=str, default="valid")
    parser.add_argument("--test_name", type=str, default="test")
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--valid_csv", type=str, default=None)
    parser.add_argument("--test_csv", type=str, default=None)
    parser.add_argument("--graph_type", type=str, default=mmcig_defaults["graph_type"])
    parser.add_argument("--id_col", type=str, default="pdbid")
    parser.add_argument("--label_col", type=str, default="-logKd/Ki")
    parser.add_argument("--epochs", type=int, default=mmcig_defaults["epochs"])
    parser.add_argument("--batch_size", type=int, default=mmcig_defaults["batch_size"])
    parser.add_argument("--num_workers", type=int, default=mmcig_defaults["num_workers"])
    parser.add_argument("--repeat", "--runs", dest="repeat", type=int, default=mmcig_defaults["repeat"])
    parser.add_argument("--early_stop_epoch", type=int, default=mmcig_defaults["early_stop_epoch"])
    parser.add_argument("--dis_threshold", type=float, default=mmcig_defaults["dis_threshold"])
    parser.add_argument(
        "--coarse_dis_threshold", type=float, default=mmcig_defaults["coarse_dis_threshold"]
    )
    parser.add_argument(
        "--protein_spatial_radius", type=float, default=mmcig_defaults["protein_spatial_radius"]
    )
    parser.add_argument(
        "--protein_spatial_topk", type=int, default=mmcig_defaults["protein_spatial_topk"]
    )
    parser.add_argument(
        "--use_protein_spatial_edges",
        dest="use_protein_spatial_edges",
        action="store_true",
        default=mmcig_defaults["use_protein_spatial_edges"],
    )
    parser.add_argument(
        "--no_protein_spatial_edges",
        dest="use_protein_spatial_edges",
        action="store_false",
    )
    parser.add_argument(
        "--coarse_use_protein_spatial",
        action="store_true",
        default=mmcig_defaults["coarse_use_protein_spatial"],
    )
    parser.add_argument("--hidden_dim", type=int, default=mmcig_defaults["hidden_dim"])
    parser.add_argument("--layer_num", type=int, default=mmcig_defaults["layer_num"])
    parser.add_argument("--num_heads", type=int, default=mmcig_defaults["num_heads"])
    parser.add_argument(
        "--num_dist_rbf_intra", type=int, default=mmcig_defaults["num_dist_rbf_intra"]
    )
    parser.add_argument(
        "--num_dist_rbf_inter", type=int, default=mmcig_defaults["num_dist_rbf_inter"]
    )
    parser.add_argument("--cutoff_intra", type=float, default=mmcig_defaults["cutoff_intra"])
    parser.add_argument("--cutoff_inter", type=float, default=mmcig_defaults["cutoff_inter"])
    parser.add_argument("--lr", type=float, default=mmcig_defaults["lr"])
    parser.add_argument(
        "--weight_decay", "--wd", dest="weight_decay", type=float, default=mmcig_defaults["weight_decay"]
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--create", action="store_true", default=mmcig_defaults["create"])
    parser.add_argument("--save_model", dest="save_model", action="store_true", default=mmcig_defaults["save_model"])
    parser.add_argument("--no_save_model", dest="save_model", action="store_false")
    parser.add_argument("--mark", type=str, default=mmcig_defaults["mark"])
    return parser.parse_args()


def resolve_path(base_dir, path_value):
    if path_value is None:
        return None
    return path_value if os.path.isabs(path_value) else os.path.join(base_dir, path_value)


def resolve_cold_start_dir(data_root, cold_start_dir):
    candidate = resolve_path(data_root, cold_start_dir)
    if candidate is not None and os.path.isdir(candidate):
        return candidate
    raise FileNotFoundError(
        f"Cold-start split directory not found: {candidate}. "
        "Please check --data_root or override --cold_start_dir."
    )


def resolve_split_csv(data_root, cold_start_dir, split_name, split_type, csv_override=None):
    if csv_override is not None:
        csv_path = resolve_path(data_root, csv_override)
    else:
        csv_path = os.path.join(cold_start_dir, f"{split_name}_{split_type}.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Cold-start split csv not found: {csv_path}. "
            f"Expected split naming like {split_name}_{split_type}.csv."
        )
    return csv_path


def load_split_df(csv_path, id_col, label_col):
    df = pd.read_csv(csv_path).copy()
    unnamed_cols = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    missing = [col for col in (id_col, label_col) if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns {missing} in {csv_path}.")

    df = df.rename(columns={id_col: "pdbid", label_col: "-logKd/Ki"})
    df["pdbid"] = df["pdbid"].astype(str).str.strip()
    df["-logKd/Ki"] = df["-logKd/Ki"].astype(np.float32)
    return df


def score_graph_root(candidate_dir, sample_ids):
    if not os.path.isdir(candidate_dir):
        return -1
    return sum(os.path.isdir(os.path.join(candidate_dir, pdbid)) for pdbid in sample_ids)


def resolve_graph_data_dir(args, cold_start_dir, sample_ids):
    if args.graph_data_dir is not None:
        graph_data_dir = resolve_path(args.data_root, args.graph_data_dir)
        if not os.path.isdir(graph_data_dir):
            raise FileNotFoundError(
                f"Graph data directory not found: {graph_data_dir}. "
                "Please check --graph_data_dir."
            )
        return graph_data_dir

    candidates = []
    seen = set()
    for candidate in (
        os.path.join(cold_start_dir, "train"),
        os.path.join(cold_start_dir, "data", "train"),
        cold_start_dir,
        os.path.join(cold_start_dir, "graph_data"),
        os.path.join(args.data_root, "data", "train"),
        os.path.join(args.data_root, "train"),
        os.path.join(args.data_root, "data"),
        args.data_root,
    ):
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)

    scored = [(candidate, score_graph_root(candidate, sample_ids)) for candidate in candidates]
    best_dir, best_score = max(scored, key=lambda item: item[1])
    if best_score > 0:
        return best_dir

    tried = ", ".join(candidate for candidate, _ in scored if os.path.isdir(candidate))
    raise FileNotFoundError(
        "Could not resolve a graph data directory that matches the cold-start split ids. "
        f"Tried: {tried or 'no existing candidate directories'}. "
        "Please pass --graph_data_dir explicitly."
    )


def build_dataset(graph_data_dir, split_df, args):
    return GraphDataset(
        graph_data_dir,
        split_df,
        dis_threshold=args.dis_threshold,
        graph_type=args.graph_type,
        create=args.create,
        coarse_dis_threshold=args.coarse_dis_threshold,
        protein_spatial_radius=args.protein_spatial_radius,
        protein_spatial_topk=args.protein_spatial_topk,
        use_protein_spatial_edges=args.use_protein_spatial_edges,
        coarse_use_protein_spatial=args.coarse_use_protein_spatial,
    )


def safe_corrcoef(pred, label):
    if len(pred) <= 1:
        return 0.0
    return float(np.nan_to_num(np.corrcoef(pred, label)[0, 1], nan=0.0))


def safe_spearman(pred, label):
    if len(pred) <= 1:
        return 0.0
    return float(np.nan_to_num(spearmanr(pred, label).correlation, nan=0.0))


def evaluate(model, dataloader, device):
    model.eval()

    pred_list = []
    label_list = []
    for data in dataloader:
        data = data.to(device)
        with torch.no_grad():
            pred = model(data).view(-1)
            label = data.y.view(-1)

        pred_list.append(pred.detach().cpu().numpy())
        label_list.append(label.detach().cpu().numpy())

    pred = np.concatenate(pred_list, axis=0)
    label = np.concatenate(label_list, axis=0)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(label, pred))),
        "mae": float(mean_absolute_error(label, pred)),
        "pearson": safe_corrcoef(pred, label),
        "spearman": safe_spearman(pred, label),
    }

    model.train()
    return metrics


def build_logger_args(args, repeat_idx, train_csv, valid_csv, test_csv, graph_data_dir):
    return {
        "model": "MMCIG_coldstart",
        "data_root": args.data_root,
        "save_dir": os.path.join(args.save_dir, f"cold_start_{args.split_type}"),
        "graph_data_dir": graph_data_dir,
        "cold_start_dir": args.cold_start_dir,
        "graph_type": args.graph_type,
        "repeat": repeat_idx,
        "fold": 0,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "early_stop_epoch": args.early_stop_epoch,
        "dis_threshold": args.dis_threshold,
        "coarse_dis_threshold": args.coarse_dis_threshold,
        "protein_spatial_radius": args.protein_spatial_radius,
        "protein_spatial_topk": args.protein_spatial_topk,
        "use_protein_spatial_edges": args.use_protein_spatial_edges,
        "coarse_use_protein_spatial": args.coarse_use_protein_spatial,
        "save_model": args.save_model,
        "create": args.create,
        "mark": args.mark,
        "split_type": args.split_type,
        "train_name": args.train_name,
        "valid_name": args.valid_name,
        "test_name": args.test_name,
        "train_csv": train_csv,
        "valid_csv": valid_csv,
        "test_csv": test_csv,
        "id_col": args.id_col,
        "label_col": args.label_col,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "hidden_dim": args.hidden_dim,
        "layer_num": args.layer_num,
        "num_heads": args.num_heads,
        "num_dist_rbf_intra": args.num_dist_rbf_intra,
        "num_dist_rbf_inter": args.num_dist_rbf_inter,
        "cutoff_intra": args.cutoff_intra,
        "cutoff_inter": args.cutoff_inter,
        "cuda": args.cuda,
        "device": args.device,
    }


def main():
    args = parse_args()
    cold_start_dir = resolve_cold_start_dir(args.data_root, args.cold_start_dir)

    train_csv = resolve_split_csv(
        args.data_root,
        cold_start_dir,
        args.train_name,
        args.split_type,
        args.train_csv,
    )
    valid_csv = resolve_split_csv(
        args.data_root,
        cold_start_dir,
        args.valid_name,
        args.split_type,
        args.valid_csv,
    )
    test_csv = resolve_split_csv(
        args.data_root,
        cold_start_dir,
        args.test_name,
        args.split_type,
        args.test_csv,
    )

    train_df = load_split_df(train_csv, args.id_col, args.label_col)
    valid_df = load_split_df(valid_csv, args.id_col, args.label_col)
    test_df = load_split_df(test_csv, args.id_col, args.label_col)

    sample_ids = pd.concat(
        [train_df["pdbid"], valid_df["pdbid"], test_df["pdbid"]],
        axis=0,
        ignore_index=True,
    ).drop_duplicates()
    graph_data_dir = resolve_graph_data_dir(args, cold_start_dir, sample_ids.head(64).tolist())

    device_name = args.device or (f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)

    summary = defaultdict(list)
    for repeat_idx in range(args.repeat):
        logger_args = build_logger_args(
            args,
            repeat_idx,
            train_csv,
            valid_csv,
            test_csv,
            graph_data_dir,
        )
        logger = TrainLogger(logger_args, "train_coldstart", create=True)
        logger.info(__file__)
        logger.info(f"cold start split_type: {args.split_type}")
        logger.info(f"graph data dir: {graph_data_dir}")
        logger.info(f"train csv: {train_csv}")
        logger.info(f"valid csv: {valid_csv}")
        logger.info(f"test csv: {test_csv}")

        train_set = build_dataset(graph_data_dir, train_df, args)
        valid_set = build_dataset(graph_data_dir, valid_df, args)
        test_set = build_dataset(graph_data_dir, test_df, args)

        logger.info(f"train data: {len(train_set)}")
        logger.info(f"valid data: {len(valid_set)}")
        logger.info(f"test data: {len(test_set)}")

        train_loader = PLIDataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )
        valid_loader = PLIDataLoader(
            valid_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        test_loader = PLIDataLoader(
            test_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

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
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.MSELoss()

        running_loss = AverageMeter()
        best_valid = BestMeter("min")
        best_state_dict = deepcopy(model.state_dict())
        best_model_path = None

        model.train()
        for epoch in range(args.epochs):
            for data in train_loader:
                data = data.to(device)
                pred, pred_graph, pred_lp, pred_pl = model(data, return_components=True)
                label = data.y.view(-1)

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
                running_loss.update(loss.item(), label.size(0))

            train_loss = running_loss.get_average()
            running_loss.reset()
            train_rmse = float(np.sqrt(train_loss))
            valid_metrics = evaluate(model, valid_loader, device)

            logger.info(
                "epoch-%d, train_loss-%.4f, train_rmse-%.4f, valid_rmse-%.4f, valid_mae-%.4f, valid_pr-%.4f, valid_sr-%.4f"
                % (
                    epoch,
                    train_loss,
                    train_rmse,
                    valid_metrics["rmse"],
                    valid_metrics["mae"],
                    valid_metrics["pearson"],
                    valid_metrics["spearman"],
                )
            )

            if valid_metrics["rmse"] < best_valid.get_best():
                best_valid.update(valid_metrics["rmse"])
                best_state_dict = deepcopy(model.state_dict())
                if args.save_model:
                    tag = (
                        "epoch-%d, train_loss-%.4f, train_rmse-%.4f, valid_rmse-%.4f, valid_pr-%.4f"
                        % (
                            epoch,
                            train_loss,
                            train_rmse,
                            valid_metrics["rmse"],
                            valid_metrics["pearson"],
                        )
                    )
                    save_model_dict(model, logger.get_model_dir(), tag)
                    best_model_path = os.path.join(logger.get_model_dir(), tag + ".pt")
            else:
                if best_valid.counter() > args.early_stop_epoch:
                    logger.info(f"early stop in epoch {epoch}")
                    logger.info("best_valid_rmse: %.4f" % best_valid.get_best())
                    break

        if args.save_model and best_model_path is not None and os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path, map_location=device))
        else:
            model.load_state_dict(best_state_dict)

        valid_metrics = evaluate(model, valid_loader, device)
        test_metrics = evaluate(model, test_loader, device)

        logger.info(
            "valid_rmse-%.4f, valid_mae-%.4f, valid_pr-%.4f, valid_sr-%.4f"
            % (
                valid_metrics["rmse"],
                valid_metrics["mae"],
                valid_metrics["pearson"],
                valid_metrics["spearman"],
            )
        )
        logger.info(
            "test_rmse-%.4f, test_mae-%.4f, test_pr-%.4f, test_sr-%.4f"
            % (
                test_metrics["rmse"],
                test_metrics["mae"],
                test_metrics["pearson"],
                test_metrics["spearman"],
            )
        )

        for key, value in valid_metrics.items():
            summary[f"valid_{key}"].append(value)
        for key, value in test_metrics.items():
            summary[f"test_{key}"].append(value)

    if summary:
        print(f"==== Cold-Start Summary ({args.split_type}) ====")
        for key, values in summary.items():
            values = np.asarray(values, dtype=np.float32)
            print(f"{key}: {values.mean():.4f} ({values.std(ddof=0):.4f})")


if __name__ == "__main__":
    main()
