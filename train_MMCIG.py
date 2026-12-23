"""Train MMCIG on the standard PDBbind train/validation/test splits."""

import os
from collections import defaultdict
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error

from MMCIG import MMCIG
from config.config_dict import Config
from dataset_MMCIG import GRAPH_TYPE_V2, GraphDataset, NODE_FEATURE_DIM, PLIDataLoader
from log.train_logger import TrainLogger
from utils import AverageMeter, BestMeter, save_model_dict


METRIC_HEADS = [
    "valid_rmse",
    "valid_pr",
    "test2013_rmse",
    "test2013_pr",
    "test2016_rmse",
    "test2016_pr",
    "test2019_rmse",
    "test2019_pr",
]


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
        raise RuntimeError("Empty dataloader encountered during evaluation.")

    pred = np.concatenate(pred_list, axis=0)
    label = np.concatenate(label_list, axis=0)
    rmse = float(np.sqrt(mean_squared_error(label, pred)))
    pearson = float(np.corrcoef(pred, label)[0, 1]) if len(pred) > 1 else float("nan")
    model.train()
    return rmse, pearson


def _resolve_device(device_value):
    if device_value:
        return torch.device(device_value)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _dataset_layout(data_root):
    return {
        "train": (os.path.join(data_root, "train"), os.path.join(data_root, "train.csv")),
        "valid": (os.path.join(data_root, "valid"), os.path.join(data_root, "valid.csv")),
        "test2013": (os.path.join(data_root, "test_2013"), os.path.join(data_root, "test2013.csv")),
        "test2016": (os.path.join(data_root, "test_2016"), os.path.join(data_root, "test2016.csv")),
        "test2019": (os.path.join(data_root, "test_2019"), os.path.join(data_root, "test2019.csv")),
    }


def main():
    cfg_name = "TrainConfig_MMCIG"
    args = Config(cfg_name).get_config()

    graph_type = args.get("graph_type", GRAPH_TYPE_V2)
    data_root = args["data_root"]
    save_model = bool(args.get("save_model", True))
    batch_size = int(args.get("batch_size", 64))
    num_workers = int(args.get("num_workers", 4))
    epochs = int(args.get("epochs", 800))
    repeats = int(args.get("repeat", 3))
    early_stop_epoch = int(args.get("early_stop_epoch", 100))
    create_graph = bool(args.get("create", False))

    dis_threshold = float(args.get("dis_threshold", 5.0))
    coarse_dis_threshold = float(args.get("coarse_dis_threshold", 8.0))
    protein_spatial_radius = float(args.get("protein_spatial_radius", 5.0))
    protein_spatial_topk = args.get("protein_spatial_topk")
    use_protein_spatial_edges = bool(args.get("use_protein_spatial_edges", True))
    coarse_use_protein_spatial = bool(args.get("coarse_use_protein_spatial", False))

    hidden_dim = int(args.get("hidden_dim", 256))
    layer_num = int(args.get("layer_num", 4))
    num_heads = int(args.get("num_heads", 8))
    num_dist_rbf_intra = int(args.get("num_dist_rbf_intra", 32))
    num_dist_rbf_inter = int(args.get("num_dist_rbf_inter", 32))
    cutoff_intra = float(args.get("cutoff_intra", 5.0))
    cutoff_inter = float(args.get("cutoff_inter", 5.0))
    lr = float(args.get("lr", 5e-4))
    weight_decay = float(args.get("weight_decay", 1e-6))
    device = _resolve_device(args.get("device"))

    layout = _dataset_layout(data_root)
    for split_name, (split_dir, csv_path) in layout.items():
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"{split_name} graph directory not found: {split_dir}")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"{split_name} CSV not found: {csv_path}")

    dataframes = {name: pd.read_csv(csv_path) for name, (_, csv_path) in layout.items()}
    graph_dataset_kwargs = dict(
        dis_threshold=dis_threshold,
        graph_type=graph_type,
        create=create_graph,
        coarse_dis_threshold=coarse_dis_threshold,
        protein_spatial_radius=protein_spatial_radius,
        protein_spatial_topk=protein_spatial_topk,
        use_protein_spatial_edges=use_protein_spatial_edges,
        coarse_use_protein_spatial=coarse_use_protein_spatial,
    )

    results = defaultdict(list)
    for repeat_idx in range(repeats):
        run_args = dict(args)
        run_args["repeat"] = repeat_idx
        run_args["graph_type"] = graph_type
        run_args["device"] = str(device)

        datasets = {
            name: GraphDataset(split_dir, dataframes[name], **graph_dataset_kwargs)
            for name, (split_dir, _) in layout.items()
        }
        loaders = {
            name: PLIDataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(name == "train"),
                num_workers=num_workers,
            )
            for name, dataset in datasets.items()
        }

        logger = TrainLogger(run_args, cfg_name, create=True)
        logger.info(__file__)
        logger.info(f"device: {device}")
        for name, dataset in datasets.items():
            logger.info(f"{name} data: {len(dataset)}")

        model = MMCIG(
            NODE_FEATURE_DIM,
            hidden_dim,
            layer_num=layer_num,
            cutoff_intra=cutoff_intra,
            cutoff_inter=cutoff_inter,
            num_dist_rbf_intra=num_dist_rbf_intra,
            num_dist_rbf_inter=num_dist_rbf_inter,
            num_heads=num_heads,
        ).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()

        running_loss = AverageMeter()
        best_valid = BestMeter("min")
        best_state_dict = deepcopy(model.state_dict())
        best_model_path = None

        model.train()
        for epoch in range(epochs):
            for data in loaders["train"]:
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

            epoch_loss = running_loss.get_average()
            running_loss.reset()
            train_rmse = float(np.sqrt(epoch_loss))
            valid_rmse, valid_pr = evaluate(model, loaders["valid"], device)
            logger.info(
                "epoch-%d, train_loss-%.4f, train_rmse-%.4f, valid_rmse-%.4f, valid_pr-%.4f"
                % (epoch, epoch_loss, train_rmse, valid_rmse, valid_pr)
            )

            if valid_rmse < best_valid.get_best():
                best_valid.update(valid_rmse)
                best_state_dict = deepcopy(model.state_dict())
                if save_model:
                    tag = (
                        "epoch-%d, train_loss-%.4f, train_rmse-%.4f, valid_rmse-%.4f, valid_pr-%.4f"
                        % (epoch, epoch_loss, train_rmse, valid_rmse, valid_pr)
                    )
                    save_model_dict(model, logger.get_model_dir(), tag)
                    best_model_path = os.path.join(logger.get_model_dir(), tag + ".pt")
            elif best_valid.counter() > early_stop_epoch:
                logger.info(f"early stop in epoch {epoch}")
                logger.info("best_rmse: %.4f" % best_valid.get_best())
                break

        if save_model and best_model_path and os.path.exists(best_model_path):
            try:
                state_dict = torch.load(best_model_path, map_location=device, weights_only=True)
            except TypeError:
                state_dict = torch.load(best_model_path, map_location=device)
            model.load_state_dict(state_dict)
        else:
            model.load_state_dict(best_state_dict)

        valid_rmse, valid_pr = evaluate(model, loaders["valid"], device)
        test2013_rmse, test2013_pr = evaluate(model, loaders["test2013"], device)
        test2016_rmse, test2016_pr = evaluate(model, loaders["test2016"], device)
        test2019_rmse, test2019_pr = evaluate(model, loaders["test2019"], device)

        metrics = locals()
        logger.info(
            "valid_rmse-%.4f, valid_pr-%.4f, test2013_rmse-%.4f, test2013_pr-%.4f, "
            "test2016_rmse-%.4f, test2016_pr-%.4f, test2019_rmse-%.4f, test2019_pr-%.4f"
            % (
                valid_rmse,
                valid_pr,
                test2013_rmse,
                test2013_pr,
                test2016_rmse,
                test2016_pr,
                test2019_rmse,
                test2019_pr,
            )
        )
        for key in METRIC_HEADS:
            results[key].append(float(metrics[key]))

    print("==== Repeat Summary (mean ± std) ====")
    for key in METRIC_HEADS:
        values = np.asarray(results[key], dtype=np.float32)
        print(f"{key}: {values.mean():.4f} ({values.std(ddof=0):.4f})")


if __name__ == "__main__":
    main()
