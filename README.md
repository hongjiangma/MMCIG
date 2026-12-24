[README .md](https://github.com/user-attachments/files/36788867/README.md)
# MMCIG

**Microenvironment-Aware and Multi-Granularity Conformational Interaction Graph for Protein–Ligand Binding Affinity Prediction**

MMCIG combines an atom-level graph with a ligand fragment–protein residue graph to predict binding affinity from 3D complex structures.

## Datasets

| Dataset | Source and split files |
| --- | --- |
| PDBbind v2016, 2013/2016 core sets, and 2019 holdout | [EHIGN](https://github.com/guaguabujianle/EHIGN_PLA) · [Benchmark CSVs](https://github.com/guaguabujianle/EHIGN_PLA/tree/main/data) |
| CSAR-HiQ-36 and CSAR-HiQ-51 | [ML-PLA](https://github.com/Biowust/ML-PLA#dataset) |
| Random, scaffold, and 30% sequence identity splits | [MMCIG split files](./cold_start_data/) |

Graph construction failed for `1XN3`, leaving 11,903 training complexes. We retained the EHIGN random and scaffold assignments for these complexes and rebuilt the 30% protein sequence identity split (9,522 training, 1,190 validation, 1,191 test).

## Quick start

```bash
pip install -r requirements.txt
python train_example.py
```

For full training, set `data_root` in [TrainConfig_MMCIG.json](./config/TrainConfig_MMCIG.json) to the directory containing the benchmark CSVs and prepared MMCIG graphs.

```bash
python train_MMCIG.py
```

**Pretrained model**

Download [model.zip](https://github.com/hongjiangma/MMCIG/releases/download/v1.0/model.zip) from [MMCIG v1.0](https://github.com/hongjiangma/MMCIG/releases/tag/v1.0) and extract it. To run inference, replace `/path/to/model.pt` with the path to an extracted checkpoint and `/path/to/data_root` with your data directory.

```bash
python predict.py --checkpoint /path/to/model.pt --data_root /path/to/data_root
```

For split-specific training, use `random`, `scaffold`, or `sequence_identity` with the training graph directory.

```bash
python train_coldstart.py --split_type sequence_identity --graph_data_dir /path/to/data_root/train
```
