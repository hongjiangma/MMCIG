"""Preprocessing utilities for MMCIG protein--ligand complexes."""

import argparse
import os
import pickle

import pandas as pd
from rdkit import Chem, RDLogger
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")


def _distance_tag(distance):
    return str(int(distance)) if float(distance).is_integer() else str(distance)


def _existing_pocket_path(complex_dir, cid, dist_tag):
    candidates = [
        os.path.join(complex_dir, f"Pocket_{dist_tag}A.pdb"),
        os.path.join(complex_dir, f"{cid}_pocket.pdb"),
    ]
    return next((p for p in candidates if os.path.exists(p)), candidates[0])


def _load_ligand(path, ligand_format):
    ligand_format = ligand_format.lower()
    if ligand_format in {"sdf", "mol"}:
        mol = Chem.MolFromMolFile(path, removeHs=True)
        if mol is None:
            mol = Chem.MolFromMolFile(path, removeHs=True, sanitize=False)
        return mol
    if ligand_format == "mol2":
        mol = Chem.MolFromMol2File(path, removeHs=True)
        if mol is None:
            mol = Chem.MolFromMol2File(path, removeHs=True, sanitize=False)
        return mol
    if ligand_format == "pdb":
        mol = Chem.MolFromPDBFile(path, removeHs=True)
        if mol is None:
            mol = Chem.MolFromPDBFile(path, removeHs=True, sanitize=False)
        return mol
    raise ValueError(f"Unsupported ligand format: {ligand_format}")


def _load_pocket(path):
    pocket = Chem.MolFromPDBFile(path, removeHs=True)
    if pocket is None:
        pocket = Chem.MolFromPDBFile(path, removeHs=True, sanitize=False)
    return pocket


def generate_pocket(data_dir, distance=5.0, input_ligand_format="mol2"):
    """Generate a ligand-centered pocket with PyMOL when no pocket file exists."""
    dist_tag = _distance_tag(distance)

    try:
        import pymol
    except ImportError as exc:
        raise ImportError(
            "PyMOL is required only for pocket generation. Install PyMOL or provide "
            "<pdbid>_pocket.pdb / Pocket_<distance>A.pdb files in advance."
        ) from exc

    for cid in os.listdir(data_dir):
        complex_dir = os.path.join(data_dir, cid)
        if not os.path.isdir(complex_dir):
            continue

        pocket_path = _existing_pocket_path(complex_dir, cid, dist_tag)
        if os.path.exists(pocket_path):
            continue

        ligand_path = os.path.join(complex_dir, f"{cid}_ligand.{input_ligand_format}")
        protein_path = os.path.join(complex_dir, f"{cid}_protein.pdb")
        output_pocket = os.path.join(complex_dir, f"Pocket_{dist_tag}A.pdb")

        if not os.path.exists(protein_path) or not os.path.exists(ligand_path):
            print(f"Warning: missing protein/ligand for {cid}, skip pocket generation.", flush=True)
            continue

        try:
            protein_obj = f"protein_{cid}"
            ligand_obj = f"ligand_{cid}"
            pymol.cmd.load(protein_path, protein_obj)
            pymol.cmd.remove(f"{protein_obj} and resn HOH")
            pymol.cmd.load(ligand_path, ligand_obj)
            pymol.cmd.remove(f"{ligand_obj} and hydrogens")
            pymol.cmd.select("Pocket", f"byres ({protein_obj} within {distance} of {ligand_obj})")
            pymol.cmd.save(output_pocket, "Pocket")
        except Exception as exc:
            print(f"Error generating pocket for {cid}: {exc}", flush=True)
        finally:
            pymol.cmd.delete("all")


def generate_complex(
    data_dir,
    data_df,
    distance=5.0,
    input_ligand_format="mol2",
    filtered_csv_out=None,
    overwrite=False,
):
    """Create <pdbid>_<distance>A.rdkit files consumed by dataset_MMCIG.py."""
    dist_tag = _distance_tag(distance)
    valid_rows = []
    success_count = 0

    pbar = tqdm(total=len(data_df))
    for _, row in data_df.iterrows():
        cid = str(row["pdbid"]).strip()
        complex_dir = os.path.join(data_dir, cid)
        save_path = os.path.join(complex_dir, f"{cid}_{dist_tag}A.rdkit")

        if os.path.exists(save_path) and not overwrite:
            valid_rows.append(row)
            success_count += 1
            pbar.update(1)
            continue

        pocket_path = _existing_pocket_path(complex_dir, cid, dist_tag)
        ligand_path = os.path.join(complex_dir, f"{cid}_ligand.{input_ligand_format}")

        if not os.path.exists(ligand_path):
            print(f"Warning: ligand file missing, drop entry: {cid}", flush=True)
            pbar.update(1)
            continue
        if not os.path.exists(pocket_path):
            print(f"Warning: pocket file missing, drop entry: {cid}", flush=True)
            pbar.update(1)
            continue

        ligand = _load_ligand(ligand_path, input_ligand_format)
        pocket = _load_pocket(pocket_path)
        if ligand is None or pocket is None:
            print(f"Warning: RDKit cannot parse ligand/pocket, drop entry: {cid}", flush=True)
            pbar.update(1)
            continue

        with open(save_path, "wb") as f:
            pickle.dump((ligand, pocket), f)

        valid_rows.append(row)
        success_count += 1
        pbar.update(1)

    pbar.close()
    print(f"Complex generation done: {success_count}/{len(data_df)}", flush=True)

    if filtered_csv_out is not None:
        pd.DataFrame(valid_rows).to_csv(filtered_csv_out, index=False)
        print(f"Filtered csv saved: {filtered_csv_out} ({len(valid_rows)} rows)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare MMCIG pocket/RDKit complex files.")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--csv_name", type=str, default=None)
    parser.add_argument("--distance", type=float, default=5.0)
    parser.add_argument("--input_ligand_format", type=str, default="mol2", choices=["mol2", "sdf", "mol", "pdb"])
    parser.add_argument("--skip_pocket_generation", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--filtered_csv_out", default=None)
    args = parser.parse_args()

    csv_name = args.csv_name or f"{args.split}.csv"
    data_dir = os.path.join(args.data_root, args.split)
    csv_path = os.path.join(args.data_root, csv_name)
    data_df = pd.read_csv(csv_path)

    if not args.skip_pocket_generation:
        generate_pocket(
            data_dir=data_dir,
            distance=args.distance,
            input_ligand_format=args.input_ligand_format,
        )

    generate_complex(
        data_dir=data_dir,
        data_df=data_df,
        distance=args.distance,
        input_ligand_format=args.input_ligand_format,
        filtered_csv_out=args.filtered_csv_out,
        overwrite=args.overwrite,
    )
