"""
Data Download Script — fetches all training and evaluation data.

Downloads:
  1. ChEMBL EGFR bioactivity data     → data/raw/chembl_egfr.csv
  2. ChEMBL ALK bioactivity data      → data/raw/chembl_alk.csv
  3. Tox21 (DeepChem MoleculeNet)     → data/raw/tox21/
  4. ESOL solubility (DeepChem)       → data/raw/esol/
  5. Lipophilicity (DeepChem)         → data/raw/lipo/
  6. BBBP blood-brain barrier         → data/raw/bbbp/
  7. BACE β-secretase inhibition      → data/raw/bace/
  8. PDB structures (EGFR + ALK)      → data/raw/pdb/

Run once before training:
    python -m scripts.download_data
    python -m scripts.download_data --targets EGFR ALK --datasets tox21 esol
    python -m scripts.download_data --skip-deepchem   # ChEMBL only
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger

RAW_DIR = Path("./data/raw")

# Known ChEMBL target IDs for our MVP targets
CHEMBL_TARGETS = {
    "EGFR": "CHEMBL203",
    "ALK":  "CHEMBL4523",
    "COX2": "CHEMBL230",
    "BCR-ABL": "CHEMBL2093872",
}

# PDB structures for docking
PDB_STRUCTURES = {
    "EGFR": "1IVO",
    "ALK":  "2XP2",
    "COX2": "5F1A",
    "COX-2": "5F1A",
}

DEEPCHEM_DATASETS = ["tox21", "esol", "lipo", "bbbp", "bace"]


# ── ChEMBL downloader ──────────────────────────────────────────────────────────

def download_chembl_target(
    target_name:   str,
    chembl_id:     str,
    output_path:   Path,
    activity_type: str  = "IC50",
    max_records:   int  = 10_000,
) -> int:
    """
    Download bioactivity data for a ChEMBL target.

    Args:
        target_name:   Human-readable name (EGFR, ALK, ...)
        chembl_id:     ChEMBL target ID (CHEMBL203)
        output_path:   Where to write the CSV
        activity_type: IC50, Ki, EC50, etc.
        max_records:   Maximum records to download

    Returns:
        Number of records saved
    """
    logger.info(f"Downloading {target_name} ({chembl_id}) from ChEMBL...")

    try:
        from chembl_webresource_client.new_client import new_client

        activity = new_client.activity
        results  = activity.filter(
            target_chembl_id  = chembl_id,
            standard_type     = activity_type,
            pchembl_value__isnull = False,
        ).only([
            "molecule_chembl_id", "canonical_smiles", "standard_value",
            "standard_units", "pchembl_value", "assay_chembl_id",
            "document_year", "activity_id",
        ])[:max_records]

        rows = list(results)
        if not rows:
            logger.warning(f"No ChEMBL data for {target_name}")
            return 0

        # Label: active if pChEMBL ≥ 6.0 (IC50 ≤ 1µM)
        for row in rows:
            try:
                pchembl = float(row.get("pchembl_value") or 0)
                row["active"] = int(pchembl >= 6.0)
                row["target"] = target_name
            except Exception:
                row["active"] = 0
                row["target"] = target_name

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

        n_active = sum(1 for r in rows if r.get("active"))
        logger.success(
            f"  ✓ {target_name}: {len(rows)} records "
            f"({n_active} active, {len(rows)-n_active} inactive) → {output_path}"
        )
        return len(rows)

    except ImportError:
        logger.error("chembl-webresource-client not installed. Run: pip install chembl-webresource-client")
        return 0
    except Exception as exc:
        logger.error(f"ChEMBL download failed for {target_name}: {exc}")
        return _fallback_chembl_download(target_name, chembl_id, output_path)


def _fallback_chembl_download(
    target_name: str, chembl_id: str, output_path: Path
) -> int:
    """Fallback: use ChEMBL REST API directly via httpx."""
    logger.info(f"  Trying REST API fallback for {target_name}...")
    try:
        import httpx
        url = (
            f"https://www.ebi.ac.uk/chembl/api/data/activity.json"
            f"?target_chembl_id={chembl_id}&standard_type=IC50"
            f"&pchembl_value__isnull=false&limit=500"
        )
        resp = httpx.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        activities = data.get("activities", [])

        if not activities:
            return 0

        for row in activities:
            try:
                pchembl = float(row.get("pchembl_value") or 0)
                row["active"] = int(pchembl >= 6.0)
                row["target"] = target_name
            except Exception:
                row["active"] = 0
                row["target"] = target_name

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            if activities:
                writer = csv.DictWriter(f, fieldnames=list(activities[0].keys()),
                                       extrasaction="ignore")
                writer.writeheader()
                writer.writerows(activities)

        logger.success(f"  ✓ Fallback: {len(activities)} records → {output_path}")
        return len(activities)

    except Exception as exc:
        logger.error(f"  Fallback also failed: {exc}")
        logger.error("No new training data written; refusing fabricated measurements")
        return 0


# ── DeepChem downloader ────────────────────────────────────────────────────────

def download_deepchem_datasets(datasets: list[str], data_dir: Path) -> dict:
    """
    Download MoleculeNet datasets via DeepChem.
    These are used for GNN training (models/gnn/train.py).

    Args:
        datasets: List of dataset names (tox21, esol, lipo, bbbp, bace)
        data_dir: Base output directory

    Returns:
        Dict mapping dataset name → number of molecules downloaded
    """
    counts = {}
    try:
        import deepchem as dc
        logger.info(f"DeepChem {dc.__version__} available ✓")
    except ImportError:
        logger.error("DeepChem not installed. Run: pip install deepchem")
        return {}

    loader_map = {
        "tox21": dc.molnet.load_tox21,
        "esol":  dc.molnet.load_delaney,
        "lipo":  dc.molnet.load_lipo,
        "bbbp":  dc.molnet.load_bbbp,
        "bace":  dc.molnet.load_bace_classification,
    }

    featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)

    for name in datasets:
        if name not in loader_map:
            logger.warning(f"Unknown dataset: {name}")
            continue

        out_dir = data_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Downloading {name}...")
        try:
            t0 = time.time()
            tasks, (train, val, test), _ = loader_map[name](
                featurizer = featurizer,
                data_dir   = str(out_dir),
            )
            n_total = len(train) + len(val) + len(test)
            elapsed = round(time.time() - t0, 1)
            counts[name] = n_total
            logger.success(
                f"  ✓ {name}: {n_total} molecules "
                f"({len(train)} train / {len(val)} val / {len(test)} test) "
                f"in {elapsed}s"
            )
        except Exception as exc:
            logger.error(f"  ✗ {name} failed: {exc}")
            counts[name] = 0

    return counts


# ── PDB structure downloader ───────────────────────────────────────────────────

def download_pdb_structures(
    targets: dict[str, str],
    out_dir: Path,
) -> dict:
    """
    Download PDB structure files for target proteins.

    Args:
        targets: Dict mapping protein name → PDB ID
        out_dir: Output directory for .pdb files

    Returns:
        Dict mapping protein name → local file path
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = {}

    try:
        from Bio.PDB import PDBList
        pdbl = PDBList(verbose=False)

        for protein, pdb_id in targets.items():
            logger.info(f"Downloading PDB {pdb_id} ({protein})...")
            try:
                path = pdbl.retrieve_pdb_file(
                    pdb_id, file_type="pdb", pdir=str(out_dir)
                )
                downloaded[protein] = path
                logger.success(f"  ✓ {protein} ({pdb_id}) → {path}")
            except Exception as exc:
                logger.warning(f"  ✗ {protein} ({pdb_id}): {exc}")

    except ImportError:
        logger.warning("Biopython not installed — skipping PDB download")
        logger.warning("Run: pip install biopython")

    return downloaded


# ── Summary writer ─────────────────────────────────────────────────────────────

def write_combined_training_csv(output_path: Path, raw_dir: Path) -> int:
    """
    Merge all ChEMBL target CSVs into one combined training CSV.
    Adds a binary 'active' label and deduplicates by SMILES.

    Args:
        output_path: Path for combined CSV
        raw_dir:     Directory containing individual target CSVs

    Returns:
        Number of unique molecules written
    """
    all_rows: list[dict] = []
    seen_smiles: set[str] = set()

    for csv_file in sorted(raw_dir.glob("chembl_*.csv")):
        with open(csv_file) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not str(row.get("activity_id") or "").strip().isdigit():
                    raise ValueError(f"Unverified ChEMBL activity ID in {csv_file}; refusing to combine training data")
                smi = row.get("canonical_smiles", "").strip()
                if smi and smi not in seen_smiles:
                    seen_smiles.add(smi)
                    all_rows.append(row)

    if not all_rows:
        logger.warning("No ChEMBL CSVs found to combine")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_rows[0].keys())
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    n_active = sum(1 for r in all_rows if str(r.get("active","0")) == "1")
    logger.success(
        f"Combined CSV: {len(all_rows)} molecules "
        f"({n_active} active) → {output_path}"
    )
    return len(all_rows)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download training data")
    parser.add_argument(
        "--targets", nargs="+",
        default=list(CHEMBL_TARGETS.keys()),
        help=f"ChEMBL targets to download. Available: {list(CHEMBL_TARGETS.keys())}",
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=DEEPCHEM_DATASETS,
        help=f"DeepChem datasets to download: {DEEPCHEM_DATASETS}",
    )
    parser.add_argument(
        "--data-dir", default="./data/raw",
        help="Output directory for downloaded data",
    )
    parser.add_argument(
        "--skip-chembl",   action="store_true", help="Skip ChEMBL downloads"
    )
    parser.add_argument(
        "--skip-deepchem", action="store_true", help="Skip DeepChem downloads"
    )
    parser.add_argument(
        "--skip-pdb",      action="store_true", help="Skip PDB structure downloads"
    )
    args = parser.parse_args()

    raw_dir = Path(args.data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "█" * 60)
    print("█  Quantum Drug Discovery — Data Download")
    print("█" * 60)

    total_molecules = 0

    # 1. ChEMBL bioactivity data
    if not args.skip_chembl:
        print("\n── ChEMBL Bioactivity Data ─────────────────────────────")
        for target in args.targets:
            chembl_id = CHEMBL_TARGETS.get(target.upper())
            if not chembl_id:
                logger.warning(f"Unknown target: {target}")
                continue
            out = raw_dir / f"chembl_{target.lower()}.csv"
            if out.exists():
                logger.info(f"  Skipping {target} — already exists at {out}")
                continue
            n = download_chembl_target(target.upper(), chembl_id, out)
            total_molecules += n

        # Combine into single training CSV
        combined = raw_dir / "training_data.csv"
        if not combined.exists():
            write_combined_training_csv(combined, raw_dir)

    # 2. DeepChem datasets
    if not args.skip_deepchem:
        print("\n── DeepChem MoleculeNet Datasets ────────────────────────")
        counts = download_deepchem_datasets(args.datasets, raw_dir)
        for name, n in counts.items():
            total_molecules += n

    # 3. PDB structures
    if not args.skip_pdb:
        print("\n── PDB Protein Structures ───────────────────────────────")
        pdb_targets = {k: v for k, v in PDB_STRUCTURES.items()
                       if k in [t.upper() for t in args.targets]}
        if pdb_targets:
            download_pdb_structures(pdb_targets, raw_dir / "pdb")

    print("\n" + "█" * 60)
    print(f"█  Download complete — {total_molecules:,} molecules total")
    print(f"█  Data directory: {raw_dir.absolute()}")
    print("█" * 60)
    print("\nNext step:")
    print("  python -m models.gnn.train --dataset tox21 --epochs 100")
    print()


if __name__ == "__main__":
    main()
