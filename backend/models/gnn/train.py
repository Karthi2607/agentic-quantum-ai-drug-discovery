"""
GNN Training Script — Multi-task ADMET Property Prediction.

Trains a Message Passing Neural Network on ChEMBL / DeepChem datasets
to predict 5 ADMET properties simultaneously.

Run:
    python -m models.gnn.train                      # default: Tox21 + ESOL
    python -m models.gnn.train --dataset tox21
    python -m models.gnn.train --epochs 100 --lr 0.001 --batch 32
    python -m models.gnn.train --checkpoint checkpoints/my_model.pt

Output:
    checkpoints/gnn_{dataset}_best.pt   — best model by val loss
    checkpoints/gnn_{dataset}_last.pt   — final epoch model
    results/training_history.json       — loss + metric per epoch
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── Add backend to path ────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from loguru import logger
from config import settings

# ── Task definitions ──────────────────────────────────────────────────────────
# Maps dataset name → (task_names, task_types)
# task_type: "classification" (BCE) or "regression" (MSE/MAE)
DATASET_TASKS = {
    "tox21": {
        "tasks": ["NR-AR","NR-AR-LBD","NR-AhR","NR-Aromatase",
                  "NR-ER","NR-ER-LBD","NR-PPAR-gamma",
                  "SR-ARE","SR-ATAD5","SR-HSE","SR-MMP","SR-p53"],
        "type": "classification",
    },
    "esol": {
        "tasks": ["measured log solubility in mols per litre"],
        "type": "regression",
    },
    "lipo": {
        "tasks": ["exp"],
        "type": "regression",
    },
    "bbbp": {
        "tasks": ["p_np"],
        "type": "classification",
    },
    "bace": {
        "tasks": ["Class"],
        "type": "classification",
    },
    "hiv": {
        "tasks": ["HIV_active"],
        "type": "classification",
    },
}


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(dataset_name: str, data_dir: str = "./data/raw"):
    """
    Load a MoleculeNet dataset using DeepChem with scaffold splitting.

    Args:
        dataset_name: One of the keys in DATASET_TASKS
        data_dir:     Directory to cache downloaded data

    Returns:
        (train_dataset, val_dataset, test_dataset, task_names)
    """
    try:
        import deepchem as dc
    except ImportError:
        raise ImportError("DeepChem required: pip install deepchem")

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"Loading {dataset_name} dataset (scaffold split)...")

    featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)
    splitter   = dc.splits.ScaffoldSplitter()

    loader_map = {
        "tox21": dc.molnet.load_tox21,
        "esol":  dc.molnet.load_delaney,
        "lipo":  dc.molnet.load_lipo,
        "bbbp":  dc.molnet.load_bbbp,
        "bace":  dc.molnet.load_bace_classification,
        "hiv":   dc.molnet.load_hiv,
    }

    if dataset_name not in loader_map:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from {list(loader_map)}")

    tasks, splits, _ = loader_map[dataset_name](
        featurizer=featurizer,
        splitter=splitter,
        data_dir=data_dir,
    )
    train, val, test = splits
    logger.info(
        f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)} | Tasks: {len(tasks)}"
    )
    return train, val, test, tasks


def dc_dataset_to_pyg(dc_dataset) -> list:
    """Convert DeepChem dataset SMILES to the project's canonical PyG graphs."""
    from ml_core.gnn_model import smiles_to_pyg
    import torch

    graphs = []

    for i, smiles in enumerate(dc_dataset.ids):
        graph = smiles_to_pyg(str(smiles))

        if graph is None:
            logger.debug(f"Skipped invalid SMILES at index {i}: {smiles}")
            continue

        try:
            y = dc_dataset.y[i]
            graph.y = torch.tensor(
                y,
                dtype=torch.float32
            ).reshape(-1)

            graphs.append(graph)

        except Exception as exc:
            logger.debug(f"Skipped graph {i}: {exc}")

    logger.info(
        f"Converted {len(graphs)}/{len(dc_dataset)} molecules to project PyG graphs"
    )

    return graphs


# ── Loss function ─────────────────────────────────────────────────────────────

def multi_task_loss(
    predictions:  "torch.Tensor",
    targets:      "torch.Tensor",
    task_type:    str = "classification",
    weights:      Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """
    Compute multi-task loss, handling NaN labels gracefully.

    For classification: Binary Cross-Entropy with logits per task.
    For regression:     MSE per task.
    Missing labels (NaN) are masked out — that task contributes 0 to loss.

    Args:
        predictions: (batch, n_tasks) raw model output
        targets:     (batch, n_tasks) labels (may contain NaN)
        task_type:   "classification" or "regression"
        weights:     Optional (batch, n_tasks) importance weights

    Returns:
        Scalar loss tensor
    """
    import torch
    import torch.nn.functional as F

    valid_mask = ~torch.isnan(targets)
    if not valid_mask.any():
        return torch.tensor(0.0, requires_grad=True)

    total_loss   = torch.tensor(0.0)
    n_valid_tasks = 0

    for t in range(targets.shape[1]):
        mask = valid_mask[:, t]
        if not mask.any():
            continue

        pred_t = predictions[mask, t]
        tgt_t  = targets[mask, t]

        if task_type == "classification":
            loss_t = F.binary_cross_entropy_with_logits(pred_t, tgt_t)
        else:
            loss_t = F.mse_loss(pred_t, tgt_t)

        if weights is not None:
            w_t      = weights[mask, t]
            loss_t   = (loss_t * w_t).mean()

        total_loss   = total_loss + loss_t
        n_valid_tasks += 1

    return total_loss / max(n_valid_tasks, 1)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    model,
    loader,
    device:    "torch.device",
    task_type: str = "classification",
    task_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Evaluate model on a DataLoader.

    Regression:
        reports MAE/RMSE per task.

    Classification:
        reports ROC-AUC per task.

    Missing labels (NaN) are ignored.
    """
    import torch
    import numpy as np
    from sklearn.metrics import roc_auc_score, mean_absolute_error

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            outputs = model(
                batch.x,
                batch.edge_index,
                batch.batch,
            )

            if task_names:
                # Convert named output heads into a consistent
                # (batch_size, n_tasks) tensor.
                preds = torch.stack(
                    [outputs[name].reshape(-1) for name in task_names],
                    dim=1,
                )
            else:
                preds = torch.stack(
                    list(outputs.values()),
                    dim=1,
                )

            all_preds.append(preds.cpu().numpy())

            if hasattr(batch, "y") and batch.y is not None:
                n_tasks = len(task_names) if task_names else preds.shape[1]
                targets = batch.y.reshape(-1, n_tasks)
                all_targets.append(targets.cpu().numpy())

    if not all_preds:
        return {"loss": float("inf")}

    preds = np.concatenate(all_preds, axis=0)

    if all_targets:
        targets = np.concatenate(all_targets, axis=0)
    else:
        targets = np.full_like(preds, np.nan)

    metrics: Dict[str, float] = {}

    n_tasks = preds.shape[1]

    for t in range(n_tasks):
        tname = (
            task_names[t]
            if task_names and t < len(task_names)
            else f"task_{t}"
        )

        p_t = preds[:, t]
        y_t = targets[:, t]

        valid = np.isfinite(y_t)

        if not valid.any():
            continue

        p_valid = p_t[valid]
        y_valid = y_t[valid]

        if task_type == "classification":
            # Convert logits to probabilities for ROC-AUC.
            from scipy.special import expit

            # ROC-AUC requires both classes to be present.
            if len(np.unique(y_valid)) > 1:
                auc = roc_auc_score(
                    y_valid,
                    expit(p_valid),
                )
                metrics[f"roc_auc_{tname[:20]}"] = round(
                    float(auc), 4
                )

        else:
            mae = mean_absolute_error(
                y_valid,
                p_valid,
            )

            rmse = float(
                np.sqrt(
                    np.mean(
                        (p_valid - y_valid) ** 2
                    )
                )
            )

            metrics[f"mae_{tname[:20]}"] = round(
                float(mae), 4
            )

            metrics[f"rmse_{tname[:20]}"] = round(
                float(rmse), 4
            )

    if task_type == "classification":
        aucs = [
            value
            for key, value in metrics.items()
            if key.startswith("roc_auc_")
        ]

        metrics["val_roc_auc"] = (
            round(float(np.mean(aucs)), 4)
            if aucs
            else 0.0
        )

        metrics["loss"] = round(
            1.0 - metrics["val_roc_auc"],
            4,
        )

    else:
        maes = [
            value
            for key, value in metrics.items()
            if key.startswith("mae_")
        ]

        metrics["val_mae"] = (
            round(float(np.mean(maes)), 4)
            if maes
            else 99.0
        )

        metrics["loss"] = metrics["val_mae"]

    model.train()

    return metrics


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def save_checkpoint(
    model,
    epoch:     int,
    metrics:   dict,
    path:      str,
    optimizer  = None,
) -> None:
    """Save model + optimiser state + metrics to a .pt checkpoint."""
    import torch
    torch.save({
        "epoch":            epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state":  optimizer.state_dict() if optimizer else None,
        "metrics":          metrics,
        "atom_feature_dim": 29,
        "bond_feature_dim": 3,
    }, path)
    logger.info(f"Checkpoint saved → {path}  (epoch={epoch}, metrics={metrics})")


def load_checkpoint(model, path: str, device: str = "cpu"):
    """Load a checkpoint into a model (in-place)."""
    import torch
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded checkpoint from {path} (epoch={ckpt.get('epoch')})")
    return ckpt.get("metrics", {})


# ── Main training loop ────────────────────────────────────────────────────────

def train(
    dataset_name:   str  = "tox21",
    epochs:         int  = 100,
    lr:             float= 1e-3,
    batch_size:     int  = 32,
    hidden_dim:     int  = 256,
    n_layers:       int  = 4,
    dropout:        float= 0.1,
    patience:       int  = 15,
    data_dir:       str  = "./data/raw",
    checkpoint_dir: str  = "./checkpoints",
    use_mlflow:     bool = True,
) -> Dict:
    """
    Full training loop for the GNN ADMET predictor.

    Args:
        dataset_name:   MoleculeNet dataset name
        epochs:         Max training epochs
        lr:             Adam learning rate
        batch_size:     Molecules per batch
        hidden_dim:     GNN hidden dimension
        n_layers:       Message-passing layers
        dropout:        Dropout rate
        patience:       Early stopping patience
        data_dir:       Data cache directory
        checkpoint_dir: Where to save .pt checkpoints
        use_mlflow:     Log metrics to MLflow

    Returns:
        Dict with training history
    """
    import torch
    import torch.nn as nn
    from torch_geometric.loader import DataLoader

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task_info = DATASET_TASKS.get(dataset_name, DATASET_TASKS["tox21"])
    task_type = task_info["type"]

    logger.info(f"Training GNN on {dataset_name} ({task_type}) — device={device}")

    # ── 1. Load data ───────────────────────────────────────────────────────────
    train_dc, val_dc, test_dc, task_names = load_dataset(dataset_name, data_dir)

    train_graphs = dc_dataset_to_pyg(train_dc)
    val_graphs   = dc_dataset_to_pyg(val_dc)
    test_graphs  = dc_dataset_to_pyg(test_dc)

    if not train_graphs:
        logger.error("No valid training graphs! Check dataset download.")
        return {}

    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_graphs,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_graphs,  batch_size=batch_size, shuffle=False, num_workers=0)

    # ── 2. Build model ─────────────────────────────────────────────────────────
    n_tasks = len(task_names)
    from ml_core.gnn_model import MolecularGNN
    model = MolecularGNN(
        in_channels=29,
        hidden_dim=hidden_dim,
        num_layers=n_layers,
        num_heads=4,
        num_outputs=n_tasks,
        output_names=task_names,
        dropout=dropout,
    ).to(device)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── 3. Optimiser + scheduler ───────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-5
    )

    # ── 4. MLflow run ──────────────────────────────────────────────────────────
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    best_path = f"{checkpoint_dir}/gnn_{dataset_name}_best.pt"
    last_path = f"{checkpoint_dir}/gnn_{dataset_name}_last.pt"

    if use_mlflow:
        try:
            import mlflow
            mlflow.set_experiment(f"GNN_{dataset_name}")
            mlflow.start_run(run_name=f"gnn_{dataset_name}_h{hidden_dim}_l{n_layers}")
            mlflow.log_params({
                "dataset": dataset_name, "epochs": epochs, "lr": lr,
                "batch_size": batch_size, "hidden_dim": hidden_dim,
                "n_layers": n_layers, "dropout": dropout, "n_tasks": n_tasks,
            })
        except Exception:
            use_mlflow = False

    # ── 5. Training loop ───────────────────────────────────────────────────────
    history       = []
    best_val_loss = float("inf")
    no_improve    = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0
        t0         = time.time()

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            preds = model(
                batch.x,
                batch.edge_index,
                batch.batch,
            )

            # ── Dataset-specific loss ─────────────────────────────────────────
            if dataset_name == "esol":
                # Single regression target.
                targets = batch.y.reshape(-1)

                pred = preds["solubility"].reshape(-1)
                valid = torch.isfinite(targets)

                if not valid.any():
                    continue

                loss = torch.nn.functional.mse_loss(
                    pred[valid],
                    targets[valid],
                )

            elif task_type == "classification":
                # Multi-task classification, e.g. Tox21.
                #
                # PyG flattens graph-level target vectors during batching.
                # Restore them to (batch_size, n_tasks).
                targets = batch.y.reshape(-1, n_tasks)

                total_loss = torch.tensor(0.0, device=device)
                valid_tasks = 0

                for task_idx, task_name in enumerate(task_names):
                    target = targets[:, task_idx]
                    pred = preds[task_name].reshape(-1)

                    valid = torch.isfinite(target)

                    if not valid.any():
                        continue

                    loss_task = torch.nn.functional.binary_cross_entropy_with_logits(
                        pred[valid],
                        target[valid],
                    )

                    total_loss = total_loss + loss_task
                    valid_tasks += 1

                if valid_tasks == 0:
                    continue

                loss = total_loss / valid_tasks

            else:
                raise NotImplementedError(
                    f"Dataset-specific training mapping has not yet been "
                    f"implemented for: {dataset_name}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches  += 1

        avg_train_loss = epoch_loss / max(n_batches, 1)

        # Validation
        val_metrics  = evaluate(model, val_loader, device, task_type, task_names)
        val_loss     = val_metrics.get("loss", float("inf"))
        elapsed      = round(time.time() - t0, 1)

        scheduler.step(val_loss)

        # Record
        record = {
            "epoch":      epoch,
            "train_loss": round(avg_train_loss, 4),
            **{k: round(v, 4) for k, v in val_metrics.items()},
            "lr":         round(optimizer.param_groups[0]["lr"], 6),
            "elapsed_s":  elapsed,
        }
        history.append(record)

        # Log to MLflow
        if use_mlflow:
            try:
                import mlflow
                mlflow.log_metrics(
                    {k: v for k, v in record.items() if isinstance(v, float)},
                    step=epoch,
                )
            except Exception:
                pass

        # Progress logging
        if epoch % 5 == 0 or epoch == 1:
            primary_metric = (
                f"roc_auc={val_metrics.get('val_roc_auc', 0):.4f}"
                if task_type == "classification"
                else f"mae={val_metrics.get('val_mae', 0):.4f}"
            )
            logger.info(
                f"Epoch {epoch:>3}/{epochs} | train_loss={avg_train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | {primary_metric} | {elapsed}s"
            )

        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve    = 0
            save_checkpoint(model, epoch, val_metrics, best_path, optimizer)
        else:
            no_improve += 1
            save_checkpoint(model, epoch, val_metrics, last_path, optimizer)

        # Early stopping
        if no_improve >= patience:
            logger.info(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    # ── 6. Final test evaluation ───────────────────────────────────────────────
    logger.info("Loading best checkpoint for test evaluation...")
    load_checkpoint(model, best_path, str(device))
    test_metrics = evaluate(model, test_loader, device, task_type, task_names)
    logger.info(f"Test metrics: {test_metrics}")

    if use_mlflow:
        try:
            import mlflow
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            mlflow.end_run()
        except Exception:
            pass

    # Save history
    history_path = Path("results/training_history.json")
    history_path.parent.mkdir(exist_ok=True)
    with open(history_path, "w") as f:
        json.dump({"dataset": dataset_name, "epochs_run": len(history),
                   "best_val_loss": best_val_loss, "test_metrics": test_metrics,
                   "history": history}, f, indent=2)

    logger.success(f"Training complete. Best val loss: {best_val_loss:.4f}")
    logger.success(f"Checkpoints: {best_path}")
    return {"history": history, "test_metrics": test_metrics, "best_val_loss": best_val_loss}


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GNN for ADMET prediction")
    parser.add_argument("--dataset",  default="tox21",    choices=list(DATASET_TASKS))
    parser.add_argument("--epochs",   default=100,        type=int)
    parser.add_argument("--lr",       default=1e-3,       type=float)
    parser.add_argument("--batch",    default=32,         type=int)
    parser.add_argument("--hidden",   default=256,        type=int)
    parser.add_argument("--layers",   default=4,          type=int)
    parser.add_argument("--dropout",  default=0.1,        type=float)
    parser.add_argument("--patience", default=15,         type=int)
    parser.add_argument("--data-dir", default="./data/raw")
    parser.add_argument("--ckpt-dir", default="./checkpoints")
    parser.add_argument("--no-mlflow",action="store_true")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("GNN ADMET Training Pipeline")
    logger.info("=" * 60)

    train(
        dataset_name   = args.dataset,
        epochs         = args.epochs,
        lr             = args.lr,
        batch_size     = args.batch,
        hidden_dim     = args.hidden,
        n_layers       = args.layers,
        dropout        = args.dropout,
        patience       = args.patience,
        data_dir       = args.data_dir,
        checkpoint_dir = args.ckpt_dir,
        use_mlflow     = not args.no_mlflow,
    )
