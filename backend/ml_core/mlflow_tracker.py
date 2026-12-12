"""
MLflow Experiment Tracker — Layer 3 training instrumentation.
Tracks hyperparameters, metrics, model artifacts, and system info
for every GNN and VAE training run. Enables reproducible research.

Usage:
    from ml_core.mlflow_tracker import ExperimentTracker
    tracker = ExperimentTracker("gnn_tox21")
    with tracker.start_run(params):
        for epoch in range(epochs):
            tracker.log_metrics({"loss": loss, "auc": auc}, step=epoch)
        tracker.log_model(model, "gnn_model")
"""
import os
import platform
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from loguru import logger

try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow not installed — tracking disabled. Run: pip install mlflow")

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ExperimentTracker:
    """
    Thin MLflow wrapper that degrades gracefully when MLflow is not installed.
    All methods are no-ops when MLflow is unavailable, so training code
    doesn't need conditional checks.
    """

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: str = None,
        artifact_location: str = "./mlruns",
    ):
        self.experiment_name = experiment_name
        self.active           = MLFLOW_AVAILABLE
        self._run             = None

        if not self.active:
            return

        # Use local file store by default; swap to http://mlflow-server:5000 in Docker
        uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", artifact_location)
        mlflow.set_tracking_uri(uri)

        try:
            mlflow.set_experiment(experiment_name)
            logger.info(f"MLflow: experiment '{experiment_name}' ready at {uri}")
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e} — tracking disabled")
            self.active = False

    @contextmanager
    def start_run(self, params: dict = None, run_name: str = None, tags: dict = None):
        """
        Context manager for a training run.
        Automatically logs params, system info, and handles exceptions.

        Usage:
            with tracker.start_run({"lr": 0.001, "epochs": 50}):
                # training loop
        """
        if not self.active:
            yield self
            return

        run_name = run_name or f"{self.experiment_name}_{datetime.now().strftime('%m%d_%H%M')}"
        all_tags = {"project": "quantum_drug_discovery", **(tags or {})}

        with mlflow.start_run(run_name=run_name, tags=all_tags) as run:
            self._run = run
            logger.info(f"MLflow run started: {run.info.run_id[:8]}…")

            # Log system info
            self._log_system_info()

            # Log hyperparameters
            if params:
                self.log_params(params)

            try:
                yield self
            except Exception as e:
                mlflow.set_tag("status", "FAILED")
                mlflow.set_tag("error",  str(e))
                raise
            finally:
                mlflow.set_tag("status", "FINISHED")
                self._run = None

    def log_params(self, params: dict):
        """Log hyperparameters (only at run start)."""
        if not self.active:
            return
        try:
            # MLflow limits param values to 500 chars
            safe = {k: str(v)[:500] for k, v in params.items()}
            mlflow.log_params(safe)
        except Exception as e:
            logger.warning(f"MLflow log_params failed: {e}")

    def log_metrics(self, metrics: dict, step: int = None):
        """Log scalar metrics (loss, AUC, RMSE, validity %)."""
        if not self.active:
            return
        try:
            mlflow.log_metrics(
                {k: float(v) for k, v in metrics.items() if v is not None},
                step=step,
            )
        except Exception as e:
            logger.warning(f"MLflow log_metrics failed: {e}")

    def log_model(self, model, artifact_name: str = "model", registered_name: str = None):
        """Save PyTorch model as MLflow artifact."""
        if not self.active or not TORCH_AVAILABLE:
            return
        try:
            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path=artifact_name,
                registered_model_name=registered_name,
            )
            logger.info(f"MLflow: model '{artifact_name}' logged")
        except Exception as e:
            logger.warning(f"MLflow log_model failed: {e}")

    def log_artifact(self, local_path: str, artifact_path: str = None):
        """Log any file (CSV, plot, checkpoint) as an artifact."""
        if not self.active:
            return
        try:
            if Path(local_path).exists():
                mlflow.log_artifact(local_path, artifact_path)
        except Exception as e:
            logger.warning(f"MLflow log_artifact failed: {e}")

    def log_figure(self, fig, filename: str):
        """Log a matplotlib figure."""
        if not self.active:
            return
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                fig.savefig(tmp.name, dpi=150, bbox_inches="tight")
                mlflow.log_artifact(tmp.name, filename)
        except Exception as e:
            logger.warning(f"MLflow log_figure failed: {e}")

    def log_confusion_matrix(self, y_true, y_pred, task_names: list[str] = None):
        """Log per-task classification metrics."""
        if not self.active:
            return
        try:
            import numpy as np
            from sklearn.metrics import roc_auc_score, average_precision_score
            y_true = np.array(y_true)
            y_pred = np.array(y_pred)
            if y_true.ndim == 1:
                y_true = y_true.reshape(-1, 1)
                y_pred = y_pred.reshape(-1, 1)
            metrics = {}
            for i in range(y_true.shape[1]):
                name = task_names[i] if task_names else f"task_{i}"
                mask = ~np.isnan(y_true[:, i])
                if mask.sum() > 0 and len(np.unique(y_true[mask, i])) > 1:
                    metrics[f"auc_{name}"]  = roc_auc_score(y_true[mask, i], y_pred[mask, i])
                    metrics[f"aupr_{name}"] = average_precision_score(y_true[mask, i], y_pred[mask, i])
            metrics["mean_auc"]  = float(np.mean([v for k, v in metrics.items() if k.startswith("auc_")]))
            metrics["mean_aupr"] = float(np.mean([v for k, v in metrics.items() if k.startswith("aupr_")]))
            self.log_metrics(metrics)
        except Exception as e:
            logger.warning(f"MLflow confusion matrix failed: {e}")

    def set_tag(self, key: str, value: str):
        if not self.active:
            return
        try:
            mlflow.set_tag(key, str(value))
        except Exception:
            pass

    def get_run_id(self) -> Optional[str]:
        if not self.active or not self._run:
            return None
        return self._run.info.run_id

    def _log_system_info(self):
        """Log Python version, GPU availability, and library versions."""
        if not self.active:
            return
        info = {
            "python_version":  platform.python_version(),
            "platform":        platform.system(),
            "cpu_count":       os.cpu_count(),
        }
        if TORCH_AVAILABLE:
            info["torch_version"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                info["gpu_name"] = torch.cuda.get_device_name(0)
        mlflow.log_params(info)


# ── Convenience functions ─────────────────────────────────────────────────────

def get_best_run(experiment_name: str, metric: str = "val_auc", higher_is_better: bool = True) -> dict:
    """Retrieve the best run for an experiment by a given metric."""
    if not MLFLOW_AVAILABLE:
        return {}
    try:
        client = mlflow.tracking.MlflowClient()
        exp    = client.get_experiment_by_name(experiment_name)
        if exp is None:
            return {}
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=[f"metrics.{metric} {'DESC' if higher_is_better else 'ASC'}"],
            max_results=1,
        )
        if runs:
            run = runs[0]
            return {
                "run_id":  run.info.run_id,
                "metrics": run.data.metrics,
                "params":  run.data.params,
                "status":  run.info.status,
            }
    except Exception as e:
        logger.warning(f"MLflow get_best_run failed: {e}")
    return {}


def list_experiments() -> list[dict]:
    """List all MLflow experiments."""
    if not MLFLOW_AVAILABLE:
        return []
    try:
        client = mlflow.tracking.MlflowClient()
        exps   = client.search_experiments()
        return [{"name": e.name, "id": e.experiment_id} for e in exps]
    except Exception:
        return []
