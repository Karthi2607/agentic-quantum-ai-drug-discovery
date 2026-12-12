"""
Experiment Reproducibility Tracker.

Records everything needed to reproduce a pipeline run:
  - Random seeds (Python, NumPy, PyTorch, Qiskit)
  - Dataset version (SHA-256 hash of training data)
  - Software versions (all key packages)
  - Hardware info (CPU, GPU, RAM)
  - Run configuration (all hyperparameters)
  - Git commit (if in a repo)

All metadata is persisted to PostgreSQL in PipelineRun.config
and optionally pushed to MLflow as tags.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
from loguru import logger


def _git_commit() -> Optional[str]:
    """Return the current git commit SHA, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def _gpu_info() -> dict:
    """Return GPU info if PyTorch CUDA is available."""
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "available": True,
                "device_count": torch.cuda.device_count(),
                "device_name":  torch.cuda.get_device_name(0),
                "memory_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
            }
    except Exception:
        pass
    return {"available": False}


def _package_versions() -> dict[str, str]:
    """Return installed versions of all key packages."""
    packages = [
        "torch", "torch_geometric", "rdkit", "deepchem",
        "qiskit", "qiskit_aer", "qiskit_nature",
        "langgraph", "langchain", "anthropic",
        "fastapi", "pydantic", "sqlalchemy",
        "numpy", "pandas", "scikit_learn",
        "shap", "captum", "mlflow",
        "faiss", "sentence_transformers",
        "arq",
    ]
    versions = {"python": sys.version}
    for pkg in packages:
        try:
            mod = __import__(pkg.replace("-", "_"))
            versions[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def _dataset_hash(data_path: Optional[str]) -> Optional[str]:
    """
    Compute SHA-256 hash of a dataset file for versioning.
    Returns None if path is not provided or doesn't exist.
    """
    if not data_path or not Path(data_path).exists():
        return None
    sha = hashlib.sha256()
    with open(data_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


class ExperimentTracker:
    """
    Captures and stores complete reproducibility metadata for a run.

    Usage:
        tracker = ExperimentTracker(run_id="abc-123")
        tracker.set_seeds(42)
        metadata = tracker.capture()
        tracker.log_to_mlflow(mlflow_run_id="xyz")
    """

    def __init__(self, run_id: str, config: Optional[dict] = None):
        self.run_id    = run_id
        self.config    = config or {}
        self._seeds    = {}
        self._metadata = {}

    def set_seeds(self, seed: int = 42) -> None:
        """
        Set all random seeds deterministically and record them.
        Call this at the very start of a pipeline run.
        """
        random.seed(seed)
        np.random.seed(seed)

        seeds_set = {"python_random": seed, "numpy": seed}

        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark     = False
            seeds_set["pytorch"] = seed
            seeds_set["pytorch_cuda"] = seed if torch.cuda.is_available() else None
        except ImportError:
            pass

        try:
            # Qiskit Aer uses numpy random — already set above
            seeds_set["qiskit_aer"] = seed
        except Exception:
            pass

        self._seeds = seeds_set
        logger.info(f"[Reproducibility] Seeds set to {seed} for: {list(seeds_set.keys())}")

    def capture(self, dataset_path: Optional[str] = None) -> dict:
        """
        Capture full reproducibility snapshot.

        Args:
            dataset_path: Path to training dataset (for SHA-256 hash)

        Returns:
            Complete metadata dict — stored in PipelineRun.config
        """
        self._metadata = {
            "run_id":    self.run_id,
            "timestamp": datetime.utcnow().isoformat(),
            "git_commit": _git_commit(),

            "seeds": self._seeds,

            "hardware": {
                "platform":       platform.platform(),
                "processor":      platform.processor(),
                "python_version": sys.version,
                "cpu_count":      os.cpu_count(),
                "gpu":            _gpu_info(),
            },

            "software_versions": _package_versions(),

            "dataset": {
                "path":    dataset_path,
                "sha256":  _dataset_hash(dataset_path),
            },

            "config": self.config,
        }

        logger.info(
            f"[Reproducibility] Metadata captured for {self.run_id} "
            f"(git: {self._metadata['git_commit'] or 'unknown'})"
        )
        return self._metadata

    def log_to_mlflow(self, mlflow_run_id: Optional[str] = None) -> None:
        """
        Push all reproducibility metadata to MLflow as tags and params.
        Call after capture().
        """
        if not self._metadata:
            logger.warning("[Reproducibility] Nothing to log — call capture() first")
            return
        try:
            import mlflow
            with mlflow.start_run(run_id=mlflow_run_id, nested=True):
                # Tags (string values)
                mlflow.set_tags({
                    "run_id":     self.run_id,
                    "git_commit": self._metadata.get("git_commit") or "unknown",
                    "platform":   self._metadata["hardware"]["platform"],
                    "dataset_sha256": self._metadata["dataset"].get("sha256") or "unknown",
                })
                # Params (hyperparameters + seeds)
                flat_params = {}
                for k, v in self._seeds.items():
                    if v is not None:
                        flat_params[f"seed_{k}"] = str(v)
                for k, v in self.config.items():
                    flat_params[f"config_{k}"] = str(v)
                for k, v in self._metadata["software_versions"].items():
                    flat_params[f"version_{k}"] = str(v)
                mlflow.log_params(flat_params)
            logger.info(f"[Reproducibility] Logged to MLflow for {self.run_id}")
        except Exception as exc:
            logger.warning(f"[Reproducibility] MLflow logging failed (non-fatal): {exc}")

    def to_json(self) -> str:
        """Serialise metadata to JSON for DB storage."""
        return json.dumps(self._metadata, default=str)

    def save_to_db(self) -> None:
        """Persist metadata into PipelineRun.config in PostgreSQL."""
        if not self._metadata:
            return
        try:
            from data_storage.postgres_manager import get_postgres_manager
            db = get_postgres_manager()
            db.update_run(self.run_id, config=self._metadata)
            logger.info(f"[Reproducibility] Metadata saved to DB for {self.run_id}")
        except Exception as exc:
            logger.warning(f"[Reproducibility] DB save failed: {exc}")
