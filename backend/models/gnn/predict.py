"""
GNN Inference — load a trained checkpoint and predict ADMET properties.

Used by:
  - api/main.py          → /api/molecule/properties endpoint
  - agents/screener      → batch scoring of generated candidates
  - ml_core/scoring_function.py → composite scorer

Usage:
    # Single molecule
    predictor = GNNPredictor()
    result = predictor.predict("CCO")
    print(result)   # {"toxicity": 0.12, "solubility": -2.4, ...}

    # Batch
    results = predictor.predict_batch(["CCO", "c1ccccc1", "CC(=O)O"])
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from loguru import logger

from config import settings


# ── Singleton model cache ──────────────────────────────────────────────────────
_predictor: Optional["GNNPredictor"] = None


def get_predictor() -> "GNNPredictor":
    """Return the shared GNNPredictor singleton (lazy-loaded)."""
    global _predictor
    if _predictor is None:
        _predictor = GNNPredictor()
    return _predictor


# ── Predictor class ────────────────────────────────────────────────────────────

class GNNPredictor:
    """
    Loads a trained GNN checkpoint and runs ADMET inference.

    Falls back to RDKit rule-based predictions if:
      - No checkpoint file found
      - PyTorch / torch_geometric not installed
      - SMILES is too large for the model

    Args:
        checkpoint_path: Path to .pt checkpoint file.
                         Defaults to settings.MODEL_CHECKPOINT_DIR/gnn_tox21_best.pt
        device:          "cpu" or "cuda" (auto-detected if None)
    """

    # Output property names — order must match model output
    PROPERTY_NAMES = [
        "toxicity",
        "solubility",
        "permeability",
        "bioavailability",
        "half_life",
    ]

    # Properties that are classification (sigmoid applied)
    CLASSIFICATION_PROPS = {"toxicity", "bioavailability"}

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device:          Optional[str] = None,
    ):
        self._model      = None
        self._device     = device
        self._loaded     = False
        self._method     = "rdkit_fallback"
        self._ckpt_path  = checkpoint_path

        self._try_load_model()

    def _find_checkpoint(self) -> Optional[str]:
        """Search for the best available checkpoint file."""
        ckpt_dir = Path(settings.MODEL_CHECKPOINT_DIR)
        candidates = [
            self._ckpt_path,
            str(ckpt_dir / "gnn_tox21_best.pt"),
            str(ckpt_dir / "gnn_esol_best.pt"),
            str(ckpt_dir / "gnn_bbbp_best.pt"),
            str(ckpt_dir / "best_model.pt"),
        ]
        for path in candidates:
            if path and Path(path).exists():
                return path
        return None

    def _try_load_model(self) -> None:
        """Attempt to load the GNN model. Silently falls back if unavailable."""
        try:
            import torch
            from ml_core.gnn_model import MolecularGNN

            ckpt_path = self._find_checkpoint()
            if ckpt_path is None:
                logger.warning(
                    "No GNN checkpoint found — using RDKit fallback. "
                    "Train the model first: make train-gnn"
                )
                return

            ckpt = torch.load(ckpt_path, map_location="cpu")
            n_tasks = ckpt.get("n_tasks", len(self.PROPERTY_NAMES))

            self._model = MolecularGNN(
                node_features = ckpt.get("atom_feature_dim", 78),
                edge_features = ckpt.get("bond_feature_dim", 12),
                hidden_dim    = ckpt.get("hidden_dim", settings.GNN_HIDDEN_DIM),
                num_layers    = ckpt.get("n_layers",   settings.GNN_NUM_LAYERS),
                dropout       = ckpt.get("dropout",    settings.GNN_DROPOUT),
                num_tasks     = n_tasks,
            )
            self._model.load_state_dict(ckpt["model_state_dict"])
            self._model.eval()

            if self._device is None:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"

            device = torch.device(self._device)
            self._model = self._model.to(device)
            self._loaded  = True
            self._method  = "gnn_trained"

            logger.info(
                f"GNN loaded from {ckpt_path} "
                f"(epoch={ckpt.get('epoch','?')}, device={self._device})"
            )

        except ImportError as exc:
            logger.warning(f"PyTorch/torch_geometric not available: {exc} — using RDKit fallback")
        except Exception as exc:
            logger.warning(f"GNN load failed: {exc} — using RDKit fallback")

    # ── Core inference ────────────────────────────────────────────────────────

    def _predict_with_model(self, smiles: str) -> Optional[Dict[str, float]]:
        """Run trained GNN inference for one molecule."""
        try:
            import torch
            from data.preprocessing import smiles_to_graph
            from scipy.special import expit   # sigmoid

            graph = smiles_to_graph(smiles)
            if graph is None:
                return None

            device = torch.device(self._device or "cpu")
            graph  = graph.to(device)

            # Add batch dimension
            graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=device)

            with torch.no_grad():
                output = self._model(graph)   # (1, n_tasks)
                raw    = output[0].cpu().numpy()

            result = {}
            for i, name in enumerate(self.PROPERTY_NAMES[:len(raw)]):
                val = float(raw[i])
                if name in self.CLASSIFICATION_PROPS:
                    val = float(expit(val))     # sigmoid → probability
                result[name] = round(val, 4)

            result["method"] = "gnn_trained"
            return result

        except Exception as exc:
            logger.debug(f"GNN inference failed for {smiles[:20]}: {exc}")
            return None

    def _predict_rdkit_fallback(self, smiles: str) -> Dict[str, float]:
        """
        Rule-based ADMET prediction using RDKit descriptors.
        Used when no trained model is available.

        Properties are estimated from Lipinski/Veber rules and
        empirical correlations — not as accurate as the trained GNN
        but always available and interpretable.
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, QED, Crippen, rdMolDescriptors

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return self._null_prediction()

            mw   = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd  = Descriptors.NumHDonors(mol)
            hba  = Descriptors.NumHAcceptors(mol)
            tpsa = Descriptors.TPSA(mol)
            rot  = Descriptors.NumRotatableBonds(mol)
            rings= Descriptors.RingCount(mol)
            qed  = QED.qed(mol)

            # Toxicity: penalise high MW, high LogP, PAINS-like features
            tox_score = min(1.0, max(0.0,
                0.2 * (mw > 500)
                + 0.2 * (logp > 5)
                + 0.15 * (hbd > 5)
                + 0.15 * (hba > 10)
                + 0.1  * (tpsa > 140)
                + 0.1  * (rings > 5)
                + 0.1  * (rot > 10)
            ))

            # Aqueous solubility: ESOL approximation (Delaney 2004)
            solubility = (
                0.16 - 0.63 * logp - 0.0062 * mw
                + 0.066 * rings - 0.74
            )

            # Caco-2 permeability: TPSA + LogP correlation
            permeability = -4.0 - 0.015 * tpsa + 0.3 * logp

            # Oral bioavailability: Lipinski pass → ~70% BA
            lipinski_pass = mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10
            veber_pass    = tpsa <= 140 and rot <= 10
            bioavail      = 0.72 if (lipinski_pass and veber_pass) else 0.35

            # Half-life: rough estimate from logP (lipophilic = longer t½)
            half_life = max(0.5, 2.0 + logp * 1.5)

            return {
                "toxicity":       round(tox_score,      4),
                "solubility":     round(solubility,      4),
                "permeability":   round(permeability,    4),
                "bioavailability":round(bioavail,        4),
                "half_life":      round(half_life,       4),
                "drug_likeness":  round(float(qed),      4),
                "mw":             round(mw,              2),
                "logp":           round(logp,            3),
                "hbd":            hbd,
                "hba":            hba,
                "tpsa":           round(tpsa,            2),
                "method":         "rdkit_fallback",
            }

        except ImportError:
            return self._null_prediction()
        except Exception as exc:
            logger.debug(f"RDKit fallback failed for {smiles[:20]}: {exc}")
            return self._null_prediction()

    @staticmethod
    def _null_prediction() -> Dict[str, float]:
        """Return neutral predictions when molecule is invalid."""
        return {
            "toxicity":       0.5,
            "solubility":     -3.0,
            "permeability":   -5.0,
            "bioavailability":0.5,
            "half_life":      4.0,
            "drug_likeness":  0.5,
            "method":         "null_fallback",
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, smiles: str) -> Dict[str, float]:
        """
        Predict ADMET properties for a single molecule.

        Tries trained GNN first, falls back to RDKit if unavailable.

        Args:
            smiles: SMILES string (any valid format)

        Returns:
            Dict with keys: toxicity, solubility, permeability,
                            bioavailability, half_life, drug_likeness,
                            method (which predictor was used)
        """
        from data.preprocessing import canonicalize_smiles

        canonical = canonicalize_smiles(smiles)
        if not canonical:
            logger.warning(f"Invalid SMILES: {smiles[:30]}")
            return {**self._null_prediction(), "valid": False}

        # Try trained GNN first
        if self._loaded and self._model is not None:
            result = self._predict_with_model(canonical)
            if result is not None:
                result["valid"]         = True
                result["smiles"]        = canonical
                result["drug_likeness"] = result.get("drug_likeness",
                    self._rdkit_drug_likeness(canonical))
                return result

        # RDKit fallback
        result          = self._predict_rdkit_fallback(canonical)
        result["valid"] = True
        result["smiles"]= canonical
        return result

    def predict_batch(
        self,
        smiles_list: List[str],
        batch_size:  int = 64,
    ) -> List[Dict[str, float]]:
        """
        Predict ADMET for a list of molecules.
        Uses batched inference when the trained GNN is available.

        Args:
            smiles_list: List of SMILES strings
            batch_size:  Batch size for GNN inference

        Returns:
            List of prediction dicts, one per input SMILES
        """
        if self._loaded and self._model is not None:
            return self._batch_gnn_inference(smiles_list, batch_size)

        # Serial RDKit fallback
        results = []
        for smi in smiles_list:
            results.append(self.predict(smi))
        logger.info(
            f"Batch prediction (rdkit_fallback): {len(results)} molecules"
        )
        return results

    def _batch_gnn_inference(
        self, smiles_list: List[str], batch_size: int
    ) -> List[Dict[str, float]]:
        """Batched GNN inference using PyTorch Geometric DataLoader."""
        try:
            import torch
            from torch_geometric.loader import DataLoader
            from data.preprocessing import smiles_to_graph, canonicalize_smiles
            from scipy.special import expit

            device = torch.device(self._device or "cpu")

            # Build graphs
            graphs      = []
            valid_idx   = []
            results_map = {}

            for i, smi in enumerate(smiles_list):
                canonical = canonicalize_smiles(smi)
                if not canonical:
                    results_map[i] = {**self._null_prediction(), "valid": False}
                    continue
                g = smiles_to_graph(canonical)
                if g is None:
                    results_map[i] = {**self._null_prediction(), "valid": False}
                    continue
                graphs.append(g)
                valid_idx.append(i)

            if not graphs:
                return [results_map.get(i, self._null_prediction())
                        for i in range(len(smiles_list))]

            # Batch inference
            loader    = DataLoader(graphs, batch_size=batch_size, shuffle=False)
            all_preds = []

            self._model.eval()
            with torch.no_grad():
                for batch in loader:
                    batch  = batch.to(device)
                    output = self._model(batch)
                    all_preds.append(output.cpu().numpy())

            raw_preds = np.concatenate(all_preds, axis=0)

            # Decode predictions
            for graph_idx, mol_idx in enumerate(valid_idx):
                raw  = raw_preds[graph_idx]
                pred = {}
                for j, name in enumerate(self.PROPERTY_NAMES[:len(raw)]):
                    val = float(raw[j])
                    if name in self.CLASSIFICATION_PROPS:
                        val = float(expit(val))
                    pred[name] = round(val, 4)
                pred["valid"]         = True
                pred["method"]        = "gnn_trained"
                pred["smiles"]        = getattr(graphs[graph_idx], "smiles", "")
                pred["drug_likeness"] = pred.get("drug_likeness",
                    self._rdkit_drug_likeness(pred.get("smiles", "")))
                results_map[mol_idx]  = pred

            logger.info(
                f"Batch GNN inference: {len(graphs)}/{len(smiles_list)} valid, "
                f"device={device}"
            )
            return [results_map.get(i, self._null_prediction())
                    for i in range(len(smiles_list))]

        except Exception as exc:
            logger.warning(f"Batch GNN inference failed: {exc} — falling back to serial")
            return [self.predict(s) for s in smiles_list]

    @staticmethod
    def _rdkit_drug_likeness(smiles: str) -> float:
        """Compute QED drug-likeness score using RDKit."""
        try:
            from rdkit import Chem
            from rdkit.Chem import QED
            mol = Chem.MolFromSmiles(smiles)
            return round(float(QED.qed(mol)), 4) if mol else 0.5
        except Exception:
            return 0.5

    # ── Convenience ───────────────────────────────────────────────────────────

    def is_trained(self) -> bool:
        """Return True if a trained checkpoint is loaded."""
        return self._loaded

    def model_info(self) -> dict:
        """Return metadata about the loaded model."""
        return {
            "method":       self._method,
            "trained":      self._loaded,
            "checkpoint":   self._ckpt_path,
            "device":       self._device,
            "n_properties": len(self.PROPERTY_NAMES),
            "properties":   self.PROPERTY_NAMES,
        }
