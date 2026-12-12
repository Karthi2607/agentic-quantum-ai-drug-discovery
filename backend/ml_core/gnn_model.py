"""
Layer 3 – ML Core: Graph Neural Network for molecular property prediction.
Architecture: GCN + attention pooling, predicts toxicity, solubility, bioactivity.
Uses PyTorch Geometric (PyG).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_add_pool
from torch_geometric.data import Data, Batch
from torch_geometric.utils import add_self_loops
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
import numpy as np
from loguru import logger
from typing import Optional
import os
import io
import hashlib
from pathlib import Path
from ml_core.gnn_registry import (REGISTRY, ESOL, MASKED_TOX, TOX21, FAST_GRAPH,
    active_models, registered_path, model_id_for_digest, metadata, ESOL_MEAN, ESOL_STD)


# ── Atom / Bond Feature Encoders ──────────────────────────────────────────────

ATOM_TYPES      = ['C','N','O','S','F','Si','P','Cl','Br','Mg','Na','Ca','Fe','I','B','other']
HYBRIDIZATION   = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                   Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                   Chem.rdchem.HybridizationType.SP3D2]

def one_hot(val, choices):
    return [int(val == c) for c in choices] + [int(val not in choices)]

def atom_features(atom) -> list[float]:
    return (
        one_hot(atom.GetSymbol(), ATOM_TYPES)
        + one_hot(atom.GetHybridization(), HYBRIDIZATION)
        + [atom.GetTotalDegree() / 6.0,
           atom.GetFormalCharge() / 4.0,
           atom.GetTotalNumHs() / 4.0,
           int(atom.GetIsAromatic()),
           int(atom.IsInRing()),
           atom.GetMass() / 200.0]
    )

ATOM_FEATURE_DIM = len(ATOM_TYPES) + 1 + len(HYBRIDIZATION) + 1 + 6  # 30


def smiles_to_pyg(smiles: str, *, legacy_embedding: bool = False) -> Optional[Data]:
    """Convert a SMILES string to a PyG Data object."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    if legacy_embedding:
        AllChem.EmbedMolecule(mol, randomSeed=42)
    mol = Chem.RemoveHs(mol)

    # Node features
    xs = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(xs, dtype=torch.float)

    # Edge indices + features (bidirectional)
    edge_indices, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_type = bond.GetBondTypeAsDouble()
        feat = [bond_type / 3.0, int(bond.GetIsAromatic()), int(bond.IsInRing())]
        edge_indices += [[i, j], [j, i]]
        edge_attrs   += [feat, feat]

    if not edge_indices:
        # single atom — add self-loop
        edge_indices = [[0, 0]]
        edge_attrs   = [[1.0, 0, 0]]

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_attr  = torch.tensor(edge_attrs, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)


# ── GNN Architecture ──────────────────────────────────────────────────────────

class MolecularGNN(nn.Module):
    """
    4-layer Graph Attention Network for molecular property prediction.
    Predicts: [bioactivity, solubility, lipophilicity, toxicity, drug_likeness].
    """
    def __init__(
        self,
        in_channels:  int = ATOM_FEATURE_DIM,
        hidden_dim:   int = 256,
        num_layers:   int = 4,
        num_heads:    int = 4,
        num_outputs:  int = 5,
        dropout:      float = 0.2,
        output_names: list[str] | None = None,
    ):
        super().__init__()
        self.dropout = dropout

        # Input projection
        self.input_proj = nn.Linear(in_channels, hidden_dim)

        # GAT layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            dim_in = hidden_dim if i > 0 else hidden_dim
            self.convs.append(
                GATConv(dim_in, hidden_dim // num_heads, heads=num_heads, dropout=dropout)
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Readout (concat mean + add pooling)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )

        # Output heads for each property
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim // 2, 1) for _ in range(num_outputs)
        ])

        default_names = [
            "bioactivity",
            "solubility",
            "lipophilicity",
            "toxicity",
            "drug_likeness",
        ]

        if output_names is None:
            if num_outputs <= len(default_names):
                self.output_names = default_names[:num_outputs]
            else:
                self.output_names = [
                    *default_names,
                    *[f"task_{i}" for i in range(len(default_names), num_outputs)]
                ]
        else:
            if len(output_names) != num_outputs:
                raise ValueError(
                    f"output_names length ({len(output_names)}) "
                    f"must equal num_outputs ({num_outputs})"
                )
            self.output_names = list(output_names)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.input_proj(x))

        for conv, norm in zip(self.convs, self.norms):
            residual = x
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x + residual)
            x = F.dropout(x, p=self.dropout, training=self.training)

        g_mean = global_mean_pool(x, batch)
        g_add  = global_add_pool(x, batch)
        g      = torch.cat([g_mean, g_add], dim=-1)
        g      = self.readout(g)

        return {name: head(g).squeeze(-1) for name, head in zip(self.output_names, self.heads)}


# ── Property Predictor ────────────────────────────────────────────────────────

class PropertyPredictor:
    """
    High-level interface for GNN-based molecular property prediction.
    Falls back to RDKit descriptors when GNN model is unavailable.
    """
    PROPERTY_NAMES = ["bioactivity", "solubility", "lipophilicity", "toxicity", "drug_likeness"]

    def __init__(self, checkpoint_path: str = None, device: str = "cpu"):
        # Default to the approved research checkpoint; explicit paths remain
        # supported for historical evaluation. No silent legacy substitution.
        self.device = torch.device(device)
        self._task_models = {}
        self._task_provenance = {}
        if checkpoint_path is not None:
            self._init_single(checkpoint_path, device)
            if self.checkpoint_loaded:
                names = set(self.model.output_names)
                metrics = self._saved_metrics
                model_id = model_id_for_digest(self._checkpoint_digest)
                task = None
                if "solubility" in names and "mae_solubility" in metrics:
                    task = "esol"
                elif names == set(TOX21) and all("roc_auc_" + n[:20] in metrics for n in names):
                    task = "tox21"
                elif (model_id == MASKED_TOX and names == set(TOX21)
                      and self._saved_schema == "qdd_tox21_masked_training_v2"
                      and self._saved_output_names == list(TOX21)
                      and isinstance(metrics.get("endpoints"), dict)
                      and set(metrics["endpoints"]) == set(TOX21)):
                    task = "tox21"
                if task is not None:
                    self._task_models[task] = self.model
                    if model_id is not None and REGISTRY[model_id][0] == task:
                        self._task_provenance[task] = metadata(model_id, FAST_GRAPH)
                else:
                    logger.warning("GNN: checkpoint task not recognized; no trained scores used")
        else:
            for model_id in active_models():
                task = REGISTRY[model_id][0]
                path = registered_path(model_id)
                try:
                    loaded = PropertyPredictor(str(path), device)
                    if loaded._task_provenance.get(task) != metadata(model_id, FAST_GRAPH):
                        raise ValueError("Checkpoint task or approved digest mismatch")
                    self._task_models[task] = loaded.model
                    self._task_provenance[task] = loaded._task_provenance[task]
                except Exception as exc:
                    logger.warning(f"GNN: selected {model_id} unavailable: {exc}")
            if self._task_models:
                self.model = next(iter(self._task_models.values()))
                self.checkpoint_loaded = True
            else:
                self._init_single(None, device)
        self.trained_tasks = tuple(self._task_models)
        logger.info(f"GNN: trained inference tasks={self.trained_tasks}, models={self._task_provenance}")

    def _init_single(self, checkpoint_path: str = None, device: str = "cpu"):
        self.device = torch.device(device)

        checkpoint = None
        state = None
        self._checkpoint_digest = None

        if checkpoint_path and os.path.exists(checkpoint_path):
            payload = Path(checkpoint_path).read_bytes()
            self._checkpoint_digest = hashlib.sha256(payload).hexdigest()
            checkpoint = torch.load(io.BytesIO(payload), map_location=self.device, weights_only=True)

            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                state = checkpoint["model_state_dict"]
                logger.info(
                    f"GNN: loading checkpoint from {checkpoint_path} "
                    f"(epoch={checkpoint.get('epoch', 'unknown')}, "
                    f"metrics={checkpoint.get('metrics', {})})"
                )
            else:
                state = checkpoint
                logger.info(f"GNN: loading raw state_dict from {checkpoint_path}")

        # Build the same architecture that produced the checkpoint.
        if state is not None:
            input_dim = state["input_proj.weight"].shape[1]
            hidden_dim = state["input_proj.weight"].shape[0]

            layer_ids = set()
            for key in state:
                if key.startswith("convs.") and key.endswith(".bias"):
                    layer_ids.add(int(key.split(".")[1]))

            num_layers = max(layer_ids) + 1 if layer_ids else 4

            head_ids = set()
            for key in state:
                if key.startswith("heads.") and key.endswith(".weight"):
                    head_ids.add(int(key.split(".")[1]))

            num_outputs = max(head_ids) + 1 if head_ids else 5

            # Infer number of attention heads from GAT parameter shape.
            gat_heads = state["convs.0.att_src"].shape[1]

            self.model = MolecularGNN(
                in_channels=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_heads=gat_heads,
                num_outputs=num_outputs,
                output_names=[
                    "NR-AR",
                    "NR-AR-LBD",
                    "NR-AhR",
                    "NR-Aromatase",
                    "NR-ER",
                    "NR-ER-LBD",
                    "NR-PPAR-gamma",
                    "SR-ARE",
                    "SR-ATAD5",
                    "SR-HSE",
                    "SR-MMP",
                    "SR-p53",
                ] if num_outputs == 12 else None,
            ).to(self.device)

            logger.info(
                f"GNN architecture from checkpoint: "
                f"in={input_dim}, hidden={hidden_dim}, "
                f"layers={num_layers}, heads={gat_heads}, "
                f"outputs={num_outputs}"
            )

            self.model.load_state_dict(state)
        else:
            self.model = MolecularGNN().to(self.device)
            logger.warning(
                "GNN: no checkpoint found — using RDKit fallback only."
            )

        self._saved_metrics = checkpoint.get("metrics", {}) if isinstance(checkpoint, dict) else {}
        self._saved_schema = checkpoint.get("schema") if isinstance(checkpoint, dict) else None
        self._saved_output_names = checkpoint.get("output_names") if isinstance(checkpoint, dict) else None
        self.checkpoint_loaded = state is not None
        self.model.eval()


    @torch.no_grad()
    def predict(self, smiles: str) -> dict:
        """Task-specific trained inference plus explicitly identified heuristics."""
        import math
        result = self._rdkit_fallback(smiles)
        if "error" in result:
            return result
        sources = {name: "rdkit_descriptor" for name in
                   ("mw", "logp", "hbd", "hba", "tpsa", "rot_bonds")}
        sources.update({name: "rdkit_heuristic" for name in self.PROPERTY_NAMES})
        result.update(property_sources=sources, trained_tasks=[], esol_raw=None,
                      tox21_endpoints={}, gnn_available=False, esol_logS=None,
                      gnn_model_provenance={})
        if not self._task_models:
            return result
        try:
            data = smiles_to_pyg(smiles)
            if data is None:
                return result
            data = data.to(self.device)
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=self.device)
        except Exception as exc:
            logger.warning(f"GNN graph conversion failed: {exc}")
            return result
        for task, model in self._task_models.items():
            try:
                outputs = model(data.x, data.edge_index, batch)
                if task == "esol":
                    raw = float(outputs["solubility"].item())
                    if not math.isfinite(raw):
                        raise ValueError("Nonfinite ESOL prediction")
                    # Monotonic bounded ranking transform, NOT logS or probability.
                    result["esol_raw"] = raw
                    result["solubility"] = float(torch.sigmoid(torch.tensor(raw)).item())
                    sources["esol_raw"] = "gnn_esol_training_target_scale_unverified"
                    if self._task_provenance.get(task, {}).get("model_id") == ESOL:
                        result["esol_logS"] = raw * ESOL_STD + ESOL_MEAN
                        sources["esol_raw"] = "gnn_esol_normalized_reconstructed"
                        sources["esol_logS"] = "gnn_esol_inverse_transform_reconstructed"
                    sources["solubility"] = "gnn_esol_raw_sigmoid_ranking_only"
                elif task == "tox21":
                    if len(outputs) != 12 or not all(torch.isfinite(v).all().item() for v in outputs.values()):
                        raise ValueError("Invalid Tox21 output")
                    endpoint_scores = {k: float(torch.sigmoid(v).item()) for k, v in outputs.items()}
                    result["tox21_endpoints"] = endpoint_scores
                    result["toxicity"] = sum(endpoint_scores.values()) / len(endpoint_scores)
                    sources["tox21_endpoints"] = "gnn_tox21_sigmoid_assay_scores_uncalibrated"
                    sources["toxicity"] = "gnn_tox21_mean_assay_score_ranking_only"
                result["trained_tasks"].append(task)
                if task in self._task_provenance:
                    result["gnn_model_provenance"][task] = dict(self._task_provenance[task])
            except Exception as exc:
                logger.warning(f"GNN {task} inference failed; using identified heuristic: {exc}")
        if result["trained_tasks"]:
            result["gnn_available"] = True
            result["method"] = "gnn_" + "_".join(result["trained_tasks"]) + "+rdkit"
        return result

    def predict_batch(self, smiles_list: list[str]) -> list[dict]:
        """Batch prediction for a list of SMILES."""
        return [self.predict(s) for s in smiles_list]

    def _rdkit_fallback(self, smiles: str) -> dict:
        """Estimate properties from RDKit 2D descriptors when GNN is unavailable."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {"error": "invalid SMILES", "smiles": smiles, "method": "none"}

        mw    = Descriptors.MolWt(mol)
        logp  = Descriptors.MolLogP(mol)
        hbd   = Descriptors.NumHDonors(mol)
        hba   = Descriptors.NumHAcceptors(mol)
        tpsa  = Descriptors.TPSA(mol)
        rot   = Descriptors.NumRotatableBonds(mol)
        rings = Descriptors.RingCount(mol)

        # Lipinski Ro5 score (0–4; 4 = fully drug-like)
        ro5  = sum([mw <= 500, logp <= 5, hbd <= 5, hba <= 10])
        dl   = ro5 / 4.0

        # Rough solubility estimate (Delaney ESOL-like)
        sol = max(0.0, min(1.0, 1.0 - (logp + 1.5) / 6.0))

        # Simple toxicity flag (high MW + multiple rings = higher risk)
        tox = min(1.0, (rings * 0.1 + max(0, mw - 400) / 1000))

        return {
            "bioactivity":   round(min(1.0, tpsa / 200.0), 3),
            "solubility":    round(sol, 3),
            "lipophilicity": round(min(1.0, (logp + 2) / 7.0), 3),
            "toxicity":      round(tox, 3),
            "drug_likeness": round(dl, 3),
            "mw":            round(mw, 2),
            "logp":          round(logp, 2),
            "hbd":           hbd,
            "hba":           hba,
            "tpsa":          round(tpsa, 2),
            "rot_bonds":     rot,
            "method":        "rdkit_fallback",
            "smiles":        smiles,
        }

    def passes_lipinski(self, smiles: str) -> bool:
        props = self._rdkit_fallback(smiles)
        return (
            props.get("mw", 9999) <= 500
            and props.get("logp", 99) <= 5
            and props.get("hbd", 99) <= 5
            and props.get("hba", 99) <= 10
        )
