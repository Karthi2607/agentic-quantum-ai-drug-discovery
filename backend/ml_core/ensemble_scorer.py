"""
Layer 3 – ML Core: Ensemble Scorer.
Combines GNN predictions + RDKit descriptors + ADMET rules
with configurable heuristic weights to produce a ranking score.

Heuristic ranking weights; comparative performance requires benchmarking.

Usage:
    scorer = EnsembleScorer()
    result = scorer.score("CC(=O)Oc1ccccc1C(=O)O")
    print(result["ensemble_score"])   # 0.79
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from ml_core.gnn_model      import PropertyPredictor
from ml_core.admet_predictor import ADMETPredictor


@dataclass
class EnsembleScore:
    smiles:         str
    # Individual model scores (0–1, higher = better)
    gnn_score:      float = 0.0
    rdkit_score:    float = 0.0
    admet_score:    float = 0.0
    # Final weighted combination
    ensemble_score: float = 0.0
    confidence:     float = 0.0   # agreement between models
    # Component breakdown
    drug_likeness:  float = 0.0
    bioactivity:    float = 0.0
    solubility:     float = 0.0
    toxicity:       float = 0.0   # lower is better; inverted for scoring
    admet_risk:     str   = "low"
    # Flags
    alerts:         list  = field(default_factory=list)
    method:         str   = "ensemble"
    # QDD_DUAL_GNN_V1
    gnn_available:  bool  = False
    trained_tasks:  list  = field(default_factory=list)
    property_sources: dict = field(default_factory=dict)
    esol_raw: Optional[float] = None
    esol_logS: Optional[float] = None
    gnn_model_provenance: dict = field(default_factory=dict)
    tox21_endpoints: dict = field(default_factory=dict)


# ── Ensemble weights (heuristic defaults; not independently validated) ──────────────────
# These can be replaced with learned weights from a meta-learner
DEFAULT_WEIGHTS = {
    "gnn":   0.50,   # trained GNN has highest weight
    "rdkit": 0.30,   # RDKit is fast and reliable
    "admet": 0.20,   # ADMET penalises safety concerns
}

# Property weights within each model's prediction
PROPERTY_WEIGHTS = {
    "drug_likeness": 0.35,
    "bioactivity":   0.25,
    "solubility":    0.20,
    "low_toxicity":  0.20,
}


class EnsembleScorer:
    """
    Ensemble of GNN + RDKit + ADMET for robust molecular scoring.
    Gracefully falls back to available components when models aren't trained.
    """

    def __init__(
        self,
        gnn_checkpoint:  Optional[str] = None,
        weights:         dict = None,
        device:          str  = "cpu",
    ):
        self.gnn   = PropertyPredictor(checkpoint_path=gnn_checkpoint, device=device)
        self.admet = ADMETPredictor()
        self.W     = weights or DEFAULT_WEIGHTS
        logger.info(
            f"EnsembleScorer: weights GNN={self.W['gnn']} "
            f"RDKit={self.W['rdkit']} ADMET={self.W['admet']}"
        )

    def score(self, smiles: str) -> EnsembleScore:
        """Score a single molecule using all three components."""
        result = EnsembleScore(smiles=smiles)

        # Trained scores only; RDKit heuristics do not count as a GNN vote.
        gnn_props = self.gnn.predict(smiles)
        if "error" in gnn_props:
            result.method = "invalid_smiles"
            result.admet_risk = "unknown"
            result.alerts = ["Invalid SMILES"]
            return result
        result.property_sources = gnn_props.get("property_sources", {})
        result.trained_tasks = gnn_props.get("trained_tasks", [])
        result.esol_raw = gnn_props.get("esol_raw")
        result.esol_logS = gnn_props.get("esol_logS")
        result.gnn_model_provenance = gnn_props.get("gnn_model_provenance", {})
        result.tox21_endpoints = gnn_props.get("tox21_endpoints", {})
        result.drug_likeness = round(float(gnn_props.get("drug_likeness", 0.5)), 4)
        result.bioactivity = round(float(gnn_props.get("bioactivity", 0.5)), 4)
        result.solubility = round(float(gnn_props.get("solubility", 0.5)), 4)
        result.toxicity = round(float(gnn_props.get("toxicity", 0.5)), 4)
        learned = []
        if "esol" in result.trained_tasks:
            learned.append(float(gnn_props["solubility"]))
        if "tox21" in result.trained_tasks:
            learned.append(1.0 - float(gnn_props["toxicity"]))
        result.gnn_available = bool(learned)
        result.gnn_score = round(float(np.mean(learned)), 4) if learned else 0.0
        result.method = "ensemble_trained_gnn" if learned else "ensemble_rdkit_admet"

        # ── RDKit baseline ────────────────────────────────────────────────────
        rdkit_props = self.gnn._rdkit_fallback(smiles)
        if "error" not in rdkit_props:
            r_dl  = rdkit_props.get("drug_likeness", 0.5)
            r_sol = rdkit_props.get("solubility",    0.5)
            r_bio = rdkit_props.get("bioactivity",   0.5)
            r_tox = rdkit_props.get("toxicity",      0.5)
            rdkit_raw = (
                r_dl  * PROPERTY_WEIGHTS["drug_likeness"]
                + r_bio * PROPERTY_WEIGHTS["bioactivity"]
                + r_sol * PROPERTY_WEIGHTS["solubility"]
                + (1 - r_tox) * PROPERTY_WEIGHTS["low_toxicity"]
            )
            result.rdkit_score = round(float(np.clip(rdkit_raw, 0, 1)), 4)

        # ── ADMET safety scoring ──────────────────────────────────────────────
        admet_profile = self.admet.predict(smiles)
        result.admet_risk = admet_profile.overall_risk
        result.alerts    = admet_profile.alerts

        # Penalty multiplier: high risk = 0.5×, medium = 0.8×, low = 1.0×
        risk_multiplier = {"low": 1.0, "medium": 0.80, "high": 0.50, "unknown": 0.85}
        risk_mult = risk_multiplier.get(admet_profile.overall_risk, 0.85)

        # QED score (0–1) as ADMET base
        qed = admet_profile.qed_score or 0.5
        # Additional ADMET factors: bioavailability, no hERG, not mutagenic
        admet_bonus = (
            (admet_profile.bioavailability or 0.5) * 0.4
            + (0 if admet_profile.herg_blocker else 0.3)
            + (0 if admet_profile.ames_mutagenic else 0.3)
        )
        admet_raw = qed * 0.5 + admet_bonus * 0.5
        result.admet_score = round(float(np.clip(admet_raw * risk_mult, 0, 1)), 4)

        # Renormalize remaining weights if trained inference was unavailable.
        active = {"rdkit": result.rdkit_score, "admet": result.admet_score}
        if result.gnn_available:
            active["gnn"] = result.gnn_score
        total_weight = sum(self.W[name] for name in active)
        if total_weight <= 0:
            raise ValueError("No positive weight for available scoring components")
        ensemble_raw = sum(active[name] * self.W[name] for name in active) / total_weight
        ensemble_raw *= risk_multiplier.get(admet_profile.overall_risk, 0.85)
        result.ensemble_score = round(float(np.clip(ensemble_raw, 0, 1)), 4)
        # Agreement heuristic, not a statistical confidence probability.
        result.confidence = round(float(1 - np.std(list(active.values()))), 4)

        return result

    def score_batch(self, smiles_list: list[str]) -> list[EnsembleScore]:
        """Score multiple molecules and return sorted by ensemble_score desc."""
        results = [self.score(s) for s in smiles_list]
        results.sort(key=lambda r: r.ensemble_score, reverse=True)
        for i, r in enumerate(results):
            r.__dict__["rank"] = i + 1
        return results

    def to_dict(self, score: EnsembleScore) -> dict:
        return {
            "smiles":         score.smiles,
            "ensemble_score": score.ensemble_score,
            "confidence":     score.confidence,
            "components": {
                "gnn":   score.gnn_score,
                "rdkit": score.rdkit_score,
                "admet": score.admet_score,
            },
            "properties": {
                "drug_likeness": score.drug_likeness,
                "bioactivity":   score.bioactivity,
                "solubility":    score.solubility,
                "toxicity":      score.toxicity,
            },
            "admet_risk": score.admet_risk,
            "alerts":     score.alerts,
            "method":     score.method,
            "gnn_available": score.gnn_available,
            "trained_tasks": score.trained_tasks,
            "property_sources": score.property_sources,
            "esol_raw": score.esol_raw,
            "esol_logS": score.esol_logS,
            "gnn_model_provenance": score.gnn_model_provenance,
            "tox21_endpoints": score.tox21_endpoints,
            "confidence_kind": "component_agreement_heuristic",
        }

    def update_weights(self, new_weights: dict):
        """
        Update ensemble weights — e.g. after meta-learning from experimental data.
        new_weights: {"gnn": 0.6, "rdkit": 0.25, "admet": 0.15}
        """
        total = sum(new_weights.values())
        self.W = {k: v / total for k, v in new_weights.items()}
        logger.info(f"EnsembleScorer: weights updated to {self.W}")
