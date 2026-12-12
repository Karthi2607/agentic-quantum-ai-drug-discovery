"""
Active Learning for iterative drug candidate improvement.

Strategy: Uncertainty Sampling + Docking Feedback Loop
  1. Predict ADMET properties with uncertainty for a candidate pool
  2. Identify high-uncertainty molecules (oracle query candidates)
  3. Run docking on those specific molecules (expensive oracle)
  4. Add docking results back to training data
  5. Fine-tune the GNN on the augmented dataset
  6. Repeat until budget exhausted or convergence

This is Bayesian Active Learning (BAL) — maximises information gain
per oracle call (docking is the oracle).

Reference: Reker & Schneider, "Active-learning strategies in computer-aided
drug discovery." Drug Discovery Today, 2015.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger


@dataclass
class ActiveLearningRound:
    """Results of one active learning round."""
    round_number:       int
    n_queried:          int           # molecules sent to oracle (docking)
    n_pool:             int           # remaining unlabelled pool size
    mean_uncertainty:   float         # avg uncertainty before oracle
    docking_scores:     dict[str, float]  # smiles → binding_energy
    model_improvement:  Optional[float]   # delta validation metric vs prev round
    timestamp:          str = field(default_factory=lambda: datetime.utcnow().isoformat())


class ActiveLearner:
    """
    Orchestrates the active learning loop.

    Args:
        uncertainty_estimator: MCDropoutEstimator for query selection
        gnn_model:             GNN model to fine-tune
        docking_pipeline:      Oracle for labelling (expensive)
        query_budget:          Max molecules to dock per round
        n_rounds:              Max active learning rounds
        uncertainty_threshold: Min std to consider a molecule "worth querying"
    """

    def __init__(
        self,
        uncertainty_estimator=None,
        gnn_model=None,
        docking_pipeline=None,
        query_budget:          int   = 10,
        n_rounds:              int   = 5,
        uncertainty_threshold: float = 0.10,
    ):
        self.estimator            = uncertainty_estimator
        self.model                = gnn_model
        self.docking              = docking_pipeline
        self.query_budget         = query_budget
        self.n_rounds             = n_rounds
        self.uncertainty_threshold = uncertainty_threshold
        self.history:             list[ActiveLearningRound] = []
        self._labelled_data:      list[dict] = []

    # ── Query strategies ──────────────────────────────────────────────────────

    def query_uncertainty_sampling(
        self, candidates: list[dict], n_query: int
    ) -> list[dict]:
        """
        Select the most uncertain molecules from the candidate pool.
        These are sent to the oracle (docking) to get ground-truth labels.

        Args:
            candidates: list of dicts with "smiles" + any scores
            n_query:    how many to select

        Returns:
            Top n_query most uncertain candidates
        """
        if self.estimator is None:
            logger.warning("No uncertainty estimator — using random sampling")
            indices = np.random.choice(len(candidates), min(n_query, len(candidates)), replace=False)
            return [candidates[i] for i in indices]

        # Compute uncertainty for each candidate
        uncertainties = []
        for cand in candidates:
            smiles = cand.get("smiles", "")
            result = self.estimator.predict_with_uncertainty(smiles, "drug_likeness")
            uncertainties.append((cand, result.std))

        # Sort by descending uncertainty
        uncertainties.sort(key=lambda x: x[1], reverse=True)
        selected = [c for c, _ in uncertainties[:n_query]]

        logger.info(
            f"[ActiveLearning] Selected {len(selected)} high-uncertainty molecules. "
            f"Max std={uncertainties[0][1]:.3f}, Min std={uncertainties[min(n_query-1, len(uncertainties)-1)][1]:.3f}"
        )
        return selected

    def query_batch_diverse(
        self, candidates: list[dict], n_query: int
    ) -> list[dict]:
        """
        BALD (Batch Active Learning by Disagreement): select uncertain AND diverse molecules.
        Combines uncertainty with Tanimoto diversity to avoid querying near-duplicates.

        Args:
            candidates: candidate pool
            n_query:    how many to select

        Returns:
            Diverse high-uncertainty subset
        """
        # Step 1: get uncertainty scores
        if self.estimator:
            scored = []
            for cand in candidates:
                result = self.estimator.predict_with_uncertainty(cand.get("smiles", ""))
                scored.append((cand, result.std))
            scored.sort(key=lambda x: x[1], reverse=True)
            # Take top 3x budget then apply diversity
            pool = [c for c, _ in scored[: n_query * 3]]
        else:
            pool = candidates

        # Step 2: diversity filter (greedy Tanimoto)
        selected = [pool[0]]
        for cand in pool[1:]:
            if len(selected) >= n_query:
                break
            # Simple string-based diversity fallback
            # TODO: Replace with Tanimoto fingerprint distance
            is_duplicate = any(
                cand.get("smiles") == s.get("smiles") for s in selected
            )
            if not is_duplicate:
                selected.append(cand)

        logger.info(f"[ActiveLearning] BALD selected {len(selected)} diverse molecules")
        return selected

    # ── Oracle (Docking) ──────────────────────────────────────────────────────

    def run_oracle(
        self, candidates: list[dict], target_pdb_id: str
    ) -> dict[str, float]:
        """
        Run docking on selected candidates (oracle call — expensive).

        Args:
            candidates:    molecules to dock
            target_pdb_id: PDB ID of the target protein

        Returns:
            dict: smiles → binding_energy (kcal/mol)
        """
        if self.docking is None:
            # Synthetic oracle for development/testing
            logger.warning("[ActiveLearning] No docking pipeline — using synthetic oracle")
            return {
                cand["smiles"]: round(np.random.uniform(-12.0, -5.0), 2)
                for cand in candidates
                if "smiles" in cand
            }

        scores = {}
        for cand in candidates:
            smiles = cand.get("smiles", "")
            try:
                result = self.docking.dock_molecule(smiles, target_pdb_id)
                scores[smiles] = result.get("binding_energy", 0.0)
                logger.debug(f"[ActiveLearning] Docked {smiles[:20]}: {scores[smiles]:.2f} kcal/mol")
            except Exception as exc:
                logger.warning(f"[ActiveLearning] Docking failed for {smiles[:20]}: {exc}")
                scores[smiles] = 0.0
        return scores

    # ── Model fine-tuning ─────────────────────────────────────────────────────

    def fine_tune(self, new_data: list[dict]) -> Optional[float]:
        """
        Fine-tune the GNN on the newly labelled data.

        Args:
            new_data: list of dicts with smiles + docking_score (new labels)

        Returns:
            Validation improvement delta (or None if model unavailable)

        TODO: Implement full fine-tuning loop:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
            for batch in DataLoader(new_data, batch_size=16):
                loss = compute_loss(self.model(batch), batch.labels)
                loss.backward(); optimizer.step()
        """
        if self.model is None:
            logger.warning("[ActiveLearning] No model to fine-tune")
            return None

        self._labelled_data.extend(new_data)
        logger.info(
            f"[ActiveLearning] Fine-tuning on {len(new_data)} new samples "
            f"(total labelled: {len(self._labelled_data)})"
        )
        # TODO: Implement actual PyTorch fine-tuning here
        return None

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(
        self,
        candidate_pool: list[dict],
        target_pdb_id:  str,
        strategy:       str = "uncertainty",   # "uncertainty" | "bald"
    ) -> list[ActiveLearningRound]:
        """
        Run the full active learning loop.

        Args:
            candidate_pool: All unlabelled candidate molecules
            target_pdb_id:  Oracle target (PDB ID for docking)
            strategy:       Query strategy to use

        Returns:
            List of ActiveLearningRound records (one per round)
        """
        pool = list(candidate_pool)
        logger.info(
            f"[ActiveLearning] Starting {self.n_rounds} rounds, "
            f"budget={self.query_budget}/round, strategy={strategy}, "
            f"pool_size={len(pool)}"
        )

        for round_num in range(1, self.n_rounds + 1):
            if not pool:
                logger.info("[ActiveLearning] Pool exhausted — stopping early")
                break

            # Step 1: Select query batch
            if strategy == "bald":
                queried = self.query_batch_diverse(pool, self.query_budget)
            else:
                queried = self.query_uncertainty_sampling(pool, self.query_budget)

            # Step 2: Compute uncertainty stats before oracle
            if self.estimator:
                stds = [
                    self.estimator.predict_with_uncertainty(c.get("smiles", "")).std
                    for c in queried
                ]
                mean_uncertainty = float(np.mean(stds)) if stds else 0.0
            else:
                mean_uncertainty = 0.0

            # Step 3: Oracle call (docking)
            docking_scores = self.run_oracle(queried, target_pdb_id)

            # Step 4: Remove queried from pool
            queried_smiles = {c.get("smiles") for c in queried}
            pool = [c for c in pool if c.get("smiles") not in queried_smiles]

            # Step 5: Add docking labels and fine-tune
            labelled = [
                {**cand, "docking_score": docking_scores.get(cand.get("smiles"), 0.0)}
                for cand in queried
            ]
            improvement = self.fine_tune(labelled)

            # Record round
            round_record = ActiveLearningRound(
                round_number=round_num,
                n_queried=len(queried),
                n_pool=len(pool),
                mean_uncertainty=round(mean_uncertainty, 4),
                docking_scores=docking_scores,
                model_improvement=improvement,
            )
            self.history.append(round_record)

            logger.info(
                f"[ActiveLearning] Round {round_num}/{self.n_rounds}: "
                f"queried={len(queried)}, pool_remaining={len(pool)}, "
                f"mean_uncertainty={mean_uncertainty:.3f}"
            )

        return self.history

    def summary(self) -> dict:
        """Return a summary of the active learning run."""
        if not self.history:
            return {"status": "no_rounds_run"}
        all_scores = {}
        for r in self.history:
            all_scores.update(r.docking_scores)

        best_smiles = min(all_scores, key=all_scores.get) if all_scores else None
        return {
            "n_rounds":          len(self.history),
            "total_queried":     sum(r.n_queried for r in self.history),
            "total_labelled":    len(self._labelled_data),
            "best_smiles":       best_smiles,
            "best_binding_energy": all_scores.get(best_smiles) if best_smiles else None,
            "uncertainty_trend": [r.mean_uncertainty for r in self.history],
        }
