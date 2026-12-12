"""
Ablation Study Runner — systematically disables pipeline components
to measure each component's contribution to final candidate quality.

Studies:
  A. Full pipeline (baseline)
  B. Without RAG (literature retrieval disabled)
  C. Without Knowledge Graph
  D. Without Quantum optimisation (classical fallback only)
  E. Without RAG + KG (generation only)
  F. GNN only (no quantum, no RAG, no KG)

Each condition runs the pipeline and records:
  - Top-10 candidate binding energies
  - ADMET pass rate
  - Drug-likeness distribution
  - Runtime per stage
  - Number of valid candidates generated

For IEEE submission: report mean ± std across N=5 random seeds.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np
from loguru import logger


class AblationCondition(str, Enum):
    FULL             = "full"               # A: all components enabled
    NO_RAG           = "no_rag"             # B: RAG disabled
    NO_KG            = "no_kg"              # C: Knowledge Graph disabled
    NO_QUANTUM       = "no_quantum"         # D: Quantum → classical fallback
    NO_OPTIMIZATION  = "no_optimization"    # E: Molecular optimization disabled
    NO_RAG_KG        = "no_rag_kg"          # F: RAG + KG both disabled
    GNN_ONLY         = "gnn_only"           # G: GNN screening only
    NO_UNCERTAINTY   = "no_uncertainty"     # H: Deterministic predictions


CONDITION_DESCRIPTIONS = {
    AblationCondition.FULL:            "Full pipeline (all components enabled)",
    AblationCondition.NO_RAG:          "Without RAG (no PubMed literature retrieval)",
    AblationCondition.NO_KG:           "Without Knowledge Graph (no Neo4j context)",
    AblationCondition.NO_QUANTUM:      "Without Quantum optimisation (classical fallback)",
    AblationCondition.NO_OPTIMIZATION: "Without molecular structure optimization",
    AblationCondition.NO_RAG_KG:       "Without RAG and Knowledge Graph",
    AblationCondition.GNN_ONLY:        "GNN screening only (no RAG/KG/Optimization/Quantum)",
    AblationCondition.NO_UNCERTAINTY:  "Without uncertainty estimation",
}


@dataclass
class AblationResult:
    """Results for one (condition, seed) pair."""
    condition:         AblationCondition
    seed:              int
    run_id:            str
    drug_name:         str
    target_protein:    str

    # Candidate quality metrics
    top10_binding_energies: list[float] = field(default_factory=list)
    mean_binding_energy:    Optional[float] = None
    best_binding_energy:    Optional[float] = None
    admet_pass_rate:        Optional[float] = None    # fraction passing Ro5 + Veber
    n_valid_candidates:     int = 0
    n_drug_like:            int = 0
    mean_drug_likeness:     Optional[float] = None

    # Runtime
    total_runtime_seconds:  Optional[float] = None
    stage_runtimes:         dict = field(default_factory=dict)

    # Metadata
    timestamp:    str = field(default_factory=lambda: datetime.utcnow().isoformat())
    error:        Optional[str] = None
    success:      bool = True


@dataclass
class AblationStudyReport:
    """Aggregated report across all conditions and seeds."""
    drug_name:      str
    target_protein: str
    n_seeds:        int
    conditions:     list[AblationCondition]
    results:        list[AblationResult]

    def summary_table(self) -> list[dict]:
        """
        Generate a summary table: one row per condition.
        Columns: condition, mean_binding ± std, admet_pass_rate ± std, runtime ± std
        """
        rows = []
        for cond in self.conditions:
            cond_results = [r for r in self.results if r.condition == cond and r.success]
            if not cond_results:
                continue

            binding = [r.mean_binding_energy for r in cond_results if r.mean_binding_energy]
            admet   = [r.admet_pass_rate      for r in cond_results if r.admet_pass_rate]
            runtime = [r.total_runtime_seconds for r in cond_results if r.total_runtime_seconds]
            n_valid = [r.n_valid_candidates    for r in cond_results]

            rows.append({
                "condition":                cond.value,
                "description":              CONDITION_DESCRIPTIONS[cond],
                "n_runs":                   len(cond_results),
                "mean_binding_energy_mean": round(float(np.mean(binding)), 3)  if binding else None,
                "mean_binding_energy_std":  round(float(np.std(binding)), 3)   if binding else None,
                "admet_pass_rate_mean":     round(float(np.mean(admet)), 3)    if admet   else None,
                "admet_pass_rate_std":      round(float(np.std(admet)), 3)     if admet   else None,
                "runtime_mean_sec":         round(float(np.mean(runtime)), 1)  if runtime else None,
                "runtime_std_sec":          round(float(np.std(runtime)), 1)   if runtime else None,
                "mean_n_valid_candidates":  round(float(np.mean(n_valid)), 1)  if n_valid else None,
            })
        return rows

    def component_contributions(self) -> dict:
        """
        Compute contribution of each component by comparing FULL vs ablated.
        Contribution = improvement in mean binding energy vs ablated condition.
        """
        full_results = [r for r in self.results if r.condition == AblationCondition.FULL and r.success]
        if not full_results:
            return {}

        full_binding = np.mean([r.mean_binding_energy for r in full_results if r.mean_binding_energy])
        contributions = {}

        component_map = {
            "RAG":     AblationCondition.NO_RAG,
            "KG":      AblationCondition.NO_KG,
            "Quantum": AblationCondition.NO_QUANTUM,
        }
        for component, condition in component_map.items():
            ablated = [r for r in self.results if r.condition == condition and r.success]
            if ablated:
                ablated_binding = np.mean(
                    [r.mean_binding_energy for r in ablated if r.mean_binding_energy]
                )
                delta = float(full_binding - ablated_binding)
                contributions[component] = {
                    "delta_binding_energy": round(delta, 3),
                    "full_mean":    round(float(full_binding), 3),
                    "ablated_mean": round(float(ablated_binding), 3),
                    "interpretation": (
                        f"{component} improves binding energy by {abs(delta):.2f} kcal/mol"
                        if delta < 0 else
                        f"Removing {component} improves binding by {delta:.2f} kcal/mol (unexpected)"
                    ),
                }
        return contributions

    def to_dict(self) -> dict:
        return {
            "drug_name":            self.drug_name,
            "target_protein":       self.target_protein,
            "n_seeds":              self.n_seeds,
            "conditions":           [c.value for c in self.conditions],
            "summary_table":        self.summary_table(),
            "component_contributions": self.component_contributions(),
            "n_total_runs":         len(self.results),
            "n_successful":         sum(1 for r in self.results if r.success),
        }


class AblationStudyRunner:
    """
    Orchestrates ablation study runs across conditions and seeds.

    Usage:
        runner = AblationStudyRunner()
        report = await runner.run(
            drug_name="Erlotinib",
            target_protein="EGFR",
            conditions=[AblationCondition.FULL, AblationCondition.NO_QUANTUM],
            seeds=[42, 123, 456],
        )
        print(json.dumps(report.to_dict(), indent=2))
    """

    def __init__(self):
        self._results: list[AblationResult] = []

    async def run_single(
        self,
        condition:      AblationCondition,
        seed:           int,
        drug_name:      str,
        target_protein: str,
        disease:        str = "NSCLC",
    ) -> AblationResult:
        """
        Run one pipeline with the specified ablation condition and seed.
        Patches the orchestrator settings to disable specified components.
        """
        import uuid
        from reproducibility.tracker import ExperimentTracker

        run_id = str(uuid.uuid4())
        tracker = ExperimentTracker(run_id=run_id, config={"ablation_condition": condition.value})
        tracker.set_seeds(seed)

        logger.info(
            f"[Ablation] Condition={condition.value}, seed={seed}, "
            f"drug={drug_name}, target={target_protein}"
        )

        result = AblationResult(
            condition=condition, seed=seed, run_id=run_id,
            drug_name=drug_name, target_protein=target_protein,
        )

        start_time = time.perf_counter()
        try:
            from agents.orchestrator import run_pipeline
            # Apply ablation patches
            pipeline_kwargs = self._build_pipeline_kwargs(condition, drug_name, target_protein, disease, run_id)
            final_state = await run_pipeline(**pipeline_kwargs)

            result.total_runtime_seconds = round(time.perf_counter() - start_time, 2)

            # Extract metrics from final state
            candidates = final_state.get("final_candidates", [])
            result.n_valid_candidates = len(candidates)
            binding_energies = [
                c.get("binding_energy", 0) for c in candidates
                if c.get("binding_energy") is not None
            ]
            drug_like_scores = [
                c.get("drug_likeness", 0) for c in candidates
                if c.get("drug_likeness") is not None
            ]

            result.top10_binding_energies = sorted(binding_energies)[:10]
            result.mean_binding_energy    = float(np.mean(binding_energies)) if binding_energies else None
            result.best_binding_energy    = min(binding_energies) if binding_energies else None
            result.mean_drug_likeness     = float(np.mean(drug_like_scores)) if drug_like_scores else None
            result.admet_pass_rate        = sum(
                1 for c in candidates if c.get("admet_pass", False)
            ) / max(len(candidates), 1)

            logger.info(
                f"[Ablation] {condition.value} seed={seed}: "
                f"n_candidates={len(candidates)}, "
                f"best_binding={result.best_binding_energy}"
            )

        except Exception as exc:
            result.success = False
            result.error   = str(exc)
            result.total_runtime_seconds = round(time.perf_counter() - start_time, 2)
            logger.error(f"[Ablation] {condition.value} seed={seed} FAILED: {exc}")

        return result

    def _build_pipeline_kwargs(
        self,
        condition:      AblationCondition,
        drug_name:      str,
        target_protein: str,
        disease:        str,
        run_id:         str,
    ) -> dict:
        """Build run_pipeline kwargs with ablation flags."""
        kwargs = dict(
            drug_name=drug_name, target_protein=target_protein,
            disease=disease, run_id=run_id,
            use_rag=True, use_kg=True, use_quantum=True, use_optimization=True,
        )
        if condition == AblationCondition.NO_RAG:
            kwargs["use_rag"] = False
        elif condition == AblationCondition.NO_KG:
            kwargs["use_kg"] = False
        elif condition == AblationCondition.NO_QUANTUM:
            kwargs["use_quantum"] = False
        elif condition == AblationCondition.NO_OPTIMIZATION:
            kwargs["use_optimization"] = False
        elif condition == AblationCondition.NO_RAG_KG:
            kwargs["use_rag"] = False
            kwargs["use_kg"]  = False
        elif condition == AblationCondition.GNN_ONLY:
            kwargs["use_rag"]          = False
            kwargs["use_kg"]           = False
            kwargs["use_quantum"]      = False
            kwargs["use_optimization"] = False
        return kwargs

    async def run(
        self,
        drug_name:      str,
        target_protein: str,
        disease:        str = "NSCLC",
        conditions:     Optional[list[AblationCondition]] = None,
        seeds:          Optional[list[int]] = None,
        parallel:       bool = False,
    ) -> AblationStudyReport:
        """
        Run all ablation conditions across all seeds.

        Args:
            drug_name:      Drug / compound to investigate
            target_protein: Target (e.g. EGFR)
            disease:        Disease context
            conditions:     Which conditions to test (default: all)
            seeds:          Random seeds for reproducibility (default: [42, 123, 456, 789, 1337])
            parallel:       Run conditions in parallel (faster, uses more RAM)

        Returns:
            AblationStudyReport with per-condition summary and contribution analysis
        """
        conditions = conditions or list(AblationCondition)
        seeds      = seeds      or [42, 123, 456, 789, 1337]

        logger.info(
            f"[Ablation] Starting study: {len(conditions)} conditions × {len(seeds)} seeds "
            f"= {len(conditions) * len(seeds)} total runs"
        )

        all_results = []
        for condition in conditions:
            for seed in seeds:
                result = await self.run_single(
                    condition=condition, seed=seed,
                    drug_name=drug_name, target_protein=target_protein, disease=disease,
                )
                all_results.append(result)

        return AblationStudyReport(
            drug_name=drug_name,
            target_protein=target_protein,
            n_seeds=len(seeds),
            conditions=conditions,
            results=all_results,
        )
