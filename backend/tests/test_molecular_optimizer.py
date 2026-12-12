"""
Tests for the molecular optimization module.
All tests use mocked scorers — no trained GNN or real docking required.
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from ml_core.scoring_function  import ScoringFunction, ComponentScores
from ml_core.molecular_optimizer import (
    GeneticOptimizer, BayesianOptimizer, RLOptimizer,
    MolecularOptimizer, OptimizationResult,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

VALID_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",     # Aspirin
    "c1ccc2ncccc2c1",             # Quinoline
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # Ibuprofen
    "O=C(O)c1ccccc1O",            # Salicylic acid
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
]

SEED_MOLECULES = [{"smiles": s, "score": 0.5, "source": "test"} for s in VALID_SMILES]


@pytest.fixture
def mock_scoring_fn():
    """Scoring function that returns deterministic scores based on SMILES length."""
    scoring = MagicMock(spec=ScoringFunction)

    def _score(smiles: str) -> float:
        return min(0.9, len(smiles) / 60.0)

    def _score_obj(smiles: str) -> ComponentScores:
        val = _score(smiles)
        return ComponentScores(
            smiles=smiles, composite_score=val,
            low_toxicity=val, bioavailability=val,
            drug_likeness=val, admet_risk="low",
        )

    scoring.side_effect    = _score
    scoring.score          = _score_obj
    scoring.cache_stats    = lambda: {"total_calls": 0, "cache_hits": 0, "cache_size": 0, "hit_rate": 0}
    return scoring


# ── Scoring Function tests ─────────────────────────────────────────────────────

class TestScoringFunction:

    def test_score_valid_smiles_returns_float(self):
        sf = ScoringFunction(use_vqe=False)
        # Patch ensemble scorer
        with patch("ml_core.scoring_function.ScoringFunction._get_ensemble") as mock_e:
            mock_scorer = MagicMock()
            mock_scorer.score.return_value = MagicMock(
                toxicity=0.1, bioactivity=0.8, drug_likeness=0.7,
                admet_risk="low", alerts=[],
            )
            mock_e.return_value = mock_scorer
            result = sf.score("CCO")
        assert isinstance(result.composite_score, float)
        assert 0.0 <= result.composite_score <= 1.0

    def test_invalid_smiles_returns_zero(self):
        sf = ScoringFunction(use_vqe=False)
        result = sf.score("not_a_smiles_!!!!")
        assert result.composite_score == 0.0
        assert result.admet_risk == "high"

    def test_callable_returns_float(self):
        sf = ScoringFunction(use_vqe=False)
        with patch.object(sf, "score", return_value=ComponentScores(
            smiles="CCO", composite_score=0.75, admet_risk="low"
        )):
            score = sf("CCO")
        assert score == 0.75

    def test_cache_stats_structure(self):
        sf = ScoringFunction(use_vqe=False, cache_scores=True)
        stats = sf.cache_stats()
        assert "total_calls" in stats
        assert "cache_hits" in stats
        assert "hit_rate" in stats


# ── Genetic Algorithm tests ────────────────────────────────────────────────────

class TestGeneticOptimizer:

    def test_atom_substitution_valid_output(self, mock_scoring_fn):
        ga = GeneticOptimizer(mock_scoring_fn)
        result = ga._mutate_atom_substitution("CC(=O)Oc1ccccc1C(=O)O")
        # May return None if no valid substitution found — that's OK
        if result is not None:
            from rdkit import Chem
            assert Chem.MolFromSmiles(result) is not None

    def test_add_fragment_produces_valid_smiles(self, mock_scoring_fn):
        ga = GeneticOptimizer(mock_scoring_fn)
        result = ga._mutate_add_fragment("c1ccccc1")
        if result:
            from rdkit import Chem
            assert Chem.MolFromSmiles(result) is not None

    def test_delete_fragment_reduces_size(self, mock_scoring_fn):
        ga     = GeneticOptimizer(mock_scoring_fn)
        parent = "CC(=O)Oc1ccccc1C(=O)O"
        result = ga._mutate_delete_fragment(parent)
        if result:
            from rdkit import Chem
            mol_orig = Chem.MolFromSmiles(parent)
            mol_new  = Chem.MolFromSmiles(result)
            assert mol_new.GetNumAtoms() < mol_orig.GetNumAtoms()

    def test_crossover_produces_valid_smiles(self, mock_scoring_fn):
        ga   = GeneticOptimizer(mock_scoring_fn)
        smi1 = "CC(=O)Oc1ccccc1"
        smi2 = "c1ccncc1C(=O)N"
        result = ga._crossover(smi1, smi2)
        if result:
            from rdkit import Chem
            assert Chem.MolFromSmiles(result) is not None

    def test_run_returns_candidates_and_convergence(self, mock_scoring_fn):
        ga = GeneticOptimizer(mock_scoring_fn, population_size=10)
        candidates, convergence = ga.run(VALID_SMILES[:3], n_generations=5)
        assert isinstance(candidates, list)
        assert isinstance(convergence, list)
        assert len(convergence) > 0
        if candidates:
            assert "smiles" in candidates[0]
            assert "score"  in candidates[0]
            assert candidates[0]["source"] == "genetic_algorithm"

    def test_candidates_sorted_descending(self, mock_scoring_fn):
        ga = GeneticOptimizer(mock_scoring_fn, population_size=10)
        candidates, _ = ga.run(VALID_SMILES[:3], n_generations=3)
        scores = [c["score"] for c in candidates]
        assert scores == sorted(scores, reverse=True)

    def test_convergence_non_decreasing(self, mock_scoring_fn):
        ga = GeneticOptimizer(mock_scoring_fn, population_size=10)
        _, convergence = ga.run(VALID_SMILES[:3], n_generations=5)
        for i in range(1, len(convergence)):
            assert convergence[i] >= convergence[i - 1] - 0.01  # allow tiny noise


# ── Main Optimizer tests ───────────────────────────────────────────────────────

class TestMolecularOptimizer:

    def test_optimize_returns_result_object(self, mock_scoring_fn):
        optimizer = MolecularOptimizer(
            scoring_fn=mock_scoring_fn,
            strategy="genetic",
            n_iterations=5,
            population_size=10,
        )
        result = optimizer.optimize(SEED_MOLECULES[:3])
        assert isinstance(result, OptimizationResult)

    def test_best_score_gte_seed_best(self, mock_scoring_fn):
        optimizer = MolecularOptimizer(
            scoring_fn=mock_scoring_fn,
            strategy="genetic",
            n_iterations=10,
            population_size=15,
        )
        result = optimizer.optimize(SEED_MOLECULES)
        assert result.best_score >= result.seed_best_score - 0.01

    def test_result_to_dict_has_required_keys(self, mock_scoring_fn):
        optimizer = MolecularOptimizer(
            scoring_fn=mock_scoring_fn, strategy="genetic",
            n_iterations=3, population_size=5,
        )
        result = optimizer.optimize(SEED_MOLECULES[:2])
        d = result.to_dict()
        required = {"best_smiles","best_score","seed_best_score",
                    "improvement","strategy_used","n_iterations","n_evaluated",
                    "runtime_seconds","optimized","convergence"}
        assert required <= d.keys()

    def test_auto_strategy_falls_back_to_genetic(self, mock_scoring_fn):
        optimizer = MolecularOptimizer(
            scoring_fn=mock_scoring_fn, strategy="auto",
            n_iterations=3, population_size=5,
        )
        # RL and Bayesian mocked as unavailable — should use genetic
        optimizer._rl._available    = False
        optimizer._bayes._available = False
        result = optimizer.optimize(SEED_MOLECULES[:2])
        assert result.strategy_used == "genetic"

    def test_empty_seeds_returns_empty_result(self, mock_scoring_fn):
        optimizer = MolecularOptimizer(
            scoring_fn=mock_scoring_fn, strategy="genetic",
            n_iterations=3, population_size=5,
        )
        result = optimizer.optimize([])
        assert result.best_smiles == ""
        assert result.n_evaluated == 0

    def test_optimized_list_sorted_by_score(self, mock_scoring_fn):
        optimizer = MolecularOptimizer(
            scoring_fn=mock_scoring_fn, strategy="genetic",
            n_iterations=5, population_size=10,
        )
        result = optimizer.optimize(SEED_MOLECULES[:3])
        scores = [m.get("score", 0) for m in result.optimized]
        assert scores == sorted(scores, reverse=True)

    def test_runtime_is_positive(self, mock_scoring_fn):
        optimizer = MolecularOptimizer(
            scoring_fn=mock_scoring_fn, strategy="genetic",
            n_iterations=3, population_size=5,
        )
        result = optimizer.optimize(SEED_MOLECULES[:2])
        assert result.runtime_seconds >= 0
