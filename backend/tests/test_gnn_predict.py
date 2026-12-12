"""Tests for models/gnn/predict.py — GNN inference and RDKit fallback."""
import pytest
from unittest.mock import patch, MagicMock
from models.gnn.predict import GNNPredictor, get_predictor

VALID_SMILES   = "C=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1N(C)CCN(C)C"
SIMPLE_SMILES  = ["CCO", "c1ccccc1", "CC(=O)O"]
INVALID_SMILES = "not_a_molecule!!!"


class TestGNNPredictorInit:
    def test_instantiates_without_error(self):
        pred = GNNPredictor()
        assert pred is not None

    def test_method_is_set(self):
        pred = GNNPredictor()
        assert pred._method in ("gnn_trained", "rdkit_fallback")

    def test_model_info_structure(self):
        pred = GNNPredictor()
        info = pred.model_info()
        assert "method" in info
        assert "trained" in info
        assert "properties" in info
        assert isinstance(info["properties"], list)

    def test_is_trained_returns_bool(self):
        pred = GNNPredictor()
        assert isinstance(pred.is_trained(), bool)


class TestPredict:
    @pytest.fixture
    def predictor(self):
        return GNNPredictor()

    def test_returns_dict(self, predictor):
        result = predictor.predict("CCO")
        assert isinstance(result, dict)

    def test_has_required_keys(self, predictor):
        result = predictor.predict("CCO")
        required = {"toxicity", "solubility", "bioavailability", "method", "valid"}
        assert required.issubset(result.keys())

    def test_valid_flag_true_for_valid_smiles(self, predictor):
        result = predictor.predict("CCO")
        assert result["valid"] is True

    def test_valid_flag_false_for_invalid_smiles(self, predictor):
        result = predictor.predict(INVALID_SMILES)
        assert result["valid"] is False

    def test_toxicity_in_range(self, predictor):
        result = predictor.predict("CCO")
        assert 0.0 <= result["toxicity"] <= 1.0

    def test_bioavailability_in_range(self, predictor):
        result = predictor.predict("CCO")
        assert 0.0 <= result["bioavailability"] <= 1.0

    def test_drug_likeness_present(self, predictor):
        result = predictor.predict("CCO")
        assert "drug_likeness" in result
        assert 0.0 <= result["drug_likeness"] <= 1.0

    def test_different_molecules_different_results(self, predictor):
        r1 = predictor.predict("CCO")
        r2 = predictor.predict("c1ccccc1")
        # At least one property should differ
        assert r1["toxicity"] != r2["toxicity"] or r1["solubility"] != r2["solubility"]

    def test_large_molecule_handled(self, predictor):
        result = predictor.predict(VALID_SMILES)
        assert result["valid"] is True
        assert "toxicity" in result

    def test_empty_string_handled(self, predictor):
        result = predictor.predict("")
        assert result["valid"] is False


class TestRDKitFallback:
    @pytest.fixture
    def fallback_predictor(self):
        pred          = GNNPredictor()
        pred._loaded  = False  # Force fallback
        pred._model   = None
        pred._method  = "rdkit_fallback"
        return pred

    def test_fallback_returns_dict(self, fallback_predictor):
        result = fallback_predictor.predict("CCO")
        assert isinstance(result, dict)

    def test_fallback_method_label(self, fallback_predictor):
        result = fallback_predictor.predict("CCO")
        assert result["method"] == "rdkit_fallback"

    def test_fallback_lipinski_properties_present(self, fallback_predictor):
        result = fallback_predictor.predict("CCO")
        assert "mw" in result
        assert "logp" in result
        assert "hbd" in result
        assert "hba" in result

    def test_aspirin_drug_like(self, fallback_predictor):
        # Aspirin is a well-known drug — should have reasonable predictions
        result = fallback_predictor.predict("CC(=O)Oc1ccccc1C(=O)O")
        assert result["valid"] is True
        assert result["mw"] < 500
        assert result["toxicity"] < 0.8

    def test_large_toxic_molecule_high_tox(self, fallback_predictor):
        # Molecule violating all Lipinski rules → high toxicity score
        heavy = "c1ccc2c(c1)ccc3cccc4ccc5cccc6ccc2c3c1c4c56"
        result = fallback_predictor._predict_rdkit_fallback(heavy)
        if result.get("valid", True):
            assert result["toxicity"] >= 0.3


class TestBatchPredict:
    @pytest.fixture
    def predictor(self):
        return GNNPredictor()

    def test_returns_list(self, predictor):
        results = predictor.predict_batch(SIMPLE_SMILES)
        assert isinstance(results, list)

    def test_length_matches_input(self, predictor):
        results = predictor.predict_batch(SIMPLE_SMILES)
        assert len(results) == len(SIMPLE_SMILES)

    def test_each_result_is_dict(self, predictor):
        results = predictor.predict_batch(SIMPLE_SMILES)
        assert all(isinstance(r, dict) for r in results)

    def test_empty_list_returns_empty(self, predictor):
        assert predictor.predict_batch([]) == []

    def test_invalid_smiles_in_batch(self, predictor):
        mixed   = ["CCO", "not_valid!!!", "c1ccccc1"]
        results = predictor.predict_batch(mixed)
        assert len(results) == 3
        assert results[0]["valid"] is True
        assert results[1]["valid"] is False
        assert results[2]["valid"] is True


class TestSingleton:
    def test_get_predictor_returns_same_instance(self):
        p1 = get_predictor()
        p2 = get_predictor()
        assert p1 is p2

    def test_get_predictor_is_gnn_predictor(self):
        pred = get_predictor()
        assert isinstance(pred, GNNPredictor)
