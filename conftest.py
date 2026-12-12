"""
conftest.py — shared pytest fixtures.
Automatically picked up by pytest for all test files in the project.
"""
import sys
import asyncio
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# Ensure backend is importable from project root
sys.path.insert(0, str(Path(__file__).parent))


# ── Event loop ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def event_loop_policy():
    return asyncio.DefaultEventLoopPolicy()


# ── Common SMILES ────────────────────────────────────────────────────────────
@pytest.fixture
def aspirin_smiles():
    return "CC(=O)Oc1ccccc1C(=O)O"

@pytest.fixture
def ibuprofen_smiles():
    return "CC(C)Cc1ccc(cc1)C(C)C(=O)O"

@pytest.fixture
def benzene_smiles():
    return "c1ccccc1"

@pytest.fixture
def sample_smiles_list(aspirin_smiles, ibuprofen_smiles, benzene_smiles):
    return [aspirin_smiles, ibuprofen_smiles, benzene_smiles]

@pytest.fixture
def invalid_smiles():
    return "NOT_A_VALID_SMILES_XYZ"


# ── Sample molecule dicts ─────────────────────────────────────────────────────
@pytest.fixture
def aspirin_mol(aspirin_smiles):
    return {
        "smiles":        aspirin_smiles,
        "name":          "Aspirin",
        "score":         0.82,
        "drug_likeness": 0.75,
        "toxicity":      0.15,
        "bioactivity":   0.68,
        "solubility":    0.72,
        "binding_energy":-8.2,
        "source":        "pubchem",
    }

@pytest.fixture
def sample_candidates(aspirin_smiles, ibuprofen_smiles, benzene_smiles):
    return [
        {"smiles": aspirin_smiles,   "score": 0.82, "binding_energy": -8.2,
         "drug_likeness": 0.75, "toxicity": 0.15},
        {"smiles": ibuprofen_smiles, "score": 0.74, "binding_energy": -7.5,
         "drug_likeness": 0.70, "toxicity": 0.20},
        {"smiles": benzene_smiles,   "score": 0.41, "binding_energy": -4.1,
         "drug_likeness": 0.45, "toxicity": 0.55},
    ]


# ── Mocked PubChem response ────────────────────────────────────────────────────
@pytest.fixture
def mock_pubchem_response(aspirin_smiles):
    return {
        "cid":               2244,
        "isomeric_smiles":   aspirin_smiles,
        "canonical_smiles":  aspirin_smiles,
        "molecular_formula": "C9H8O4",
        "molecular_weight":  180.16,
        "inchi":             "InChI=1S/C9H8O4/...",
        "inchikey":          "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
    }


# ── Mocked ChEMBL response ────────────────────────────────────────────────────
@pytest.fixture
def mock_chembl_response(aspirin_smiles):
    return [{
        "chembl_id":       "CHEMBL25",
        "pref_name":       "ASPIRIN",
        "canonical_smiles": aspirin_smiles,
        "mw":              "180.16",
        "alogp":           "1.31",
        "max_phase":       4,
    }]


# ── Mocked pipeline run ───────────────────────────────────────────────────────
@pytest.fixture
def mock_pipeline_run(sample_candidates):
    return {
        "run_id":           "test-run-001",
        "status":           "complete",
        "drug":             "Aspirin",
        "target":           "COX-2",
        "disease":          "Inflammation",
        "agent_logs":       [
            {"agent": "research",   "message": "Ingestion complete", "timestamp": "2025-01-01T10:00:00"},
            {"agent": "generation", "message": "20 molecules generated", "timestamp": "2025-01-01T10:01:00"},
            {"agent": "screening",  "message": "Screening done", "timestamp": "2025-01-01T10:02:00"},
            {"agent": "quantum",    "message": "VQE+QAOA complete", "timestamp": "2025-01-01T10:03:00"},
            {"agent": "docking",    "message": "Docking complete", "timestamp": "2025-01-01T10:04:00"},
            {"agent": "report",     "message": "Report generated", "timestamp": "2025-01-01T10:05:00"},
        ],
        "final_candidates": sample_candidates,
    }


# ── Mocked report ─────────────────────────────────────────────────────────────
@pytest.fixture
def mock_report(aspirin_smiles, sample_candidates):
    return {
        "run_id":            "test-run-001",
        "drug":              "Aspirin",
        "target":            "COX-2",
        "disease":           "Inflammation",
        "total_screened":    20,
        "best_binding":      -8.2,
        "final_candidates":  sample_candidates,
        "top_candidate":     sample_candidates[0],
        "llm_report":        "## Executive Summary\nTest report.\n## Recommendations\nProceed.",
        "generated_at":      "2025-01-01T10:05:00",
    }


# ── Tmp output dir ────────────────────────────────────────────────────────────
@pytest.fixture
def tmp_report_dir(tmp_path):
    d = tmp_path / "reports"
    d.mkdir()
    return d


# ── Property predictor (no checkpoint) ───────────────────────────────────────
@pytest.fixture
def property_predictor():
    from backend.ml_core.gnn_model import PropertyPredictor
    return PropertyPredictor()


# ── Docking pipeline ──────────────────────────────────────────────────────────
@pytest.fixture
def docking_pipeline():
    from backend.docking.docking_pipeline import DockingPipeline
    return DockingPipeline()


# ── SHAP explainer ────────────────────────────────────────────────────────────
@pytest.fixture
def shap_explainer():
    from backend.xai.report_generator import SHAPExplainer
    return SHAPExplainer()
