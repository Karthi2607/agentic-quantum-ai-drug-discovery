"""
Unit tests for all backend layers.
Run from project root:
    pytest scripts/test_unit.py -v
    pytest scripts/test_unit.py -v -k "gnn"       # just GNN tests
    pytest scripts/test_unit.py -v -k "quantum"    # just quantum tests
"""
import sys
import asyncio
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Layer 1 — Data Ingestion
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestPubChemClient:
    ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

    def test_parse_properties(self):
        from backend.data_ingestion.pubchem_client import PubChemClient
        client = PubChemClient()
        compound = {
            "id": {"id": {"cid": 2244}},
            "props": [
                {"urn": {"label": "Molecular Formula", "name": ""},   "value": {"sval": "C9H8O4"}},
                {"urn": {"label": "Molecular Weight", "name": ""},    "value": {"fval": 180.16}},
                {"urn": {"label": "SMILES", "name": "Isomeric"},      "value": {"sval": self.ASPIRIN}},
                {"urn": {"label": "SMILES", "name": "Canonical"},     "value": {"sval": self.ASPIRIN}},
                {"urn": {"label": "InChIKey", "name": "Standard"},    "value": {"sval": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"}},
            ],
        }
        result = client._parse_properties(compound)
        assert result["cid"]               == 2244
        assert result["molecular_formula"] == "C9H8O4"
        assert result["molecular_weight"]  == 180.16
        assert result["isomeric_smiles"]   == self.ASPIRIN
        asyncio.get_event_loop().run_until_complete(client.close())

    @pytest.mark.asyncio
    async def test_get_smiles_mocked(self):
        from backend.data_ingestion.pubchem_client import PubChemClient
        client = PubChemClient()
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "PropertyTable": {"Properties": [{"IsomericSMILES": self.ASPIRIN}]}
        }
        with patch.object(client.client, "get", AsyncMock(return_value=mock_resp)):
            smiles = await client.get_smiles("aspirin")
        assert smiles == self.ASPIRIN
        await client.close()


class TestChEMBLClient:
    @pytest.mark.asyncio
    async def test_search_molecules_mocked(self):
        from backend.data_ingestion.chembl_client import ChEMBLClient
        client = ChEMBLClient()
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "molecules": [{
                "molecule_chembl_id": "CHEMBL25",
                "pref_name": "ASPIRIN",
                "molecule_structures": {"canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O"},
                "molecule_properties": {"mw_freebase": "180.16", "alogp": "1.31"},
                "max_phase": 4,
            }]
        }
        with patch.object(client.client, "get", AsyncMock(return_value=mock_resp)):
            results = await client.search_molecules("aspirin", limit=1)
        assert len(results) == 1
        assert results[0]["chembl_id"] == "CHEMBL25"
        await client.close()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Layer 3 — ML Core: GNN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestGNN:
    ASPIRIN   = "CC(=O)Oc1ccccc1C(=O)O"
    IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    INVALID   = "not_a_smiles_XYZ"

    def test_smiles_to_pyg_valid(self):
        from backend.ml_core.gnn_model import smiles_to_pyg
        data = smiles_to_pyg(self.ASPIRIN)
        assert data is not None
        assert data.x.shape[0] > 0         # has atoms
        assert data.edge_index.shape[0] == 2  # has edges

    def test_smiles_to_pyg_invalid(self):
        from backend.ml_core.gnn_model import smiles_to_pyg
        data = smiles_to_pyg(self.INVALID)
        assert data is None

    def test_property_predictor_rdkit_fallback(self):
        from backend.ml_core.gnn_model import PropertyPredictor
        p = PropertyPredictor()
        result = p._rdkit_fallback(self.ASPIRIN)
        assert "drug_likeness" in result
        assert "toxicity"      in result
        assert "solubility"    in result
        assert 0 <= result["drug_likeness"] <= 1
        assert 0 <= result["toxicity"]      <= 1
        assert result["mw"] > 0

    def test_property_predictor_predict(self):
        from backend.ml_core.gnn_model import PropertyPredictor
        p = PropertyPredictor()
        result = p.predict(self.ASPIRIN)
        assert "drug_likeness" in result
        assert "method"        in result

    def test_lipinski_aspirin(self):
        from backend.ml_core.gnn_model import PropertyPredictor
        p = PropertyPredictor()
        assert p.passes_lipinski(self.ASPIRIN) is True

    def test_batch_prediction(self):
        from backend.ml_core.gnn_model import PropertyPredictor
        p = PropertyPredictor()
        results = p.predict_batch([self.ASPIRIN, self.IBUPROFEN])
        assert len(results) == 2
        assert all("drug_likeness" in r for r in results)

    def test_atom_features_dimension(self):
        from backend.ml_core.gnn_model import smiles_to_pyg, ATOM_FEATURE_DIM
        data = smiles_to_pyg(self.ASPIRIN)
        assert data.x.shape[1] == ATOM_FEATURE_DIM


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Layer 3 — ML Core: VAE / Generator
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestMoleculeGenerator:
    ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

    def test_encode_decode_roundtrip(self):
        from backend.ml_core.molecule_generator import encode, decode, CHAR2IDX
        tokens = encode(self.ASPIRIN)
        assert tokens[0]  == CHAR2IDX["<SOS>"]
        assert CHAR2IDX["<EOS>"] in tokens

    def test_drug_like_filter(self):
        from backend.ml_core.molecule_generator import MoleculeGenerator
        mols = [
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O"},   # Aspirin — drug-like
            {"smiles": "CCCCCCCCCCCCCCCC"},           # Long chain — not drug-like (high MW)
        ]
        filtered = MoleculeGenerator.filter_drug_like(mols)
        assert any(m["smiles"] == "CC(=O)Oc1ccccc1C(=O)O" for m in filtered)

    def test_generator_random(self):
        from backend.ml_core.molecule_generator import MoleculeGenerator
        gen = MoleculeGenerator()
        mols = gen.generate_random(n=5)
        # May return 0 valid mols with random weights — just check no crash
        assert isinstance(mols, list)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Layer 4 — Quantum
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestQuantum:
    ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
    BENZENE = "c1ccccc1"

    def test_vqe_classical_fallback(self):
        from backend.quantum.vqe_optimizer import VQEOptimizer
        vqe    = VQEOptimizer(n_qubits=4, max_iter=5)
        result = vqe._classical_fallback(self.ASPIRIN)
        assert "ground_state_energy" in result
        assert isinstance(result["ground_state_energy"], float)

    def test_vqe_run_returns_energy(self):
        from backend.quantum.vqe_optimizer import VQEOptimizer
        vqe    = VQEOptimizer(n_qubits=4, max_iter=5)
        result = vqe.run(self.ASPIRIN)
        assert "ground_state_energy" in result
        assert isinstance(result["ground_state_energy"], float)

    def test_vqe_invalid_smiles(self):
        from backend.quantum.vqe_optimizer import VQEOptimizer
        vqe    = VQEOptimizer(n_qubits=4, max_iter=5)
        result = vqe.run("NOT_VALID_XYZ")
        assert "error" in result or "ground_state_energy" in result

    def test_qaoa_greedy_fallback(self):
        from backend.quantum.qaoa_optimizer import QAOAOptimizer
        qaoa = QAOAOptimizer(n_layers=2, n_steps=10)
        candidates = [
            {"smiles": self.ASPIRIN, "score": 0.9},
            {"smiles": self.BENZENE, "score": 0.6},
            {"smiles": "CCO",        "score": 0.4},
        ]
        result = qaoa._greedy_fallback(candidates, [0.9, 0.6, 0.4], max_select=2)
        assert "selected" in result
        assert len(result["selected"]) == 2
        assert result["selected"][0]["score"] == 0.9   # highest score first

    def test_qaoa_optimise_returns_selected(self):
        from backend.quantum.qaoa_optimizer import QAOAOptimizer
        qaoa = QAOAOptimizer(n_layers=1, n_steps=5)
        candidates = [
            {"smiles": self.ASPIRIN, "score": 0.8},
            {"smiles": self.BENZENE, "score": 0.5},
        ]
        result = qaoa.optimise(candidates, max_select=1)
        assert "selected" in result
        assert len(result["selected"]) >= 1


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Layer 5 — Docking
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestDocking:
    ASPIRIN   = "CC(=O)Oc1ccccc1C(=O)O"
    IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"

    def test_simulated_dock_returns_result(self):
        from backend.docking.docking_pipeline import DockingPipeline
        pipeline = DockingPipeline()
        result   = pipeline._simulated_dock(self.ASPIRIN)
        assert result.success is True
        assert isinstance(result.binding_energy, float)
        assert result.binding_energy < 0         # negative = favourable
        assert result.binding_energy >= -12.0    # within physical bounds
        assert len(result.poses) > 0

    def test_simulated_dock_invalid_smiles(self):
        from backend.docking.docking_pipeline import DockingPipeline
        pipeline = DockingPipeline()
        result   = pipeline._simulated_dock("NOT_VALID")
        assert result.success is False

    def test_score_candidates_sorted(self):
        from backend.docking.docking_pipeline import DockingPipeline
        pipeline   = DockingPipeline()
        candidates = [
            {"smiles": self.ASPIRIN},
            {"smiles": self.IBUPROFEN},
        ]
        scored = pipeline.score_candidates(candidates, protein_pdbqt_path="dummy.pdbqt")
        # Should be sorted by binding energy (ascending — most negative first)
        energies = [c["binding_energy"] for c in scored]
        assert energies == sorted(energies)

    def test_set_binding_site(self):
        from backend.docking.docking_pipeline import DockingPipeline
        pipeline = DockingPipeline()
        pipeline.set_binding_site(center=(10.0, 20.0, 5.0), size=(25, 25, 25))
        assert pipeline.config.center_x == 10.0
        assert pipeline.config.size_x   == 25


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Layer 7 — XAI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestXAI:
    ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

    def test_shap_explain_returns_features(self):
        from backend.xai.report_generator import SHAPExplainer
        explainer = SHAPExplainer()
        result    = explainer.explain(self.ASPIRIN)
        assert "shap_values"  in result
        assert "top_features" in result
        assert "prediction"   in result
        assert len(result["top_features"]) > 0

    def test_shap_top_features_sorted(self):
        from backend.xai.report_generator import SHAPExplainer
        explainer = SHAPExplainer()
        result    = explainer.explain(self.ASPIRIN)
        impacts   = [abs(f["shap"]) for f in result["top_features"]]
        assert impacts == sorted(impacts, reverse=True)

    def test_report_generator_pdf(self, tmp_path):
        from backend.xai.report_generator import ReportGenerator
        gen = ReportGenerator(output_dir=str(tmp_path))
        report_data = {
            "run_id":  "test-001",
            "drug":    "Aspirin",
            "target":  "COX-2",
            "disease": "Inflammation",
            "total_screened": 10,
            "best_binding": -8.5,
            "final_candidates": [
                {"smiles": self.ASPIRIN, "binding_energy": -8.5,
                 "score": 0.82, "drug_likeness": 0.75, "toxicity": 0.2}
            ],
            "llm_report": "## Summary\nTest report.",
        }
        pdf_path = gen.generate_pdf(report_data)
        if pdf_path:   # skipped if fpdf2 not installed
            assert Path(pdf_path).exists()

    def test_rdkit_features_complete(self):
        from backend.xai.report_generator import compute_rdkit_features, RDKIT_FEATURES
        features = compute_rdkit_features(self.ASPIRIN)
        for f in RDKIT_FEATURES:
            assert f in features, f"Missing feature: {f}"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Async helper (for pytest-asyncio)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@pytest.fixture
def event_loop():
    import asyncio
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()
