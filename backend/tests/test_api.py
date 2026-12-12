"""API endpoint tests using FastAPI TestClient."""
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    # Patch heavy dependencies before importing app
    with patch("ml_core.gnn_model.PropertyPredictor", MagicMock),          patch("xai.report_generator.SHAPExplainer",  MagicMock),          patch("xai.report_generator.ReportGenerator", MagicMock),          patch("data_storage.postgres_manager.PostgresManager", MagicMock):
        from api.main import app
        return TestClient(app, raise_server_exceptions=False)


class TestRootAndHealth:
    def test_root_returns_200(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "name" in r.json()

    def test_docs_returns_200(self, client):
        r = client.get("/docs")
        assert r.status_code == 200

    def test_health_live(self, client):
        r = client.get("/health/live")
        assert r.status_code == 200
        assert r.json()["status"] == "alive"

    def test_health_unknown_service_returns_400(self, client):
        r = client.get("/health/does_not_exist")
        assert r.status_code == 400


class TestLegacyPipelineEndpoints:
    """
    C-6: these routes now require DEMO_MODE=True — they 403 otherwise.
    Each test explicitly patches api.main.DEMO_MODE (not
    api.demo_mode.DEMO_MODE — main.py imported the value by reference at
    module load time, so the patch target is where it's *used*) to verify
    the legacy handlers still work correctly for real demo deployments.
    """
    def test_list_runs_returns_list(self, client):
        with patch("api.main.DEMO_MODE", True), \
             patch("data_storage.postgres_manager.PostgresManager") as MockDB:
            MockDB.return_value.session.return_value.__enter__ = MagicMock(return_value=MagicMock(
                query=MagicMock(return_value=MagicMock(
                    order_by=MagicMock(return_value=MagicMock(
                        limit=MagicMock(return_value=MagicMock(all=MagicMock(return_value=[])))))))))
            MockDB.return_value.session.return_value.__exit__ = MagicMock(return_value=False)
            r = client.get("/api/pipeline")
            assert r.status_code == 200
            assert isinstance(r.json(), list)

    def test_get_run_404(self, client):
     with patch("api.main.DEMO_MODE", True), \
         patch("api.main._db") as mock_db:
        mock_db.get_run.return_value = None
        r = client.get("/api/pipeline/nonexistent-id")
        assert r.status_code == 404

    def test_start_pipeline_missing_field(self, client):
        with patch("api.main.DEMO_MODE", True):
            r = client.post("/api/pipeline/start", json={"drug_name": "Aspirin"})
            assert r.status_code == 422   # Pydantic validation error


class TestLegacyPipelineDisabledOutsideDemoMode:
    """C-6 regression tests: the legacy pipeline API must be unreachable
    unless the backend is explicitly running in DEMO_MODE."""

    def test_start_pipeline_403_by_default(self, client):
        r = client.post("/api/pipeline/start", json={
            "drug_name": "Aspirin", "target_protein": "COX-2", "disease": "inflammation",
        })
        assert r.status_code == 403

    def test_get_run_403_by_default(self, client):
        r = client.get("/api/pipeline/some-run-id")
        assert r.status_code == 403

    def test_list_runs_403_by_default(self, client):
        r = client.get("/api/pipeline")
        assert r.status_code == 403


class TestMoleculeEndpoints:
    def test_properties_missing_smiles(self, client):
        r = client.post("/api/molecule/properties", json={})
        assert r.status_code == 422

    def test_properties_valid_smiles(self, client):
        with patch("ml_core.gnn_model.PropertyPredictor") as MockPred:
            MockPred.return_value.predict.return_value = {
                "drug_likeness": 0.8, "toxicity": 0.1, "bioactivity": 0.75
            }
            r = client.post("/api/molecule/properties", json={"smiles": "CCO"})
            assert r.status_code == 200

    def test_explain_valid_smiles(self, client):
        with patch("xai.report_generator.SHAPExplainer") as MockExp:
            MockExp.return_value.explain.return_value = {"shap_values": {}}
            r = client.post("/api/molecule/explain", json={"smiles": "CCO"})
            assert r.status_code == 200


class TestAuthEndpoints:
    def test_register_missing_password(self, client):
        r = client.post("/auth/register", json={"email": "test@test.com"})
        assert r.status_code == 422

    def test_login_wrong_credentials(self, client):
        with patch("auth.routes._get_user_by_email", return_value=None):
            r = client.post("/auth/login", json={"email": "x@x.com", "password": "wrongpass"})
            assert r.status_code == 401

    def test_me_without_token(self, client):
        r = client.get("/auth/me")
        assert r.status_code in (401, 403)
