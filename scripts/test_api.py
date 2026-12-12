"""
API integration tests — tests the running FastAPI app end-to-end.
Uses httpx.AsyncClient so no real server needs to be running.

Run:
    pytest scripts/test_api.py -v
"""
import sys
import pytest
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from httpx import AsyncClient, ASGITransport
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not HTTPX_AVAILABLE,
    reason="pip install httpx to run API integration tests"
)


@pytest.fixture(scope="module")
async def client():
    """Create an in-process test client for the FastAPI app."""
    from backend.api.main import app
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


# ── Health ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


@pytest.mark.asyncio
async def test_root(client):
    r = await client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert "name" in data
    assert "version" in data


# ── Molecule endpoints ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_properties_aspirin(client):
    r = await client.post(
        "/api/molecule/properties",
        json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "drug_likeness" in data
    assert "toxicity"      in data
    assert "method"        in data


@pytest.mark.asyncio
async def test_properties_invalid_smiles(client):
    r = await client.post(
        "/api/molecule/properties",
        json={"smiles": "NOT_VALID_XYZ"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "error" in data or "drug_likeness" in data


@pytest.mark.asyncio
async def test_explain_aspirin(client):
    r = await client.post(
        "/api/molecule/explain",
        json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "shap_values"  in data
    assert "top_features" in data
    assert "prediction"   in data


@pytest.mark.asyncio
async def test_to_sdf_aspirin(client):
    r = await client.post(
        "/api/molecule/to_sdf",
        json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "sdf" in data
    if data["sdf"]:
        assert "V2000" in data["sdf"] or "M  END" in data["sdf"]


@pytest.mark.asyncio
async def test_admet_aspirin(client):
    r = await client.post(
        "/api/molecule/admet",
        json={"smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "absorption" in data
    assert "toxicity"   in data
    assert "overall_risk" in data


# ── Pipeline endpoints ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_pipeline_list_empty(client):
    r = await client.get("/api/pipeline")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


@pytest.mark.asyncio
async def test_pipeline_start(client):
    r = await client.post(
        "/api/pipeline/start",
        json={
            "drug_name":      "Aspirin",
            "target_protein": "COX-2",
            "disease":        "Inflammation",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert "run_id" in data
    assert data["status"] in ("queued", "running")
    return data["run_id"]


@pytest.mark.asyncio
async def test_pipeline_status_not_found(client):
    r = await client.get("/api/pipeline/nonexistent-run-id")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_pipeline_report_not_complete(client):
    # Start a run first
    start_r = await client.post(
        "/api/pipeline/start",
        json={"drug_name": "Ibuprofen", "target_protein": "COX-1", "disease": "Pain"},
    )
    run_id = start_r.json()["run_id"]
    # Report should 404 or 202 (not complete yet)
    r = await client.get(f"/api/pipeline/{run_id}/report")
    assert r.status_code in (202, 404)


# ── Knowledge graph ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_graph_stats(client):
    r = await client.get("/api/graph/stats")
    assert r.status_code == 200
    # Will either return counts or a connection error message
    data = r.json()
    assert isinstance(data, dict)


@pytest.mark.asyncio
async def test_quantum_circuit(client):
    r = await client.get("/api/quantum/circuit?n_qubits=4&reps=2")
    assert r.status_code == 200
    data = r.json()
    assert "n_qubits"     in data
    assert "n_parameters" in data


# ── Report export ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_export_not_found(client):
    r = await client.post(
        "/api/report/export",
        json={"run_id": "nonexistent-id", "format": "pdf"},
    )
    assert r.status_code == 404
