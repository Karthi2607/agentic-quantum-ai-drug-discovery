"""
Additional API routes — extra.py
Phase 1 fixes:
  - All "from X import Y" replaced with "from X import Y" (Bug 3)
  - PIPELINE_RUNS references removed; run data fetched from PostgresManager (Bug 4)
  - SHAPRequest class defined (Bug 5)
  - HTTPException imported (Bug 6)
"""
from fastapi import APIRouter, HTTPException, Depends, Query, Path
from auth.rbac import get_current_user, check_run_ownership, require_admin, require_researcher, compute_rate_limit
from auth.rbac import compute_execution_slot
from auth.models import User
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from loguru import logger

router = APIRouter(prefix="/api", tags=["Extra"])


# ── Request Models ────────────────────────────────────────────────────────────

class SDFRequest(BaseModel):
    smiles: str = Field(..., min_length=1, max_length=512)

class ADMETRequest(BaseModel):
    smiles: str = Field(..., min_length=1, max_length=512)

class RepurposeRequest(BaseModel):
    disease: str = Field(..., min_length=1, max_length=128)

class CaptumRequest(BaseModel):
    smiles:        str = Field(..., min_length=1, max_length=512)
    property_name: str = Field("drug_likeness", min_length=1, max_length=64)

# SHAPRequest was referenced by captum_batch but never defined — fixed (Bug 5)
class SHAPRequest(BaseModel):
    smiles:        str = Field(..., min_length=1, max_length=512)
    property_name: str = Field("drug_likeness", min_length=1, max_length=64)


# ── SDF Generation for 3D Viewer ─────────────────────────────────────────────

@router.post("/molecule/to_sdf", dependencies=[Depends(get_current_user), compute_rate_limit('molecular')])
def smiles_to_sdf(req: SDFRequest):
    """Convert SMILES to 3D SDF string for use with 3Dmol.js."""
    with compute_execution_slot('molecular'):
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            mol = Chem.MolFromSmiles(req.smiles)
            if mol is None:
                return {"error": "Invalid SMILES", "sdf": None}
            mol    = Chem.AddHs(mol)
            result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            if result != 0:
                AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol)
            mol = Chem.RemoveHs(mol)
            sdf = Chem.MolToMolBlock(mol)
            return {"sdf": sdf, "smiles": req.smiles}
        except Exception as e:
            logger.error(f"SDF generation error: {e}")
            return {"error": str(e), "sdf": None}


# ── ADMET Predictor ──────────────────────────────────────────────────────────

@router.post("/molecule/admet", dependencies=[require_researcher, compute_rate_limit('molecular')])
def predict_admet(req: ADMETRequest):
    """Full ADMET profile: Absorption, Distribution, Metabolism, Excretion, Toxicity."""
    with compute_execution_slot('molecular'):
        try:
            # Fixed: was "from ml_core.admet_predictor import …" (Bug 3)
            from ml_core.admet_predictor import ADMETPredictor
            predictor = ADMETPredictor()
            profile   = predictor.predict(req.smiles)
            return predictor.to_dict(profile)
        except Exception as e:
            return {"error": str(e), "smiles": req.smiles}


# ── Quantum Circuit Info ─────────────────────────────────────────────────────

@router.get("/quantum/circuit", dependencies=[Depends(get_current_user), compute_rate_limit('circuit')])
def get_circuit_info(n_qubits: int = Query(4, ge=4, le=4), reps: int = Query(2, ge=1, le=4)):
    """Return VQE circuit metadata (qubit count, depth, parameter count)."""
    with compute_execution_slot('circuit'):
        try:
            # Fixed: was "from quantum.vqe_optimizer import …" (Bug 3)
            from quantum.vqe_optimizer import VQEOptimizer
            vqe     = VQEOptimizer(n_qubits=n_qubits, reps=reps)
            diagram = vqe.get_circuit_diagram()
            if not isinstance(diagram, str) or not diagram.strip():
                raise RuntimeError("Circuit diagram unavailable")
            return {
                "n_qubits":     n_qubits,
                "reps":         reps,
                "n_parameters": n_qubits * (reps + 1) * 2,
                "circuit_type": "EfficientSU2",
                "entanglement": "linear",
                "diagram":      diagram,
            }
        except Exception as e:
            from fastapi import HTTPException as _qdd_circuit_http_error
            raise _qdd_circuit_http_error(status_code=500, detail="Quantum circuit generation failed") from None


# ── Knowledge Graph Endpoints ─────────────────────────────────────────────────

@router.get("/graph/stats", dependencies=[Depends(get_current_user), compute_rate_limit('graph')])
def graph_stats():
    """Return Neo4j knowledge graph node/edge counts."""
    with compute_execution_slot('graph'):
        try:
            # Fixed: was "from data_storage.neo4j_manager import …" (Bug 3)
            from data_storage.neo4j_manager import Neo4jManager
            neo4j = Neo4jManager()
            stats = neo4j.get_graph_stats()
            neo4j.close()
            return stats
        except Exception as e:
            return {"error": str(e), "note": "Is Neo4j running? docker compose up -d neo4j"}


@router.get("/graph/drug/{drug_name}", dependencies=[Depends(get_current_user), compute_rate_limit('graph')])
def get_drug_targets(drug_name: str = Path(..., min_length=1, max_length=128)):
    """Return all protein targets for a drug from the knowledge graph."""
    with compute_execution_slot('graph'):
        try:
            from data_storage.neo4j_manager import Neo4jManager
            neo4j   = Neo4jManager()
            targets = neo4j.get_drug_targets(drug_name)
            neo4j.close()
            return {"drug": drug_name, "targets": targets}
        except Exception as e:
            return {"error": str(e)}


@router.post("/graph/repurpose", dependencies=[Depends(get_current_user), compute_rate_limit('graph')])
def repurpose_drug(req: RepurposeRequest):
    """Find drug repurposing candidates for a disease from the knowledge graph."""
    with compute_execution_slot('graph'):
        try:
            from data_storage.neo4j_manager import Neo4jManager
            neo4j      = Neo4jManager()
            candidates = neo4j.find_drug_repurposing_candidates(req.disease)
            neo4j.close()
            return {"disease": req.disease, "candidates": candidates}
        except Exception as e:
            return {"error": str(e)}


@router.get("/graph/path/{drug}/{disease}", dependencies=[Depends(get_current_user), compute_rate_limit('graph')])
def find_path(drug: str = Path(..., min_length=1, max_length=128), disease: str = Path(..., min_length=1, max_length=128)):
    """Find the shortest path between a drug and disease in the knowledge graph."""
    with compute_execution_slot('graph'):
        try:
            from data_storage.neo4j_manager import Neo4jManager
            neo4j = Neo4jManager()
            paths = neo4j.shortest_path(drug, disease)
            neo4j.close()
            return {"drug": drug, "disease": disease, "paths": paths}
        except Exception as e:
            return {"error": str(e)}


# ── CSV / JSON Report Export ──────────────────────────────────────────────────
# Fixed: PIPELINE_RUNS no longer exists (removed in v2 rewrite).
# Results are now read from PostgreSQL via PostgresManager. (Bug 4)

def _owned_report_run(run_id, user):
    from data_storage.postgres_manager import get_postgres_manager
    db = get_postgres_manager()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(404, detail="Run not found")
    check_run_ownership(run.submitted_by, user)
    return db, run


@router.get("/report/csv/{run_id}")
def export_csv(run_id: str, user: User = Depends(get_current_user)):
    import io, csv, json
    db, run = _owned_report_run(run_id, user)
    candidates = db.get_top_candidates(run_id, limit=100)
    fields = ["rank", "smiles", "overall_score", "binding_score", "docking_success",
              "docking_method", "docking_receptor_pdb_id", "drug_likeness", "toxicity_score",
              "solubility", "esol_raw", "source", "quantum_surrogate_eigenvalue",
              "quantum_energy_kind", "quantum_method", "provenance"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for c in candidates:
        row = {}
        for key in fields:
            value = c.get(key)
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                value = "'" + value
            row[key] = value
        writer.writerow(row)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=candidates_{run_id[:8]}.csv"})


@router.get("/report/json/{run_id}")
def export_json(run_id: str, user: User = Depends(get_current_user)):
    from data_storage.postgres_manager import result_snapshot
    db, run = _owned_report_run(run_id, user)
    snap = result_snapshot(run)
    return JSONResponse(content={
        "run_id": run_id, "drug": run.drug_name, "target": run.target_protein,
        "status": run.status.value if hasattr(run.status, "value") else run.status,
        "final_candidates": db.get_top_candidates(run_id, limit=100),
        "agent_logs": run.agent_logs or [],
        "quantum_results": snap.get("quantum_results", []),
        "quantum_selection": snap.get("quantum_selection", {}),
        "report": snap.get("report"),
    })


# ── Captum Atom Attribution ───────────────────────────────────────────────────

@router.post("/molecule/captum", dependencies=[require_researcher, compute_rate_limit('molecular')])
def captum_attribution(req: CaptumRequest):
    """Compute Captum Integrated Gradients atom-level attribution."""
    with compute_execution_slot('molecular'):
        try:
            # Fixed: was "from xai.captum_explainer import …" (Bug 3)
            from xai.captum_explainer import CaptumGNNExplainer
            explainer = CaptumGNNExplainer(model=None, target_property=req.property_name)
            return explainer.explain(req.smiles, req.property_name)
        except Exception as e:
            return {"error": str(e), "smiles": req.smiles}


@router.post("/molecule/captum/batch", dependencies=[require_researcher, compute_rate_limit('molecular')])
def captum_batch(req: SHAPRequest):   # SHAPRequest now defined above (Bug 5)
    """Compare atom attributions across a candidate set."""
    with compute_execution_slot('molecular'):
        try:
            from xai.captum_explainer import CaptumGNNExplainer
            explainer = CaptumGNNExplainer()
            return explainer.compare_atoms([req.smiles])
        except Exception as e:
            return {"error": str(e)}


# ── Node2Vec / Knowledge Graph ────────────────────────────────────────────────

@router.post("/graph/train_embeddings", dependencies=[require_admin, compute_rate_limit('training')])
def train_node2vec():
    """Train Node2Vec embeddings on the current Neo4j graph."""
    with compute_execution_slot('training'):
        try:
            # Fixed: was "from knowledge_graph…" (Bug 3)
            from knowledge_graph.graph_analytics import KnowledgeGraphAnalytics
            from data_storage.neo4j_manager      import Neo4jManager
            neo4j     = Neo4jManager()
            analytics = KnowledgeGraphAnalytics(neo4j_manager=neo4j)
            success   = analytics.train_embeddings()
            neo4j.close()
            return {"success": success, "stats": analytics.stats()}
        except Exception as e:
            return {"error": str(e)}


@router.get("/graph/similar/{drug_name}", dependencies=[Depends(get_current_user), compute_rate_limit('graph')])
def similar_drugs(drug_name: str = Path(..., min_length=1, max_length=128), top_k: int = Query(5, ge=1, le=25)):
    """Find drugs most similar to a given drug in Node2Vec embedding space."""
    with compute_execution_slot('graph'):
        try:
            from knowledge_graph.graph_analytics import KnowledgeGraphAnalytics
            analytics = KnowledgeGraphAnalytics()
            return {"drug": drug_name, "similar": analytics.similar_approved_drugs(drug_name, top_k)}
        except Exception as e:
            return {"error": str(e)}
