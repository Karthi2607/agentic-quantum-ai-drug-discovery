"""
FastAPI Application — Quantum-AI Drug Discovery Platform v2.1

Changes in this revision:
  - /health now delegates to health.checker (HealthChecker module)
  - WebSocket ACTIVE_WS replaced by Redis PubSubManager (multi-pod safe)
  - FAISSStore singleton loaded at startup via vector_store module
  - Rate limiter on /api/v1/pipeline/start via cache.redis_client
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from loguru import logger

from config import settings
from api.demo_mode import DEMO_MODE, demo_pipeline_run, stream_demo_events
from auth.routes import router as auth_router
from api.routes.extra import router as extra_router
from api.routes.health import router as health_router
from auth.rbac import get_current_user, require_researcher, require_admin, check_run_ownership, compute_rate_limit
from auth.rbac import compute_execution_slot
from auth.models import User
from data_storage.postgres_manager import get_postgres_manager, PipelineStatus, result_snapshot
from xai.report_generator import SHAPExplainer, ReportGenerator
from ml_core.gnn_model import PropertyPredictor


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.APP_NAME,
    version="2.1.0",
    description=(
        "Agentic Quantum-AI Drug Discovery — JWT auth, Arq background jobs, "
        "PostgreSQL persistence, Redis pub/sub, FAISS vector store, full health checks."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[*settings.CORS_ORIGINS, 'http://127.0.0.1:3000'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Retry-After"],
)

# Register routers
app.include_router(auth_router)      # /auth/*
app.include_router(health_router)    # /health, /health/live, /health/ready, /health/{service}
app.include_router(extra_router)     # /api/* legacy routes
from api.routes.docking_viewer import router as docking_viewer_router
app.include_router(docking_viewer_router)
from api.routes.model_attribution import router as model_attribution_router
app.include_router(model_attribution_router)



# ── Shared services ───────────────────────────────────────────────────────────

_db         = get_postgres_manager()
_predictor  = PropertyPredictor()
_shap       = SHAPExplainer()
_report_gen = ReportGenerator(output_dir=settings.REPORT_OUTPUT_DIR)


# ── Startup / Shutdown ────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    """
    Startup tasks — run once when the server process starts.
    1. Load FAISS index from disk into memory
    2. Verify Arq can connect to Redis (warn if not, don't fail)
    3. Ensure DB tables exist
    """
    logger.info("── App startup ────────────────────────────────────────")

    # 1. Load embedder + FAISS index (dimension must be decided together —
    #    get_faiss_store()'s dimension param only takes effect on the very
    #    first call, and this startup hook IS that first call in a running
    #    app, so it has to be the real embedder's dimension, not the
    #    768-default, or every later request-time get_faiss_store(dimension=
    #    embedder.dim) call would silently be ignored. See audit C-7.)
    try:
        from vector_store.faiss_store import get_faiss_store
        from rag.rag_pipeline import get_embedding_backend
        embedder = get_embedding_backend()
        store = get_faiss_store(dimension=embedder.dim)
        logger.info(f"FAISS: {store.total_vectors} vectors loaded (dim={embedder.dim})")
    except Exception as exc:
        logger.warning(f"FAISS load failed (non-fatal): {exc}")

    # 2. Ping Redis (Arq connectivity)
    try:
        from cache.redis_client import get_redis
        client = await get_redis()
        ok = await client.ping()
        logger.info(f"Redis: {'connected' if ok else 'UNREACHABLE — live submissions unavailable'}")
    except Exception as exc:
        logger.warning(f"Redis ping failed: {exc}")

    # 3. Ensure DB tables (idempotent)
    try:
        _db.create_tables()
    except Exception as exc:
        logger.error(f"DB table creation failed: {exc}")

    logger.info(f"── Startup complete ────────────────────────────────────")
    if DEMO_MODE:
        logger.warning("🎭 DEMO_MODE=true — pipeline returns pre-cached results instantly")


@app.on_event("shutdown")
async def shutdown():
    """Save FAISS index to disk on graceful shutdown."""
    try:
        from vector_store.faiss_store import get_faiss_store
        store = get_faiss_store()
        if store._dirty:
            store.save()
            logger.info("FAISS: dirty index saved on shutdown")
    except Exception as exc:
        logger.warning(f"FAISS save on shutdown failed: {exc}")


# ── Arq pool ──────────────────────────────────────────────────────────────────

_arq_pool = None


async def get_arq_pool():
    global _arq_pool
    if _arq_pool is None:
        try:
            from arq import create_pool
            from arq.connections import RedisSettings
            _arq_pool = await create_pool(RedisSettings(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                database=settings.REDIS_DB,
                password=settings.REDIS_PASSWORD or None,
            ))
        except Exception as exc:
            logger.warning(f"Arq pool unavailable: {exc}")
    return _arq_pool


# ── Request / Response models ─────────────────────────────────────────────────

class PipelineRequest(BaseModel):
    drug_name:      str
    target_protein: str
    disease:        str
    seed:           int = Field(default=42, strict=True, ge=0, le=4294967295)
    n_candidates:   int = 200

class PropertyRequest(BaseModel):
    smiles:           str = Field(..., min_length=1, max_length=512)
    return_shap:      bool = False
    with_uncertainty: bool = False

class FAISSAddRequest(BaseModel):
    texts:     list[str]
    metadatas: list[dict]


# ══════════════════════════════════════════════════════════════════════════════
# Root
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/", tags=["Info"])
def root():
    return {
        "name":      settings.APP_NAME,
        "version":   "2.1.0",
        "status":    "running",
        "demo_mode": DEMO_MODE,
        "docs":      "/docs",
        "health":    "/health",
        "auth":      "POST /auth/login",
    }


# ══════════════════════════════════════════════════════════════════════════════
# /api/v1  — versioned, JWT-protected routes
# ══════════════════════════════════════════════════════════════════════════════

# ── Pipeline ──────────────────────────────────────────────────────────────────

# Single API process only: serialize admission, not execution.
_PIPELINE_OUTSTANDING_LIMIT = 3
_pipeline_admission_lock = asyncio.Lock()

@app.post("/api/v1/pipeline/start", tags=["Pipeline v1"])
async def start_pipeline_v1(
    request: Request,
    req:     PipelineRequest,
    user:    User = require_researcher,
):
    """
    Start a drug discovery pipeline run.
    Rate limited to 5 starts per minute per user.
    Dispatched to Arq background worker.
    Pipeline state persisted to PostgreSQL — survives restarts.
    """
    async with _pipeline_admission_lock:
        # Rate limit: 5 starts / 60s per user
        from cache.redis_client import check_rate_limit
        allowed, count = await check_rate_limit(
            key=f"pipeline_start:{user.email}",
            limit=5,
            window_seconds=60,
        )
        if count == 0:
            raise HTTPException(status_code=503, detail="Pipeline rate limiter unavailable")
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit: max 5 pipeline starts per minute (current: {count})",
            )

        # Fail closed rather than execute an unbounded live workflow in the API.
        pool = await get_arq_pool()
        if pool is None:
            raise HTTPException(status_code=503, detail="Pipeline queue unavailable")
        try:
            queue_ready = await pool.ping()
        except Exception:
            queue_ready = False
        if not queue_ready:
            raise HTTPException(status_code=503, detail="Pipeline queue unavailable")

        # Arq queue includes the executing job in this deployment.
        from data_storage.postgres_manager import PipelineRun
        try:
            outstanding = await pool.zcard("arq:queue")
            with _db.session() as db:
                active = db.query(PipelineRun).filter(
                    PipelineRun.status.in_([PipelineStatus.PENDING, PipelineStatus.RUNNING])
                ).count()
        except Exception:
            raise HTTPException(status_code=503, detail="Pipeline admission state unavailable")
        if max(outstanding, active) >= _PIPELINE_OUTSTANDING_LIMIT:
            raise HTTPException(status_code=429, detail="Pipeline capacity reached; retry after an existing run finishes")

        run_id = str(uuid.uuid4())

        # Capture reproducibility metadata
        from reproducibility.tracker import ExperimentTracker
        tracker = ExperimentTracker(
            run_id=run_id,
            config={
                "drug_name":      req.drug_name,
                "target_protein": req.target_protein,
                "disease":        req.disease,
                "seed":           req.seed,
                "n_candidates":   req.n_candidates,
                "user":           user.email,
            },
        )
        tracker.set_seeds(req.seed)
        metadata = tracker.capture()
        metadata["generation_seed_requested"] = req.seed
        metadata["seed_scope"] = "request seed controls constrained molecular generation; actual docking and quantum settings are recorded separately"

        # Persist run to PostgreSQL
        _db.create_run(
            run_id=run_id,
            drug_name=req.drug_name,
            target_protein=req.target_protein,
            disease=req.disease,
            submitted_by=user.email,
            config=metadata,
        )

        # Mirror initial state to Redis for fast polling
        from cache.redis_client import get_pipeline_cache
        pc = get_pipeline_cache()
        try:
            await pc.set_status(run_id, "pending", layer=0)
        except Exception:
            # PostgreSQL is authoritative; cache mirroring is best effort.
            logger.warning(f"Pipeline {run_id}: initial cache mirror unavailable")

        # Submit only through the verified Arq queue.
        try:
            job = await pool.enqueue_job(
                "run_pipeline_task",
                run_id, req.drug_name, req.target_protein, req.disease, user.email,
                generation_seed=req.seed,
                _job_id=run_id,
            )
            if job is None:
                raise RuntimeError("Enqueue returned no job")
        except Exception:
            # A Redis timeout may occur AFTER committing the enqueue.
            # Never mark such a job failed or retry blindly; preserve its identity.
            logger.warning(f"Pipeline {run_id}: enqueue outcome uncertain; reconcile before retry")
            raise HTTPException(status_code=503, detail={
                "message": "Pipeline enqueue outcome uncertain; check run status before retrying",
                "run_id": run_id,
            })
        logger.info(f"Pipeline {run_id} enqueued by {user.email}")

        return {
            "run_id":          run_id,
            "status":          "queued",
            "submitted_by":    user.email,
            "ws_url":          f"/ws/pipeline/{run_id}",
            "reproducibility": {
                "seed":       req.seed,
                "git_commit": metadata.get("git_commit"),
            },
        }


@app.get("/api/v1/pipeline/{run_id}", tags=["Pipeline v1"])
async def get_pipeline_v1(run_id: str, user: User = Depends(get_current_user)):
    """
    Get pipeline status from Redis (fast) falling back to PostgreSQL.
    """
    run = _db.get_run(run_id)
    if not run:
        raise HTTPException(404, detail="Run not found")
    check_run_ownership(run.submitted_by, user)
    snapshot = result_snapshot(run)
    cached, live_logs = {}, []
    try:
        from cache.redis_client import get_pipeline_cache
        pc = get_pipeline_cache()
        cached = await pc.get_status(run_id) or {}
        live_logs = await pc.get_logs(run_id, last_n=10) or []
    except Exception as exc:
        logger.warning(f"Redis unavailable for status read: {exc}")
    persisted_logs = run.agent_logs or []
    logs = persisted_logs if run.status in (PipelineStatus.COMPLETED, PipelineStatus.FAILED) else (live_logs or persisted_logs)
    # Older corrected runs may only have the typed event in durable logs.
    event = next((l["data"] for l in reversed(logs)
                  if isinstance(l, dict) and isinstance(l.get("data"), dict)
                  and l["data"].get("quantum_schema") == "qdd_quantum_v2"), {})
    selection = {k: v for k, v in event.items() if k not in ("quantum_schema", "quantum_results")}
    return {
        **run.to_dict(),
        "current_layer": run.current_layer if run.status in (PipelineStatus.COMPLETED, PipelineStatus.FAILED) else cached.get("layer", run.current_layer),
        "recent_logs": logs[-10:],
        "agent_logs": persisted_logs or logs,
        "top_candidates": _db.get_top_candidates(run_id, limit=10),
        "quantum_results": snapshot.get("quantum_results", event.get("quantum_results", [])),
        "quantum_selection": snapshot.get("quantum_selection", selection),
        "report": snapshot.get("report"),
    }


@app.get("/api/v1/experiments", tags=["Experiment Library"])
def experiment_library_v1(page: int = 1, page_size: int = 12, q: str = "", target: str = "", status: str = "", sort: str = "newest", user: User = Depends(get_current_user)):
    """List only the authenticated account's saved experiments, without executing a run."""
    from api.experiment_library import list_experiments
    with _db.session() as db:
        try:
            return list_experiments(db, user.email, page, page_size, q, target, status, sort)
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid experiment library filters")


@app.get("/api/v1/pipeline", tags=["Pipeline v1"])
def list_pipelines_v1(limit: int = 50, user: User = Depends(get_current_user)):
    """List pipeline runs from PostgreSQL (newest first)."""
    from data_storage.postgres_manager import PipelineRun
    with _db.session() as db:
        runs = (
            db.query(PipelineRun)
            .filter_by(submitted_by=user.email)
            .order_by(PipelineRun.started_at.desc())
            .limit(max(1, min(limit, 100)))
            .all()
        )
    return [r.to_dict() for r in runs]


@app.post("/api/v1/pipeline/{run_id}/cancel", tags=["Pipeline v1"])
async def cancel_pipeline_v1(run_id: str, user: User = require_researcher):
    run = _db.get_run(run_id)
    if not run:
        raise HTTPException(404, detail="Run not found")
    check_run_ownership(run.submitted_by, user)
    if run.status not in (PipelineStatus.PENDING, PipelineStatus.RUNNING):
        raise HTTPException(409, detail="Run is already terminal")
    pool = await get_arq_pool()
    if pool:
        await pool.abort_job(run_id)
    if not _db.mark_cancelled(run_id, user.email):
        raise HTTPException(409, detail="Run became terminal before cancellation")
    return {"run_id": run_id, "status": "cancelled", "cancelled_by": user.email}


# ── Molecules ─────────────────────────────────────────────────────────────────

@app.post("/api/v1/molecule/properties", tags=["Molecules v1"], dependencies=[compute_rate_limit('molecular')])
def predict_properties_v1(req: PropertyRequest, user: User = Depends(get_current_user)):
    """
    Predict ADMET properties for a SMILES string.
    Optionally include MC Dropout uncertainty estimates.
    """
    with compute_execution_slot('molecular'):
        props = _predictor.predict(req.smiles)
        if req.with_uncertainty:
            from research.uncertainty import MCDropoutEstimator
            ue = MCDropoutEstimator(model=getattr(_predictor, "model", None))
            props["uncertainty"] = {
                prop: ue.predict_with_uncertainty(req.smiles, prop).__dict__
                for prop in ["drug_likeness", "bioavailability", "solubility"]
            }
        if req.return_shap:
            props["shap"] = _shap.explain(req.smiles)
        return props


# ── FAISS / Vector Store ──────────────────────────────────────────────────────

@app.get("/api/v1/vector-store/stats", tags=["Vector Store"])
def vector_store_stats(user: User = Depends(get_current_user)):
    """Return FAISS index statistics: vector count, size, sources."""
    from vector_store.faiss_store import get_faiss_store
    from rag.rag_pipeline import get_embedding_backend
    # Pass the real embedder's dimension so the singleton FAISSStore is
    # sized to match whatever vector_store_add() actually inserts (see C-7
    # below) — the store's dimension param only takes effect on the very
    # first get_faiss_store() call, so both endpoints must agree on it.
    dim = get_embedding_backend().dim
    return get_faiss_store(dimension=dim).stats()


@app.post("/api/v1/vector-store/add", tags=["Vector Store"])
def vector_store_add(req: FAISSAddRequest, user: User = require_researcher):
    """
    Add new text chunks to the FAISS index with metadata.
    Persists to disk immediately after adding.
    """
    from vector_store.faiss_store import get_faiss_store, VectorMetadata
    from rag.rag_pipeline import get_embedding_backend

    if len(req.texts) != len(req.metadatas):
        raise HTTPException(
            status_code=422,
            detail=f"texts ({len(req.texts)}) and metadatas ({len(req.metadatas)}) must have equal length",
        )

    # C-7: real embeddings, computed once and reused for both the store's
    # dimension and the vectors themselves — this used to insert
    # np.zeros(...) regardless of the input text, which made every stored
    # vector identical and silently broke similarity search for anything
    # added through this endpoint.
    embedder = get_embedding_backend()
    store    = get_faiss_store(dimension=embedder.dim)

    # Build metadata objects
    metas = []
    for i, (text, meta) in enumerate(zip(req.texts, req.metadatas)):
        metas.append(VectorMetadata(
            chunk_id=meta.get("chunk_id", f"manual_{uuid.uuid4().hex[:8]}"),
            text=text,
            title=meta.get("title"),
            doi=meta.get("doi"),
            source=meta.get("source", "manual"),
            publication_date=meta.get("publication_date"),
        ))

    embeddings = embedder.embed(req.texts)
    total = store.add(embeddings, metas, auto_save=True)
    return {
        "added": len(req.texts),
        "total_vectors": total,
        "embedding_backend": "sentence-transformers" if embedder.sbert else "tfidf-fallback",
    }


@app.post("/api/v1/vector-store/search", tags=["Vector Store"])
def vector_store_search(
    query:     str,
    top_k:     int  = 5,
    threshold: Optional[float] = None,
    user:      User = Depends(get_current_user),
):
    """Search the FAISS index. Returns ranked results with metadata."""
    from vector_store.faiss_store import get_faiss_store
    from rag.rag_pipeline import get_embedding_backend

    embedder = get_embedding_backend()
    store    = get_faiss_store(dimension=embedder.dim)
    if store.total_vectors == 0:
        return {"results": [], "total_vectors": 0}

    # C-7: real query embedding (previously np.zeros — every search would
    # have returned whatever vectors happened to sit closest to the origin,
    # regardless of the query text, which isn't similarity search at all).
    q_vec = embedder.embed_one(query)
    results = store.search(q_vec, top_k=top_k, score_threshold=threshold)
    return {
        "query":         query,
        "total_vectors": store.total_vectors,
        "results":       [r.to_dict() for r in results],
    }


# ── Research ──────────────────────────────────────────────────────────────────

@app.post("/api/v1/research/uncertainty", tags=["Research"])
def estimate_uncertainty(
    smiles_list:   list[str],
    property_name: str = "drug_likeness",
    n_samples:     int = 30,
    user:          User = require_researcher,
):
    from research.uncertainty import MCDropoutEstimator
    estimator = MCDropoutEstimator(
        model=getattr(_predictor, "model", None),
        n_samples=n_samples,
    )
    results = estimator.predict_batch_with_uncertainty(smiles_list, property_name)
    return [r.__dict__ for r in results]


@app.post("/api/v1/research/ablation", tags=["Research"])
async def run_ablation(
    drug_name:      str,
    target_protein: str,
    disease:        str       = "NSCLC",
    seeds:          list[int] = None,
    user:           User      = require_admin,
):
    from research.ablation import AblationStudyRunner
    runner = AblationStudyRunner()
    report = await runner.run(
        drug_name=drug_name, target_protein=target_protein,
        disease=disease, seeds=seeds or [42, 123, 456],
    )
    return report.to_dict()


@app.post("/api/v1/research/benchmark", tags=["Research"])
def run_benchmark(
    method_scores:   list[float],
    baseline_scores: dict[str, list[float]],
    method_name:     str  = "Quantum-AI Pipeline",
    user:            User = require_researcher,
):
    from research.statistical import StatisticalAnalyzer
    report = StatisticalAnalyzer(n_bootstrap=10_000).benchmark(
        method_scores, baseline_scores, method_name
    )
    return report.to_dict()


@app.post("/api/v1/research/active_learning", tags=["Research"])
async def start_active_learning(
    smiles_list:   list[str],
    target_pdb_id: str,
    strategy:      str = "uncertainty",
    n_rounds:      int = 5,
    query_budget:  int = 10,
    user:          User = require_researcher,
):
    from research.active_learning import ActiveLearner
    candidates = [{"smiles": s} for s in smiles_list]
    learner    = ActiveLearner(query_budget=query_budget, n_rounds=n_rounds)
    history    = await learner.run(candidates, target_pdb_id, strategy=strategy)
    return {"n_rounds": len(history), "summary": learner.summary(),
            "history": [{"round": r.round_number, "n_queried": r.n_queried,
                         "mean_uncertainty": r.mean_uncertainty,
                         "best_docking": min(r.docking_scores.values()) if r.docking_scores else None}
                        for r in history]}


# ── Backward-compatible legacy routes (DEMO_MODE only — see C-6) ───────────────
#
# These routes were previously reachable with NO authentication at all —
# audit finding C-6. The frontend now authenticates and talks to the
# JWT-protected /api/v1/pipeline/* routes instead (see auth-aware client
# in frontend/src/api/client.js and the Login screen in App entry point).
# These legacy routes are kept only so DEMO_MODE deployments (public demo
# instances with no real user accounts) keep working, and are otherwise
# disabled — never silently left open.

def require_demo_mode() -> None:
    """FastAPI dependency: 403s any legacy route when DEMO_MODE is off."""
    if not DEMO_MODE:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "This legacy endpoint is disabled outside DEMO_MODE. "
                "Use the authenticated /api/v1/pipeline/* routes instead."
            ),
        )


@app.post("/api/pipeline/start", tags=["Pipeline (legacy)"], dependencies=[Depends(require_demo_mode)])
async def start_pipeline_legacy(req: PipelineRequest):
    run_id = str(uuid.uuid4())

    # ── Demo mode: skip heavy computation, return instantly ───────────────────
    if DEMO_MODE:
        result = await demo_pipeline_run(run_id, req.drug_name, req.target_protein)
        _db.create_run(run_id=run_id, drug_name=req.drug_name,
                       target_protein=req.target_protein, config={"demo": True})
        from data_storage.postgres_manager import PipelineStatus
        _db.update_run(run_id, status=PipelineStatus.COMPLETED, current_layer=8,
                       agent_logs=result["agent_logs"])
        for i, c in enumerate(result["top_candidates"]):
            _db.save_candidate({**c, "run_id": run_id})
        return {"run_id": run_id, "status": "completed", "demo_mode": True}

    _db.create_run(run_id=run_id, drug_name=req.drug_name,
                   target_protein=req.target_protein, config={})
    from workers.tasks import run_pipeline_task
    asyncio.create_task(
        run_pipeline_task({}, run_id, req.drug_name,
                         req.target_protein, req.disease, "anonymous", generation_seed=req.seed)
    )
    return {"run_id": run_id, "status": "queued"}


@app.get("/api/pipeline/{run_id}", tags=["Pipeline (legacy)"], dependencies=[Depends(require_demo_mode)])
def get_pipeline_legacy(run_id: str):
    run = _db.get_run(run_id)
    if not run or not (run.config or {}).get("demo") or run.submitted_by:
        raise HTTPException(404)
    return {
        "run_id": run.run_id, "status": run.status,
        "drug": run.drug_name, "target": run.target_protein,
        "final_candidates": _db.get_top_candidates(run_id, 5),
    }


@app.get("/api/pipeline", tags=["Pipeline (legacy)"], dependencies=[Depends(require_demo_mode)])
def list_runs_legacy():
    from data_storage.postgres_manager import PipelineRun
    with _db.session() as db:
        runs = (db.query(PipelineRun).filter(PipelineRun.config["demo"].as_boolean() == True)
                .filter(PipelineRun.submitted_by == "").order_by(PipelineRun.started_at.desc()).limit(50).all())
    return [{"run_id": r.run_id, "status": r.status, "drug": r.drug_name} for r in runs]


@app.post("/api/molecule/properties", tags=["Molecules (legacy)"], dependencies=[require_researcher, compute_rate_limit('molecular')])
def predict_properties_legacy(req: PropertyRequest):
    with compute_execution_slot('molecular'):
        return _predictor.predict(req.smiles)


@app.post("/api/molecule/explain", tags=["Molecules (legacy)"], dependencies=[require_researcher, compute_rate_limit('molecular')])
def explain_legacy(req: PropertyRequest):
    with compute_execution_slot('molecular'):
        return _shap.explain(req.smiles)


# ── WebSocket — powered by Redis PubSub ───────────────────────────────────────

from api.ws_security import install_websocket_routes
from auth.rbac import authorize_session_claims
from auth.jwt_handler import decode_access_token
from jose import JWTError
from cache.redis_client import PubSubManager, get_pool

async def _ws_redis_client():
    from redis.asyncio import Redis
    return Redis(connection_pool=await get_pool())

install_websocket_routes(
    app, db=_db, authorize_session=authorize_session_claims, decode_access=decode_access_token,
    jwt_error=JWTError, check_ownership=check_run_ownership,
    configured_origins=[*settings.CORS_ORIGINS, 'http://127.0.0.1:3000'],
    redis_client=_ws_redis_client, subscribe=PubSubManager.subscribe,
    demo_stream=stream_demo_events if DEMO_MODE else None,
)


# ── Report download endpoints ─────────────────────────────────────────────────

@app.get("/api/pipeline/{run_id}/report", tags=["Reports"])
def download_report(run_id: str, format: str = "pdf", user: User = Depends(get_current_user)):
    """
    Download the PDF or DOCX report for a completed run.
    ?format=pdf  (default)
    ?format=docx
    """
    import os
    from fastapi.responses import FileResponse

    run = _db.get_run(run_id)
    if not run:
        raise HTTPException(404, detail=f"Run '{run_id}' not found")
    check_run_ownership(run.submitted_by, user)
    if format not in ("pdf", "docx"):
        raise HTTPException(422, detail="Unsupported report format")
    if run.status != "completed":
        raise HTTPException(409, detail="Report not yet available")

    snapshot = result_snapshot(run)
    if not isinstance(snapshot.get("report"), dict) or not snapshot["report"]:
        raise HTTPException(409, detail="Complete scientific report unavailable for this historical run; use JSON/CSV export")
    report_data = {
        **snapshot["report"],
        "final_candidates": _db.get_top_candidates(run_id, 10),
        "quantum_results": snapshot.get("quantum_results", []),
        "quantum_selection": snapshot.get("quantum_selection", {}),
    }

    if format == "docx":
        path = _report_gen.generate_docx(report_data)
        if not path:
            raise HTTPException(500, detail="DOCX generation failed; see server diagnostics")
        return FileResponse(path, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           filename=f"report_{run_id[:8]}.docx")
    else:
        path = _report_gen.generate_pdf(report_data)
        if not path:
            raise HTTPException(500, detail="PDF generation failed; see server diagnostics")
        return FileResponse(path, media_type="application/pdf",
                           filename=f"report_{run_id[:8]}.pdf")


# Dedicated process-local Prometheus registry and cached health collection.
from api.observability import install_observability
install_observability(app)
