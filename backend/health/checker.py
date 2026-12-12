"""
Dedicated Health Check Module.

Performs connectivity/readiness probes (not scientific validation):
  ┌─────────────────┬────────────────────────────────────────────────────┐
  │ Service         │ Probe                                              │
  ├─────────────────┼────────────────────────────────────────────────────┤
  │ PostgreSQL      │ SELECT 1 query with measured latency               │
  │ Neo4j           │ driver.verify_connectivity() + node count          │
  │ Redis           │ PING plus write/read latency                         │
  │ MLflow          │ HTTP GET /health with timeout                      │
  │ FAISS index     │ file exists + loadable + vector count              │
  │ RAG pipeline    │ cached pipeline construction; no inference                │
  │ Quantum backend │ AerSimulator instantiates + small circuit runs     │
  └─────────────────┴────────────────────────────────────────────────────┘

Returns a HealthReport with per-service ServiceStatus objects.
Results are cached for 30 seconds to avoid hammering services.

Usage:
    checker = HealthChecker()
    report = await checker.run_all()
    print(report.to_dict())

    # Used in the /health endpoint:
    @app.get("/health")
    async def health():
        return (await get_health_checker().run_all()).to_dict()
"""
from __future__ import annotations

import asyncio
import uuid
from functools import lru_cache
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from loguru import logger


# ── Per-service result ─────────────────────────────────────────────────────────

@dataclass
class ServiceStatus:
    name:          str
    ok:            bool
    latency_ms:    Optional[float]  = None    # round-trip time where measurable
    detail:        Optional[str]    = None    # e.g. "42,381 vectors loaded"
    error:         Optional[str]    = None    # first line of exception if failed
    checked_at:    str              = field(default_factory=lambda: datetime.utcnow().isoformat())

    run_counts: Optional[dict[str, int]] = None
    knowledge_count: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "ok":         self.ok,
            "latency_ms": self.latency_ms,
            "detail":     self.detail,
            "error":      self.error,
            "checked_at": self.checked_at,
        }


# ── Full health report ─────────────────────────────────────────────────────────

@dataclass
class HealthReport:
    services:   dict[str, ServiceStatus]
    overall:    str       # "healthy" | "degraded" | "unhealthy"
    timestamp:  str       = field(default_factory=lambda: datetime.utcnow().isoformat())

    # Services whose failure marks the whole platform as "unhealthy"
    CRITICAL = {"postgres", "redis"}

    @classmethod
    def _compute_overall(cls, services: dict[str, ServiceStatus]) -> str:
        failed = {n for n, s in services.items() if not s.ok}
        if failed & cls.CRITICAL:
            return "unhealthy"     # critical service down
        if failed:
            return "degraded"      # non-critical service down
        return "healthy"

    def to_dict(self) -> dict:
        return {
            "status":    self.overall,
            "timestamp": self.timestamp,
            "services":  {name: svc.to_dict() for name, svc in self.services.items()},
        }

    def to_http_status(self) -> int:
        return 200 if self.overall in ("healthy", "degraded") else 503


# ── Individual probes ──────────────────────────────────────────────────────────

def _failure(name: str, exc: Exception) -> ServiceStatus:
    # Avoid exposing credentials, connection strings or arbitrary exception text.
    return ServiceStatus(name=name, ok=False, error=type(exc).__name__)


def _elapsed(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _postgres_sync() -> ServiceStatus:
    t0 = time.perf_counter()
    from data_storage.postgres_manager import get_postgres_manager
    import sqlalchemy
    db = get_postgres_manager()
    with db.session() as sess:
        sess.execute(sqlalchemy.text("SELECT 1"))
    stats = db.get_run_stats()
    return ServiceStatus("postgres", True, _elapsed(t0),
                         f"runs by status: {stats}", run_counts=stats)


def _neo4j_sync() -> ServiceStatus:
    t0 = time.perf_counter()
    from data_storage.neo4j_manager import Neo4jManager
    neo4j = Neo4jManager()
    try:
        neo4j.driver.verify_connectivity()
        with neo4j.driver.session() as sess:
            count = int(sess.run("MATCH (n) RETURN count(n) AS cnt").single()["cnt"])
    finally:
        neo4j.close()
    return ServiceStatus("neo4j", True, _elapsed(t0),
                         f"{count} nodes in graph", knowledge_count=count)


async def _check_redis() -> ServiceStatus:
    t0 = time.perf_counter()
    from cache.redis_client import get_redis
    client = await get_redis()
    if not await client.ping():
        return ServiceStatus("redis", False, _elapsed(t0), error="PING failed")
    # Unique probe key avoids cross-process collisions; TTL cleans up on failure.
    token = uuid.uuid4().hex
    key = f"health:probe:{token}"
    await client.set(key, {"token": token}, ttl=10)
    val = await client.get(key)
    if val != {"token": token}:
        return ServiceStatus("redis", False, _elapsed(t0), error="Read-back mismatch")
    return ServiceStatus("redis", True, _elapsed(t0), "PING + write/read probe passed")


def _mlflow_sync() -> ServiceStatus:
    t0 = time.perf_counter()
    import httpx
    from config import settings
    resp = httpx.get(f"{settings.MLFLOW_TRACKING_URI.rstrip('/')}/health", timeout=4)
    ok = resp.status_code == 200
    return ServiceStatus("mlflow", ok, _elapsed(t0), f"HTTP {resp.status_code}",
                         None if ok else f"Unexpected status {resp.status_code}")


def _faiss_sync() -> ServiceStatus:
    t0 = time.perf_counter()
    from vector_store.faiss_store import get_faiss_store
    store = get_faiss_store()
    ok, msg = store.is_healthy()
    stats = store.stats()
    count = int(stats["total_vectors"])
    return ServiceStatus("faiss", ok, _elapsed(t0),
                         f"{count} vectors, {stats['index_file_kb']} KB on disk, sources={stats['sources']}",
                         None if ok else msg, knowledge_count=count)


@lru_cache(maxsize=1)
def _rag_probe_instance():
    # Reuse the successfully constructed readiness instance. Failed initialization
    # is not cached. This is not a test of embedding or retrieval inference.
    from rag.rag_pipeline import RAGPipeline
    return RAGPipeline()


def _rag_sync() -> ServiceStatus:
    t0 = time.perf_counter()
    _rag_probe_instance()
    return ServiceStatus("rag", True, _elapsed(t0),
                         "pipeline initialized (cached readiness instance; inference not tested)")


def _quantum_sync() -> ServiceStatus:
    t0 = time.perf_counter()
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    counts = dict(AerSimulator().run(qc, shots=64, seed_simulator=42).result().get_counts())
    ok = set(counts) == {"00", "11"} and sum(counts.values()) == 64 and min(counts.values()) > 0
    return ServiceStatus("quantum", ok, _elapsed(t0),
                         f"AerSimulator Bell state counts: {counts}",
                         None if ok else "Unexpected Bell-state measurement distribution")


async def _check_postgres():
    return await asyncio.to_thread(_postgres_sync)


async def _check_neo4j():
    return await asyncio.to_thread(_neo4j_sync)


async def _check_mlflow():
    return await asyncio.to_thread(_mlflow_sync)


async def _check_faiss():
    return await asyncio.to_thread(_faiss_sync)


async def _check_rag():
    return await asyncio.to_thread(_rag_sync)


async def _check_quantum():
    return await asyncio.to_thread(_quantum_sync)


# ── Health Checker ─────────────────────────────────────────────────────────────

def _probes():
    return {"postgres": _check_postgres, "neo4j": _check_neo4j,
            "redis": _check_redis, "mlflow": _check_mlflow,
            "faiss": _check_faiss, "rag": _check_rag, "quantum": _check_quantum}


class HealthChecker:
    """Concurrent probes with a shared refresh and at most one outstanding task per service.

    A timeout bounds the caller's wait, not the lifetime of a blocking library
    call. Retain the task after timeout to prevent unbounded duplicate threads.
    This singleton is intended for one asyncio event loop per server process.
    """
    def __init__(self, cache_ttl: int = 30, timeout_per_check: float = 8.0):
        self.cache_ttl = cache_ttl
        self.timeout_per_check = timeout_per_check
        self._last_report: Optional[HealthReport] = None
        self._last_check_time = 0.0
        self._refresh_task: Optional[asyncio.Task] = None
        self._inflight: dict[str, asyncio.Task] = {}

    @property
    def latest_report(self) -> Optional[HealthReport]:
        return self._last_report

    async def _execute(self, probe_fn, name):
        try:
            return await probe_fn()
        except Exception as exc:
            return _failure(name, exc)

    async def _run_probe(self, probe_fn, name: str) -> ServiceStatus:
        task = self._inflight.get(name)
        if task is None or task.done():
            task = asyncio.create_task(self._execute(probe_fn, name))
            self._inflight[name] = task
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=self.timeout_per_check)
        except asyncio.TimeoutError:
            return ServiceStatus(name=name, ok=False,
                                 error=f"Probe timed out after {self.timeout_per_check}s")

    async def _refresh(self) -> HealthReport:
        probes = _probes()
        results = await asyncio.gather(*(self._run_probe(fn, name) for name, fn in probes.items()))
        services = dict(zip(probes, results))
        report = HealthReport(services, HealthReport._compute_overall(services))
        self._last_report = report
        self._last_check_time = time.monotonic()
        failed = [name for name, svc in services.items() if not svc.ok]
        if failed:
            logger.warning(f"Health check {report.overall.upper()}: failed={failed}")
        else:
            logger.debug("Health check: all services OK")
        return report

    async def run_all(self, force: bool = False) -> HealthReport:
        task = self._refresh_task
        if task is not None and not task.done():
            return await asyncio.shield(task)
        if not force and self._last_report is not None and time.monotonic() - self._last_check_time < self.cache_ttl:
            return self._last_report
        self._refresh_task = asyncio.create_task(self._refresh())
        return await asyncio.shield(self._refresh_task)

    async def run_single(self, service: str) -> ServiceStatus:
        probe_map = _probes()
        fn = probe_map.get(service)
        if fn is None:
            return ServiceStatus(name=service, ok=False,
                                 error=f"Unknown service '{service}'. Valid: {list(probe_map)}")
        return await self._run_probe(fn, service)


_checker: Optional[HealthChecker] = None


def get_health_checker() -> HealthChecker:
    global _checker
    if _checker is None:
        _checker = HealthChecker(cache_ttl=30, timeout_per_check=8.0)
    return _checker
