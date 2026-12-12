"""
Health Routes — dedicated /health/* endpoints.

GET  /health                → full probe of all services (cached 30s)
GET  /health/{service}      → re-probe a single service (bypasses cache)
GET  /health/live           → liveness: is the process running? (always 200)
GET  /health/ready          → readiness: are critical services up? (200 or 503)
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response
from loguru import logger

from health.checker import get_health_checker

router = APIRouter(prefix="/health", tags=["Health"])

VALID_SERVICES = {"postgres", "neo4j", "redis", "mlflow", "faiss", "rag", "quantum"}


@router.get("", summary="Full health check — all services")
async def health_all(force: bool = False):
    """
    Run probes on all backend services concurrently.
    Results are cached for 30 seconds. Pass ?force=true to bypass cache.

    Returns 200 for healthy/degraded, 503 if any critical service is down.
    Critical services: postgres, redis.
    """
    checker = get_health_checker()
    report  = await checker.run_all(force=force)
    status_code = report.to_http_status()
    return Response(
        content=__import__("json").dumps(report.to_dict()),
        status_code=status_code,
        media_type="application/json",
    )


@router.get("/live", summary="Liveness probe")
def health_live():
    """
    Kubernetes liveness probe — always returns 200 if the process is alive.
    Does NOT check external services.
    """
    return {"status": "alive"}


@router.get("/ready", summary="Readiness probe")
async def health_ready():
    """
    Kubernetes readiness probe.
    Returns 200 only if PostgreSQL and Redis are both healthy.
    Used by load-balancers to decide whether to route traffic here.
    """
    checker  = get_health_checker()
    report   = await checker.run_all()

    pg_ok    = report.services.get("postgres")
    redis_ok = report.services.get("redis")

    critical_ok = (
        pg_ok    is not None and pg_ok.ok and
        redis_ok is not None and redis_ok.ok
    )

    if not critical_ok:
        failed = [
            name for name in ("postgres", "redis")
            if not (report.services.get(name) and report.services[name].ok)
        ]
        raise HTTPException(
            status_code=503,
            detail=f"Not ready — critical services down: {failed}",
        )

    return {
        "status":   "ready",
        "postgres": pg_ok.to_dict() if pg_ok else None,
        "redis":    redis_ok.to_dict() if redis_ok else None,
    }


@router.get("/{service}", summary="Single-service health probe")
async def health_single(service: str):
    """
    Re-probe a single named service, bypassing the 30-second cache.
    Useful for targeted debugging without triggering all probes.

    Valid service names: postgres, neo4j, redis, mlflow, faiss, rag, quantum
    """
    if service not in VALID_SERVICES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown service '{service}'. Valid: {sorted(VALID_SERVICES)}",
        )

    checker = get_health_checker()
    status  = await checker.run_single(service)

    status_code = 200 if status.ok else 503
    return Response(
        content=__import__("json").dumps({service: status.to_dict()}),
        status_code=status_code,
        media_type="application/json",
    )
