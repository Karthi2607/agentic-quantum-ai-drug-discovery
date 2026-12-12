"""
Arq Worker — Redis-backed async task queue worker.

Run with:    python -m workers.worker
Or via Docker: command: python -m workers.worker (see docker-compose.yml)

WorkerSettings defines:
  - Which functions are available as tasks
  - Redis connection pool settings
  - Job timeout, retry, health-check intervals
"""
from __future__ import annotations

import sys
import os
from loguru import logger
from arq import run_worker
from arq.connections import RedisSettings

from config import settings
from workers.tasks import run_pipeline_task, run_docking_task, run_quantum_task


async def startup(ctx: dict) -> None:
    """Called once when the worker process starts."""
    logger.info("Arq worker starting up...")
    logger.info(f"Redis: {settings.REDIS_HOST}:{settings.REDIS_PORT}")
    logger.info(f"Functions registered: run_pipeline_task, run_docking_task, run_quantum_task")


async def shutdown(ctx: dict) -> None:
    """Called once when the worker process shuts down."""
    logger.info("Arq worker shutting down cleanly.")


class WorkerSettings:
    """
    Arq WorkerSettings — all configuration for the background worker.
    https://arq-docs.helpmanual.io/
    """
    queue_name = "arq:queue"
    # Serialize heavy Arq jobs in this single-worker deployment.
    max_jobs = 1

    # ── Task functions ─────────────────────────────────────────────────────────
    functions = [
        run_pipeline_task,   # full 7-agent drug discovery pipeline
        run_docking_task,    # AutoDock Vina docking
        run_quantum_task,    # QAOA warm-start optimisation
    ]

    # ── Lifecycle hooks ────────────────────────────────────────────────────────
    on_startup  = startup
    on_shutdown = shutdown

    # ── Redis connection ───────────────────────────────────────────────────────
    redis_settings = RedisSettings(
        host=settings.REDIS_HOST,
        port=settings.REDIS_PORT,
        database=settings.REDIS_DB,
        password=settings.REDIS_PASSWORD or None,
    )

    # ── Timeouts and retries ───────────────────────────────────────────────────
    # Pipeline can take 10–20 min for large candidate sets
    job_timeout     = 1800    # 30 minutes max per job
    max_tries       = 2       # retry once on failure (docking transient errors)
    keep_result     = 3600    # keep job results in Redis for 1 hour
    poll_delay      = 0.5     # seconds between queue polls
    health_check_interval = 60  # seconds between worker health pings


if __name__ == "__main__":
    logger.info("Starting Arq background worker...")
    run_worker(WorkerSettings)
