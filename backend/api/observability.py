"""Process-local Prometheus metrics; no secrets, raw URL paths or run IDs in labels.

Scrapes read an in-memory snapshot, never initiate dependency I/O. Health refresh
is managed by FastAPI startup/shutdown. Intended for the current single API
process; do not interpret worker execution or multi-process totals from this.
"""
from __future__ import annotations

import asyncio
import math
import time
from datetime import datetime, timezone

from fastapi import Response
from loguru import logger
from prometheus_client import (
    CollectorRegistry, Counter, Histogram, Gauge, CONTENT_TYPE_LATEST,
    generate_latest, ProcessCollector, PlatformCollector, GCCollector,
)
from prometheus_client.core import GaugeMetricFamily
from health.checker import get_health_checker

_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE", "CONNECT"}
_STATUSES = ("pending", "running", "completed", "failed")
_SERVICES = ("postgres", "neo4j", "redis", "mlflow", "faiss", "rag", "quantum")


class SnapshotCollector:
    def __init__(self, checker):
        self.checker = checker

    def collect(self):
        report = self.checker.latest_report
        yield GaugeMetricFamily("qdd_health_report_available", "Whether a completed health report exists", value=float(report is not None))
        if report is None:
            yield GaugeMetricFamily("qdd_health_report_fresh", "Whether the report is recent enough to use", value=0)
            return
        stamp = datetime.fromisoformat(report.timestamp).replace(tzinfo=timezone.utc).timestamp()
        age = max(0.0, time.time() - stamp)
        fresh = age <= 2 * self.checker.cache_ttl + self.checker.timeout_per_check
        yield GaugeMetricFamily("qdd_health_report_timestamp_seconds", "Unix time of the last completed health report", value=stamp)
        yield GaugeMetricFamily("qdd_health_report_age_seconds", "Age of cached report", value=age)
        yield GaugeMetricFamily("qdd_health_report_fresh", "Whether the report is recent enough to use", value=float(fresh))
        if not fresh:
            return  # stale dependency values must not look current
        up = GaugeMetricFamily("qdd_service_up", "Last completed dependency probe result", labels=["service"])
        latency = GaugeMetricFamily("qdd_service_probe_duration_seconds", "Elapsed probe duration including dependency calls", labels=["service"])
        knowledge = GaugeMetricFamily("qdd_knowledge_items", "Observed knowledge store size, not retrieval readiness", labels=["store"])
        for name in _SERVICES:
            svc = report.services.get(name)
            if svc is None:
                continue
            up.add_metric([name], int(svc.ok))
            if svc.latency_ms is not None and math.isfinite(svc.latency_ms) and svc.latency_ms >= 0:
                latency.add_metric([name], svc.latency_ms / 1000)
            if name in ("neo4j", "faiss") and svc.ok and svc.knowledge_count is not None:
                knowledge.add_metric([name], svc.knowledge_count)
        yield up
        yield latency
        yield knowledge
        pg = report.services.get("postgres")
        if pg is not None and pg.ok and pg.run_counts is not None:
            counts = {str(k).rsplit(".", 1)[-1].lower(): v for k, v in pg.run_counts.items()}
            runs = GaugeMetricFamily("qdd_pipeline_runs", "Persisted database rows by status, not active worker jobs", labels=["status"])
            for status in _STATUSES:
                runs.add_metric([status], counts.get(status, 0))
            yield runs


class HttpMetricsMiddleware:
    def __init__(self, app, requests, duration, inflight):
        self.app, self.requests, self.duration, self.inflight = app, requests, duration, inflight

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") == "/metrics":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = 500
        self.inflight.inc()

        async def observe_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, observe_send)
        finally:
            # Starlette/FastAPI assign the matched route to the scope. Never
            # fall back to request.url.path or user-controlled identifiers.
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            method = scope.get("method", "OTHER")
            method = method if method in _METHODS else "OTHER"
            code = str(status) if 100 <= status <= 599 else "unknown"
            self.inflight.dec()
            self.requests.labels(method, route, code).inc()
            self.duration.labels(method, route).observe(time.perf_counter() - started)


def install_observability(app):
    """Register once per FastAPI app; does not change any existing routes/auth."""
    if getattr(app.state, "qdd_observability_installed", False):
        return
    checker = get_health_checker()
    registry = CollectorRegistry()
    ProcessCollector(registry=registry)
    PlatformCollector(registry=registry)
    GCCollector(registry=registry)
    requests = Counter("qdd_http_requests_total", "Completed HTTP requests by route template and status", ["method", "route", "status"], registry=registry)
    duration = Histogram("qdd_http_request_duration_seconds", "HTTP request duration including response body", ["method", "route"], registry=registry)
    inflight = Gauge("qdd_http_requests_in_progress", "HTTP requests currently in progress", registry=registry)
    registry.register(SnapshotCollector(checker))
    app.add_middleware(HttpMetricsMiddleware, requests=requests, duration=duration, inflight=inflight)

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return Response(content=generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST, "Cache-Control": "no-store"})

    async def refresh_loop():
        while True:
            try:
                await checker.run_all()
            except Exception as exc:
                logger.warning(f"Health metrics refresh failed: {type(exc).__name__}")
            await asyncio.sleep(max(1, checker.cache_ttl))

    async def start():
        task = getattr(app.state, "qdd_health_refresh_task", None)
        if task is None or task.done():
            app.state.qdd_health_refresh_task = asyncio.create_task(refresh_loop())

    async def stop():
        task = getattr(app.state, "qdd_health_refresh_task", None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            app.state.qdd_health_refresh_task = None

    # main.py installs after existing startup handlers, so FAISS is initialized first.
    app.add_event_handler("startup", start)
    app.add_event_handler("shutdown", stop)
    app.state.qdd_observability_installed = True
    app.state.qdd_metrics_registry = registry
