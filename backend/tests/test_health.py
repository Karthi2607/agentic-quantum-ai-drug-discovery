"""Tests for the dedicated health check module."""
import pytest
from unittest.mock import patch, AsyncMock
from health.checker import HealthChecker, HealthReport, ServiceStatus


class TestHealthReport:
    def _report(self, statuses: dict) -> HealthReport:
        services = {n: ServiceStatus(name=n, ok=ok) for n, ok in statuses.items()}
        return HealthReport(services=services, overall=HealthReport._compute_overall(services))

    def test_all_ok_healthy(self):
        r = self._report({"postgres": True, "redis": True, "neo4j": True})
        assert r.overall == "healthy"
        assert r.to_http_status() == 200

    def test_noncritical_down_degraded(self):
        r = self._report({"postgres": True, "redis": True, "neo4j": False, "mlflow": False})
        assert r.overall == "degraded"
        assert r.to_http_status() == 200

    def test_critical_postgres_down_unhealthy(self):
        r = self._report({"postgres": False, "redis": True})
        assert r.overall == "unhealthy"
        assert r.to_http_status() == 503

    def test_critical_redis_down_unhealthy(self):
        r = self._report({"postgres": True, "redis": False})
        assert r.overall == "unhealthy"

    def test_to_dict_keys(self):
        r = self._report({"postgres": True})
        d = r.to_dict()
        assert {"status", "timestamp", "services"} <= d.keys()


class TestHealthChecker:

    @pytest.mark.asyncio
    async def test_run_all_returns_all_services(self):
        checker = HealthChecker(cache_ttl=0)
        ok_probe = AsyncMock(return_value=ServiceStatus(name="x", ok=True))
        patches = {svc: ok_probe for svc in
                   ["_check_postgres","_check_neo4j","_check_redis",
                    "_check_mlflow","_check_faiss","_check_rag","_check_quantum"]}
        with patch.multiple("health.checker", **patches):
            report = await checker.run_all(force=True)
        assert len(report.services) == 7

    @pytest.mark.asyncio
    async def test_cache_returns_same_object(self):
        checker  = HealthChecker(cache_ttl=60)
        ok_probe = AsyncMock(return_value=ServiceStatus(name="x", ok=True))
        patches  = {svc: ok_probe for svc in
                    ["_check_postgres","_check_neo4j","_check_redis",
                     "_check_mlflow","_check_faiss","_check_rag","_check_quantum"]}
        with patch.multiple("health.checker", **patches):
            r1 = await checker.run_all(force=True)
            r2 = await checker.run_all(force=False)
        assert r1 is r2

    @pytest.mark.asyncio
    async def test_timeout_marks_service_down(self):
        checker = HealthChecker(cache_ttl=0, timeout_per_check=0.01)
        async def slow():
            import asyncio; await asyncio.sleep(10)
        status = await checker._run_probe(slow, "slow_svc")
        assert status.ok is False
        assert "timed out" in status.error

    @pytest.mark.asyncio
    async def test_run_single_unknown_returns_error(self):
        checker = HealthChecker()
        s = await checker.run_single("not_a_service")
        assert s.ok is False
        assert "Unknown service" in s.error
