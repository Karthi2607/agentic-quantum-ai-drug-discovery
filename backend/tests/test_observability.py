"""Isolated tests; no network, database, model or simulator dependencies required."""
import asyncio
import threading
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client.parser import text_string_to_metric_families
from health import checker as hc
from api import observability as obs


def test_nonblocking_and_singleflight(monkeypatch):
    async def scenario():
        gate = threading.Event()
        began = threading.Event()
        calls = []
        def blocking():
            calls.append(1)
            began.set()
            gate.wait(2)
            return hc.ServiceStatus('postgres', True, 1)
        monkeypatch.setattr(hc, '_postgres_sync', blocking)
        monkeypatch.setattr(hc, '_probes', lambda: {'postgres': hc._check_postgres})
        c = hc.HealthChecker(timeout_per_check=.5)
        a = asyncio.create_task(c.run_all(force=True))
        b = asyncio.create_task(c.run_all(force=True))
        try:
            assert await asyncio.to_thread(began.wait, .3)
            assert not a.done()
            assert calls == [1]
        finally:
            gate.set()
        x, y = await asyncio.gather(a, b)
        assert x is y and x.overall == 'healthy'
        assert await c.run_all() is x
        assert calls == [1]
    asyncio.run(scenario())


def test_timeout_does_not_duplicate_thread(monkeypatch):
    async def scenario():
        gate = threading.Event()
        calls = []
        def blocked():
            calls.append(1)
            gate.wait(2)
            return hc.ServiceStatus('postgres', True)
        monkeypatch.setattr(hc, '_postgres_sync', blocked)
        monkeypatch.setattr(hc, '_probes', lambda: {'postgres': hc._check_postgres})
        c = hc.HealthChecker(timeout_per_check=.03)
        try:
            report = await c.run_all(force=True)
            assert report.overall == 'unhealthy'
            assert 'timed out' in report.services['postgres'].error
            assert not (await c.run_single('postgres')).ok
            assert calls == [1]
        finally:
            gate.set()
            await asyncio.gather(*c._inflight.values())
        assert (await c.run_all(force=True)).overall == 'healthy'
        assert calls == [1, 1]
    asyncio.run(scenario())


def test_cancelled_waiter_does_not_cancel_shared_refresh(monkeypatch):
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        async def probe():
            started.set()
            await release.wait()
            return hc.ServiceStatus('redis', True)
        monkeypatch.setattr(hc, '_probes', lambda: {'redis': probe})
        c = hc.HealthChecker()
        a = asyncio.create_task(c.run_all())
        await started.wait()
        a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await a
        release.set()
        assert (await c.run_all()).overall == 'healthy'
    asyncio.run(scenario())


@pytest.mark.parametrize('ping,match,ok', [(True, True, True), (True, False, False), (False, True, False)])
def test_redis_probe(monkeypatch, ping, match, ok):
    import sys
    from types import ModuleType
    class Client:
        async def ping(self): return ping
        async def set(self, key, value, ttl):
            assert key.startswith('health:probe:') and ttl == 10
            self.value = value
        async def get(self, key): return self.value if match else {'wrong': 1}
    async def get_redis(): return Client()
    package = ModuleType('cache'); package.__path__ = []
    module = ModuleType('cache.redis_client'); module.get_redis = get_redis
    monkeypatch.setitem(sys.modules, 'cache', package)
    monkeypatch.setitem(sys.modules, 'cache.redis_client', module)
    assert asyncio.run(hc._check_redis()).ok is ok


def test_metrics_http_and_cached_snapshot(monkeypatch):
    async def scenario():
        c = hc.HealthChecker()
        monkeypatch.setattr(obs, 'get_health_checker', lambda: c)
        c._last_report = hc.HealthReport({
            'postgres': hc.ServiceStatus('postgres', True, 4, run_counts={'PipelineStatus.COMPLETED': 52}),
            'redis': hc.ServiceStatus('redis', False),
            'faiss': hc.ServiceStatus('faiss', True, 1, knowledge_count=0),
        }, 'unhealthy')
        async def forbidden(*args, **kwargs): raise AssertionError('scrape must not run probes')
        monkeypatch.setattr(c, 'run_all', forbidden)
        app = FastAPI()
        @app.get('/runs/{run_id}')
        async def run(run_id: str): return {'id': run_id}
        @app.get('/error')
        async def error(): raise RuntimeError('test')
        obs.install_observability(app)
        obs.install_observability(app)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url='http://test') as client:
            assert (await client.get('/runs/secret-id')).status_code == 200
            assert (await client.get('/missing/secret-id')).status_code == 404
            assert (await client.get('/error')).status_code == 500
            r = await client.get('/metrics')
            assert r.status_code == 200
            assert 'text/plain' in r.headers['content-type']
            samples = { (s.name, tuple(sorted(s.labels.items()))): s.value for f in text_string_to_metric_families(r.text) for s in f.samples }
            def sample(name, **labels): return samples[name, tuple(sorted(labels.items()))]
            assert sample('qdd_http_requests_total', method='GET', route='/runs/{run_id}', status='200') == 1
            assert sample('qdd_http_requests_total', method='GET', route='unmatched', status='404') == 1
            assert sample('qdd_http_requests_total', method='GET', route='/error', status='500') == 1
            assert sample('qdd_http_requests_in_progress') == 0
            assert sample('qdd_service_up', service='redis') == 0
            assert sample('qdd_pipeline_runs', status='completed') == 52
            assert sample('qdd_pipeline_runs', status='failed') == 0
            assert sample('qdd_knowledge_items', store='faiss') == 0
            assert 'secret-id' not in r.text
            c._last_report.timestamp = (datetime.utcnow() - timedelta(minutes=5)).isoformat()
            stale = (await client.get('/metrics')).text
            assert 'qdd_health_report_fresh 0.0' in stale
            assert 'qdd_service_up{' not in stale
            c._last_report = None
            assert 'qdd_health_report_available 0.0' in (await client.get('/metrics')).text
    asyncio.run(scenario())
