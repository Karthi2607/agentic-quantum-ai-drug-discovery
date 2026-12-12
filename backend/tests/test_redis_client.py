"""Tests for the Redis integration layer (mocked — no real Redis)."""
import pytest
from unittest.mock import AsyncMock, patch
from cache.redis_client import RedisClient, PipelineCache


class TestRedisClient:

    @pytest.mark.asyncio
    async def test_get_miss_returns_none(self):
        client = RedisClient()
        mock   = AsyncMock(); mock.get.return_value = None
        with patch.object(client, "_conn", return_value=mock):
            assert await client.get("missing") is None

    @pytest.mark.asyncio
    async def test_set_get_roundtrip(self):
        import json
        client = RedisClient()
        store  = {}
        async def setex(k, ttl, v): store[k] = v
        async def get(k): return store.get(k)
        mock = AsyncMock(); mock.setex = setex; mock.get = get
        with patch.object(client, "_conn", return_value=mock):
            await client.set("k", {"x": 1}, ttl=10)
            val = await client.get("k")
        assert val == {"x": 1}

    def test_key_namespacing(self):
        c = RedisClient(prefix="ns")
        assert c._k("foo") == "ns:foo"

    @pytest.mark.asyncio
    async def test_ping_true(self):
        client = RedisClient()
        mock   = AsyncMock(); mock.ping.return_value = True
        with patch.object(client, "_conn", return_value=mock):
            assert await client.ping() is True

    @pytest.mark.asyncio
    async def test_ping_false_on_error(self):
        client = RedisClient()
        with patch.object(client, "_conn", side_effect=Exception("down")):
            assert await client.ping() is False


class TestPipelineCache:

    @pytest.mark.asyncio
    async def test_set_status_stores_correctly(self):
        store = {}
        async def mock_set(k, v, ttl=None): store[k] = v
        async def mock_get(k): return store.get(k)
        client = RedisClient()
        with patch.object(client, "set", mock_set), patch.object(client, "get", mock_get):
            pc = PipelineCache(client)
            await pc.set_status("run1", "running", layer=4)
            result = await pc.get_status("run1")
        assert result["status"] == "running"
        assert result["layer"] == 4


class TestRateLimiter:

    @pytest.mark.asyncio
    async def test_fails_open_on_redis_error(self):
        from cache.redis_client import check_rate_limit
        with patch("cache.redis_client.get_pool", side_effect=Exception("Redis down")):
            allowed, count = await check_rate_limit("key", limit=5, window_seconds=60)
        assert allowed is True   # never block requests when Redis is down
