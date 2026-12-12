"""
Redis Integration Layer — dedicated client module.

Provides:
  1. Singleton connection pool (one pool per process, shared across requests)
  2. Typed get/set/delete with automatic JSON serialisation
  3. Cache decorator  @redis_cache(ttl=300)  for any async function
  4. Pub/Sub manager for real-time WebSocket pipeline events
     (replaces the in-memory ACTIVE_WS dict — survives multi-process deploys)
  5. Rate limiter  check_rate_limit(key, limit, window_seconds)
  6. Job-status helpers that mirror Arq job states into Redis keys

Usage:
    client = await get_redis()
    await client.set("key", {"data": 123}, ttl=60)
    value = await client.get("key")            # → {"data": 123}

    async with get_pubsub() as ps:
        await ps.subscribe("pipeline:run_id")
        async for msg in ps.listen():
            ...
"""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from functools import wraps
from typing import Any, AsyncIterator, Callable, Optional

import redis.asyncio as aioredis
from loguru import logger


# ── Connection pool singleton ──────────────────────────────────────────────────

_pool: Optional[aioredis.ConnectionPool] = None
_sync_client: Optional[Any] = None   # sync redis.Redis used by health check


def _build_url() -> str:
    from config import settings
    auth = f":{settings.REDIS_PASSWORD}@" if settings.REDIS_PASSWORD else ""
    return f"redis://{auth}{settings.REDIS_HOST}:{settings.REDIS_PORT}/{settings.REDIS_DB}"


async def get_pool() -> aioredis.ConnectionPool:
    """Return (or create) the async Redis connection pool."""
    global _pool
    if _pool is None:
        url = _build_url()
        _pool = aioredis.ConnectionPool.from_url(
            url,
            max_connections=20,
            decode_responses=True,   # all keys/values are strings
            socket_connect_timeout=5,
            socket_timeout=5,
            retry_on_timeout=True,
        )
        logger.info(f"Redis pool created → {url.split('@')[-1]}")
    return _pool


def get_sync_client():
    """Sync client used for health checks (non-async contexts)."""
    global _sync_client
    if _sync_client is None:
        import redis as syncredis
        from config import settings
        _sync_client = syncredis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            db=settings.REDIS_DB,
            password=settings.REDIS_PASSWORD or None,
            decode_responses=True,
            socket_connect_timeout=3,
        )
    return _sync_client


# ── Typed Redis client wrapper ─────────────────────────────────────────────────

class RedisClient:
    """
    Thin wrapper around aioredis that auto-serialises Python objects to JSON.
    All keys are namespaced under a prefix to avoid collisions.
    """

    def __init__(self, prefix: str = "qdd"):
        self._prefix = prefix
        self._client: Optional[aioredis.Redis] = None

    def _k(self, key: str) -> str:
        """Apply namespace prefix."""
        return f"{self._prefix}:{key}"

    async def _conn(self) -> aioredis.Redis:
        if self._client is None:
            pool = await get_pool()
            self._client = aioredis.Redis(connection_pool=pool)
        return self._client

    async def get(self, key: str) -> Optional[Any]:
        """Get a value. Returns None if key does not exist or is expired."""
        r = await self._conn()
        raw = await r.get(self._k(key))
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw

    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """
        Set a value with optional TTL (seconds).
        Value is JSON-serialised automatically.
        """
        r = await self._conn()
        serialised = json.dumps(value, default=str)
        if ttl:
            await r.setex(self._k(key), ttl, serialised)
        else:
            await r.set(self._k(key), serialised)

    async def delete(self, key: str) -> int:
        r = await self._conn()
        return await r.delete(self._k(key))

    async def exists(self, key: str) -> bool:
        r = await self._conn()
        return bool(await r.exists(self._k(key)))

    async def expire(self, key: str, ttl: int) -> None:
        r = await self._conn()
        await r.expire(self._k(key), ttl)

    async def incr(self, key: str) -> int:
        r = await self._conn()
        return await r.incr(self._k(key))

    async def lpush(self, key: str, *values) -> int:
        r = await self._conn()
        return await r.lpush(self._k(key), *[json.dumps(v, default=str) for v in values])

    async def lrange(self, key: str, start: int = 0, end: int = -1) -> list:
        r = await self._conn()
        raw_list = await r.lrange(self._k(key), start, end)
        return [json.loads(v) for v in raw_list]

    async def ping(self) -> bool:
        """Returns True if Redis responds to PING."""
        try:
            r = await self._conn()
            return await r.ping()
        except Exception:
            return False

    async def latency_ms(self) -> Optional[float]:
        """Measure round-trip latency to Redis in milliseconds."""
        t0 = time.perf_counter()
        ok = await self.ping()
        return round((time.perf_counter() - t0) * 1000, 2) if ok else None


# ── Pipeline job-status helpers ────────────────────────────────────────────────

class PipelineCache:
    """
    Mirrors live pipeline state into Redis so all API pods see the same state.
    Keys:  qdd:pipeline:{run_id}:status    → string
           qdd:pipeline:{run_id}:layer     → int
           qdd:pipeline:{run_id}:logs      → list (LPUSH, max 100)
    """

    def __init__(self, client: RedisClient):
        self._r = client

    async def set_status(self, run_id: str, status: str, layer: int = 0) -> None:
        await self._r.set(f"pipeline:{run_id}:status", status, ttl=86400)
        await self._r.set(f"pipeline:{run_id}:layer",  layer,  ttl=86400)

    async def get_status(self, run_id: str) -> dict:
        status = await self._r.get(f"pipeline:{run_id}:status") or "unknown"
        layer  = await self._r.get(f"pipeline:{run_id}:layer")  or 0
        return {"status": status, "layer": int(layer)}

    async def append_log(self, run_id: str, log_entry: dict) -> None:
        await self._r.lpush(f"pipeline:{run_id}:logs", log_entry)
        # Cap at 100 log entries
        r = await self._r._conn()
        await r.ltrim(self._r._k(f"pipeline:{run_id}:logs"), 0, 99)

    async def get_logs(self, run_id: str, last_n: int = 20) -> list:
        return await self._r.lrange(f"pipeline:{run_id}:logs", 0, last_n - 1)


# ── Pub/Sub manager ────────────────────────────────────────────────────────────

class PubSubManager:
    """
    Redis Pub/Sub for broadcasting pipeline events to WebSocket clients.
    Replaces the in-memory ACTIVE_WS dict — works across multiple API pods.
    """

    CHANNEL_PREFIX = "qdd:events"

    @classmethod
    def _channel(cls, run_id: str) -> str:
        return f"{cls.CHANNEL_PREFIX}:{run_id}"

    @classmethod
    async def publish(cls, run_id: str, event: dict) -> None:
        """Publish a pipeline event to all subscribers of this run_id."""
        try:
            pool = await get_pool()
            r = aioredis.Redis(connection_pool=pool)
            try:
                await r.publish(
                    cls._channel(run_id),
                    json.dumps(event, default=str),
                )
            except Exception as exc:
                logger.warning(f"PubSub publish failed for {run_id}: {exc}")
        except Exception as exc:
            logger.warning(f"PubSub connection failed for {run_id}: {exc}")

    @classmethod
    @asynccontextmanager
    async def subscribe(
        cls,
        run_id: str,
    ) -> AsyncIterator[AsyncIterator[dict]]:
        """
        Context manager that subscribes to a run's event channel.
        Yields an async generator of event dicts.
        """
        pool = await get_pool()
        r = aioredis.Redis(connection_pool=pool)
        ps = r.pubsub()
        try:
            await ps.subscribe(cls._channel(run_id))
            async def _generate():
                async for raw in ps.listen():
                    if raw["type"] == "message":
                        try:
                            yield json.loads(raw["data"])
                        except (json.JSONDecodeError, KeyError):
                            pass

            yield _generate()
        finally:
            try:
                await ps.unsubscribe(cls._channel(run_id))
            finally:
                await ps.aclose()

# ── Rate limiter ───────────────────────────────────────────────────────────────

async def check_rate_limit(
    key: str,
    limit: int,
    window_seconds: int,
) -> tuple[bool, int]:
    """
    Sliding-window rate limiter using Redis INCR + EXPIRE.

    Args:
        key: Unique identifier (e.g. f"ratelimit:{user_id}:{endpoint}")
        limit: Max requests allowed in the window
        window_seconds: Window length in seconds

    Returns:
        (allowed: bool, current_count: int)
    """
    try:
        pool = await get_pool()
        r = aioredis.Redis(connection_pool=pool)
        full_key = f"qdd:ratelimit:{key}"

        pipe = r.pipeline()
        pipe.incr(full_key)
        pipe.expire(full_key, window_seconds)
        results = await pipe.execute()
        count = results[0]
        return count <= limit, count
    except Exception as exc:
        logger.warning(f"Rate limit check failed ({exc}) — allowing request")
        return True, 0

# ── Cache decorator ────────────────────────────────────────────────────────────

def redis_cache(ttl: int = 300, key_prefix: str = "cache"):
    """
    Async function decorator that caches the return value in Redis.

    Usage:
        @redis_cache(ttl=60)
        async def expensive_function(smiles: str) -> dict:
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            cache_key = f"{key_prefix}:{func.__name__}:{args}:{sorted(kwargs.items())}"
            client = RedisClient()
            cached = await client.get(cache_key)
            if cached is not None:
                logger.debug(f"Redis cache hit: {cache_key[:60]}")
                return cached
            result = await func(*args, **kwargs)
            await client.set(cache_key, result, ttl=ttl)
            return result
        return wrapper
    return decorator


# ── Module-level singletons ────────────────────────────────────────────────────

_redis_client: Optional[RedisClient] = None


async def get_redis() -> RedisClient:
    """Return the shared RedisClient singleton."""
    global _redis_client
    if _redis_client is None:
        _redis_client = RedisClient()
    return _redis_client


def get_pipeline_cache() -> PipelineCache:
    """Return a PipelineCache backed by the shared RedisClient."""
    client = RedisClient()
    return PipelineCache(client)
