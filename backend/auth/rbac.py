"""
RBAC — Role-Based Access Control FastAPI dependencies.

Usage in route:
    @router.post("/api/v1/pipeline/start")
    async def start(req: ..., user=Depends(require_researcher)):
        ...

Roles hierarchy:  ADMIN > RESEARCHER > VIEWER
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError
from sqlalchemy.orm import Session
from loguru import logger

from auth.jwt_handler import decode_access_token
from auth.session_registry import session_row, unauthorized, unavailable
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from auth.models import Role, User
from data_storage.postgres_manager import get_postgres_manager

bearer_scheme = HTTPBearer(auto_error=False)
_db = get_postgres_manager()


# ── Token → User ──────────────────────────────────────────────────────────────

async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> User:
    if credentials is None:
        raise unauthorized()
    try:
        claims = decode_access_token(credentials.credentials)
    except JWTError:
        raise unauthorized() from None
    return await run_in_threadpool(authorize_session_claims, claims)


def authorize_session_claims(claims):
    """Shared server-side authorization, available for the next WS integration."""
    try:
        with _db.session() as db:
            session_row(db,claims)
            user = db.query(User).filter_by(id=claims["user_id"],email=claims["sub"],is_active=True).first()
            if user is None: raise unauthorized()
        return user
    except SQLAlchemyError:
        raise unavailable() from None
    except JWTError:
        raise unauthorized() from None


# ── Role-based dependency factories ───────────────────────────────────────────

def _require_role(*allowed_roles: Role):
    async def dependency(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not permitted. Required: {[r.value for r in allowed_roles]}",
            )
        return user
    return dependency


# Viewer can only read (GET) — restrict write ops to Researcher+
require_viewer     = Depends(get_current_user)                         # any authenticated user
require_researcher = Depends(_require_role(Role.RESEARCHER, Role.ADMIN))
require_admin      = Depends(_require_role(Role.ADMIN))


# ── Helper used in routes ─────────────────────────────────────────────────────

def check_run_ownership(run_owner_email: str, current_user: User) -> None:
    """
    Raise 403 if the current user did not create the run and is not an admin.
    Call this in any endpoint that returns per-user run data.
    """
    if current_user.role != Role.ADMIN and current_user.email != run_owner_email:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not own this pipeline run",
        )


# QDD computational rate limits; fixed windows anchored at first admitted request.
_QDD_COMPUTE_LIMITS = {"molecular": 30, "graph": 60, "circuit": 30, "training": 2}
_QDD_COMPUTE_LUA = """
local value = redis.call('GET', KEYS[1])
if not value then
    redis.call('SET', KEYS[1], '1', 'PX', ARGV[2])
    return {1, 1, tonumber(ARGV[2])}
end
local count = tonumber(value)
local ttl = redis.call('PTTL', KEYS[1])
if not count or count < 1 or count ~= math.floor(count) or ttl < 0 then
    return redis.error_reply('invalid compute counter')
end
if count >= tonumber(ARGV[1]) then
    return {0, count, ttl}
end
count = redis.call('INCR', KEYS[1])
return {1, count, ttl}
"""

async def _qdd_compute_counter(client, key, limit, window_ms):
    import asyncio
    result = await asyncio.wait_for(client.eval(_QDD_COMPUTE_LUA, 1, key, limit, window_ms), timeout=2.0)
    if not isinstance(result, (list, tuple)) or len(result) != 3 or any(type(v) is not int for v in result):
        raise RuntimeError("Invalid compute rate-limit response")
    allowed, count, ttl = result
    if allowed not in (0, 1) or count < 1 or not 0 <= ttl <= window_ms or (allowed == 1 and count > limit) or (allowed == 0 and count < limit):
        raise RuntimeError("Invalid compute rate-limit state")
    return allowed, count, ttl

async def _qdd_compute_client():
    from redis.asyncio import Redis
    from cache.redis_client import get_pool
    return Redis(connection_pool=await get_pool())

def compute_rate_limit(group):
    if group not in _QDD_COMPUTE_LIMITS:
        raise ValueError("Unknown compute rate-limit group")
    async def dependency(user: User = Depends(get_current_user)):
        try:
            if type(user.id) is not int or user.id < 1:
                raise RuntimeError("Invalid user identity")
            client = await _qdd_compute_client()
            allowed, _, ttl = await _qdd_compute_counter(client, f"qdd:compute:rate:v1:{group}:{user.id}", _QDD_COMPUTE_LIMITS[group], 60000)
        except Exception:
            raise HTTPException(status_code=503, detail="Computational admission temporarily unavailable") from None
        if not allowed:
            raise HTTPException(status_code=429, detail="Computational request limit exceeded", headers={"Retry-After": str(max(1, (ttl + 999) // 1000))})
    return Depends(dependency)


# QDD local-container execution admission (Linux flock, no lease expiry).
from contextlib import contextmanager as _qdd_contextmanager
import os as _qdd_os
import stat as _qdd_stat
import fcntl as _qdd_fcntl

_QDD_SLOT_DIR = '/tmp/qdd-compute-slots-v1-' + str(_qdd_os.geteuid())
_QDD_SLOT_CAPACITY = {'molecular': 1, 'circuit': 1, 'graph': 2, 'training': 1}

@_qdd_contextmanager
def compute_execution_slot(group):
    if group not in _QDD_SLOT_CAPACITY:
        raise ValueError('Unknown computation group')
    directory = None
    held = []
    def busy():
        return HTTPException(status_code=429, detail='Computational capacity busy', headers={'Retry-After': '2'})
    def take(name, shared=False):
        fd = _qdd_os.open(name, _qdd_os.O_RDWR | _qdd_os.O_CREAT | _qdd_os.O_NOFOLLOW | _qdd_os.O_CLOEXEC, 0o600, dir_fd=directory)
        try:
            info = _qdd_os.fstat(fd)
            if not _qdd_stat.S_ISREG(info.st_mode) or info.st_uid != _qdd_os.geteuid() or info.st_mode & 0o077 or info.st_nlink != 1:
                raise OSError('Unsafe slot file')
            try:
                _qdd_fcntl.flock(fd, (_qdd_fcntl.LOCK_SH if shared else _qdd_fcntl.LOCK_EX) | _qdd_fcntl.LOCK_NB)
            except BlockingIOError:
                _qdd_os.close(fd)
                return False
            held.append(fd)
            return True
        except BaseException:
            _qdd_os.close(fd)
            raise
    try:
        try:
            try:
                _qdd_os.mkdir(_QDD_SLOT_DIR, 0o700)
            except FileExistsError:
                pass
            directory = _qdd_os.open(_QDD_SLOT_DIR, _qdd_os.O_RDONLY | _qdd_os.O_DIRECTORY | _qdd_os.O_NOFOLLOW | _qdd_os.O_CLOEXEC)
            info = _qdd_os.fstat(directory)
            if info.st_uid != _qdd_os.geteuid() or info.st_mode & 0o077:
                raise OSError('Unsafe slot directory')
            if group in ('graph', 'training'):
                if not take('graph-access.lock', shared=(group == 'graph')):
                    raise busy()
            if not any(take(group + '-' + str(i) + '.lock') for i in range(_QDD_SLOT_CAPACITY[group])):
                raise busy()
        except OSError:
            raise HTTPException(status_code=503, detail='Computational capacity unavailable') from None
        yield
    finally:
        for fd in reversed(held):
            _qdd_os.close(fd)
        if directory is not None:
            _qdd_os.close(directory)
