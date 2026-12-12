"""Run-scoped single-use WebSocket tickets. No reusable JWT in the handshake."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
import time
from uuid import UUID, RFC_4122

from fastapi import HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

PROTOCOL = 'qdd.pipeline.v1'
TICKET_PREFIX = 'qdd.ticket.'
TICKET_TTL = 30
AUTH_RECHECK_SECONDS = 2.0
TICKET_SESSION_LIMIT = 12
TICKET_USER_LIMIT = 30
TICKET_WINDOW_MS = 60000

# Redis standalone: both rolling quotas and ticket issuance in one script.
# Redis TIME is the common clock across API workers. Rejected requests do not
# extend the window. A failed ticket write can consume quota but cannot mint
# an unmetered ticket. No reusable credentials are used as rate-limit keys.
TICKET_ADMISSION_LUA = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local window = tonumber(ARGV[1])
local limits = {tonumber(ARGV[2]), tonumber(ARGV[3])}
local retry = 0
for i = 1, 2 do
    redis.call('ZREMRANGEBYSCORE', KEYS[i], '-inf', now - window)
    if redis.call('ZCARD', KEYS[i]) >= limits[i] then
        local oldest = redis.call('ZRANGE', KEYS[i], 0, 0, 'WITHSCORES')
        retry = math.max(retry, tonumber(oldest[2]) + window - now)
    end
end
if retry > 0 then return {0, retry} end
if redis.call('EXISTS', KEYS[3]) ~= 0 then return {-1, 0} end
for i = 1, 2 do
    redis.call('ZADD', KEYS[i], now, KEYS[3])
    redis.call('PEXPIRE', KEYS[i], window)
end
local ok = redis.call('SET', KEYS[3], ARGV[4], 'NX', 'EX', ARGV[5])
if not ok then return {-1, 0} end
return {1, 0}
"""


def _admission_keys(identity, ticket):
    if type(identity['user_id']) is not int or identity['user_id'] < 1:
        raise ValueError('Invalid identity')
    if not valid_session_id(identity['sid']):
        raise ValueError('Invalid session')
    session_digest = hashlib.sha256(identity['sid'].encode('ascii')).hexdigest()
    return ('qdd:ws:rate:v1:session:' + session_digest,
            'qdd:ws:rate:v1:user:' + str(identity['user_id']), _key(ticket))


async def _admit_ticket(client, identity, ticket, record):
    keys = _admission_keys(identity, ticket)
    result = await asyncio.wait_for(client.eval(
        TICKET_ADMISSION_LUA, 3, *keys, TICKET_WINDOW_MS,
        TICKET_SESSION_LIMIT, TICKET_USER_LIMIT, json.dumps(record), TICKET_TTL), 2)
    if (not isinstance(result, (list, tuple)) or len(result) != 2 or
            any(type(v) is not int for v in result)):
        raise RuntimeError('Invalid admission result')
    allowed, retry_ms = result
    if allowed == 1 and retry_ms == 0:
        return 0
    if allowed == 0 and 0 < retry_ms <= TICKET_WINDOW_MS:
        return (retry_ms + 999) // 1000
    raise RuntimeError('Ticket admission failed')
TERMINAL = {'completed', 'failed', 'cancelled', 'canceled', 'complete', 'error'}
BROWSER_ORIGINS = frozenset({'http://localhost:3000', 'http://127.0.0.1:3000', 'http://localhost:5173'})


def _status(value):
    return str(getattr(value, 'value', value)).lower().split('.')[-1]


def _key(ticket):
    return 'qdd:ws:ticket:v1:' + hashlib.sha256(ticket.encode('ascii')).hexdigest()


def _run_id(value):
    try:
        return str(UUID(value)) == value
    except (ValueError, TypeError, AttributeError):
        return False


def valid_session_id(value):
    try:
        parsed = UUID(value)
        return type(value) is str and str(parsed) == value and parsed.version == 4 and parsed.variant == RFC_4122
    except (ValueError, TypeError, AttributeError):
        return False


class AuthorizationLost(Exception):
    pass


def install_websocket_routes(app, *, db, authorize_session, decode_access, jwt_error,
                             check_ownership, configured_origins, redis_client,
                             subscribe, demo_stream=None):
    """Use the same persistent session authorization as protected HTTP routes."""
    origins = BROWSER_ORIGINS.intersection(configured_origins)
    if not origins:
        raise RuntimeError('No approved WebSocket browser origins')

    def origin_of(headers):
        values = headers.getlist('origin')
        return values[0] if len(values) == 1 and values[0] in origins else None

    def snapshot(identity, run_id):
        # Check the live session and account before looking up the run.
        user = authorize_session(identity)
        run = db.get_run(run_id)
        if run is None:
            raise HTTPException(403, 'Run unavailable')
        check_ownership(run.submitted_by, user)
        return {'type': 'state', 'run_id': run_id, 'status': _status(run.status),
                'layer': run.current_layer}

    @app.post('/api/v1/ws/ticket/{run_id}')
    async def issue_ws_ticket(run_id: str, request: Request):
        origin = origin_of(request.headers)
        if not origin or not _run_id(run_id):
            raise HTTPException(403, 'WebSocket ticket denied')
        values = request.headers.getlist('authorization')
        match = re.fullmatch(r'Bearer ([A-Za-z0-9_.-]{1,8192})', values[0], re.I) if len(values) == 1 else None
        if not match:
            raise HTTPException(401, 'Unauthorized')
        try:
            claims = decode_access(match[1])
        except jwt_error:
            raise HTTPException(401, 'Unauthorized') from None
        if not valid_session_id(claims.get('sid')):
            raise HTTPException(401, 'Unauthorized')
        identity = {k: claims[k] for k in ('user_id', 'sub', 'exp', 'sid')}
        state = await run_in_threadpool(snapshot, identity, run_id)
        remaining = identity['exp'] - time.time()
        if remaining <= 0:
            raise HTTPException(401, 'Unauthorized')
        ticket = secrets.token_urlsafe(32)
        record = dict(identity, run_id=run_id, origin=origin)
        try:
            client = await asyncio.wait_for(redis_client(), 2)
            # Absolute access expiry is checked again at consume; Redis TTL is an upper bound.
            retry_after = await _admit_ticket(client, identity, ticket, record)
        except Exception:
            raise HTTPException(503, 'WebSocket ticket unavailable',
                                headers={'Cache-Control': 'no-store'}) from None
        if retry_after:
            raise HTTPException(429, 'WebSocket ticket limit exceeded',
                                headers={'Retry-After': str(retry_after), 'Cache-Control': 'no-store'})
        return JSONResponse({'ticket': ticket, 'expires_in': TICKET_TTL},
                            headers={'Cache-Control': 'no-store'})

    @app.websocket('/ws/pipeline/{run_id}')
    async def ws_pipeline(websocket: WebSocket, run_id: str):
        origin = origin_of(websocket.headers)
        protocols = websocket.scope.get('subprotocols', [])
        # Reject legacy query credentials and arbitrary query parameters.
        if (not origin or not _run_id(run_id) or websocket.scope.get('query_string') or
                len(protocols) != 2 or protocols[0] != PROTOCOL or
                not re.fullmatch(r'qdd\.ticket\.[A-Za-z0-9_-]{43}', protocols[1])):
            await websocket.close(code=1008)
            return
        try:
            client = await asyncio.wait_for(redis_client(), 2)
            raw = await asyncio.wait_for(client.getdel(_key(protocols[1][len(TICKET_PREFIX):])), 2)
            if raw is None:
                raise ValueError('Missing ticket')
            identity = json.loads(raw)
            if (not isinstance(identity, dict) or identity.get('run_id') != run_id or
                    identity.get('origin') != origin or not valid_session_id(identity.get('sid')) or
                    type(identity.get('exp')) is not int or
                    type(identity.get('user_id')) is not int or not isinstance(identity.get('sub'), str) or
                    identity['exp'] <= time.time()):
                raise ValueError('Invalid ticket')
            state = await run_in_threadpool(snapshot, identity, run_id)
            if identity['exp'] <= time.time():
                raise ValueError('Expired ticket')
        except Exception:
            await websocket.close(code=1008)
            return
        expiry = identity['exp']
        tasks = []
        close_code = 1000
        await websocket.accept(subprotocol=PROTOCOL)  # never echo the ticket

        async def send(event):
            # Recheck immediately before each data frame, not just on the idle poll.
            # An already authorized/in-flight send cannot be recalled by logout.
            try:
                await run_in_threadpool(snapshot, identity, run_id)
            except Exception:
                raise AuthorizationLost from None
            remaining = expiry - time.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait_for(websocket.send_json(event), min(5.0, remaining))

        async def watch_disconnect():
            while True:
                message = await websocket.receive()
                if message['type'] == 'websocket.disconnect':
                    return 'disconnect'
                # This is a server-to-client stream; no application messages accepted.
                return 'policy'

        async def watch_authorization():
            # Also catch terminal runs when a Redis event was missed.
            while True:
                await asyncio.sleep(min(AUTH_RECHECK_SECONDS, max(0, expiry - time.time())))
                if expiry <= time.time():
                    return 'expiry'
                try:
                    latest = await run_in_threadpool(snapshot, identity, run_id)
                except Exception:
                    return 'policy'
                if latest['status'] in TERMINAL:
                    return 'terminal'

        async def stream():
            if demo_stream is not None:
                class BoundedSocket:
                    async def send_json(self, event):
                        await send(event)
                await send(state)
                await demo_stream(BoundedSocket(), run_id)
                return 'terminal'
            async with subscribe(run_id) as events:
                # Subscribe first, then obtain persisted state: reduces the event gap.
                try:
                    latest = await run_in_threadpool(snapshot, identity, run_id)
                except Exception:
                    raise AuthorizationLost from None
                await send(latest)
                if latest['status'] in TERMINAL:
                    return 'terminal'
                async for event in events:
                    await send(event)
                    if isinstance(event, dict) and (_status(event.get('status')) in TERMINAL or
                                                       (not event.get('status') and _status(event.get('type')) in {'completed', 'failed', 'cancelled', 'canceled'})):
                        return 'terminal'
            return 'ended'

        try:
            if state['status'] in TERMINAL:
                await send(state)
                return
            tasks = [asyncio.create_task(f()) for f in (stream, watch_disconnect, watch_authorization)]
            done, _ = await asyncio.wait(tasks, timeout=max(0, expiry - time.time()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if not done:
                close_code = 1008
            else:
                outcomes = [task.result() for task in done]
                if any(x in ('policy', 'expiry') for x in outcomes):
                    close_code = 1008
                elif 'terminal' not in outcomes and 'disconnect' not in outcomes:
                    close_code = 1011
        except AuthorizationLost:
            close_code = 1008
        except asyncio.TimeoutError:
            close_code = 1008 if expiry <= time.time() else 1011
        except Exception:
            close_code = 1011
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await websocket.close(code=close_code)
            except Exception:
                pass
