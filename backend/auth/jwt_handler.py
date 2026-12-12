"""
JWT Handler — access token + refresh token lifecycle.

Access token:  15 minutes,  HS256, payload = {sub, role, type:"access"}
Refresh token: 7 days,      HS256, payload = {sub, jti, type:"refresh"}
               jti (JWT ID) is stored as SHA-256 hash in refresh_tokens table.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from jose import JWTError, jwt
from passlib.context import CryptContext
from loguru import logger

from config import settings

# ── Constants ──────────────────────────────────────────────────────────────────
ALGORITHM              = "HS256"
ACCESS_TOKEN_MINUTES   = 15
REFRESH_TOKEN_DAYS     = 7

# ── Password hashing ───────────────────────────────────────────────────────────
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(plain: str) -> str:
    return pwd_context.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


# ── Token creation ─────────────────────────────────────────────────────────────

def canonical_session_id(value):
    if type(value) is not str:
        raise JWTError("Missing session identifier")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        raise JWTError("Invalid session identifier") from None
    if str(parsed) != value or parsed.version != 4 or parsed.variant != uuid.RFC_4122:
        raise JWTError("Invalid session identifier")
    return value


def _bounded_expiry(now, deadline, lifetime):
    # Registry uses naive UTC; JWT numeric dates use whole UTC seconds.
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    expiry = min(now + lifetime, deadline)
    expiry = datetime.fromtimestamp(int(expiry.timestamp()), timezone.utc)
    if int(expiry.timestamp()) <= int(now.timestamp()):
        raise JWTError("Session deadline reached")
    return expiry


def create_access_token(user_id: int, email: str, role: str, session_id: str, deadline: datetime) -> str:
    """
    Create a short-lived JWT access token (15 min).
    Payload: sub=email, user_id, role, type, exp, iat
    """
    now = datetime.now(timezone.utc)
    payload = {
        "sub":     email,
        "user_id": user_id,
        "role":    role,
        "type":    "access",
        "iat":     now,
        "exp":     _bounded_expiry(now, deadline, timedelta(minutes=ACCESS_TOKEN_MINUTES)),
        "sid":     canonical_session_id(session_id),
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=ALGORITHM)


def create_refresh_token(user_id: int, email: str, session_id: str, deadline: datetime) -> tuple[str, str, datetime]:
    """
    Create a long-lived refresh token (7 days).

    Returns:
        (raw_token, token_hash_for_db, expires_at)
    The caller must persist token_hash_for_db to the refresh_tokens table.
    """
    jti = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    expires_at = _bounded_expiry(now, deadline, timedelta(days=REFRESH_TOKEN_DAYS))
    payload = {
        "sub":     email,
        "user_id": user_id,
        "jti":     jti,
        "sid":     canonical_session_id(session_id),
        "type":    "refresh",
        "iat":     now,
        "exp":     expires_at,
    }
    raw_token  = jwt.encode(payload, settings.JWT_SECRET, algorithm=ALGORITHM)
    token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
    return raw_token, token_hash, expires_at


# ── Token validation ───────────────────────────────────────────────────────────

def decode_access_token(token: str) -> dict:
    """
    Decode and validate an access token.

    Raises:
        JWTError: if token is invalid, expired, or wrong type
    Returns:
        Decoded payload dict
    """
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[ALGORITHM])
        if payload.get("type") != "access":
            raise JWTError("Token is not an access token")
        now_seconds = int(datetime.now(timezone.utc).timestamp())
        if type(payload.get('sub')) is not str or not payload['sub'].strip() or payload['sub'] != payload['sub'].strip():
            raise JWTError('Invalid subject claim')
        if type(payload.get('user_id')) is not int or payload['user_id'] <= 0:
            raise JWTError('Invalid user identity claim')
        if type(payload.get('iat')) is not int or type(payload.get('exp')) is not int:
            raise JWTError('Invalid time claims')
        if payload['iat'] <= 0 or payload['iat'] > now_seconds + 30 or payload['exp'] <= now_seconds or payload['exp'] <= payload['iat']:
            raise JWTError('Invalid token time window')
        if payload['exp'] - payload['iat'] > ACCESS_TOKEN_MINUTES * 60:
            raise JWTError('Invalid token lifetime')
        if 'nbf' in payload and (type(payload['nbf']) is not int or payload['nbf'] > now_seconds):
            raise JWTError('Invalid not-before claim')
        if type(payload.get('role')) is not str or payload['role'] not in ('admin', 'researcher', 'viewer'):
            raise JWTError('Invalid role claim')
        canonical_session_id(payload.get("sid"))
        return payload
    except JWTError as exc:
        logger.warning("Access JWT rejected")
        raise
    except (TypeError, ValueError, OverflowError):
        raise JWTError("Invalid token claims") from None


def decode_refresh_token(token: str) -> dict:
    """
    Decode and validate a refresh token (type check only — DB revocation checked separately).
    """
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[ALGORITHM])
        if payload.get("type") != "refresh":
            raise JWTError("Token is not a refresh token")
        now_seconds = int(datetime.now(timezone.utc).timestamp())
        if type(payload.get('sub')) is not str or not payload['sub'].strip() or payload['sub'] != payload['sub'].strip():
            raise JWTError('Invalid subject claim')
        if type(payload.get('user_id')) is not int or payload['user_id'] <= 0:
            raise JWTError('Invalid user identity claim')
        if type(payload.get('iat')) is not int or type(payload.get('exp')) is not int:
            raise JWTError('Invalid time claims')
        if payload['iat'] <= 0 or payload['iat'] > now_seconds + 30 or payload['exp'] <= now_seconds or payload['exp'] <= payload['iat']:
            raise JWTError('Invalid token time window')
        if payload['exp'] - payload['iat'] > REFRESH_TOKEN_DAYS * 86400:
            raise JWTError('Invalid token lifetime')
        if 'nbf' in payload and (type(payload['nbf']) is not int or payload['nbf'] > now_seconds):
            raise JWTError('Invalid not-before claim')
        if type(payload.get('jti')) is not str or not payload['jti'].strip() or payload['jti'] != payload['jti'].strip():
            raise JWTError('Invalid refresh identifier')
        canonical_session_id(payload.get("sid"))
        return payload
    except JWTError as exc:
        logger.warning("Refresh JWT rejected")
        raise
    except (TypeError, ValueError, OverflowError):
        raise JWTError("Invalid token claims") from None


def hash_token(raw_token: str) -> str:
    """SHA-256 hash of a raw token — used to look it up in the DB."""
    return hashlib.sha256(raw_token.encode()).hexdigest()
