"""
Auth Routes — /auth/* endpoints for registration, login, token refresh, and profile.

POST /auth/register    — create account (admin only in production; open for initial setup)
POST /auth/login       — email + password → access + refresh tokens
POST /auth/refresh     — refresh token → new access token
POST /auth/logout      — revoke refresh token
GET  /auth/me          — current user profile
PATCH /auth/users/{id}/role  — change user role (admin only)
"""
from __future__ import annotations

import hashlib
import uuid
from jose import JWTError
from sqlalchemy.exc import SQLAlchemyError
from auth.session_registry import (utc_now, new_session, session_row, save_refresh, consume_refresh, revoke_session, unauthorized, unavailable)
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session
from loguru import logger

from auth.jwt_handler import (
    hash_password, verify_password,
    create_access_token, create_refresh_token,
    decode_refresh_token, hash_token,
)
from auth.models import Role, User, RefreshToken
from auth.rbac import get_current_user, require_admin
from data_storage.postgres_manager import get_postgres_manager

router = APIRouter(prefix="/auth", tags=["Auth"])
_db = get_postgres_manager()


# ── Request / Response schemas ─────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email:     EmailStr
    password:  str = Field(..., min_length=8)
    full_name: Optional[str] = None
    # Accepted for backward compatibility with existing clients that send
    # it, but NEVER trusted to set the actual role — see register() below.
    # Kept as a field (rather than removed) so old request bodies don't
    # start failing validation; its value is ignored server-side.
    role:      Role = Role.VIEWER

class LoginRequest(BaseModel):
    email:    EmailStr
    password: str

class TokenResponse(BaseModel):
    access_token:  str
    refresh_token: str
    token_type:    str = "bearer"
    role:          str
    email:         str

class RefreshRequest(BaseModel):
    refresh_token: str

class AccessTokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    refresh_token: str

class UserProfile(BaseModel):
    id:         int
    email:      str
    full_name:  Optional[str]
    role:       str
    is_active:  bool
    created_at: datetime

class RoleUpdateRequest(BaseModel):
    role: Role


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_user_by_email(email: str) -> Optional[User]:
    with _db.session() as db:
        return db.query(User).filter_by(email=email).first()






# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/register", response_model=UserProfile, status_code=201)
def register(req: RegisterRequest):
    """
    Register a new user.

    First user is automatically promoted to ADMIN (bootstrap).
    Every subsequent self-registration is forced to VIEWER regardless of
    what `role` is sent in the request body — `RegisterRequest.role` is
    intentionally NOT trusted here (see PATCH /auth/users/{id}/role for
    the only supported, admin-gated way to change a role after signup).
    """
    if _get_user_by_email(req.email):
        raise HTTPException(status_code=400, detail="Email already registered")

    with _db.session() as db:
        is_first_user = db.query(User).count() == 0
        # SECURITY: req.role is client-controlled input and must never be
        # used to set a role directly — that was a privilege-escalation
        # vulnerability (audit finding C-1). Self-registration only ever
        # produces ADMIN (bootstrap, first user) or VIEWER (everyone else).
        role = Role.ADMIN if is_first_user else Role.VIEWER
        if not is_first_user and req.role != Role.VIEWER:
            logger.warning(
                f"Registration for {req.email} requested role={req.role!r}; "
                f"ignored — self-registration is always VIEWER. "
                f"Use PATCH /auth/users/{{id}}/role as an admin instead."
            )

        user = User(
            email=req.email,
            hashed_password=hash_password(req.password),
            full_name=req.full_name,
            role=role,
            is_active=True,
        )
        db.add(user)
        db.flush()
        logger.info(f"Registered new user: {req.email} [{role}]")
        return UserProfile(
            id=user.id, email=user.email, full_name=user.full_name,
            role=user.role, is_active=user.is_active, created_at=user.created_at,
        )


@router.post("/login", response_model=TokenResponse)
def login(req: LoginRequest):
    """Create a persistent session and initial token atomically."""
    try:
        with _db.session() as db:
            user = db.query(User).filter_by(email=req.email).first()
            if not user or not verify_password(req.password, user.hashed_password):
                raise HTTPException(401, "Incorrect email or password")
            if not user.is_active:
                raise HTTPException(403, "Account is deactivated")
            sid = str(uuid.uuid4())
            now = utc_now()
            deadline = new_session(db, sid, user.id, now)
            access = create_access_token(user.id,user.email,user.role,sid,deadline)
            raw_rt,digest,expiry = create_refresh_token(user.id,user.email,sid,deadline)
            save_refresh(db,sid,user.id,digest,expiry.replace(tzinfo=None))
            user.last_login = now
            result = TokenResponse(access_token=access,refresh_token=raw_rt,role=user.role,email=user.email)
        return result
    except SQLAlchemyError:
        raise unavailable() from None
    except JWTError:
        raise unauthorized() from None


@router.post("/refresh", response_model=AccessTokenResponse)
def refresh_token(req: RefreshRequest):
    """Serialize refresh and logout on the persistent session row."""
    try:
        claims = decode_refresh_token(req.refresh_token)
        digest = hash_token(req.refresh_token)
        with _db.session() as db:
            row = session_row(db,claims,lock=True)
            now = utc_now()
            if claims["exp"] <= int(now.replace(tzinfo=timezone.utc).timestamp()):
                raise unauthorized()
            user = db.query(User).filter_by(id=claims["user_id"],is_active=True).first()
            if not user or user.email != claims["sub"]:
                raise unauthorized()
            consumed_deadline = consume_refresh(db,claims,digest,now)
            deadline = min(row["expires_at"],consumed_deadline,datetime.fromtimestamp(claims["exp"],timezone.utc).replace(tzinfo=None))
            access = create_access_token(user.id,user.email,user.role,claims["sid"],deadline)
            raw_rt,next_hash,expiry = create_refresh_token(user.id,user.email,claims["sid"],deadline)
            save_refresh(db,claims["sid"],user.id,next_hash,expiry.replace(tzinfo=None))
            result = AccessTokenResponse(access_token=access,refresh_token=raw_rt)
        return result
    except SQLAlchemyError:
        raise unavailable() from None
    except JWTError:
        raise unauthorized() from None


@router.post("/logout", status_code=204)
def logout(req: RefreshRequest):
    """Idempotent for invalid credentials; revoke a verified session atomically."""
    try:
        claims = decode_refresh_token(req.refresh_token)
    except JWTError:
        return None
    try:
        with _db.session() as db:
            revoke_session(db,claims,hash_token(req.refresh_token))
    except HTTPException as exc:
        if exc.status_code != 401: raise
    except SQLAlchemyError:
        raise unavailable() from None
    return None


@router.get("/me", response_model=UserProfile)
def me(user: User = Depends(get_current_user)):
    """Return the currently authenticated user's profile."""
    return UserProfile(
        id=user.id, email=user.email, full_name=user.full_name,
        role=user.role, is_active=user.is_active, created_at=user.created_at,
    )


@router.patch("/users/{user_id}/role", response_model=UserProfile)
def update_role(user_id: int, req: RoleUpdateRequest, admin: User = require_admin):
    """Change a user's role. Admin only."""
    with _db.session() as db:
        user = db.query(User).filter_by(id=user_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        user.role = req.role
        db.flush()
        logger.info(f"Admin {admin.email} changed {user.email} role → {req.role}")
        return UserProfile(
            id=user.id, email=user.email, full_name=user.full_name,
            role=user.role, is_active=user.is_active, created_at=user.created_at,
        )


@router.get("/users", response_model=list[UserProfile])
def list_users(admin: User = require_admin):
    """List all users. Admin only."""
    with _db.session() as db:
        users = db.query(User).order_by(User.created_at).all()
        return [
            UserProfile(
                id=u.id, email=u.email, full_name=u.full_name,
                role=u.role, is_active=u.is_active, created_at=u.created_at,
            )
            for u in users
        ]
