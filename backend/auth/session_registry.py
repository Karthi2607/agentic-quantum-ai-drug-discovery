"""Session lifecycle on PostgreSQL; requires explicitly migrated schema.
All mutating functions use caller-owned transactions. Never commit here.
"""
from datetime import datetime, timedelta, timezone
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from fastapi import HTTPException
from jose import JWTError
from auth.jwt_handler import canonical_session_id


def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def unauthorized():
    return HTTPException(401, "Invalid or inactive session", headers={"WWW-Authenticate":"Bearer"})


def unavailable():
    return HTTPException(503, "Authentication storage temporarily unavailable")


def new_session(db, sid, user_id, now):
    canonical_session_id(sid)
    # Floor deadline to JWT precision; never extend it on refresh.
    deadline = (now + timedelta(days=7)).replace(microsecond=0)
    db.execute(text("INSERT INTO auth_sessions(id,user_id,created_at,expires_at) VALUES(CAST(:sid AS uuid),:uid,:now,:deadline)"),dict(sid=sid,uid=user_id,now=now,deadline=deadline))
    return deadline


def session_row(db, claims, lock=False, require_active=True):
    sid = canonical_session_id(claims.get("sid"))
    sql = "SELECT id,user_id,created_at,expires_at,revoked_at FROM auth_sessions WHERE id=CAST(:sid AS uuid) AND user_id=:uid"
    if lock: sql += " FOR UPDATE"
    row = db.execute(text(sql),dict(sid=sid,uid=claims["user_id"])).mappings().one_or_none()
    if row is None:
        raise unauthorized()
    if require_active and (row["revoked_at"] is not None or row["expires_at"] <= utc_now() or claims["exp"] <= int(utc_now().replace(tzinfo=timezone.utc).timestamp())):
        raise unauthorized()
    return row


def save_refresh(db, sid, uid, digest, deadline):
    db.execute(text("INSERT INTO refresh_tokens(user_id,token_hash,expires_at,revoked,created_at,session_id) VALUES(:uid,:digest,:deadline,FALSE,:now,CAST(:sid AS uuid))"),dict(uid=uid,digest=digest,deadline=deadline,now=utc_now(),sid=sid))


def consume_refresh(db, claims, digest, now):
    # Caller already holds the session row lock. Logout uses the same lock order.
    result = db.execute(text("UPDATE refresh_tokens SET revoked=TRUE WHERE session_id=CAST(:sid AS uuid) AND user_id=:uid AND token_hash=:digest AND revoked=FALSE AND expires_at>:now RETURNING expires_at"),dict(sid=claims["sid"],uid=claims["user_id"],digest=digest,now=now)).scalars().all()
    if len(result)!=1:
        raise unauthorized()
    return result[0]


def revoke_session(db, claims, digest):
    row = session_row(db, claims, lock=True, require_active=False)
    # A signed, stored predecessor may revoke its own session after rotation.
    # This is deliberate: concurrent browser logout must not lose to refresh.
    count = db.execute(text("SELECT count(*) FROM refresh_tokens WHERE session_id=CAST(:sid AS uuid) AND user_id=:uid AND token_hash=:digest"),dict(sid=claims["sid"],uid=claims["user_id"],digest=digest)).scalar_one()
    if count != 1: raise unauthorized()
    db.execute(text("UPDATE auth_sessions SET revoked_at=:now WHERE id=CAST(:sid AS uuid) AND user_id=:uid AND revoked_at IS NULL"),dict(now=max(utc_now(),row["created_at"]),sid=claims["sid"],uid=claims["user_id"]))
    db.execute(text("UPDATE refresh_tokens SET revoked=TRUE WHERE session_id=CAST(:sid AS uuid) AND user_id=:uid AND revoked=FALSE"),dict(sid=claims["sid"],uid=claims["user_id"]))
