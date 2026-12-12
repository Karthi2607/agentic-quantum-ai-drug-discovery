"""
Auth Models — SQLAlchemy ORM tables for users, roles, and refresh tokens.
Added alongside existing postgres_manager.py tables (same Base via import).
"""
from __future__ import annotations
import enum
from datetime import datetime
from sqlalchemy import Column, Integer, String, Boolean, DateTime, Enum as SAEnum, Text, ForeignKey
from sqlalchemy.orm import relationship
from data_storage.postgres_manager import Base   # share the same declarative Base


class Role(str, enum.Enum):
    ADMIN      = "admin"       # full access — start/stop pipelines, manage users
    RESEARCHER = "researcher"  # start pipelines, view/export results
    VIEWER     = "viewer"      # read-only GET endpoints only


class User(Base):
    __tablename__ = "users"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    email           = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name       = Column(String(255))
    role            = Column(SAEnum(Role), default=Role.VIEWER, nullable=False)
    is_active       = Column(Boolean, default=True)
    created_at      = Column(DateTime, default=datetime.utcnow)
    last_login      = Column(DateTime)

    refresh_tokens  = relationship("RefreshToken", back_populates="user", cascade="all, delete")

    def __repr__(self) -> str:
        return f"<User {self.email} [{self.role}]>"


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    user_id    = Column(Integer, ForeignKey("users.id"), nullable=False)
    token_hash = Column(String(255), nullable=False, index=True)  # SHA-256 of the raw token
    expires_at = Column(DateTime, nullable=False)
    revoked    = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="refresh_tokens")
