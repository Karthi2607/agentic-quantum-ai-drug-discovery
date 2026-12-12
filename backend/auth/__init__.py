"""Auth module — JWT, RBAC, user management."""
from auth.jwt_handler import create_access_token, create_refresh_token, decode_access_token, verify_password, hash_password
from auth.models import User, Role, RefreshToken
from auth.rbac import get_current_user, require_researcher, require_admin

__all__ = [
    "create_access_token", "create_refresh_token", "decode_access_token",
    "verify_password", "hash_password",
    "User", "Role", "RefreshToken",
    "get_current_user", "require_researcher", "require_admin",
]
