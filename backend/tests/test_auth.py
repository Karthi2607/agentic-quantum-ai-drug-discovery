"""
Auth route tests — focused on the C-1 privilege-escalation fix.

register() must never let the client set their own role: the first user
in the system is bootstrapped to ADMIN, and every user after that is
forced to VIEWER regardless of what `role` is sent in the request body.
Role changes after signup are only possible via the admin-gated
PATCH /auth/users/{id}/role endpoint (also covered here).
"""
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


def _make_user(id=1, email="user@example.com", role="viewer", is_active=True, full_name=None):
    """Build a MagicMock that looks enough like the User ORM model for
    the response_model=UserProfile serialization to succeed."""
    from datetime import datetime
    u = MagicMock()
    u.id, u.email, u.full_name = id, email, full_name
    u.role, u.is_active = role, is_active
    u.created_at = datetime.utcnow()
    return u


@pytest.fixture(scope="module")
def client():
    with patch("ml_core.gnn_model.PropertyPredictor", MagicMock), \
         patch("xai.report_generator.SHAPExplainer",  MagicMock), \
         patch("xai.report_generator.ReportGenerator", MagicMock), \
         patch("data_storage.postgres_manager.PostgresManager", MagicMock):
        from api.main import app
        return TestClient(app, raise_server_exceptions=False)


def _mock_session(db_mock):
    """Wire MockDB (a MagicMock standing in for auth.routes._db) so that
    `with _db.session() as db:` yields db_mock."""
    ctx = MagicMock()
    ctx.__enter__ = MagicMock(return_value=db_mock)
    ctx.__exit__  = MagicMock(return_value=False)
    return ctx


class TestRegistrationCannotEscalatePrivilege:
    """Regression tests for audit finding C-1."""

    def test_first_user_becomes_admin_regardless_of_requested_role(self, client):
        with patch("auth.routes._db") as mock_db, \
             patch("auth.routes._get_user_by_email", return_value=None):
            db_session = MagicMock()
            db_session.query.return_value.count.return_value = 0     # no users yet
            mock_db.session.return_value = _mock_session(db_session)

            created = {}

            def _add(user):
                created["user"] = user

            db_session.add.side_effect = _add

            def _flush():
                  from datetime import datetime
                  created["user"].id = 1
                  created["user"].created_at = datetime.utcnow()

            db_session.flush.side_effect = _flush

            r = client.post("/auth/register", json={
            "email": "first@example.com",
            "password": "supersecret1",
            "role": "viewer",
            })
            
            
            assert r.status_code == 201
            assert r.json()["role"] == "admin"

    def test_second_user_forced_to_viewer_even_when_admin_requested(self, client):
        """The core C-1 regression test: a self-registration payload of
        {"role": "admin"} must NOT grant admin — this was the vulnerability."""
        with patch("auth.routes._db") as mock_db, \
             patch("auth.routes._get_user_by_email", return_value=None):
            db_session = MagicMock()
            db_session.query.return_value.count.return_value = 5     # users already exist
            mock_db.session.return_value = _mock_session(db_session)

            created = {}
            def _add(user):
                created["user"] = user
                user.id = 42
                from datetime import datetime
                user.created_at = datetime.utcnow()
            db_session.add.side_effect = _add

            r = client.post("/auth/register", json={
                "email": "attacker@example.com", "password": "supersecret1",
                "role": "admin",   # attempted privilege escalation
            })
            assert r.status_code == 201
            assert r.json()["role"] == "viewer"          # NOT admin
            assert created["user"].role.value == "viewer"

    def test_second_user_with_no_role_field_defaults_to_viewer(self, client):
        """Backward compatibility: clients that don't send `role` at all
        still get a normal viewer account."""
        with patch("auth.routes._db") as mock_db, \
             patch("auth.routes._get_user_by_email", return_value=None):
            db_session = MagicMock()
            db_session.query.return_value.count.return_value = 3
            mock_db.session.return_value = _mock_session(db_session)
            def _add(user):
              from datetime import datetime
              user.id = 7
              user.created_at = datetime.utcnow()

            db_session.add.side_effect = _add

            r = client.post("/auth/register", json={
                "email": "normal@example.com", "password": "supersecret1",
            })
            assert r.status_code == 201
            assert r.json()["role"] == "viewer"

def test_duplicate_email_rejected(client):
        with patch("auth.routes._get_user_by_email", return_value=_make_user()):
            r = client.post("/auth/register", json={
                "email": "user@example.com", "password": "supersecret1",
            })
            assert r.status_code == 400


class TestRoleChangeRequiresAdmin:
    def test_role_change_without_token_rejected(self, client):
        r = client.patch("/auth/users/42/role", json={"role": "admin"})
        assert r.status_code == 401

    def test_role_change_with_viewer_token_rejected(self, client):
        from auth.jwt_handler import create_access_token
        token = create_access_token(user_id=1, email="viewer@example.com", role="viewer")
        with patch("auth.rbac._db") as mock_rbac_db:
            db_session = MagicMock()
            db_session.query.return_value.filter_by.return_value.first.return_value = \
                _make_user(id=1, email="viewer@example.com", role="viewer")
            mock_rbac_db.session.return_value = _mock_session(db_session)

            r = client.patch(
                "/auth/users/42/role",
                json={"role": "admin"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert r.status_code == 403
