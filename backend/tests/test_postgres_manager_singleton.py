"""Regression test for audit finding C-8 — PostgresManager connection-pool
proliferation. get_postgres_manager() must be a true process-wide singleton:
calling it repeatedly must never construct a second SQLAlchemy engine/pool."""
from unittest.mock import patch, MagicMock


def test_get_postgres_manager_returns_same_instance():
    import data_storage.postgres_manager as pm

    # Reset module-level singleton state so this test is independent of
    # whatever earlier imports/tests may have already created.
    pm._postgres_manager_singleton = None

    with patch.object(pm, "PostgresManager") as MockCls:
        MockCls.return_value = MagicMock(name="the_one_instance")

        first  = pm.get_postgres_manager()
        second = pm.get_postgres_manager()
        third  = pm.get_postgres_manager()

        assert first is second is third
        # The underlying constructor must only run once, no matter how many
        # times get_postgres_manager() is called.
        MockCls.assert_called_once()

    pm._postgres_manager_singleton = None  # don't leak state to other tests
