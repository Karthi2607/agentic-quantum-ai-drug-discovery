"""
Config validation tests — audit finding H-8.

_check_production_secrets() must refuse to boot when JWT_SECRET /
POSTGRES_PASSWORD / NEO4J_PASSWORD are still at their placeholder
defaults, UNLESS DEBUG=true or DEMO_MODE=true (local dev / public demo
are explicitly exempt so they keep working with zero .env edits).

Tested by constructing Settings directly (with _env_file=None so the
test doesn't pick up whatever .env happens to be on disk) rather than by
re-importing the config module, since `settings = get_settings()` runs
once at module import time and is shared process-wide.
"""
import pytest
from config import (
    Settings,
    InsecureDefaultConfigError,
    _check_production_secrets,
    _DEFAULT_JWT_SECRET,
    _DEFAULT_POSTGRES_PASSWORD,
    _DEFAULT_NEO4J_PASSWORD,
)


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


class TestFailsFastOnDefaultSecrets:
    def test_raises_when_all_defaults_and_not_demo_or_debug(self):
        s = _settings(DEBUG=False, DEMO_MODE=False)
        with pytest.raises(InsecureDefaultConfigError) as exc:
            _check_production_secrets(s)
        msg = str(exc.value)
        assert "JWT_SECRET" in msg
        assert "POSTGRES_PASSWORD" in msg
        assert "NEO4J_PASSWORD" in msg

    def test_raises_when_only_one_secret_is_default(self):
        s = _settings(
            DEBUG=False, DEMO_MODE=False,
            JWT_SECRET="a-real-generated-secret",
            POSTGRES_PASSWORD="a-real-password",
            NEO4J_PASSWORD=_DEFAULT_NEO4J_PASSWORD,  # still default
        )
        with pytest.raises(InsecureDefaultConfigError) as exc:
            _check_production_secrets(s)
        msg = str(exc.value)
        assert "insecure placeholder default values: NEO4J_PASSWORD." in msg
    def test_does_not_raise_in_demo_mode(self):
        s = _settings(DEBUG=False, DEMO_MODE=True)
        _check_production_secrets(s)  # must not raise

    def test_does_not_raise_in_debug_mode(self):
        s = _settings(DEBUG=True, DEMO_MODE=False)
        _check_production_secrets(s)  # must not raise

    def test_does_not_raise_with_real_secrets_configured(self):
        s = _settings(
            DEBUG=False, DEMO_MODE=False,
            JWT_SECRET="a-real-generated-secret",
            POSTGRES_PASSWORD="a-real-password",
            NEO4J_PASSWORD="another-real-password",
        )
        _check_production_secrets(s)  # must not raise
