"""
Central configuration — v2.
Phase 1 fixes:
  - JWT_SECRET now has a default (no longer crashes without .env) (Bug 11)
  - ANTHROPIC_API_KEY now has a default empty string (Bug 11)
  - Added GNN_DROPOUT field (Bug 21 — referenced in models/gnn/predict.py)
  - Added DEMO_MODE field
Phase 2A fix:
  - H-8: refuses to start with default JWT_SECRET/POSTGRES_PASSWORD/
    NEO4J_PASSWORD unless DEBUG=true or DEMO_MODE=true — see
    _check_production_secrets() below. This does not reintroduce Bug 11:
    DEBUG=true (local dev) and DEMO_MODE=true (public demo) still boot
    with zero .env edits, exactly as before.
"""
from __future__ import annotations
import secrets
from functools import lru_cache
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── App ─────────────────────────────────────────────────────────────────
    APP_NAME:    str  = "Quantum Drug Discovery Platform"
    APP_VERSION: str  = "2.0.0"
    DEBUG:       bool = False
    LOG_LEVEL:   str  = "INFO"

    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8501",
        "http://frontend:80",
        "http://frontend",
    ]

    # ── Auth / JWT ───────────────────────────────────────────────────────────
    # Default is a placeholder — override with a real secret in .env.
    # A missing JWT_SECRET no longer crashes the application (Bug 11).
    JWT_SECRET: str = Field(
        default="change-me-generate-with-secrets-token-hex-32",
        env="JWT_SECRET",
    )

    # ── API Keys ─────────────────────────────────────────────────────────────
    # Empty default — pipeline agents will fail gracefully when calling Claude
    # if the key is not set, but the API server itself will start. (Bug 11)
    ANTHROPIC_API_KEY: str = Field(default="", env="ANTHROPIC_API_KEY")

    # ── PostgreSQL ───────────────────────────────────────────────────────────
    POSTGRES_HOST:     str = "localhost"
    POSTGRES_PORT:     int = 5432
    POSTGRES_DB:       str = "drugdiscovery"
    POSTGRES_USER:     str = "admin"
    POSTGRES_PASSWORD: str = "changeme"

    @property
    def POSTGRES_URL(self) -> str:
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # ── Redis ────────────────────────────────────────────────────────────────
    REDIS_HOST:     str        = "localhost"
    REDIS_PORT:     int        = 6379
    REDIS_DB:       int        = 0
    REDIS_PASSWORD: str | None = None

    @property
    def REDIS_URL(self) -> str:
        auth = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
        return f"redis://{auth}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    # ── Neo4j ────────────────────────────────────────────────────────────────
    NEO4J_URI:      str = "bolt://localhost:7687"
    NEO4J_USER:     str = "neo4j"
    NEO4J_PASSWORD: str = "changeme"

    # ── MLflow ───────────────────────────────────────────────────────────────
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"

    # ── External Data APIs ───────────────────────────────────────────────────
    PUBCHEM_BASE_URL:  str = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    CHEMBL_BASE_URL:   str = "https://www.ebi.ac.uk/chembl/api/data"
    PDB_BASE_URL:      str = "https://data.rcsb.org/rest/v1"
    DRUGBANK_BASE_URL: str = "https://go.drugbank.com/structures"

    # ── Quantum ──────────────────────────────────────────────────────────────
    QUANTUM_BACKEND: str = "aer_simulator"
    QUANTUM_SHOTS:   int = 1024
    VQE_MAX_ITER:    int = 100
    QAOA_LAYERS:     int = 3

    # ── ML ───────────────────────────────────────────────────────────────────
    MODEL_CHECKPOINT_DIR: str   = "./checkpoints"
    GNN_HIDDEN_DIM:       int   = 256
    GNN_NUM_LAYERS:       int   = 4
    GNN_DROPOUT:          float = 0.1   # Added — Bug 21
    BATCH_SIZE:           int   = 32
    LEARNING_RATE:        float = 1e-4

    # ── Docking ──────────────────────────────────────────────────────────────
    AUTODOCK_EXHAUSTIVENESS: int = 8
    DOCKING_NUM_MODES:       int = 9

    # ── Reporting ────────────────────────────────────────────────────────────
    REPORT_OUTPUT_DIR: str = "./reports"

    # ── Demo mode ────────────────────────────────────────────────────────────
    DEMO_MODE: bool = False

    class Config:
        env_file = ".env"
        extra    = "ignore"


# ── H-8: refuse to start with default secrets outside DEMO_MODE/DEBUG ──────────
#
# Bug 11 (see module docstring) deliberately removed the old crash-on-missing
# -JWT_SECRET behavior so local dev didn't need a hand-edited .env. That also
# meant the app would boot silently with JWT_SECRET/POSTGRES_PASSWORD/
# NEO4J_PASSWORD left at their well-known placeholder values in ANY
# environment, including a real deployment — combined with the C-1/C-6
# auth issues, an unedited default here is a full-compromise path.
#
# This restores a fail-fast check, but scoped precisely per the audit: it
# only fires when BOTH DEBUG=false AND DEMO_MODE=false. Local dev
# (DEBUG=true) and public demo deployments (DEMO_MODE=true) are explicitly
# exempt and keep working exactly as before with no .env edits required.

_DEFAULT_JWT_SECRET       = "change-me-generate-with-secrets-token-hex-32"
_DEFAULT_POSTGRES_PASSWORD = "changeme"
_DEFAULT_NEO4J_PASSWORD    = "changeme"


class InsecureDefaultConfigError(RuntimeError):
    """Raised at startup when placeholder secrets are still in use outside
    DEMO_MODE/DEBUG (audit finding H-8). Intentionally a hard failure, not
    a logged warning — see the module-level comment above for why."""


def _check_production_secrets(s: "Settings") -> None:
    if s.DEMO_MODE or s.DEBUG:
        return  # explicitly allowed: local dev and public demo deployments

    insecure = []
    if not s.JWT_SECRET.strip() or s.JWT_SECRET == _DEFAULT_JWT_SECRET:
        insecure.append("JWT_SECRET")
    if not s.POSTGRES_PASSWORD.strip() or s.POSTGRES_PASSWORD == _DEFAULT_POSTGRES_PASSWORD:
        insecure.append("POSTGRES_PASSWORD")
    if not s.NEO4J_PASSWORD.strip() or s.NEO4J_PASSWORD == _DEFAULT_NEO4J_PASSWORD:
        insecure.append("NEO4J_PASSWORD")

    if insecure:
        raise InsecureDefaultConfigError(
            "Refusing to start: the following secrets are empty or still set to their "
            f"insecure placeholder default values: {', '.join(insecure)}.\n"
            "\n"
            "An unedited default here is a full-compromise path, not a minor "
            "issue — fix ONE of the following and restart:\n"
            "\n"
            "  1. Set real values in your .env file, e.g.:\n"
            "       JWT_SECRET=$(python -c \"import secrets; print(secrets.token_hex(32))\")\n"
            "       POSTGRES_PASSWORD=<a real password>\n"
            "       NEO4J_PASSWORD=<a real password>\n"
            "\n"
            "  2. Local development machine → set DEBUG=true in .env\n"
            "\n"
            "  3. Public demo deployment with no real user data → set DEMO_MODE=true in .env\n"
        )


@lru_cache()
def get_settings() -> Settings:
    s = Settings()
    _check_production_secrets(s)
    return s


settings = get_settings()
