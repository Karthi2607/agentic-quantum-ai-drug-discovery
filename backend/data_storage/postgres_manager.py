"""
Layer 2 – Data Storage: PostgreSQL via SQLAlchemy.
v2: Added serialise helpers on ORM models, disease field on PipelineRun,
    get_run_stats(), and get_top_candidates() returning plain dicts.
"""
from datetime import datetime
import math
import json
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text,
    DateTime, JSON, ForeignKey, Enum as SAEnum, Boolean, text,
)
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker, Session
from sqlalchemy.pool import QueuePool
import enum
from loguru import logger
from contextlib import contextmanager

from config import settings


class Base(DeclarativeBase):
    pass


# ── Enums ─────────────────────────────────────────────────────────────────────

class PipelineStatus(str, enum.Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"


class AgentRole(str, enum.Enum):
    RESEARCH   = "research"
    GENERATION = "generation"
    SCREENING  = "screening"
    QUANTUM    = "quantum"
    DOCKING    = "docking"
    REPORT     = "report"


# ── ORM Models ────────────────────────────────────────────────────────────────

class Molecule(Base):
    __tablename__ = "molecules"

    id                = Column(Integer, primary_key=True, autoincrement=True)
    name              = Column(String(255), nullable=False, index=True)
    smiles            = Column(Text)
    inchi             = Column(Text)
    inchikey          = Column(String(27), unique=True, index=True)
    molecular_formula = Column(String(100))
    molecular_weight  = Column(Float)
    cid               = Column(Integer, index=True)
    chembl_id         = Column(String(20), index=True)
    alogp             = Column(Float)
    hbd               = Column(Integer)
    hba               = Column(Integer)
    psa               = Column(Float)
    ro5_violations    = Column(Integer)
    max_phase         = Column(Integer)
    source            = Column(JSON)
    created_at        = Column(DateTime, default=datetime.utcnow)
    updated_at        = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    properties   = relationship("MoleculeProperty", back_populates="molecule", cascade="all, delete")
    docking_runs = relationship("DockingResult",    back_populates="molecule", cascade="all, delete")
    candidates   = relationship("Candidate",        back_populates="molecule", cascade="all, delete")

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "smiles": self.smiles,
            "inchikey": self.inchikey, "molecular_weight": self.molecular_weight,
            "chembl_id": self.chembl_id, "ro5_violations": self.ro5_violations,
            "source": self.source, "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class MoleculeProperty(Base):
    __tablename__ = "molecule_properties"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    molecule_id   = Column(Integer, ForeignKey("molecules.id"), nullable=False)
    property_name = Column(String(100), nullable=False)
    value         = Column(Float)
    confidence    = Column(Float)
    method        = Column(String(50))
    created_at    = Column(DateTime, default=datetime.utcnow)

    molecule = relationship("Molecule", back_populates="properties")


class ProteinTarget(Base):
    __tablename__ = "protein_targets"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    name         = Column(String(255), nullable=False, index=True)
    pdb_id       = Column(String(4), index=True)
    uniprot_id   = Column(String(10), index=True)
    chembl_id    = Column(String(20), index=True)
    organism     = Column(String(100))
    disease      = Column(String(255))
    target_type  = Column(String(50))
    pdb_file_url = Column(Text)
    created_at   = Column(DateTime, default=datetime.utcnow)

    docking_runs = relationship("DockingResult", back_populates="target", cascade="all, delete")


class DockingResult(Base):
    __tablename__ = "docking_results"

    id                = Column(Integer, primary_key=True, autoincrement=True)
    molecule_id       = Column(Integer, ForeignKey("molecules.id"), nullable=False)
    target_id         = Column(Integer, ForeignKey("protein_targets.id"), nullable=False)
    run_id            = Column(String(36), index=True)
    binding_energy    = Column(Float)
    rmsd_lb           = Column(Float)
    rmsd_ub           = Column(Float)
    num_modes         = Column(Integer)
    best_mode_poses   = Column(JSON)
    quantum_optimized = Column(Boolean, default=False)
    quantum_energy    = Column(Float)
    created_at        = Column(DateTime, default=datetime.utcnow)

    molecule = relationship("Molecule", back_populates="docking_runs")
    target   = relationship("ProteinTarget", back_populates="docking_runs")

    def to_dict(self) -> dict:
        return {
            "id": self.id, "run_id": self.run_id,
            "binding_energy": self.binding_energy,
            "quantum_energy": self.quantum_energy,
            "quantum_optimized": self.quantum_optimized,
            "num_modes": self.num_modes,
        }


class Candidate(Base):
    __tablename__ = "candidates"

    id             = Column(Integer, primary_key=True, autoincrement=True)
    molecule_id    = Column(Integer, ForeignKey("molecules.id"), nullable=True)
    run_id         = Column(String(36), index=True)
    smiles         = Column(Text)
    overall_score  = Column(Float)
    binding_score  = Column(Float)
    drug_likeness  = Column(Float)
    toxicity_score = Column(Float)
    quantum_score  = Column(Float)
    rank           = Column(Integer)
    shap_values    = Column(JSON)
    report_path    = Column(Text)
    created_at     = Column(DateTime, default=datetime.utcnow)

    molecule = relationship("Molecule", back_populates="candidates")

    def to_dict(self) -> dict:
        return {
            "rank":          self.rank,
            "smiles":        self.smiles,
            "overall_score": self.overall_score,
            "binding_score": self.binding_score,
            "drug_likeness": self.drug_likeness,
            "toxicity_score": self.toxicity_score,
            "quantum_score": self.quantum_score,
            "shap_values":   self.shap_values,
        }


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    id             = Column(Integer, primary_key=True, autoincrement=True)
    run_id         = Column(String(36), unique=True, nullable=False, index=True)
    drug_name      = Column(String(255))
    target_protein = Column(String(255))
    disease        = Column(String(255))        # ← new field
    submitted_by   = Column(String(255))        # ← user email
    status         = Column(SAEnum(PipelineStatus), default=PipelineStatus.PENDING)
    current_layer  = Column(Integer, default=0)
    agent_logs     = Column(JSON, default=list)
    config         = Column(JSON)               # reproducibility metadata lives here
    started_at     = Column(DateTime, default=datetime.utcnow)
    completed_at   = Column(DateTime)
    error          = Column(Text)

    def to_dict(self) -> dict:
        return {
            "run_id":        self.run_id,
            "drug_name":     self.drug_name,
            "target_protein": self.target_protein,
            "disease":       self.disease,
            "submitted_by":  self.submitted_by,
            "status":        self.status,
            "current_layer": self.current_layer,
            "started_at":    self.started_at.isoformat() if self.started_at else None,
            "completed_at":  self.completed_at.isoformat() if self.completed_at else None,
            "error":         self.error,
        }


class AgentLog(Base):
    __tablename__ = "agent_logs"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    run_id    = Column(String(36), index=True, nullable=False)
    agent     = Column(SAEnum(AgentRole), nullable=False)
    message   = Column(Text)
    data      = Column(JSON)
    timestamp = Column(DateTime, default=datetime.utcnow)


RESULTS_KEY = "qdd_results_v1"

def json_safe(value):
    """Convert numerical scalars and nonfinite values to strict JSON."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    raise TypeError(f"Unsupported result type: {type(value).__name__}")

def result_snapshot(run):
    config = run.config if isinstance(run.config, dict) else {}
    snapshot = config.get(RESULTS_KEY)
    return snapshot if isinstance(snapshot, dict) else {}


# ── Database Manager ──────────────────────────────────────────────────────────

class PostgresManager:
    def __init__(self, db_url: str = None):
        self.engine = create_engine(
            db_url or settings.POSTGRES_URL,
            poolclass=QueuePool,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
        )
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_tables(self) -> None:
        """Create all tables. Imports auth models to register them with Base."""
        try:
            from auth.models import User, RefreshToken  # registers with Base
        except ImportError:
            logger.warning("auth.models not importable — auth tables not created")
        Base.metadata.create_all(self.engine)
        logger.info("PostgreSQL: all tables created / verified.")

    @contextmanager
    def session(self) -> Session:
        db = self.SessionLocal()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    # ── Molecules ─────────────────────────────────────────────────────────────

    def upsert_molecule(self, record_dict: dict) -> Molecule:
        with self.session() as db:
            existing = db.query(Molecule).filter_by(
                inchikey=record_dict.get("inchikey")
            ).first()
            if existing:
                for k, v in record_dict.items():
                    if hasattr(existing, k) and v is not None:
                        setattr(existing, k, v)
                db.flush()
                return existing
            mol = Molecule(**{k: v for k, v in record_dict.items() if hasattr(Molecule, k)})
            db.add(mol)
            db.flush()
            return mol

    def get_molecule(self, molecule_id: int) -> Molecule | None:
        with self.session() as db:
            return db.query(Molecule).filter_by(id=molecule_id).first()

    def list_molecules(self, limit: int = 100) -> list[dict]:
        with self.session() as db:
            rows = db.query(Molecule).order_by(Molecule.created_at.desc()).limit(limit).all()
            return [r.to_dict() for r in rows]

    # ── Pipeline Runs ─────────────────────────────────────────────────────────

    def create_run(
        self, run_id: str, drug_name: str, target_protein: str,
        config: dict, disease: str = "", submitted_by: str = "",
    ) -> PipelineRun:
        with self.session() as db:
            run = PipelineRun(
                run_id=run_id, drug_name=drug_name,
                target_protein=target_protein, disease=disease,
                submitted_by=submitted_by, status=PipelineStatus.PENDING,
                config=config,
            )
            db.add(run)
            db.flush()
            return run

    def update_run(self, run_id: str, **kwargs) -> None:
        with self.session() as db:
            db.query(PipelineRun).filter_by(run_id=run_id).update(kwargs)

    def mark_cancelled(self, run_id: str, email: str) -> bool:
        with self.session() as db:
            count = (db.query(PipelineRun).filter_by(run_id=run_id)
                     .filter(PipelineRun.status.in_([PipelineStatus.PENDING, PipelineStatus.RUNNING]))
                     .update({"status": PipelineStatus.FAILED,
                              "error": f"Cancelled by {email}",
                              "completed_at": datetime.utcnow()}, synchronize_session=False))
            return count == 1

    def get_run(self, run_id: str) -> PipelineRun | None:
        with self.session() as db:
            return db.query(PipelineRun).filter_by(run_id=run_id).first()

    def get_run_stats(self) -> dict:
        """Return counts per status for the monitoring dashboard."""
        with self.session() as db:
            from sqlalchemy import func
            rows = db.query(PipelineRun.status, func.count()).group_by(PipelineRun.status).all()
            return {str(status): count for status, count in rows}

    def log_agent(self, run_id: str, agent: AgentRole, message: str, data: dict = None) -> None:
        with self.session() as db:
            log = AgentLog(run_id=run_id, agent=agent, message=message, data=data or {})
            db.add(log)

    # ── Docking ───────────────────────────────────────────────────────────────

    def save_docking_result(self, result_dict: dict) -> DockingResult:
        with self.session() as db:
            r = DockingResult(**{k: v for k, v in result_dict.items() if hasattr(DockingResult, k)})
            db.add(r)
            db.flush()
            return r

    # ── Candidates ────────────────────────────────────────────────────────────

    def save_candidate(self, candidate_dict: dict) -> Candidate:
        with self.session() as db:
            c = Candidate(**{k: v for k, v in candidate_dict.items() if hasattr(Candidate, k)})
            db.add(c)
            db.flush()
            return c

    def complete_run(self, run_id: str, final_state: dict) -> None:
        """Atomically replace this run's candidate rows and store typed results."""
        if final_state.get("status") != "complete":
            raise ValueError("Pipeline did not finish")
        candidates = []
        for i, raw in enumerate(final_state.get("final_candidates", [])[:10], 1):
            cand = json_safe(dict(raw))
            # Internal filesystem paths are not necessary for API display.
            cand.pop("docking_pose_file", None)
            cand.update(rank=i, overall_score=cand.get("score"),
                        binding_score=cand.get("binding_energy"),
                        toxicity_score=cand.get("toxicity"),
                        quantum_score=None, quantum_energy=None)
            candidates.append(cand)
        report = dict(final_state.get("report") or {})
        report.pop("final_candidates", None)
        report.pop("top_candidate", None)
        snapshot = json_safe({
            "schema": "qdd_results_v1",
            "candidates": candidates,
            "quantum_results": final_state.get("quantum_results", []),
            "quantum_selection": final_state.get("quantum_selection", {}),
            "report": report,
        })
        logs = json_safe(final_state.get("agent_logs", []))
        # Fail before writing if any payload cannot be represented as strict JSON.
        json.dumps(snapshot, allow_nan=False)
        json.dumps(logs, allow_nan=False)
        with self.session() as db:
            run = db.query(PipelineRun).filter_by(run_id=run_id).with_for_update().one()
            if run.status != PipelineStatus.RUNNING:
                raise ValueError(f"Cannot complete run in status {run.status}")
            db.query(Candidate).filter_by(run_id=run_id).delete(synchronize_session=False)
            for cand in candidates:
                db.add(Candidate(
                    run_id=run_id, smiles=cand.get("smiles"),
                    overall_score=cand.get("overall_score"),
                    binding_score=cand.get("binding_score"),
                    toxicity_score=cand.get("toxicity_score"),
                    drug_likeness=cand.get("drug_likeness"),
                    quantum_score=None, rank=cand["rank"],
                    shap_values=cand.get("shap_values"),
                ))
            run.config = {**(run.config or {}), RESULTS_KEY: snapshot}
            run.agent_logs = logs
            run.status = PipelineStatus.COMPLETED
            run.current_layer = 8
            run.completed_at = datetime.utcnow()
            run.error = None

    def get_top_candidates(self, run_id: str, limit: int = 10) -> list[dict]:
        """Return stored final rank for new runs; retain legacy ordering otherwise."""
        with self.session() as db:
            run = db.query(PipelineRun).filter_by(run_id=run_id).first()
            snapshot = result_snapshot(run) if run else {}
            if snapshot.get("schema") == "qdd_results_v1":
                return snapshot.get("candidates", [])[:limit]
            rows = (
                db.query(Candidate).filter_by(run_id=run_id)
                .order_by(Candidate.overall_score.desc().nullslast())
                .limit(limit).all()
            )
            return [r.to_dict() for r in rows]


# ── Singleton accessor (audit finding C-8) ─────────────────────────────────────
#
# Before this fix, `PostgresManager()` was instantiated separately in 9
# different places across the codebase — auth/rbac.py, auth/routes.py,
# api/main.py, api/routes/extra.py (x2, INSIDE per-request handlers),
# health/checker.py, workers/tasks.py (x2, INSIDE per-task functions),
# and reproducibility/tracker.py. Each call creates its own SQLAlchemy
# engine with pool_size=10 + max_overflow=20 (up to 30 connections each);
# the per-request/per-task ones accumulate a fresh pool on every call
# rather than reusing one, risking Postgres connection exhaustion
# (default max_connections=100) under moderate concurrent load.
#
# get_postgres_manager() is the single supported way to obtain a
# PostgresManager in application code from here on — it lazily creates
# exactly one instance per process and returns that same instance on every
# subsequent call. It's also a valid FastAPI dependency
# (`db: PostgresManager = Depends(get_postgres_manager)`).
#
# PostgresManager() itself is intentionally left unrestricted (still a
# normal constructor, not a private/guarded one) — tests throughout the
# suite construct/patch it directly (`patch("data_storage.postgres_manager.
# PostgresManager")`), and turning it into an enforced singleton class
# would have broken that isolation. The discipline is "always go through
# get_postgres_manager() in real request/task code," not "the class
# physically prevents a second instance."

_postgres_manager_singleton: "PostgresManager | None" = None


def get_postgres_manager() -> "PostgresManager":
    """Return the process-wide PostgresManager singleton, creating it on
    first use. Use this everywhere instead of calling PostgresManager()
    directly (see module-level comment above for why)."""
    global _postgres_manager_singleton
    if _postgres_manager_singleton is None:
        _postgres_manager_singleton = PostgresManager()
        logger.info("PostgresManager singleton created (one shared connection pool for this process).")
    return _postgres_manager_singleton
