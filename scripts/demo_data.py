"""
Demo Data Seeder — populates the platform with 4 pre-run discovery campaigns.
Run once after init_db.py:
    python scripts/demo_data.py

Seeds:
  1. Aspirin      → COX-2   (NSAID baseline)
  2. Ibuprofen    → COX-2   (NSAID comparison)
  3. Imatinib     → BCR-ABL (CML kinase inhibitor)
  4. Osimertinib  → EGFR    (NSCLC — matches our MVP target)
"""
from __future__ import annotations
import sys, os, uuid
from datetime import datetime, timedelta
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

from loguru import logger
from data_storage.postgres_manager import PostgresManager, PipelineStatus

DEMO_RUNS = [
    {
        "drug_name":      "Aspirin",
        "target_protein": "COX-2",
        "disease":        "Inflammation / Pain",
        "best_binding":   -8.4,
        "n_screened":     187,
        "n_optimized":    42,
        "candidates": [
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O",                score: 0.82, "binding_energy": -8.4, "drug_likeness": 0.91, "optimized": False},
            {"smiles": "CC(=O)Oc1ccc(CC(=O)O)cc1",             score: 0.79, "binding_energy": -7.9, "drug_likeness": 0.88, "optimized": True},
            {"smiles": "CC(=O)Oc1ccc(NC(=O)C)cc1",             score: 0.76, "binding_energy": -7.6, "drug_likeness": 0.85, "optimized": True},
        ],
        "pubmed_count":   12,
        "runtime_s":      142,
    },
    {
        "drug_name":      "Ibuprofen",
        "target_protein": "COX-2",
        "disease":        "Inflammation / Pain",
        "best_binding":   -9.1,
        "n_screened":     203,
        "n_optimized":    58,
        "candidates": [
            {"smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",           score: 0.86, "binding_energy": -9.1, "drug_likeness": 0.93, "optimized": False},
            {"smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)N",           score: 0.83, "binding_energy": -8.7, "drug_likeness": 0.91, "optimized": True},
            {"smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)NC",          score: 0.81, "binding_energy": -8.4, "drug_likeness": 0.89, "optimized": True},
        ],
        "pubmed_count":   18,
        "runtime_s":      158,
    },
    {
        "drug_name":      "Imatinib",
        "target_protein": "BCR-ABL",
        "disease":        "Chronic Myeloid Leukemia (CML)",
        "best_binding":   -11.2,
        "n_screened":     241,
        "n_optimized":    67,
        "candidates": [
            {"smiles": "Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C", score: 0.91, "binding_energy": -11.2, "drug_likeness": 0.88, "optimized": False},
            {"smiles": "Cc1ccc(cc1Nc2nccc(n2)c3ccncc3)NC(=O)c4ccc(cc4)CN5CCNCC5",    score: 0.89, "binding_energy": -10.8, "drug_likeness": 0.86, "optimized": True},
        ],
        "pubmed_count":   31,
        "runtime_s":      204,
    },
    {
        "drug_name":      "Osimertinib",
        "target_protein": "EGFR",
        "disease":        "Non-Small Cell Lung Cancer (NSCLC)",
        "best_binding":   -12.1,
        "n_screened":     256,
        "n_optimized":    74,
        "candidates": [
            {"smiles": "C=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1N(C)CCN(C)C",      score: 0.94, "binding_energy": -12.1, "drug_likeness": 0.90, "optimized": False},
            {"smiles": "C=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1N(C)CCN1CCOCC1",   score: 0.92, "binding_energy": -11.7, "drug_likeness": 0.89, "optimized": True},
            {"smiles": "C=CC(=O)Nc1cc2c(Nc3cccc(Cl)c3)ncnc2cc1N(C)CCN(C)C",         score: 0.90, "binding_energy": -11.3, "drug_likeness": 0.87, "optimized": True},
        ],
        "pubmed_count":   44,
        "runtime_s":      231,
    },
]


def seed_demo_runs():
    db = PostgresManager()

    logger.info("Seeding demo pipeline runs...")
    seeded = 0
    for demo in DEMO_RUNS:
        run_id = f"demo-{demo['drug_name'].lower()}-{uuid.uuid4().hex[:6]}"
        started = datetime.utcnow() - timedelta(hours=random.randint(1, 48))
        completed = started + timedelta(seconds=demo["runtime_s"])

        # Create the run
        db.create_run(
            run_id=run_id,
            drug_name=demo["drug_name"],
            target_protein=demo["target_protein"],
            disease=demo["disease"],
            submitted_by="demo@quantumdrug.ai",
            config={
                "seed": 42,
                "demo": True,
                "pubmed_count": demo["pubmed_count"],
            },
        )

        # Mark completed with full metadata
        db.update_run(
            run_id,
            status=PipelineStatus.COMPLETED,
            current_layer=8,
            completed_at=completed,
            agent_logs=[
                {"agent": "planner",      "msg": f"Plan: target={demo['target_protein']}, priority=HIGH", "ts": started.isoformat()},
                {"agent": "research",     "msg": f"{demo['pubmed_count']} PubMed papers retrieved",        "ts": (started + timedelta(seconds=15)).isoformat()},
                {"agent": "knowledge",    "msg": "Knowledge Graph context retrieved",                         "ts": (started + timedelta(seconds=30)).isoformat()},
                {"agent": "screening",    "msg": f"{demo['n_screened']} molecules screened via Ensemble",  "ts": (started + timedelta(seconds=60)).isoformat()},
                {"agent": "optimization", "msg": f"{demo['n_optimized']} structures optimized via GA+RL", "ts": (started + timedelta(seconds=100)).isoformat()},
                {"agent": "quantum",      "msg": "VQE + QAOA warm-start complete",                            "ts": (started + timedelta(seconds=150)).isoformat()},
                {"agent": "docking",      "msg": f"Best ΔG = {demo['best_binding']} kcal/mol",            "ts": (started + timedelta(seconds=200)).isoformat()},
                {"agent": "report",       "msg": "IEEE-style report generated",                                "ts": completed.isoformat()},
            ],
        )

        # Save candidates
        for i, cand in enumerate(demo["candidates"]):
            db.save_candidate({
                "run_id":         run_id,
                "smiles":         cand["smiles"],
                "overall_score":  cand["score"],
                "binding_score":  cand["binding_energy"],
                "drug_likeness":  cand["drug_likeness"],
                "toxicity_score": round(random.uniform(0.05, 0.25), 3),
                "quantum_score":  round(random.uniform(0.7, 0.95), 3),
                "rank":           i + 1,
                "shap_values":    {"MolWt": 0.12, "MolLogP": -0.08, "TPSA": 0.05},
            })

        logger.success(
            f"  ✓ {demo['drug_name']} → {demo['target_protein']} "
            f"[{len(demo['candidates'])} candidates, ΔG={demo['best_binding']}]"
        )
        seeded += 1

    logger.success(f"Demo seeding complete: {seeded} runs added.")


if __name__ == "__main__":
    seed_demo_runs()
