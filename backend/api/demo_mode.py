"""
Demo Mode — returns pre-cached results instantly without heavy computation.

Enable by setting DEMO_MODE=true in .env
Used for presentation day fallback if live pipeline is slow or unavailable.

When DEMO_MODE=true:
  POST /api/pipeline/start → creates a run using pre-seeded demo data
  GET  /api/pipeline/{id}  → returns completed state immediately (no waiting)
  WebSocket                → sends synthetic events with small delays
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from os import environ

DEMO_MODE = environ.get("DEMO_MODE", "false").lower() == "true"

DEMO_CANDIDATES = [
    {
        "rank": 1, "smiles": "C=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1N(C)CCN(C)C",
        "overall_score": 0.94, "binding_score": -12.1, "drug_likeness": 0.90,
        "toxicity_score": 0.08, "quantum_score": 0.91, "optimized": False,
    },
    {
        "rank": 2, "smiles": "C=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1N(C)CCN1CCOCC1",
        "overall_score": 0.92, "binding_score": -11.7, "drug_likeness": 0.89,
        "toxicity_score": 0.10, "quantum_score": 0.88, "optimized": True,
    },
    {
        "rank": 3, "smiles": "C=CC(=O)Nc1cc2c(Nc3cccc(Cl)c3)ncnc2cc1N(C)CCN(C)C",
        "overall_score": 0.90, "binding_score": -11.3, "drug_likeness": 0.87,
        "toxicity_score": 0.12, "quantum_score": 0.85, "optimized": True,
    },
]

DEMO_LOGS = [
    {"agent": "planner",      "msg": "High priority: EGFR kinase inhibition for NSCLC", "ts": None},
    {"agent": "research",     "msg": "Retrieved 44 PubMed articles on EGFR inhibitors", "ts": None},
    {"agent": "knowledge",    "msg": "KG: 3 pathways, 8 similar drugs found", "ts": None},
    {"agent": "screening",    "msg": "Ensemble GNN screened 256 molecules (ADMET)", "ts": None},
    {"agent": "optimization", "msg": "GA optimizer: 74 structures, +0.041 improvement", "ts": None},
    {"agent": "quantum",      "msg": "VQE+QAOA warm-start: top-3 selected", "ts": None},
    {"agent": "docking",      "msg": "AutoDock: best ΔG = -12.1 kcal/mol", "ts": None},
    {"agent": "report",       "msg": "IEEE report generated (PDF + DOCX)", "ts": None},
]


async def demo_pipeline_run(run_id: str, drug: str, target: str) -> dict:
    """Simulate a completed pipeline run for demo mode."""
    now = datetime.utcnow().isoformat()
    logs = [{**log, "ts": now} for log in DEMO_LOGS]
    return {
        "run_id":          run_id,
        "status":          "completed",
        "drug_name":       drug,
        "target_protein":  target,
        "disease":         "NSCLC",
        "current_layer":   8,
        "agent_logs":      logs,
        "top_candidates":  DEMO_CANDIDATES,
        "total_screened":  256,
        "total_optimized": 74,
        "pubmed_count":    44,
        "optimization_result": {
            "strategy_used":  "genetic",
            "n_evaluated":    74,
            "improvement":    0.041,
            "best_score":     0.940,
            "seed_best_score":0.899,
            "runtime_seconds":8.2,
        },
        "started_at":    now,
        "completed_at":  now,
    }


async def stream_demo_events(websocket, run_id: str) -> None:
    """Stream synthetic pipeline events for demo mode WebSocket."""
    for i, log in enumerate(DEMO_LOGS):
        await asyncio.sleep(1.2)
        agent_id = log["agent"]
        await websocket.send_json({
            "type":   "layer",
            "layer":  i + 1,
            "agent":  agent_id,
            "msg":    log["msg"],
            "run_id": run_id,
        })
    await asyncio.sleep(0.5)
    await websocket.send_json({
        "type":        "completed",
        "run_id":      run_id,
        "status":      "completed",
        "n_candidates": len(DEMO_CANDIDATES),
    })
