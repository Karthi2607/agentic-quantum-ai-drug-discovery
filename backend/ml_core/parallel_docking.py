"""Bounded, ordered subprocess docking for constrained discovery."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

CHILD = """
import json, sys
from docking.docking_pipeline import DockingPipeline, configure_reference_target
from ml_core.constrained_workflow import dock_one
from data_ingestion.target_registry import is_egfr_target, configure_target
smiles, target = json.loads(sys.argv[1])
pipe = DockingPipeline()
receptor = configure_target(pipe, target) if is_egfr_target(target) else configure_reference_target(pipe, target)
result = dock_one(pipe, receptor, {"smiles": smiles}, "1M17") if is_egfr_target(target) else dock_one(pipe, receptor, {"smiles": smiles})
print("QDD_FULL_DOCK_RESULT=" + json.dumps(result, allow_nan=False), flush=True)
"""


def cpu_capacity():
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.is_file():
        limit, period = quota.read_text().split()
        if limit != "max":
            count = min(count, int(limit) / int(period))
    return count


def worker_configuration():
    raw = os.environ.get("QDD_DOCKING_WORKERS", "1")
    if raw not in ("1", "2", "4"):
        raise ValueError("QDD_DOCKING_WORKERS must be 1, 2 or 4")
    requested = int(raw)
    capacity = cpu_capacity()
    effective = max(w for w in (1, 2, 4) if w <= requested and (w == 1 or 2*w <= capacity))
    return requested, effective, capacity


def run_ordered(items, runner, workers):
    items = list(items)
    if workers not in (1, 2, 4):
        raise ValueError("Invalid docking worker count")
    if workers == 1 or len(items) <= 1:
        return [runner(row) for row in items]
    ordered = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(runner, row): i for i, row in enumerate(items)}
        for future in as_completed(futures):
            ordered[futures[future]] = future.result()
    return ordered


def isolated_dock(row, target):
    # Fresh interpreter and Vina object for every job. No inherited mutable
    # model, pipeline or RDKit RNG object. An infrastructure error fails the
    # experiment; a normal unsuccessful dock retains the original failure fields.
    child = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps([row["smiles"], target])],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True, text=True, timeout=180,
    )
    if child.returncode:
        raise RuntimeError("Docking subprocess failed: " + (child.stderr or child.stdout)[-1800:])
    prefix = "QDD_FULL_DOCK_RESULT="
    lines = [s[len(prefix):] for s in child.stdout.splitlines() if s.startswith(prefix)]
    if len(lines) != 1:
        raise RuntimeError("Missing unique docking subprocess result")
    value = json.loads(lines[0])
    required = {"smiles", "docking_success", "binding_energy", "docking_poses",
                "docking_method", "docking_metadata", "docking_pose_file",
                "docking_error", "docking_receptor_pdb_id", "selection_eligible"}
    if not isinstance(value, dict) or not required <= value.keys() or value["smiles"] != row["smiles"]:
        raise RuntimeError("Invalid docking subprocess result")
    if type(value["docking_success"]) is not bool:
        raise RuntimeError("Invalid docking subprocess status")
    return dict(row, **value)
