"""Cache-first routing. Scientific cache format and keys remain unchanged."""
import os
import time
from pathlib import Path

def enabled():
    flag = os.environ.get("QDD_CACHE_FIRST", "0")
    if flag not in ("0", "1"):
        raise ValueError("QDD_CACHE_FIRST must be 0 or 1")
    return flag == "1" and os.environ.get("QDD_DOCKING_CACHE", "0") == "1"

def try_hit(pipeline, smiles, receptor):
    """Return only verified hits; leave misses and corruption to the locked child."""
    if not enabled():
        return None
    from docking.docking_pipeline import DockingPipeline, DockingResult, VINA_AVAILABLE, MEEKO_AVAILABLE
    from docking.docking_cache import Cache, fingerprint
    if (type(pipeline) is not DockingPipeline or not VINA_AVAILABLE or
            not MEEKO_AVAILABLE or pipeline.config.seed <= 0):
        return None
    started = time.perf_counter()
    spec = fingerprint(pipeline, smiles, receptor)
    root = Path(__file__).resolve().parents[1] / "data" / "docking_cache_v1"
    cache = Cache(root)
    key = cache.key(spec)
    with cache.locked(key):
        try:
            entry = cache.read(spec)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
            return None
        return cache.materialize(spec, entry, pipeline.tmp, receptor, DockingResult, started)

def dispatch(items, hit, miss, run_ordered, workers):
    """Resolve hits first; route only unresolved rows; restore original order."""
    items = list(items)
    out = [None] * len(items)
    pending = []
    for i, row in enumerate(items):
        result = hit(row)
        if result is None:
            pending.append((i, row))
        else:
            out[i] = result
    if pending:
        results = run_ordered([row for _, row in pending], miss, workers)
        if len(results) != len(pending):
            raise RuntimeError("Cache-first result count mismatch")
        for (i, row), result in zip(pending, results):
            if result is None or result.get("smiles") != row.get("smiles"):
                raise RuntimeError("Cache-first result identity mismatch")
            out[i] = result
    for row, result in zip(items, out):
        if result is None or result.get("smiles") != row.get("smiles"):
            raise RuntimeError("Cache-first result identity mismatch")
    return out, dict(parent_hits=len(items)-len(pending), subprocess_jobs=len(pending))
