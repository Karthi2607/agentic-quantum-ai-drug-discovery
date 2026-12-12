"""Run-owner-only on-demand model explanations; no arbitrary input/checkpoint."""
from threading import Lock
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from auth.models import User
from auth.rbac import get_current_user, check_run_ownership
from data_storage.postgres_manager import get_postgres_manager, result_snapshot
from ml_core.model_attribution import explain_saved, AttributionError, TASKS, METHODS
from loguru import logger

router = APIRouter(tags=["Model attribution"])
_busy = Lock()

@router.get("/api/v1/pipeline/{run_id}/attribution/{rank}")
def saved_attribution(run_id: str, response: Response,
                      rank: int = Path(ge=1, le=100),
                      target: str = Query("solubility", max_length=32),
                      method: str = Query("integrated_gradients", max_length=32),
                      user: User = Depends(get_current_user)):
    run = get_postgres_manager().get_run(run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    check_run_ownership(run.submitted_by, user)
    if run.status != "completed":
        raise HTTPException(409, "Completed experiment required")
    if target not in TASKS or method not in METHODS:
        raise HTTPException(422, "Unsupported attribution target or method")
    matches = [c for c in (result_snapshot(run) or {}).get("candidates", []) if c.get("rank") == rank]
    if len(matches) != 1:
        raise HTTPException(404, "Saved candidate unavailable")
    if not _busy.acquire(blocking=False):
        raise HTTPException(429, "Another attribution is running; retry after it completes")
    try:
        result = explain_saved(matches[0], target, method)
    except AttributionError as exc:
        raise HTTPException(409, str(exc)) from None
    except Exception:
        logger.exception("Model attribution failed")
        raise HTTPException(503, "Model attribution unavailable; inspect backend logs") from None
    finally:
        _busy.release()
    response.headers["Cache-Control"] = "no-store"
    return {**result, "run_id": run_id, "rank": rank}
