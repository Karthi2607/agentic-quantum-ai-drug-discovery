"""Authenticated run-specific docking viewer endpoint; no client file paths."""
from fastapi import APIRouter, Depends, HTTPException, Path, Response
from auth.models import User
from auth.rbac import get_current_user, check_run_ownership
from data_storage.postgres_manager import get_postgres_manager, result_snapshot
from api.docking_structures import load_structure, StructureError

router = APIRouter(tags=['Docking evidence'])

@router.get('/api/v1/pipeline/{run_id}/docking/{rank}/{mode}')
def saved_docking_pose(run_id: str, response: Response, rank: int = Path(ge=1,le=100),
                       mode: int = Path(ge=1,le=50), user: User = Depends(get_current_user)):
    run=get_postgres_manager().get_run(run_id)
    if run is None: raise HTTPException(404,'Run not found')
    check_run_ownership(run.submitted_by,user)
    if run.status != 'completed': raise HTTPException(409,'Completed experiment required')
    snapshot=result_snapshot(run) or {}
    matches=[c for c in snapshot.get('candidates',[]) if c.get('rank')==rank]
    if len(matches)!=1: raise HTTPException(404,'Saved candidate unavailable')
    try:
        result=load_structure(matches[0],mode)
    except (StructureError,OSError,UnicodeError) as exc:
        # Never expose host filesystem paths or arbitrary file contents.
        raise HTTPException(409, str(exc) if isinstance(exc,StructureError) else 'Saved coordinates unavailable') from None
    response.headers['Cache-Control']='no-store'
    return {**result,'run_id':run_id,'rank':rank}
