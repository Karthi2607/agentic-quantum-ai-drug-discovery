"""Account-scoped read-only experiment summaries. No scientific computation."""
import math
from data_storage.postgres_manager import PipelineRun, PipelineStatus


def _number(v):
    return v if type(v) in (int, float) and math.isfinite(v) else None


def _integer(v, low, high):
    return v if type(v) is int and low <= v <= high else None


def summarize(row):
    typed = row.snapshot_schema == 'qdd_results_v1' and isinstance(row.candidates, list)
    candidates = [c for c in row.candidates if isinstance(c, dict)] if typed else []
    scores = [_number(c.get('score', c.get('overall_score'))) for c in candidates]
    scores = [v for v in scores if v is not None]
    energies = [_number(c.get('binding_energy')) for c in candidates
                if c.get('docking_method') == 'AutoDock Vina'
                and isinstance(c.get('docking_metadata'), dict)
                and c['docking_metadata'].get('simulated') is False]
    energies = [v for v in energies if v is not None]
    rep = row.reproducibility if isinstance(row.reproducibility, dict) else {}
    request = row.request_config if isinstance(row.request_config, dict) else {}
    # The reproducibility wrapper contains the original submitted request.
    # Explicit invalid nested values remain unknown; never substitute generation budgets.
    seed = _integer(request['seed'], 0, 4294967295) if 'seed' in request else _integer(row.seed, 0, 4294967295)
    if 'seed' not in request and seed is None: seed = _integer(rep.get('seed'), 0, 4294967295)
    count = _integer(request['n_candidates'], 1, 2147483647) if 'n_candidates' in request else _integer(row.n_candidates, 1, 2147483647)
    if 'n_candidates' not in request and count is None: count = _integer(rep.get('n_candidates'), 1, 2147483647)
    return dict(run_id=row.run_id, drug_name=row.drug_name, target_protein=row.target_protein,
                disease=row.disease, status=row.status.value if isinstance(row.status, PipelineStatus) else str(row.status),
                started_at=row.started_at.isoformat() if row.started_at else None,
                completed_at=row.completed_at.isoformat() if row.completed_at else None,
                seed=seed, n_candidates=count, retained_candidates=len(candidates) if typed else None,
                best_vina=min(energies) if energies else None, top_composite=max(scores) if scores else None)


def list_experiments(db, email, page=1, page_size=12, q='', target='', status='', sort='newest'):
    if not isinstance(email, str) or not email: raise ValueError('Missing account identity')
    if not 1 <= page <= 100000 or not 1 <= page_size <= 50: raise ValueError('Invalid page')
    if status not in ('', 'pending', 'running', 'completed', 'failed') or sort not in ('newest', 'oldest'): raise ValueError('Invalid filters')
    if len(q)>120 or len(target)>255: raise ValueError('Filter too long')
    from sqlalchemy import or_
    R = PipelineRun
    owned = db.query(R).filter(R.submitted_by == email)
    targets = [r[0] for r in owned.with_entities(R.target_protein).filter(R.target_protein.isnot(None)).distinct().order_by(R.target_protein).all() if r[0]]
    filtered = owned
    if q.strip():
        term = q.strip()
        filtered = filtered.filter(or_(*(col.icontains(term, autoescape=True) for col in (R.run_id, R.drug_name, R.target_protein, R.disease))))
    if target: filtered = filtered.filter(R.target_protein == target)
    if status: filtered = filtered.filter(R.status == PipelineStatus(status))
    total = filtered.count()
    ordering = (R.started_at.desc().nullslast(), R.id.desc()) if sort == 'newest' else (R.started_at.asc().nullslast(), R.id.asc())
    # Only selected summary fields, never the full report, paths, logs or owner address.
    rows = filtered.with_entities(R.run_id, R.drug_name, R.target_protein, R.disease, R.status,
        R.started_at, R.completed_at, R.config['seed'].label('seed'),
        R.config['n_candidates'].label('n_candidates'), R.config['reproducibility'].label('reproducibility'),
        R.config['config'].label('request_config'),
        R.config['qdd_results_v1']['schema'].label('snapshot_schema'),
        R.config['qdd_results_v1']['candidates'].label('candidates')).order_by(*ordering).offset((page-1)*page_size).limit(page_size).all()
    return dict(items=[summarize(r) for r in rows], total=total, page=page, page_size=page_size, targets=targets)
