"""One-time recovery of the 45 reviewed August 2026 pipeline records.
Run only in a one-off worker container with backend/worker stopped.
Default: preview only. --apply: archive then mark exact rows failed atomically.
No Redis writes, source edits, deletions or docking.
"""
import argparse
import asyncio
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path('/app')
DATA = ROOT / 'data'
GUARDS = {
    'data_storage/postgres_manager.py': '8d7986c8231d0893663016eddd6b2fc72dca52084161a8ab678614a14d273a4d',
    'workers/worker.py': 'b56f28a7328002e2a739bd32692742d34d9a74dfe05b50de60fb9f1d04959cf6',
    'ml_core/constrained_workflow.py': 'c8378cba94034e8e4e2f82686ecaaa9d62f7d9a44aee88edea9f13782d1b700f',
    'docking/docking_cache.py': '601f0100fb4e882c6d4041c5ec439ec87d6bd0977000a57f71016ac97912f0db',
}
IDS = '''54b0ad8c-f69b-48dd-acf6-d6f077f15c18
f5f5bc8f-bbd2-4fd3-b89b-f96f1c928000
67db6783-5dd2-4442-a194-c384ceda1bd6
1446cdb6-5e83-4827-b31a-987e056a5271
873dc091-3ca4-48a0-8c7b-664bff722fd5
fe77ba2f-bcd7-49cc-8080-31a3bf218173
df482190-c602-4171-a84e-ccff58564b85
441067e1-bf40-417d-8244-9f9ba32be763
17b529b4-9bf3-4dd6-b677-5f173282d33d
bcf9e54d-5134-44f1-b0bc-c06579f54ddb
4767b569-3240-439e-8234-5e7bc8e2edee
c9ce5754-31f1-49e3-bf47-84b37f612e7e
1c6b1234-7b4b-472a-aaff-d83f5a6eaed6
eab1ca30-a1bf-4e5c-8fed-ebe1470d8797
14b9b4d9-4ce0-48e7-9f67-a17319824e3c
65888883-93f1-496f-9f42-1dd52d5d3ca2
114e6bf1-d5e7-49bf-884e-479b8a59aa3a
5776fa11-5f81-48af-bee1-aebe81f67135
606a3e23-ed97-4b5b-a17e-f222cca9bc71
d3fc2e47-7f95-40e2-8ad3-588dab7051e8
c2a30243-158d-4ca7-a4a0-1c88a6452057
7b4a8be5-4c92-42d7-8eca-2cc9bff49b8f
875c1090-50cc-40db-a8f5-91ff46c58788
f1631721-7b22-4f7b-8d5b-c91590d5a84f
bd1a38d5-97c9-4ab0-8a23-7f99e17693a5
d95ee265-3b65-482f-ba60-90b7ed94e673
3785c429-4ed7-4a51-838b-62c4d1d21d6a
a538fe0c-7526-4a2b-bc59-10f3ebd0fb5c
a10691fd-4ac4-4b9b-aac7-9fa2a34c15dc
e67947b4-8ae1-4b1f-ac43-381e0fb2fa60
fae79881-6cfa-4cdc-a4de-7ffb32ef4c14
6a1b3cad-9046-4eec-852a-1a48c5cd98ae
62d9ef22-4e88-4ab6-81c0-cf819111c462
30c54207-3699-4bb1-943f-60be9ac456ef
fda47fb9-087e-4caf-823b-79ca9c4e6466
965ec547-d717-4b36-97c6-0aaa59aab36f
69105460-685d-46d4-a5a4-32c49cb2f584
3418c7b4-fd1c-4e5a-8258-7d87dbd9197e
a765b1c7-44d5-4516-ac68-d1a806dd97c2
a1fe9557-5d47-40d1-a407-1d6cbbe23f23
d5c77616-d985-4c5f-bef9-b1fb6de78579
3ac2f52f-b566-4d78-adbc-a1e59abb84c7
5891860d-9235-4eac-a8b2-a8ba8743d143
dd2ba10c-7c49-4275-887f-ca3b4065d0b3
521c6740-db1e-42a1-90ab-38b9bacc5131'''.split()
EXPECTED = {rid: 'pending' if i < 40 else 'running' for i, rid in enumerate(IDS)}
REASON = 'Historical orphan reconciliation: August 2026 submission; no surviving Arq job or execution marker; original failure cause unknown.'

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def snapshot(row):
    return {col.key: getattr(row, col.key) for col in row.__table__.columns}

def enumval(value):
    return getattr(value, 'value', value)

def validate(records):
    check(len(records)==45 and {r['run_id'] for r in records}==set(EXPECTED), 'Active IDs differ from reviewed set')
    for r in records:
        rid=r['run_id']
        check(enumval(r['status'])==EXPECTED[rid], 'Status changed: '+rid)
        check(r['drug_name']=='Aspirin' and r['target_protein']=='COX-2', 'Identity changed: '+rid)
        check(r['started_at'] is not None and datetime(2026,8,6)<=r['started_at']<datetime(2026,8,8), 'Date changed: '+rid)
        check(r['current_layer']==0 and not r['agent_logs'] and r['completed_at'] is None, 'Execution evidence changed: '+rid)
        check(not (r.get('config') or {}).get('qdd_results_v1'), 'Scientific report exists: '+rid)

async def check_queue():
    from arq import create_pool
    from arq.jobs import Job
    from arq.constants import in_progress_key_prefix
    from workers.worker import WorkerSettings
    pool=await create_pool(WorkerSettings.redis_settings)
    try:
        queue=WorkerSettings.queue_name
        check(queue=='arq:queue', 'Unexpected queue')
        check(await pool.zcard(queue)==0, 'Queue not empty')
        async for key in pool.scan_iter(match=in_progress_key_prefix+'*'):
            raise RuntimeError('In-progress marker exists')
        for rid in IDS:
            check(enumval(await Job(rid,pool,_queue_name=queue).status())=='not_found', 'Arq job exists: '+rid)
        check(await pool.zcard(queue)==0, 'Queue changed during verification')
    finally:
        await pool.aclose()

def write_new(path, obj):
    import os
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj,f,indent=2,default=str,allow_nan=False)
        f.flush(); os.fsync(f.fileno())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true')
    args=p.parse_args()
    check(len(IDS)==len(set(IDS))==45,'Invalid ID allowlist')
    for name,h in GUARDS.items():
        check(sha(ROOT/name)==h,'Source guard mismatch: '+name)
    cache=DATA/'docking_cache_v1'
    check(sum(x.is_dir() and len(x.name)==64 and all(c in '0123456789abcdef' for c in x.name) for x in cache.iterdir())==47,'Cache count changed')
    from sqlalchemy import text
    from data_storage.postgres_manager import get_postgres_manager, PipelineRun, PipelineStatus, Candidate, DockingResult, AgentLog
    manager=get_postgres_manager()
    now=datetime.utcnow()
    active_status=[PipelineStatus.PENDING,PipelineStatus.RUNNING]
    with manager.session() as db:
        # Prevent concurrent pipeline row writes during the transaction.
        db.execute(text("SET LOCAL lock_timeout = '5s'"))
        db.execute(text('LOCK TABLE pipeline_runs IN SHARE ROW EXCLUSIVE MODE'))
        rows=db.query(PipelineRun).filter(PipelineRun.status.in_(active_status)).all()
        records=[snapshot(r) for r in rows]
        validate(records)
        for model in (Candidate,DockingResult,AgentLog):
            check(db.query(model).filter(model.run_id.in_(IDS)).count()==0,'Related records exist in '+model.__tablename__+'; manual review required')
        asyncio.run(check_queue())
        print('Reviewed records:',len(records))
        print('Status counts:',dict(Counter(enumval(r['status']) for r in records)))
        print('Queue empty; all 45 Arq jobs absent; no related scientific rows')
        if not args.apply:
            print('ORPHAN RECOVERY PREFLIGHT PASSED; NO DATABASE CHANGES')
            return
        backup=DATA/('orphan_recovery_backup_'+now.strftime('%Y%m%dT%H%M%S_%fZ')+'.json')
        write_new(backup, {'schema':'qdd_orphan_recovery_backup_v1','captured_at_utc':now,'records':records})
        print('Backup:',backup, 'SHA256:',sha(backup),flush=True)
        asyncio.run(check_queue())
        for row in rows:
            row.status=PipelineStatus.FAILED
            row.error=REASON
            row.completed_at=now
        db.flush()
        check(db.query(PipelineRun).filter(PipelineRun.status.in_(active_status)).count()==0,'Active records remain; rolling back')
        check(db.query(PipelineRun).filter(PipelineRun.run_id.in_(IDS),PipelineRun.status==PipelineStatus.FAILED).count()==45,'Recovery count mismatch')
    # session() commits on successful exit; verify using a fresh session.
    with manager.session() as db:
        check(db.query(PipelineRun).filter(PipelineRun.run_id.in_(IDS),PipelineRun.status==PipelineStatus.FAILED).count()==45,'Post-commit verification failed')
        check(db.query(PipelineRun).filter(PipelineRun.status.in_(active_status)).count()==0,'New active records appeared')
    print('ORPHAN RECOVERY COMMITTED; 45 FAILED; 0 ACTIVE; NO RECORDS DELETED')

if __name__=='__main__':
    main()
