"""Guarded first-stage concurrency containment; single Arq worker only.
Default: read-only preflight plus new JSON report. --apply: stop backend/worker first.
No changes to docking/cache sources, scientific configuration or database records.
"""
import argparse
import ast
import asyncio
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock, patch

GUARDS = {'api/main.py': '2ca42c447b369afab16432970c974c723a4021b1e406db64da5d113bee4e9cc0', 'cache/redis_client.py': 'a7940eba6c691a522352954b9ac304923a0700e6920a0e956ec7ffa1514e220a', 'data_storage/postgres_manager.py': '8d7986c8231d0893663016eddd6b2fc72dca52084161a8ab678614a14d273a4d', 'docking/docking_cache.py': '601f0100fb4e882c6d4041c5ec439ec87d6bd0977000a57f71016ac97912f0db', 'docking/docking_pipeline.py': 'd0d282be7036a1ef6a65cd2f15904abb3622b801c12c681254803efc661195b1', 'ml_core/cache_first_docking.py': 'be9aff30b430915834ea66315ed9db3fb092e4139220fd21f73b6ec67bf41eb1', 'ml_core/constrained_workflow.py': 'c8378cba94034e8e4e2f82686ecaaa9d62f7d9a44aee88edea9f13782d1b700f', 'ml_core/parallel_docking.py': 'b72063f4245410c7c184414526f1d19f1d56edc9e427b132a1511460e2813afa', 'workers/__init__.py': 'd876ca77f79f1164c3364d28a170039e0aebcf9e51c89e7a7aace84b841c9183', 'workers/tasks.py': '7d49d16a0a9607f3e06e85d11833d436eaae6d3e46a8933aeb61910399681fa9', 'workers/worker.py': 'b56f28a7328002e2a739bd32692742d34d9a74dfe05b50de60fb9f1d04959cf6'}
CHANGES = {'workers/worker.py': [('    queue_name = "arq:queue"\n', '    queue_name = "arq:queue"\n    # Serialize heavy Arq jobs in this single-worker deployment.\n    max_jobs = 1\n')], 'api/main.py': [('UNREACHABLE \u2014 jobs will run inline', 'UNREACHABLE \u2014 live submissions unavailable'), ('    run_id = str(uuid.uuid4())\n\n    # Capture reproducibility metadata', '    # Fail closed rather than execute an unbounded live workflow in the API.\n    pool = await get_arq_pool()\n    if pool is None:\n        raise HTTPException(status_code=503, detail="Pipeline queue unavailable")\n    try:\n        queue_ready = await pool.ping()\n    except Exception:\n        queue_ready = False\n    if not queue_ready:\n        raise HTTPException(status_code=503, detail="Pipeline queue unavailable")\n\n    run_id = str(uuid.uuid4())\n\n    # Capture reproducibility metadata'), ('    # Enqueue to Arq (or fall back to inline for dev)\n    pool = await get_arq_pool()\n    if pool:\n        await pool.enqueue_job(\n            "run_pipeline_task",\n            run_id, req.drug_name, req.target_protein, req.disease, user.email,\n            generation_seed=req.seed,\n            _job_id=run_id,\n        )\n        logger.info(f"Pipeline {run_id} enqueued by {user.email}")\n    else:\n        from workers.tasks import run_pipeline_task\n        asyncio.create_task(\n            run_pipeline_task({}, run_id, req.drug_name, req.target_protein, req.disease, user.email, generation_seed=req.seed)\n        )\n        logger.warning(f"Pipeline {run_id} running inline (no Redis)")', '    # Submit only through the verified Arq queue.\n    await pool.enqueue_job(\n        "run_pipeline_task",\n        run_id, req.drug_name, req.target_protein, req.disease, user.email,\n        generation_seed=req.seed,\n        _job_id=run_id,\n    )\n    logger.info(f"Pipeline {run_id} enqueued by {user.email}")')]}
NEW = {'workers/worker.py': '16a2e6bd15186b597cd2ac3c41f95c4d5f22372f83ed190ef677e520ae52fae4', 'api/main.py': '6bcc317dfb19d04b34150b8bae84ee37a3274aaed8fd3300e00e5a1bc845e84c'}
ROOT = Path('/app')
REPORT = ROOT / 'data/concurrency_guard_preflight_v1.json'

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def prepare(root):
    for name, expected in GUARDS.items():
        check(digest((root/name).read_bytes()) == expected, 'Source mismatch: '+name)
    payloads = {}
    for name, edits in CHANGES.items():
        s = (root/name).read_bytes().decode('utf-8')
        for index, (before, after) in enumerate(edits, 1):
            check(s.count(before)==1, f'Patch anchor mismatch: {name} edit {index}; found {s.count(before)}, expected 1')
            s = s.replace(before, after)
        b = s.encode('utf-8')
        check(digest(b)==NEW[name], 'Payload mismatch: '+name)
        compile(b,name,'exec')
        payloads[name] = b
    return payloads

def tests(payloads):
    tree = ast.parse(payloads['workers/worker.py'])
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='WorkerSettings')
    cap = [n for n in cls.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='max_jobs' for t in n.targets)]
    check(len(cap)==1 and ast.literal_eval(cap[0].value)==1,'Worker cap invalid')
    tree = ast.parse(payloads['api/main.py'])
    fn = next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='start_pipeline_v1')
    fn.decorator_list=[]
    for arg in fn.args.args: arg.annotation=None
    fn.args.defaults=[]
    mod=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
    code=compile(mod,'isolated_endpoint','exec')
    class HTTPException(Exception):
        def __init__(self,status_code,detail): self.status_code=status_code; self.detail=detail
    req=types.SimpleNamespace(drug_name='test',target_protein='test',disease='test',seed=505,n_candidates=200)
    user=types.SimpleNamespace(email='synthetic')
    async def exercise(mode):
        db=Mock(); pc=types.SimpleNamespace(set_status=AsyncMock())
        tracker=Mock();tracker.capture.return_value={'git_commit':None}
        factory=Mock(return_value=tracker)
        cache=types.ModuleType('cache.redis_client')
        cache.check_rate_limit=AsyncMock(return_value=(mode!='limited',1))
        cache.get_pipeline_cache=Mock(return_value=pc)
        repro=types.ModuleType('reproducibility.tracker');repro.ExperimentTracker=factory
        pool=types.SimpleNamespace(ping=AsyncMock(return_value=mode!='ping_false'),enqueue_job=AsyncMock(return_value=object()))
        if mode=='ping_error': pool.ping.side_effect=ConnectionError('synthetic')
        ns={'HTTPException':HTTPException,'get_arq_pool':AsyncMock(return_value=None if mode=='no_pool' else pool), '_db':db,'uuid':types.SimpleNamespace(uuid4=lambda:'synthetic-run'),'logger':Mock()}
        exec(code,ns)
        with patch.dict(sys.modules,{'cache.redis_client':cache,'reproducibility.tracker':repro}):
            try:
                result=await ns['start_pipeline_v1'](None,req,user)
            except HTTPException as exc:
                check(mode!='ok' and exc.status_code==(429 if mode=='limited' else 503),'Wrong rejection')
                db.create_run.assert_not_called();factory.assert_not_called();pool.enqueue_job.assert_not_awaited();pc.set_status.assert_not_awaited()
            else:
                check(mode=='ok' and result['status']=='queued' and result['run_id']=='synthetic-run','Wrong successful response')
                db.create_run.assert_called_once();pc.set_status.assert_awaited_once_with('synthetic-run','pending',layer=0)
                pool.enqueue_job.assert_awaited_once_with('run_pipeline_task','synthetic-run','test','test','test','synthetic',generation_seed=505,_job_id='synthetic-run')
    for mode in ('limited','no_pool','ping_false','ping_error','ok'):
        asyncio.run(exercise(mode))
    return 6

def runtime():
    from arq.worker import Worker
    from workers.worker import WorkerSettings
    import importlib.metadata
    from data_storage.postgres_manager import get_postgres_manager, PipelineRun, PipelineStatus
    signature=inspect.signature(Worker.__init__)
    check('max_jobs' in signature.parameters,'Arq max_jobs unsupported')
    check(not hasattr(WorkerSettings,'max_jobs'),'Original worker has unexpected explicit cap')
    with get_postgres_manager().session() as db:
        active=db.query(PipelineRun).filter(PipelineRun.status.in_([PipelineStatus.PENDING,PipelineStatus.RUNNING])).count()
    cache=ROOT/'data/docking_cache_v1'
    count=sum(p.is_dir() and len(p.name)==64 and all(c in '0123456789abcdef' for c in p.name) for p in cache.iterdir())
    check(count==47,'Unexpected persistent cache entry count')
    return {'arq_version':importlib.metadata.version('arq'),'arq_default_max_jobs':signature.parameters['max_jobs'].default,'active_pipeline_records':active,'persistent_cache_entries':count}

def atomic_write(path, data):
    mode=path.stat().st_mode & 0o777
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.chmod(name,mode);os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--apply',action='store_true')
    mode.add_argument('--self-test',type=Path,metavar='SOURCE_ROOT')
    args=parser.parse_args()
    root=args.self_test if args.self_test else ROOT
    payloads=prepare(root); n=tests(payloads)
    if args.self_test:
        print(f'{n} local source/endpoint tests passed');return
    state=runtime()
    check(state['active_pipeline_records']==0,'Pending/running pipeline records exist; inspect before continuing')
    evidence={'schema':'qdd_concurrency_guard_preflight_v1','passed':True,'source_guards':GUARDS,'new_hashes':NEW,'local_tests_passed':n,'runtime':state,'scope':'single worker process; no global queue cap or concurrency experiment'}
    if not args.apply:
        with REPORT.open('x',encoding='utf-8') as f: json.dump(evidence,f,indent=2,default=str)
        print(json.dumps(evidence['runtime'],indent=2,default=str))
        print('CONCURRENCY GUARD PREFLIGHT PASSED; NO SOURCE CHANGES');return
    prior=json.loads(REPORT.read_text())
    check(prior.get('passed') is True and prior.get('source_guards')==GUARDS and prior.get('new_hashes')==NEW,'Matching preflight required')
    check(prior.get('runtime',{}).get('arq_version')==state['arq_version'],'Arq version changed')
    backup=ROOT/'data/source_backups'/('concurrency_guard_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    originals={name:(ROOT/name).read_bytes() for name in payloads}
    for name,b in originals.items():
        out=backup/name;out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('xb') as f:f.write(b)
        check(digest(out.read_bytes())==GUARDS[name],'Backup checksum mismatch')
    changed=[]
    try:
        for name,b in payloads.items():
            check(digest((ROOT/name).read_bytes())==GUARDS[name],'Concurrent source change: '+name)
            atomic_write(ROOT/name,b);changed.append(name)
            check(digest((ROOT/name).read_bytes())==NEW[name],'Installed checksum mismatch')
        for name,h in GUARDS.items():
            check(digest((ROOT/name).read_bytes())==NEW.get(name,h),'Post-install guard mismatch: '+name)
    except BaseException:
        for name in reversed(changed): atomic_write(ROOT/name,originals[name])
        raise
    print('CONCURRENCY GUARD APPLIED; SINGLE WORKER CAP=1')
    print('Backup:',backup)
    print(json.dumps(NEW,indent=2))

if __name__=='__main__':main()
