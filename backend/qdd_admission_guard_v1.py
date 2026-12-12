"""QDD bounded admission V1: single API process, single Arq worker.
Default preflight is read-only except report creation. --apply requires offline services.
No distributed queue guarantee; ambiguous enqueue outcomes require reconciliation.
"""
import argparse, ast, asyncio, hashlib, json, os, sys, tempfile, types
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock, patch
from contextlib import contextmanager
import base64, zlib
GUARDS = {'api/main.py': '6bcc317dfb19d04b34150b8bae84ee37a3274aaed8fd3300e00e5a1bc845e84c', 'cache/redis_client.py': 'a7940eba6c691a522352954b9ac304923a0700e6920a0e956ec7ffa1514e220a', 'data_storage/postgres_manager.py': '8d7986c8231d0893663016eddd6b2fc72dca52084161a8ab678614a14d273a4d', 'docking/docking_cache.py': '601f0100fb4e882c6d4041c5ec439ec87d6bd0977000a57f71016ac97912f0db', 'docking/docking_pipeline.py': 'd0d282be7036a1ef6a65cd2f15904abb3622b801c12c681254803efc661195b1', 'ml_core/cache_first_docking.py': 'be9aff30b430915834ea66315ed9db3fb092e4139220fd21f73b6ec67bf41eb1', 'ml_core/constrained_workflow.py': 'c8378cba94034e8e4e2f82686ecaaa9d62f7d9a44aee88edea9f13782d1b700f', 'ml_core/parallel_docking.py': 'b72063f4245410c7c184414526f1d19f1d56edc9e427b132a1511460e2813afa', 'workers/__init__.py': 'd876ca77f79f1164c3364d28a170039e0aebcf9e51c89e7a7aace84b841c9183', 'workers/tasks.py': '7d49d16a0a9607f3e06e85d11833d436eaae6d3e46a8933aeb61910399681fa9', 'workers/worker.py': '16a2e6bd15186b597cd2ac3c41f95c4d5f22372f83ed190ef677e520ae52fae4'}
NEW = 'b811849e88b43f96825cdce41d63978f7900673f0bfca9a335d9e28ce71ef063'
PAYLOAD = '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'
ROOT = Path("/app")
REPORT = ROOT / "data/admission_guard_preflight_v1.json"

def check(ok, msg):
    if not ok: raise RuntimeError(msg)
def digest(b): return hashlib.sha256(b).hexdigest()
def prepare(root):
    for name, h in GUARDS.items():
        check(digest((root/name).read_bytes())==h, "Source mismatch: "+name)
    b=zlib.decompress(base64.b64decode(PAYLOAD))
    check(digest(b)==NEW,"Payload mismatch")
    compile(b,"api/main.py","exec")
    return b
def atomic_write(path, data):
    mode=path.stat().st_mode & 0o777
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.chmod(name,mode);os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)

def tests(payload):
    tree=ast.parse(payload)
    fn=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='start_pipeline_v1')
    fn.decorator_list=[]; fn.args.defaults=[]
    for arg in fn.args.args: arg.annotation=None
    code=compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])), 'endpoint', 'exec')
    class HTTPException(Exception):
        def __init__(self,status_code,detail): self.status_code=status_code; self.detail=detail
    async def exercise(mode):
        state={'db': 3 if mode=='db_full' else 0,'queue':3 if mode=='queue_full' else 0}
        records=[]
        db=Mock(); db.create_run.side_effect=lambda **kw: (records.append(kw),state.__setitem__('db',state['db']+1))
        query=Mock(); query.filter.return_value.count.side_effect=lambda: state['db']
        @contextmanager
        def session(): yield types.SimpleNamespace(query=Mock(return_value=query))
        db.session=session
        cache=types.ModuleType('cache.redis_client'); cache.check_rate_limit=AsyncMock(return_value=(mode!='limited',0 if mode=='rate_down' else 6 if mode=='limited' else 1))
        pc=types.SimpleNamespace(set_status=AsyncMock()); cache.get_pipeline_cache=lambda:pc
        if mode=='mirror_down': pc.set_status.side_effect=ConnectionError()
        repro=types.ModuleType('reproducibility.tracker'); tracker=Mock(); tracker.capture.return_value={}; repro.ExperimentTracker=Mock(return_value=tracker)
        pg=types.ModuleType('data_storage.postgres_manager'); pg.PipelineRun=types.SimpleNamespace(status=Mock())
        async def enqueue(*args,**kw):
            await asyncio.sleep(0)
            if mode=='enqueue_down': raise ConnectionError()
            if mode=='enqueue_none': return None
            state['queue']+=1; return object()
        pool=types.SimpleNamespace(ping=AsyncMock(return_value=mode!='ping_false'),zcard=AsyncMock(side_effect=lambda key:state['queue']),enqueue_job=AsyncMock(side_effect=enqueue))
        if mode=='queue_down': pool.zcard.side_effect=ConnectionError()
        ns={'HTTPException':HTTPException,'get_arq_pool':AsyncMock(return_value=None if mode=='no_pool' else pool),'_db':db,'uuid':__import__('uuid'),'logger':Mock(),'PipelineStatus':types.SimpleNamespace(PENDING='pending',RUNNING='running'),'_PIPELINE_OUTSTANDING_LIMIT':3,'_pipeline_admission_lock':asyncio.Lock()}
        exec(code,ns)
        req=types.SimpleNamespace(drug_name='test',target_protein='test',disease='test',seed=505,n_candidates=200)
        async def call(i):
            try: return await ns['start_pipeline_v1'](None,req,types.SimpleNamespace(email=str(i)))
            except HTTPException as exc: return exc
        with patch.dict(sys.modules,{'cache.redis_client':cache,'reproducibility.tracker':repro,'data_storage.postgres_manager':pg}):
            if mode=='concurrent':
                outcomes=await asyncio.gather(*(call(i) for i in range(5)))
                check(sum(isinstance(x,dict) for x in outcomes)==3 and sum(isinstance(x,HTTPException) and x.status_code==429 for x in outcomes)==2,'Concurrent admission cap failed')
                check(len(records)==state['queue']==3,'Concurrent side effect mismatch');return
            result=await call(0)
            if mode in ('ok','mirror_down'):
                check(isinstance(result,dict) and result['status']=='queued' and len(records)==1 and state['queue']==1,'Success failed')
            elif mode in ('enqueue_down','enqueue_none'):
                check(isinstance(result,HTTPException) and result.status_code==503 and len(records)==1 and result.detail['run_id']==records[0]['run_id'],'Uncertain enqueue handling failed')
            else:
                expected=429 if mode in ('limited','queue_full','db_full') else 503
                check(isinstance(result,HTTPException) and result.status_code==expected and not records and pool.enqueue_job.await_count==0,'Rejection failed: '+mode)
    modes=('ok','limited','rate_down','no_pool','ping_false','queue_down','queue_full','db_full','mirror_down','enqueue_down','enqueue_none','concurrent')
    for mode in modes: asyncio.run(exercise(mode))
    return len(modes)

async def runtime():
    from arq import create_pool
    from arq.constants import in_progress_key_prefix
    from workers.worker import WorkerSettings
    from data_storage.postgres_manager import get_postgres_manager, PipelineRun, PipelineStatus
    check(WorkerSettings.max_jobs==1 and WorkerSettings.queue_name=='arq:queue','Worker settings changed')
    pool=await create_pool(WorkerSettings.redis_settings)
    try:
        count=await pool.zcard(WorkerSettings.queue_name)
        markers=[k async for k in pool.scan_iter(match=in_progress_key_prefix+'*')]
    finally: await pool.aclose()
    with get_postgres_manager().session() as db:
        active=db.query(PipelineRun).filter(PipelineRun.status.in_([PipelineStatus.PENDING,PipelineStatus.RUNNING])).count()
    cache=sum(p.is_dir() and len(p.name)==64 and all(c in '0123456789abcdef' for c in p.name) for p in (ROOT/'data/docking_cache_v1').iterdir())
    check(count==0 and not markers and active==0,'Nonempty queue or active database rows')
    check(cache==47,'Unexpected cache count')
    return {'queue_members':count,'in_progress':len(markers),'active_db_records':active,'cache_entries':cache,'worker_max_jobs':1}

def main():
    parser=argparse.ArgumentParser(description=__doc__); mode=parser.add_mutually_exclusive_group(); mode.add_argument('--apply',action='store_true'); mode.add_argument('--self-test',type=Path); a=parser.parse_args()
    b=prepare(a.self_test or ROOT); n=tests(b)
    if a.self_test: print(f'{n} synthetic endpoint tests passed');return
    state=asyncio.run(runtime()); evidence={'schema':'qdd_admission_guard_v1','passed':True,'source_guards':GUARDS,'new_api_sha256':NEW,'synthetic_tests_passed':n,'runtime':state,'capacity':3,'scope':'one API process, one worker; no external producers; uncertain enqueue retained for reconciliation'}
    if not a.apply:
        with REPORT.open('x',encoding='utf-8') as f: json.dump(evidence,f,indent=2)
        print(json.dumps(state));print('ADMISSION GUARD PREFLIGHT PASSED; NO SOURCE CHANGES');return
    prior=json.loads(REPORT.read_text());check(prior.get('passed') is True and prior.get('source_guards')==GUARDS and prior.get('new_api_sha256')==NEW,'Matching preflight required')
    path=ROOT/'api/main.py'; original=path.read_bytes();check(digest(original)==GUARDS['api/main.py'],'Source changed')
    backup=ROOT/'data/source_backups'/('admission_guard_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))/'api/main.py';backup.parent.mkdir(parents=True,exist_ok=False)
    with backup.open('xb') as f: f.write(original);f.flush();os.fsync(f.fileno())
    check(digest(backup.read_bytes())==GUARDS['api/main.py'],'Backup mismatch')
    try:
        atomic_write(path,b)
        for name,h in GUARDS.items(): check(digest((ROOT/name).read_bytes())==(NEW if name=='api/main.py' else h),'Post-install mismatch: '+name)
    except BaseException:
        atomic_write(path,original);raise
    print('ADMISSION GUARD APPLIED; SINGLE API CAP=3');print('Backup:',backup);print('API SHA256:',NEW)
if __name__=='__main__': main()
