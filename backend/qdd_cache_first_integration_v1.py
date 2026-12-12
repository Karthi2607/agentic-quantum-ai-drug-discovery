"""QDD cache-first scheduler integration. Default: non-installing preflight.
Apply only with services stopped, after passing preflight. Cache keys unchanged.
"""
import argparse,base64,hashlib,json,os,shutil,sys,tempfile,time,types,zlib
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path("/app")
DATA=ROOT/"data"
REPORT=DATA/"cache_first_integration_preflight_v1.json"
MANIFEST = {'ml_core/constrained_workflow.py': {'old': 'aae90af2e260d0d5ab73b1366e88e1e79374a82442a791bce02f1353e467e2a3', 'new': 'c8378cba94034e8e4e2f82686ecaaa9d62f7d9a44aee88edea9f13782d1b700f', 'data': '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'}, 'ml_core/cache_first_docking.py': {'old': None, 'new': 'be9aff30b430915834ea66315ed9db3fb092e4139220fd21f73b6ec67bf41eb1', 'data': 'eNqtVktz2zYQvutXbHkiOwxrX5PqoNhqq3Fqp3bGF4+GA5FLCTUIcABQjvLrs3hQougkM5mWF4G72N1vH99SSZJcsWqHbxqujQWtesvltoCHiqO0vOEVVE4PjdIts8BkDc94MKCxZVxCL6sdk1usiyRJZrztlLagzHCyvMVZo1ULHbM7wTcQFR/pdTarsQGUbCOwTrO3M6CnEWwLc3JRoNxzrWSxRZsm/1xfl1eLq7+W5R+r+4dPSQ7JRZJ5C94EI6ksEKKUFKS9TKJD92jGDcIjEz0utVb6lT9oe8p+g3ABSsNl9KzR9lpGSHPn0+f/LWzXd1c3q9s/g8+ILtqENK0+lDtu0453KLjEHEzLBZqcolTYWaUjXqrjfYirpDjAHjV1AWsgY/MOBLI9QsuNQePBVErrvrNcSbAKLHVKqOqZ7lc7LkJXYpFcfSbFHiV5qySGBrhu1eTDzUH8LQfUQ/uug/zjMZkouEfTC5vD4+p2US4eF6sPi/cfljn8vVze3J0E3w8Uhi1G8ZOZQ0MK1J3m0g65pPbQ4bGWGXDj05vAcr104nM0JD0m7x53Y4LPGQ7Oi0rJhm8Lg1TU3+dw8YPaGcu0pWtzP/hFh7opK9VLizoNI2U6rEg9SulHExGmUBHAuWdMWpYNXSnLrNBolNhjmhUd00RV83S5ht8gqZlliT+MK1ruL8MchPrOQ2lT5zoEIU6T1GsLOqcOZ9C8cLuLijBZKelHNaDBfntWTwKjT840snrkzV/47NKD9O7BkzEfETOHGzzE0ydqcTwurNV809vhfSVr/BzPd8SQRqgX/5qdQ5n2ZyQL6GilEb+Y4F/Qg8wD+vzUfdt2p4a8mvPY8CxwvOaG1ly1S7nFlvpIlM09V8lDL0ula9RY5/Ci9DNqMya8b6bnOPhN/M6vYgw7oJex2zVJX2gL0CuhcfPNt1wyAd71iewuPHVAcGMDllB88kjSJ1eONfxKu0SOtR3KmlJzN9aBoMQCnruQbq+i7FvUVK9oM2aBKwbZuf1Gt0+dJqZGJRHUhT1vT4xYsM6d0jQEy0aTIszEhFJ44muKFfwO+yB6mmJyRRhVPn1yubi0ymNa0XI9NGrozTgHV6joMINf5v492k0Hzn9o7onxxP/4qTn7voZq+J3gArZuXJJTMIdtKEN+rJ2EL7wbIg5iMwn9qtZuiQVJ+EyF7ZL4DMj/ufDc10+kwmv3P8EevpXN9xrmsiQE0wQja8hiBOf/TOs/phQ3B+HLieoVbW6/ed1n3cxPZHozHg9aEf2m06pCY8p/1SZcHLTZ7Cuf7/yr'}, 'tests/test_cache_first_docking.py': {'old': None, 'new': '5645b11cb30df6ef52ba646c06711511b3c8b24c48a6d9ab848e0bae0de66730', 'data': 'eNqlVN9v0zAQfu9fYfnJQaYao09FlhgbA4Q0xEC8VFXkxtfVLLEr22Ed0/53zk7aJmvGj1GplWvf3ffd3XdHKT2VxQqeL7XzgThbB22uSG10IAF88K+IseSbNpJ8tws/ppSOdLW2LpD1bTQYLZ2tSFXmhXVA2qcihsxTyFzZ4jqGlJ4Uy571eC2dLEsodzatu6tNbp0CB2o0et3gjCvprpNHBcHpn8Bois8TFofNGooAivIZo0eU0xeUn8vSQ8ZZPMe73n/8fnU1ZPNspGCZcs2XpbzyrLLmGm7XMhQrPgSRTUcEPx2zsYcA5gejn8/O8tOT0/dv8/MPl1++0sY/+6392afTjx8u3jV+tMFqPKT3EIu5HIORixIUy4j2ZMtjtCeOB1mXoUt9gKWCcpilk9pj+UVToH9hi2XscTW2z7fDUZsfstQqFfkPRB8tJ11I1QLe6LBqJTiO/MGzb7Ks4a1z1mXTByweF9FKB4+iQUiW8bsjfnwff1/wY/7yvquNVo95pTcYMnq1xJ298WKmdBGYr3QJXvjgmM64jxoXOiNL64gm2hAnzRWwSTZPjkr7lC4oMWtvEAwjMwzZBk8AEGpnSELAF46TokTkTVEOS4ybrme0QafzLEJFggSwneTCGthFx8kygOwCVJ5X2nt+Y901ON/Ba1vZPggx2b3sGY9hgy1SbLOHTWluInaKnj3k3xnqIfxkjtuHEx9k8AL7t4WL6XmOGfFSVgsliZs2xWhLEePQjDe58UlPkLNBhogzF2L4LYLND0LEXh5GKLVHGm1Xe7id5opZI4hDHaT2pZlpO9bDbeogUqooWTAhjzYCh7jRH/f1Yu1sAd7ncTmLyfPdW3fyoFqHW9Z2ON4ikYVWCm2fSRyVND7kJKFqa9IEMXphcdNAUcer3c6hDzfTrkezOd+FHTxNMiGi1UE+Rwd5HPXoa/QOOtzi6PkqYbWpDKyAyxpNq2YJ8GQs6NafdjTeY363VcGUntD7+V5lcXT2/zpmb+g97+g5am7Pt7BI4qlkk/P/MnXb4zM5xYr32a10qXJIPe5IAhcrczstdJkxmlxIcnl8+Q4m03V8UkpI6/FCo3r+LRF0eEoaHbe/TCLS7nTjQQa/AFi2JPY='}}
GUARDS = {'ml_core/constrained_workflow.py': 'aae90af2e260d0d5ab73b1366e88e1e79374a82442a791bce02f1353e467e2a3', 'ml_core/parallel_docking.py': 'b72063f4245410c7c184414526f1d19f1d56edc9e427b132a1511460e2813afa', 'docking/docking_cache.py': '601f0100fb4e882c6d4041c5ec439ec87d6bd0977000a57f71016ac97912f0db', 'docking/docking_pipeline.py': 'd0d282be7036a1ef6a65cd2f15904abb3622b801c12c681254803efc661195b1', 'data/docking_test/5KIR_receptor.pdbqt': '5342271cb57624d2618e8c7e2c7809e983368ba89f0d5509584360c9326f2db8', 'data/cached_production_seed505_v1.json': '23aca35e3f8bd4755b00c41c84ef2597c0c24b6e16d682a4a49fa42477329433', 'data/cache_scheduler_benchmark_v1.json': 'de8c33221fb40c4d8064d463a630383af8043b559f272486fad66a3e9c9e1447'}

def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def manifest_hash():
    return hashlib.sha256(json.dumps(MANIFEST,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def payloads():
    result={}
    for name,entry in MANIFEST.items():
        data=zlib.decompress(base64.b64decode(entry["data"]))
        check(hashlib.sha256(data).hexdigest()==entry["new"],"Payload hash mismatch: "+name)
        compile(data,name,"exec")
        result[name]=data
    return result
def guards():
    for name,expected in GUARDS.items():
        check(sha(ROOT/name)==expected,"Source/evidence guard failed: "+name)
    for name,entry in MANIFEST.items():
        path=ROOT/name
        check((sha(path) if path.is_file() else None)==entry["old"],"Unexpected source state: "+name)
def load_module(name,data,path):
    m=types.ModuleType(name)
    m.__file__=str(path)
    m.__package__=name.rpartition(".")[0]
    sys.modules[name]=m
    exec(compile(data,str(path),"exec"),m.__dict__)
    return m

def verify_row(row, expected, output_root, seen_paths):
    meta = row['docking_metadata']
    previous = expected['docking_metadata']
    cm = meta['cache']
    old = previous['cache']
    for k in ('smiles', 'docking_success', 'binding_energy', 'docking_poses', 'docking_method', 'docking_receptor_pdb_id'):
        check(row[k] == expected[k], 'Docking record mismatch: ' + k)
    for k in ('receptor', 'smiles', 'seed', 'cpu', 'exhaustiveness', 'n_poses', 'energy_range', 'box_center', 'box_size', 'simulated', 'rmsd_reference', 'ligand_preparation'):
        check(meta[k] == previous[k], 'Docking settings or preparation mismatch: ' + k)
    check(cm['status'] == 'hit' and cm['physical_docking_executed'] is False, 'Unexpected non-hit')
    for k in ('key', 'origin', 'pose_sha256', 'ligand_sha256'):
        check(cm[k] == old[k], 'Cache evidence mismatch: ' + k)
    p = Path(row['docking_pose_file']).resolve()
    check(p.is_relative_to(output_root) and str(p) not in seen_paths, 'Nonunique or unsafe output path')
    check(meta['pose_file'] == str(p), 'Pose path mismatch')
    check(sha(p) == old['pose_sha256'], 'Materialized pose hash mismatch')
    check(sha(p.with_name('ligand.pdbqt')) == old['ligand_sha256'], 'Materialized ligand hash mismatch')
    seen_paths.add(str(p))
    return dict(smiles=row['smiles'], key=cm['key'], binding_energy=row['binding_energy'],
                pose_sha256=cm['pose_sha256'], ligand_sha256=cm['ligand_sha256'],
                lookup_seconds=cm['lookup_seconds'], matched=True)


def preflight():
    guards()
    data=payloads()
    check(os.environ.get("QDD_DOCKING_CACHE")=="1","Enable existing docking cache first")
    import ml_core
    import ml_core.parallel_docking as pd
    from docking.docking_pipeline import DockingPipeline,configure_reference_target
    from docking.docking_cache import Cache, fingerprint
    check(pd.worker_configuration()[:2]==(4,4),"Four-worker setup required")
    benchmark=json.loads((DATA/"cache_scheduler_benchmark_v1.json").read_text())
    check(benchmark["passed"] is True and benchmark["verified_lookups"]==76 and
          benchmark["persistent_cache_unchanged"] is True,"Benchmark not verified")
    cf=load_module("ml_core.cache_first_docking",data["ml_core/cache_first_docking.py"],ROOT/"ml_core/cache_first_docking.py")
    ml_core.cache_first_docking=cf
    cw=load_module("ml_core._cache_first_preflight",data["ml_core/constrained_workflow.py"],ROOT/"ml_core/constrained_workflow.py")
    import pytest
    def forbidden(*a,**k): raise RuntimeError("Physical docking forbidden in preflight")
    DockingPipeline.dock=forbidden
    cache=Cache(DATA/"docking_cache_v1")
    def snapshot():
        return {p.name:{n:sha(p/n) for n in ("manifest.json","poses.pdbqt","ligand.pdbqt")}
                for p in sorted(cache.root.iterdir()) if p.is_dir() and len(p.name)==64 and
                all(c in "0123456789abcdef" for c in p.name)}
    before=snapshot()
    check(len(before)>=47,"Persistent cache missing entries")
    opt=json.loads((DATA/"cached_production_seed505_v1.json").read_text())["config"]["qdd_results_v1"]["report"]["optimization_result"]
    ref=opt["reference_control"]; rows=opt["docking_attempts"]
    check(len(rows)==18 and [r["smiles"] for r in rows]==opt["docking_allocation"]["direct_smiles"]+opt["docking_allocation"]["graph_smiles"],"Allocation mismatch")
    started=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="qdd_cache_first_preflight_",dir=DATA) as tmp:
        out=Path(tmp).resolve()
        test_path=out/"test_cache_first_docking.py"
        test_path.write_bytes(data["tests/test_cache_first_docking.py"])
        check(pytest.main(["-q",str(test_path),"--disable-warnings","--tb=short"])==0,"Routing tests failed")
        os.environ["QDD_CACHE_FIRST"]="1"
        pipe=DockingPipeline()
        receptor=configure_reference_target(pipe,"COX-2")
        pipe.tmp=out
        def hit(row):
            result=cf.try_hit(pipe,row["smiles"],receptor)
            return None if result is None else cw.format_dock_result(row,result)
        records=[];paths=set();stages=[]
        for stage,batch in (("reference",[ref]),("direct",rows[:9]),("graph",rows[9:])):
            t=time.perf_counter()
            inputs=[{"smiles":r["smiles"]} for r in batch]
            result,stats=cf.dispatch(inputs,hit,forbidden,pd.run_ordered,4)
            check(stats==dict(parent_hits=len(batch),subprocess_jobs=0),"Unexpected subprocess route")
            records.extend(verify_row(r,e,out,paths) for r,e in zip(result,batch))
            stages.append(dict(stage=stage,wall_seconds=time.perf_counter()-t,**stats))
        # Simulate missing and corrupted entries at the read boundary without changing
        # any real entry, and verify the two unresolved jobs reach a stub child only.
        orig=Cache.read
        missing,invalid=rows[0]["smiles"],rows[1]["smiles"]
        def fake_read(self,spec):
            if spec["smiles"]==missing: raise FileNotFoundError("simulated miss")
            if spec["smiles"]==invalid: raise ValueError("simulated corrupt entry")
            return orig(self,spec)
        Cache.read=fake_read
        dispatched=[]
        def stub_run(items,runner,workers):
            dispatched.extend(r["smiles"] for r in items)
            return pd.run_ordered(items,runner,workers)
        try:
            batch=[{"smiles":r["smiles"]} for r in rows[:4]]
            result,mixed=cf.dispatch(batch,hit,lambda r:dict(r,diagnostic_stub=True),stub_run,4)
            check(mixed==dict(parent_hits=2,subprocess_jobs=2) and dispatched==[missing,invalid],"Mixed routing mismatch")
            check([r["smiles"] for r in result]==[r["smiles"] for r in batch],"Mixed order mismatch")
            check(all(r.get("diagnostic_stub") is True for r in result[:2]),"Stub routing mismatch")
        finally:
            Cache.read=orig
    check(snapshot()==before,"Persistent cache changed")
    guards()
    report=dict(schema="qdd_cache_first_integration_preflight_v1",passed=True,
                manifest_sha256=manifest_hash(),new_hashes={k:v["new"] for k,v in MANIFEST.items()},
                source_guards=GUARDS,routing_tests_passed=13,verified_hits=len(records),
                unique_temporary_pose_paths=len(paths),stages=stages,records=records,
                mixed_routing_simulated=mixed,persistent_entries=len(before),persistent_cache_unchanged=True,
                production_source_changes=False,physical_docking_jobs=0,wall_seconds=time.perf_counter()-started)
    REPORT.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("CACHE FIRST PREFLIGHT PASSED 19/19; ROUTING TESTS 13/13; MIXED ROUTING 2+2")
    print("NO PRODUCTION SOURCE CHANGES; NO NEW DOCKING; CACHE ENTRIES UNCHANGED")
    print("REPORT:",REPORT)

def apply():
    guards()
    data=payloads()
    report=json.loads(REPORT.read_text())
    check(report["passed"] is True and report["manifest_sha256"]==manifest_hash()
          and report["source_guards"]==GUARDS and report["verified_hits"]==19
          and report["routing_tests_passed"]==13 and report["persistent_cache_unchanged"] is True,
          "Run successful preflight before applying")
    backup=DATA/"source_backups"/("cache_first_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    backup.mkdir(parents=True)
    for name,entry in MANIFEST.items():
        if entry["old"] is not None:
            target=backup/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,target)
    written=[]
    try:
        for name,content in data.items():
            path=ROOT/name
            written.append(name)
            path.write_bytes(content)
            check(sha(path)==MANIFEST[name]["new"],"Write verification failed")
    except BaseException:
        for name in reversed(written):
            if MANIFEST[name]["old"] is None:
                (ROOT/name).unlink(missing_ok=True)
            else:
                shutil.copy2(backup/name,ROOT/name)
        raise
    print("CACHE FIRST PATCH APPLIED; DEFAULT OFF")
    print("Backup:",backup)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    apply() if args.apply else preflight()
