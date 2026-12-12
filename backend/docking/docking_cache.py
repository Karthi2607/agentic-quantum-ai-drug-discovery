"""Opt-in content-addressed cache of real Vina evidence, not candidate scores."""
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import uuid

SCHEMA = 'qdd_docking_cache_v1'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fingerprint(pipeline, smiles, receptor):
    import rdkit, meeko, vina
    from docking import docking_pipeline as dp
    config = dataclasses.asdict(pipeline.config)
    require(type(config['seed']) is int and config['seed'] > 0, 'Cache requires explicit nonzero seed')
    require(all(isinstance(config[k], (float, int)) and math.isfinite(config[k]) for k in ('center_x','center_y','center_z','size_x','size_y','size_z')), 'Invalid box')
    require(all(config[k] > 0 for k in ('size_x','size_y','size_z','cpu','exhaustiveness','n_poses')), 'Invalid docking parameters')
    return dict(schema=SCHEMA, smiles=smiles, receptor_sha256=digest(Path(receptor).read_bytes()),
                config=config, scoring_function='vina', preparation='qdd_ligand_preparation_v2',
                docking_source_sha256=digest(Path(dp.__file__).read_bytes()),
                cache_source_sha256=digest(Path(__file__).read_bytes()),
                dependencies=dict(rdkit=rdkit.__version__, meeko=meeko.__version__, vina=vina.__version__),
                python=sys.version, machine=platform.machine(), system=platform.system())


def settings(spec):
    c=spec['config']
    return dict(box_center=[c['center_x'],c['center_y'],c['center_z']], box_size=[c['size_x'],c['size_y'],c['size_z']],
                seed=c['seed'],cpu=c['cpu'],exhaustiveness=c['exhaustiveness'],n_poses=c['n_poses'],energy_range=c['energy_range'],simulated=False)


def parse_poses(data):
    poses=[]
    for line in data.decode('utf-8').splitlines():
        if line.startswith('REMARK VINA RESULT:'):
            e,lb,ub=map(float,line.split()[3:6]); require(all(math.isfinite(v) for v in (e,lb,ub)), 'Nonfinite pose')
            poses.append(dict(mode=len(poses)+1,energy=e,rmsd_lb=lb,rmsd_ub=ub))
    require(bool(poses),'Empty pose evidence')
    return poses


def validate(spec, payload, ligand, pose):
    require(payload['spec']==spec and payload['schema']==SCHEMA,'Cache key mismatch')
    require(payload['ligand_sha256']==digest(ligand) and payload['pose_sha256']==digest(pose),'Artifact checksum mismatch')
    require(any(x.startswith((b'ATOM',b'HETATM')) for x in ligand.splitlines()),'Invalid ligand')
    meta=payload['metadata']; prep=meta['ligand_preparation']
    require(all(meta.get(k)==v for k,v in settings(spec).items()) and meta['simulated'] is False,'Docking settings mismatch')
    require(meta['smiles']==spec['smiles'] and meta['rmsd_reference']=='best_predicted_pose','Identity mismatch')
    require(prep['success'] is True and prep['schema']==spec['preparation'] and prep['seed']==spec['config']['seed'] and prep['pdbqt_sha256']==digest(ligand),'Preparation mismatch')
    require(payload['poses']==parse_poses(pose) and len(payload['poses'])<=spec['config']['n_poses'],'Pose records mismatch')
    require(payload['origin'] in ('live_vina','verified_historical_import'),'Unknown origin')


class Cache:
    def __init__(self, root):
        self.root=Path(root)
        self.root.mkdir(mode=0o700,parents=True,exist_ok=True)

    @staticmethod
    def key(spec):
        return digest(canonical_json(spec))

    @contextlib.contextmanager
    def locked(self, key):
        with (self.root/(key+'.lock')).open('a+b') as file:
            fcntl.flock(file.fileno(),fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(file.fileno(),fcntl.LOCK_UN)

    def read(self,spec):
        path=self.root/self.key(spec)
        envelope=json.loads((path/'manifest.json').read_bytes())
        p=envelope['payload']; require(envelope['sha256']==digest(canonical_json(p)),'Manifest checksum mismatch')
        l=(path/'ligand.pdbqt').read_bytes(); v=(path/'poses.pdbqt').read_bytes()
        validate(spec,p,l,v)
        return p,l,v

    def publish(self,spec,result,origin):
        require(result.success is True and result.method=='AutoDock Vina' and result.smiles==spec['smiles'],'Not real successful docking')
        path=Path(result.pose_file); meta=dict(result.metadata)
        require(meta['pose_file']==str(path),'Pose path mismatch')
        l=path.with_name('ligand.pdbqt').read_bytes(); v=path.read_bytes()
        # Strip original file paths and prior cache provenance. The cache stores no user/run identity.
        meta.pop('pose_file'); meta.pop('receptor'); meta.pop('cache',None)
        p=dict(schema=SCHEMA,spec=spec,metadata=meta,poses=result.poses,ligand_sha256=digest(l),pose_sha256=digest(v),origin=origin)
        validate(spec,p,l,v)
        require(result.binding_energy==p['poses'][0]['energy'],'Best score mismatch')
        key=self.key(spec); dest=self.root/key
        if dest.exists():
            old,ol,ov=self.read(spec)
            require(old['poses']==p['poses'] and ol==l and ov==v,'Conflicting existing cache evidence')
            return False
        tmp=Path(tempfile.mkdtemp(prefix='.staging_',dir=self.root))
        try:
            for name,data in [('ligand.pdbqt',l),('poses.pdbqt',v),('manifest.json',canonical_json(dict(payload=p,sha256=digest(canonical_json(p)))) )]:
                with (tmp/name).open('xb') as f:
                    f.write(data);f.flush();os.fsync(f.fileno())
            os.rename(tmp,dest)
            fd=os.open(self.root,os.O_RDONLY|os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
        finally:
            if tmp.exists(): shutil.rmtree(tmp)
        return True

    def materialize(self,spec,entry,output_root,receptor,result_type,started):
        p,l,v=entry; out=Path(tempfile.mkdtemp(prefix='vina_',dir=output_root))
        pose=out/'poses.pdbqt'; ligand=out/'ligand.pdbqt'
        try:
            ligand.write_bytes(l);pose.write_bytes(v)
            meta=dict(p['metadata'],receptor=str(receptor),pose_file=str(pose),cache=dict(schema=SCHEMA,status='hit',key=self.key(spec),origin=p['origin'],physical_docking_executed=False,pose_sha256=p['pose_sha256'],ligand_sha256=p['ligand_sha256'],lookup_seconds=time.perf_counter()-started,preparation_timing_kind='historical'))
            (out/'metadata.json').write_bytes(canonical_json(dict(meta,poses=p['poses'])))
            ligand.with_suffix('.pdbqt.preparation.json').write_bytes(canonical_json(meta['ligand_preparation']))
            poses=p['poses']; best=poses[0]
            return result_type(smiles=spec['smiles'],binding_energy=best['energy'],all_energies=[x['energy'] for x in poses],rmsd_lb=best['rmsd_lb'],rmsd_ub=best['rmsd_ub'],poses=poses,method='AutoDock Vina',success=True,pose_file=str(pose),metadata=meta)
        except BaseException:
            shutil.rmtree(out,ignore_errors=True);raise

    def execute(self,spec,output_root,receptor,result_type,runner):
        started=time.perf_counter();key=self.key(spec)
        with self.locked(key):
            invalid=False
            if (self.root/key).exists():
                try: entry=self.read(spec)
                except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError,OverflowError):
                    invalid=True
                    os.rename(self.root/key,self.root/('.invalid_'+key+'_'+uuid.uuid4().hex))
                else:
                    return self.materialize(spec,entry,output_root,receptor,result_type,started)
            # Never cache failures, and never relabel old evidence as a fresh Vina execution.
            result=runner(); status='invalidated_miss' if invalid else 'miss'; stored=False
            if result.success:
                try: self.publish(spec,result,'live_vina');stored=True
                except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError,OverflowError): status='miss_store_failed'
            result.metadata=dict(result.metadata,cache=dict(schema=SCHEMA,status=status,key=key,physical_docking_executed=True if result.success and result.method=='AutoDock Vina' else None,physical_docking_attempted=True,stored=stored,preparation_timing_kind='current'))
            return result


def cached_dock(pipeline,smiles,receptor):
    flag=os.environ.get('QDD_DOCKING_CACHE','0')
    if flag=='0': return pipeline.dock(smiles,receptor)
    require(flag=='1','QDD_DOCKING_CACHE must be 0 or 1')
    from docking.docking_pipeline import DockingResult, DockingPipeline, VINA_AVAILABLE, MEEKO_AVAILABLE
    # Only the supported production implementation is eligible. Nonzero seeds only.
    if type(pipeline) is not DockingPipeline or not VINA_AVAILABLE or not MEEKO_AVAILABLE or pipeline.config.seed<=0:
        return pipeline.dock(smiles,receptor)
    spec=fingerprint(pipeline,smiles,receptor)
    root=Path(__file__).resolve().parents[1]/'data'/'docking_cache_v1'
    return Cache(root).execute(spec,pipeline.tmp,receptor,DockingResult,lambda:pipeline.dock(smiles,receptor))
