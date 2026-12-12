"""Cache integrity tests; no Vina execution required."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import copy
import json
import time
import pytest
from docking.docking_cache import Cache, SCHEMA, digest, settings, canonical_json, cached_dock

@dataclass
class Result:
    smiles: str
    binding_energy: float
    all_energies: list
    rmsd_lb: float = 0.
    rmsd_ub: float = 0.
    poses: list = field(default_factory=list)
    method: str = 'AutoDock Vina'
    success: bool = True
    pose_file: str = ''
    metadata: dict = field(default_factory=dict)

@pytest.fixture
def fixture(tmp_path):
    spec=dict(schema=SCHEMA,smiles='CC',receptor_sha256='a'*64,preparation='qdd_ligand_preparation_v2',config=dict(center_x=1.,center_y=2.,center_z=3.,size_x=20.,size_y=20.,size_z=20.,seed=42,cpu=2,n_poses=9,exhaustiveness=8,energy_range=10.))
    src=tmp_path/'source'; src.mkdir(); out=tmp_path/'out'; out.mkdir(); ligand=b'ATOM  test\n'; pose=b'REMARK VINA RESULT: -5.000 0.000 0.000\n'
    (src/'ligand.pdbqt').write_bytes(ligand); (src/'poses.pdbqt').write_bytes(pose)
    result=Result('CC',-5.,[-5.],poses=[dict(mode=1,energy=-5.,rmsd_lb=0.,rmsd_ub=0.)],pose_file=str(src/'poses.pdbqt'),metadata=dict(settings(spec),smiles='CC',rmsd_reference='best_predicted_pose',receptor='receptor',pose_file=str(src/'poses.pdbqt'),ligand_preparation=dict(schema=spec['preparation'],seed=42,success=True,pdbqt_sha256=digest(ligand))))
    return Cache(tmp_path/'cache'),spec,out,result

def execute(f,runner):
    c,s,o,r=f; return c.execute(s,o,'receptor',Result,runner)

def test_miss_then_hit(fixture):
    c,s,o,r=fixture
    miss=execute(fixture,lambda:copy.deepcopy(r)); assert miss.metadata['cache']['status']=='miss'
    hit=execute(fixture,lambda:pytest.fail('unexpected dock')); assert hit.metadata['cache']['status']=='hit'
    assert hit.binding_energy==r.binding_energy and hit.poses==r.poses and hit.pose_file!=r.pose_file
    assert Path(hit.pose_file).read_bytes()==Path(r.pose_file).read_bytes()

def test_independent_copy(fixture):
    c,s,o,r=fixture; execute(fixture,lambda:copy.deepcopy(r)); a=execute(fixture,lambda:pytest.fail()); b=execute(fixture,lambda:pytest.fail())
    assert a.pose_file!=b.pose_file; Path(a.pose_file).write_text('damaged'); assert Path(b.pose_file).read_bytes()==Path(r.pose_file).read_bytes(); c.read(s)

@pytest.mark.parametrize('field,value',[('seed',7),('cpu',4),('exhaustiveness',16),('n_poses',5),('center_x',2.),('size_x',21.),('energy_range',3.)])
def test_setting_invalidation(fixture,field,value):
    c,s,o,r=fixture; changed=copy.deepcopy(s); changed['config'][field]=value; assert c.key(changed)!=c.key(s)

@pytest.mark.parametrize('field,value',[('receptor_sha256','b'*64),('smiles','CCC'),('preparation','new'),('docking_source_sha256','new'),('dependencies',{'vina':'new'})])
def test_identity_invalidation(fixture,field,value):
    c,s,o,r=fixture; changed=copy.deepcopy(s); changed[field]=value; assert c.key(changed)!=c.key(s)

@pytest.mark.parametrize('filename',['ligand.pdbqt','poses.pdbqt','manifest.json'])
def test_corruption_redock(fixture,filename):
    c,s,o,r=fixture; execute(fixture,lambda:copy.deepcopy(r)); (c.root/c.key(s)/filename).write_text('bad'); result=execute(fixture,lambda:copy.deepcopy(r)); assert result.metadata['cache']['status']=='invalidated_miss'; c.read(s)

def test_failure_not_cached(fixture):
    c,s,o,r=fixture; r.success=False; result=execute(fixture,lambda:copy.deepcopy(r)); assert not result.success and not (c.root/c.key(s)).exists()

def test_simulated_not_cached(fixture):
    c,s,o,r=fixture; r.method='Simulated'; result=execute(fixture,lambda:copy.deepcopy(r)); assert result.metadata['cache']['status']=='miss_store_failed' and not (c.root/c.key(s)).exists()

def test_concurrent_single_flight(fixture):
    c,s,o,r=fixture; calls=[]
    def runner():
        calls.append(1); time.sleep(.05); return copy.deepcopy(r)
    with ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(lambda _:execute(fixture,runner),range(4)))
    assert len(calls)==1 and sum(x.metadata['cache']['status']=='hit' for x in results)==3
    assert len({x.pose_file for x in results})==4

def test_default_off(monkeypatch):
    class Pipe:
        def dock(self,s,r): return (s,r)
    monkeypatch.delenv('QDD_DOCKING_CACHE',raising=False); assert cached_dock(Pipe(),'CC','x')==('CC','x')
