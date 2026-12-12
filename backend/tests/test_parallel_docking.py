"""Unit checks: no Vina runs and no production file writes."""
import json
from types import SimpleNamespace
import threading
import time
import pytest
from ml_core import parallel_docking as pd

@pytest.mark.parametrize("requested,capacity,expected",[
    ("1",16,1),("2",16,2),("4",16,4),("4",6,2),("4",3,1)])
def test_capacity(monkeypatch,requested,capacity,expected):
    monkeypatch.setenv("QDD_DOCKING_WORKERS",requested)
    monkeypatch.setattr(pd,"cpu_capacity",lambda:capacity)
    assert pd.worker_configuration()==(int(requested),expected,capacity)

def test_default_and_bad(monkeypatch):
    monkeypatch.delenv("QDD_DOCKING_WORKERS",raising=False)
    monkeypatch.setattr(pd,"cpu_capacity",lambda:16)
    assert pd.worker_configuration()[1]==1
    monkeypatch.setenv("QDD_DOCKING_WORKERS","8")
    with pytest.raises(ValueError): pd.worker_configuration()

def test_ordered_overlap():
    barrier=threading.Barrier(4)
    lock=threading.Lock()
    active=peak=0
    def run(i):
        nonlocal active,peak
        with lock:
            active+=1;peak=max(peak,active)
        barrier.wait(timeout=5)
        time.sleep(.002*(4-i))
        with lock: active-=1
        return i
    assert pd.run_ordered(range(4),run,4)==list(range(4))
    assert peak==4

def test_empty_and_failure():
    assert pd.run_ordered([],lambda x:x,4)==[]
    def fail(x): raise RuntimeError("test failure")
    with pytest.raises(RuntimeError,match="test failure"):
        pd.run_ordered([1,2],fail,2)

def fake_result():
    return dict(smiles="X",docking_success=False,binding_energy=None,docking_poses=[],
                docking_method="vina_failed",docking_metadata={},docking_pose_file=None,
                docking_error="test",docking_receptor_pdb_id="5KIR",selection_eligible=False)

def test_normal_failure_retained(monkeypatch):
    value=fake_result()
    monkeypatch.setattr(pd.subprocess,"run",lambda *a,**k:SimpleNamespace(returncode=0,stdout="QDD_FULL_DOCK_RESULT="+json.dumps(value),stderr=""))
    assert pd.isolated_dock({"smiles":"X","property_score":.5},"COX-2")==dict(value,property_score=.5)

def test_child_failure(monkeypatch):
    monkeypatch.setattr(pd.subprocess,"run",lambda *a,**k:SimpleNamespace(returncode=1,stdout="",stderr="test failure"))
    with pytest.raises(RuntimeError,match="test failure"): pd.isolated_dock({"smiles":"X"},"COX-2")

def test_identity_failure(monkeypatch):
    monkeypatch.setattr(pd.subprocess,"run",lambda *a,**k:SimpleNamespace(returncode=0,stdout="QDD_FULL_DOCK_RESULT="+json.dumps(fake_result()),stderr=""))
    with pytest.raises(RuntimeError,match="Invalid docking subprocess result"):
        pd.isolated_dock({"smiles":"Y"},"COX-2")
