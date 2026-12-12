"""Constrained workflow unit tests. Docking and learned inference are mocked."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from rdkit import Chem
from ml_core.constrained_workflow import (
    REFERENCE, POLICY, LeadPolicy, verify_reference, graph_fallback, property_row,
    prescreen, validated_selected, comparable, canonical,
)
from ml_core.scoring_function import ComponentScores

def fake_score(s):
    meta=dict(gnn_available=True,trained_tasks=["esol","tox21"],
              optimization_components=dict(low_toxicity=.8,bioavailability=.6,drug_likeness=1.,solubility=.4),
              optimization_risk_multiplier=1.,property_sources={"drug_likeness":"rdkit_heuristic"},
              toxicity=.2,solubility=.4,bioavailability=.6,drug_likeness=1.)
    return ComponentScores(s,.73,admet_risk="low",candidate_metadata=meta)

def test_identity():
    data=dict(smiles=REFERENCE,cid=5090,chembl_id="CHEMBL122",sources=["pubchem","chembl"])
    assert verify_reference(" Rofecoxib ","COX-2",data)["identity_verified"]
    for bad in [dict(data,smiles="CCO"),dict(data,cid=123),dict(data,cid=None,chembl_id=None)]:
        with pytest.raises(ValueError): verify_reference("Rofecoxib","COX-2",bad)
    with pytest.raises(ValueError): verify_reference("Aspirin","COX-2",data)
    with pytest.raises(ValueError): verify_reference("Rofecoxib","EGFR",data)

def test_chemistry_and_graph():
    policy=LeadPolicy()
    assert policy.accepts(REFERENCE)
    for s in ("not_smiles","CCO","C1CO[SH]C1","C1OSCS1","CC.CC",
              "C=C1OCC(c2ccc([SH]=O)cc2)=C1c1ccccc1"):
        assert not policy.accepts(s)
    rows=graph_fallback(REFERENCE,30,policy)
    assert rows==graph_fallback(REFERENCE,30,policy)
    assert len(rows)==30 and len({r["smiles"] for r in rows})==30
    assert all(policy.accepts(r["smiles"]) and r["source"]=="graph_fallback"
               and r["smiles"]!=policy.reference for r in rows)

def test_real_qed_and_missing_model():
    policy=LeadPolicy()
    r=property_row(SimpleNamespace(score=fake_score),dict(smiles=REFERENCE,source="reference_control"),policy)
    assert r["drug_likeness"]==policy.check(REFERENCE)["qed"]!=1
    assert r["property_sources"]["drug_likeness"]=="rdkit_qed"
    assert r["score"]==pytest.approx(.4*.8+.25*.6+.2*r["drug_likeness"]+.15*.4)
    def bad(s):
        x=fake_score(s); x.candidate_metadata["trained_tasks"]=["esol"]; return x
    with pytest.raises(ValueError,match="Both trained"): property_row(SimpleNamespace(score=bad),r,policy)

def setup_dock(monkeypatch,tmp_path,policy,fail_control=False,fail_all=False):
    monkeypatch.setenv("QDD_DOCKING_WORKERS", "1")
    monkeypatch.setenv("QDD_DOCKING_CACHE", "0")
    from docking import docking_pipeline as d
    pose=tmp_path/"mock.pdbqt";pose.write_text("MOCK TEST ONLY")
    meta=dict(receptor="mock",box_center=[1,2,3],box_size=[20]*3,seed=42,cpu=2,
              exhaustiveness=8,n_poses=9,energy_range=10,simulated=False)
    class FakeDock:
        def dock(self,s,receptor):
            ref=s==policy.reference
            failed=(ref and fail_control) or (not ref and fail_all)
            return SimpleNamespace(success=not failed,method="AutoDock Vina" if not failed else "vina_failed",
                binding_energy=None if failed else (-10. if ref else -9.),metadata=dict(meta),
                poses=[] if failed else [{"mode":1,"energy":-9.}],pose_file=str(pose),
                error="mock failure" if failed else None)
    monkeypatch.setattr(d,"DockingPipeline",FakeDock)
    monkeypatch.setattr(d,"configure_reference_target",lambda p,t:"mock")
    return pose

def test_prescreen_and_final_membership(monkeypatch,tmp_path):
    policy=LeadPolicy()
    pose=setup_dock(monkeypatch,tmp_path,policy)
    rows=graph_fallback(REFERENCE,6,policy)+[{"smiles":"CCO","source":"bad"}]
    pool,new,summary=prescreen(SimpleNamespace(score=fake_score),policy,rows,"COX-2",False)
    assert len(pool)==6 and not new and summary["shortfall"]==0
    assert len(summary["revalidated_rejections"])==1
    assert summary["status"]=="disabled_by_ablation"
    assert all(r["docking_gap_vs_reference"]==1 for r in pool)
    selected=validated_selected(pool[:3],summary)
    assert len(selected)==3
    with pytest.raises(ValueError): validated_selected([{"smiles":"CCO"}],summary)
    pose.unlink()
    with pytest.raises(ValueError): validated_selected(pool[:1],summary)
    json.dumps(summary,allow_nan=False)

def test_control_failure_and_shortfall(monkeypatch,tmp_path):
    policy=LeadPolicy()
    rows=graph_fallback(REFERENCE,4,policy)
    scorer=SimpleNamespace(score=fake_score)
    setup_dock(monkeypatch,tmp_path,policy,fail_control=True)
    with pytest.raises(RuntimeError,match="Reference docking failed"): prescreen(scorer,policy,rows,"COX-2",False)
    setup_dock(monkeypatch,tmp_path,policy,fail_all=True)
    pool,new,summary=prescreen(scorer,policy,rows,"COX-2",False)
    assert pool==[] and summary["shortfall"]==3
    assert all(r["binding_energy"] is None for r in summary["docking_attempts"])

def test_graph_budget(monkeypatch,tmp_path):
    policy=LeadPolicy()
    setup_dock(monkeypatch,tmp_path,policy)
    rows=graph_fallback(REFERENCE,6,policy)
    pool,new,summary=prescreen(SimpleNamespace(score=fake_score),policy,rows,"COX-2",True)
    assert 0<len(new)<=POLICY["graph_evaluation_budget"]
    assert summary["counts"]["docked"]<=POLICY["docking_budget"]
    assert len(pool)<=POLICY["simulator_cap"]
    assert all(policy.accepts(r["smiles"]) for r in new+pool)
    assert all(r["source"]=="graph_optimization" for r in new)
    assert summary["not_docked_smiles"]
    json.dumps(summary,allow_nan=False)
