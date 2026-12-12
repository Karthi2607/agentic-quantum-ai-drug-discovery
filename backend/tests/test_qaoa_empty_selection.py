import numpy as np
import pytest
from quantum.qaoa_optimizer import QAOAOptimizer, build_drug_selection_qubo
from quantum.qaoa_warm_start import QAOAWarmStart, basis_objectives
import quantum.qaoa_warm_start as engine

CANDIDATES=[{"smiles":"CCO","score":.2},{"smiles":"CCN","score":.9},{"smiles":"CCC","score":.7}]
SIM=np.array([[0,.3,.3],[.3,0,.3],[.3,.3,0]])

def test_qubo_matches_basis_cost():
    scores=np.array([c["score"] for c in CANDIDATES])
    Q=build_drug_selection_qubo(scores,SIM,2)
    _,costs,_,penalty=basis_objectives(scores,SIM,2)
    for i,cost in enumerate(costs):
        x=np.array(list(map(int,format(i,"03b"))))
        assert x@Q@x+penalty*4 == pytest.approx(cost)

@pytest.mark.parametrize("solver",[QAOAOptimizer,QAOAWarmStart])
def test_exact_cardinality_and_attribution(solver):
    r=solver(n_layers=2,n_steps=30).optimise(CANDIDATES,2,SIM)
    assert len(r["selected"])==2
    assert r["bitstring"].count("1")==2
    assert r["objective_gap"]>=0
    assert r["quantum_executed"]
    assert r["warm_start"] == (solver is QAOAWarmStart)
    assert r["qaoa_selected_count"]==2
    assert r["classical_selected_count"]==0

@pytest.mark.parametrize("solver",[QAOAOptimizer,QAOAWarmStart])
def test_zero_feasible_mass_classical_fallback(monkeypatch,solver):
    def all_zero(params,phase,angles,layers):
        probs=np.zeros(len(phase)); probs[0]=1; return probs
    monkeypatch.setattr(engine,"probabilities",all_zero)
    r=solver(n_layers=1,n_steps=4).optimise(CANDIDATES,2,SIM)
    assert not r["quantum_executed"]
    assert r["method"]=="classical_exact_qaoa_fallback"
    assert r["qaoa_selected_count"]==0
    assert r["classical_selected_count"]==2
    assert r["selected_indices"]==[1,2]
    assert r["objective_gap"]==0
