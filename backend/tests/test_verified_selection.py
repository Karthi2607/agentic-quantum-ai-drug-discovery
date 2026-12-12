import itertools
import numpy as np
import pytest
from quantum.qaoa_warm_start import QAOAWarmStart
from quantum.verified_selection import choose_verified

C=[{'smiles':s,'score':v} for s,v in zip(['CCO','CCN','CCC','CCCC','CCCO'],[.9,.8,.7,.6,.5])]
SIM=np.zeros((5,5))

def raw(ix,mode='warm'):
    n=len(C)
    return dict(selected_indices=list(ix), selected=[C[i] for i in ix], target_count=len(ix),
                method='QAOA_'+mode+'_start_statevector',quantum_executed=True, warm_start=mode=='warm',
                qaoa_selected_count=len(ix),classical_selected_count=0,optimisation_steps=40,
                selected_objective=-sum(C[i]['score'] for i in ix),selected_probability=.2,
                optimal_probability=.1,feasible_probability=.5,bitstring=''.join('1' if i in ix else '0' for i in range(n)))

def exact(k=2):
    return QAOAWarmStart().classical_select(C,k,SIM)

ERR={'error':'test error','quantum_executed':False}

def test_raw_cold_preferred_over_refined_warm():
    w=raw([0,2]);c=raw([0,1],'cold');r=choose_verified(C,exact(),w,c,SIM)
    assert r['selected_indices']==[0,1] and r['final_selection_origin']=='raw_cold_qaoa'
    assert r['qaoa_selected_count']==2 and r['classical_selected_count']==0
    assert r['baselines']['warm']['selected_indices']==[0,2] and r['refinements']['warm']['changed']
    assert r['total_quantum_evaluations']==80 and r['exact_verified']

def test_refined_solution_has_no_raw_probabilities():
    w=raw([0,2]);r=choose_verified(C,exact(),w,ERR,SIM)
    assert r['selected_indices']==[0,1] and r['method']=='classical_single_swap_exact_verified'
    assert not r['quantum_executed'] and r['quantum_diagnostics_executed']
    assert r['classical_selected_count']==2 and r['qaoa_selected_count']==0
    assert 'selected_probability' not in r and 'optimal_probability' not in r
    assert r['baselines']['warm']['selected_probability']==.2
    assert r['refinements']['warm']['classical_objective_evaluations']==7

def test_exact_fallback_two_swaps():
    r=choose_verified(C,exact(),raw([3,4]),ERR,SIM)
    assert r['method']=='classical_exact_verified_fallback' and r['exact_verified']
    assert r['selected_indices']==[0,1] and r['objective_gap']==0
    assert r['quantum_diagnostics_executed'] and not r['quantum_executed']

def test_both_fail():
    r=choose_verified(C,exact(),ERR,ERR,SIM)
    assert r['method']=='classical_exact_emergency_fallback' and r['fallback_reason']=='test error'
    assert not r['quantum_diagnostics_executed'] and r['classical_selected_count']==2

@pytest.mark.parametrize('k',[0,5])
def test_trivial(k):
    r=choose_verified(C,exact(k),ERR,ERR,SIM)
    assert r['exact_verified'] and r['final_selection_origin']=='classical_trivial' and len(r['selected'])==k

def test_size_limit_not_exact():
    c=[dict(smiles='CCO',score=.5) for _ in range(16)];s=np.zeros((16,16))
    e=QAOAWarmStart().classical_select(c,3,s);r=choose_verified(c,e,ERR,ERR,s)
    assert r['method']=='classical_greedy_size_limit' and not r['exact_verified'] and r['objective_gap'] is None

def test_invalid_reference_rejected():
    e=dict(exact(),selected_indices=[3,4],selected_objective=-1.1)
    with pytest.raises(ValueError,match='not optimal'):choose_verified(C,e,ERR,ERR,SIM)

def test_corrupt_raw_objective_rejected():
    with pytest.raises(ValueError,match='Raw quantum objective mismatch'):
        choose_verified(C,exact(),dict(raw([0,2]),selected_objective=-999),ERR,SIM)

def test_actual_solver_and_independent_reference():
    q=QAOAWarmStart(n_layers=3,n_steps=40)
    r=choose_verified(C,q.classical_select(C,3,SIM),q.optimise(C,3,SIM),q.cold_optimise(C,3,SIM),SIM)
    assert r['exact_verified'] and r['selected_indices']==[0,1,2] and r['objective_gap']<=1e-9
    assert r['total_quantum_evaluations']==80
