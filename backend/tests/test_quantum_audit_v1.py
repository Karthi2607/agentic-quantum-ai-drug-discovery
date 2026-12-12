"""QDD_QUANTUM_AUDIT_V1 regression tests."""
import itertools
import numpy as np
import pytest
from types import SimpleNamespace
from ml_core.scoring_function import ScoringFunction
from ml_core.molecular_optimizer import MolecularOptimizer
from quantum.vqe_optimizer import VQEOptimizer, descriptor_terms, exact_surrogate
import quantum.vqe_optimizer as vqe_module
from quantum.qaoa_warm_start import QAOAWarmStart, basis_objectives, objective, probabilities, QUANTUM_METHOD


def test_surrogate_fallback_is_same_objective(monkeypatch):
    monkeypatch.setattr(vqe_module,'QISKIT_AVAILABLE',False)
    r=VQEOptimizer().run('CCO')
    assert r['ground_state_energy'] is None and not r['physical_energy'] and not r['quantum_executed']
    assert r['energy_unit']=='dimensionless'
    assert r['surrogate_eigenvalue']==pytest.approx(exact_surrogate(descriptor_terms('CCO')))
    assert r['converged'] is None


def test_vqe_against_exact():
    if not vqe_module.QISKIT_AVAILABLE:pytest.skip('Qiskit not installed in test environment')
    r=VQEOptimizer(max_iter=100).run('CCO')
    assert r['quantum_executed'],r
    assert r['ground_state_energy'] is None
    assert r['surrogate_eigenvalue']>=r['exact_surrogate_eigenvalue']-1e-7
    assert r['absolute_error']==pytest.approx(abs(r['surrogate_eigenvalue']-r['exact_surrogate_eigenvalue']))
    assert r['converged']==(r['absolute_error']<=r['convergence_tolerance'])
    h=vqe_module.build_molecular_hamiltonian('CCO')
    assert np.linalg.eigvalsh(h.to_matrix()).min()==pytest.approx(r['exact_surrogate_eigenvalue'])
    print('VQE surrogate benchmark:',r)


def test_cardinality_penalty_and_bit_order():
    scores=np.array([.2,.9,.7,.1]);sim=np.array([[0,.2,.3,.4],[.2,0,.9,.2],[.3,.9,0,.2],[.4,.2,.2,0]])
    c,p,f,_=basis_objectives(scores,sim,2)
    for i,x in enumerate(itertools.product([0,1],repeat=4)):
        assert c[i]==pytest.approx(objective(np.array(x),scores,sim))
        assert f[i]==(sum(x)==2)
    assert f[np.argmin(p)]
    angles=np.array([0.,np.pi,0.,np.pi]);pr=probabilities(np.zeros(2),p,angles,1)
    assert np.argmax(pr)==5 and pr.sum()==pytest.approx(1.)


def test_qaoa_exact_k_and_reference():
    candidates=[dict(smiles=s,score=v) for s,v in zip(['CCO','CCCO','c1ccccc1','CC(=O)O'],[.3,.8,.7,.5])]
    q=QAOAWarmStart(n_layers=2,n_steps=30)
    r=q.optimise(candidates,max_select=2); c=q.classical_select(candidates,max_select=2)
    assert r['method']==QUANTUM_METHOD,r
    assert r['quantum_executed'] and r['warm_start']
    assert len(r['selected'])==2 and r['bitstring'].count('1')==2
    assert r['objective_gap']==pytest.approx(r['selected_objective']-c['selected_objective'],abs=1e-9)
    assert 0<r['selected_probability']<=r['feasible_probability']+1e-9<=1+1e-9
    assert r['qaoa_selected_count']==2 and r['classical_selected_count']==0
    assert q.optimise(candidates,max_select=0)['selected']==[]
    assert len(q.optimise(candidates,max_select=10)['selected'])==4
    print('QAOA benchmark:',{k:v for k,v in r.items() if k!='selected'})


def test_qaoa_failure_uses_exact(monkeypatch):
    import quantum.qaoa_warm_start as mod
    def fail(*args):raise RuntimeError('injected failure')
    monkeypatch.setattr(mod,'classical_warm_start',fail)
    candidates=[{'smiles':'CCO','score':.6},{'smiles':'CCC','score':.8}]
    r=QAOAWarmStart().optimise(candidates,max_select=1)
    assert r['method']=='classical_exact_qaoa_fallback' and r['classical_selected_count']==1
    assert not r['quantum_executed'] and r['selected']==[candidates[1]]


def test_zero_score_and_no_binding():
    e=SimpleNamespace(toxicity=0.,bioactivity=.99,drug_likeness=0.,solubility=0.,admet_risk='low',alerts=[],property_sources={})
    scorer=SimpleNamespace(score=lambda s:e)
    def never(*a):raise AssertionError('VQE must not rank molecules')
    sf=ScoringFunction(ensemble_scorer=scorer,vqe_optimizer=SimpleNamespace(run=never),use_vqe=True)
    r=sf.score('CCO')
    assert r.low_toxicity==1 and r.drug_likeness==0 and r.binding_energy_raw is None
    assert r.candidate_metadata['optimization_components']['solubility']==0
    assert r.bioavailability!=e.bioactivity
    assert not sf.use_vqe


def test_seed_scores_recomputed_and_provenance_retained():
    from ml_core.scoring_function import ComponentScores
    class Fake:
        def score(self,s):return ComponentScores(s,{'CCO':.2,'CCCO':.7}[s],candidate_metadata={'trained_tasks':['esol']})
        def __call__(self,s):return self.score(s).composite_score
        def cache_stats(self):return {}
    opt=MolecularOptimizer(scoring_fn=Fake(),strategy='genetic',n_iterations=1,population_size=3)
    opt._ga.run=lambda *a,**kw:([{'smiles':'CCCO','score':.7,'source':'genetic_algorithm'}],[.2,.7])
    r=opt.optimize([{'smiles':'OCC','score':.99,'source':'selfies_vae_trained'}])
    assert r.best_smiles=='CCCO' and r.improvement==pytest.approx(.5)
    seed=r.optimized[1]
    assert seed['score']==.2 and seed['screening_score']==.99 and seed['source']=='selfies_vae_trained'
    assert seed['trained_tasks']==['esol'] and r.n_iterations==1
