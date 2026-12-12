"""Exact-verified selection policy; raw statevector records are never rewritten."""
from itertools import combinations
import math
import time
from quantum.qaoa_warm_start import MAX_QUBITS, similarity_matrix

TOL = 1e-9
POLICY = 'qdd_exact_verified_hybrid_v1'

def compact(record):
    return {k:v for k,v in record.items() if k != 'selected'}

def choose_verified(candidates, exact, warm, cold, diversity_matrix=None):
    """Prefer an exact raw quantum proposal, then exact refined proposal,
    then exact classical output. Counts identify the final selection mechanism,
    not causal credit for individual molecules. Beyond solver size limit no
    exact claim. All probabilities describe raw statevector proposals only.
    """
    started = time.perf_counter()
    n = len(candidates)
    k = int(exact['target_count'])
    arms = {'warm':warm, 'cold':cold}
    baselines = {'exact':compact(exact), **{name:compact(r) for name,r in arms.items()}}
    executed = any(r.get('quantum_executed') is True for r in arms.values())
    refinements = {}
    verification_combinations = 0
    def finish(result, origin, verified):
        out = dict(result, selection_policy=POLICY, final_selection_origin=origin,
                   exact_verified=verified, quantum_diagnostics_executed=executed,
                   baselines=baselines, refinements=refinements,
                   total_quantum_evaluations=sum(int(r.get('optimisation_steps',0)) for r in arms.values() if r.get('quantum_executed') is True),
                   refinement_objective_evaluations=sum(r['classical_objective_evaluations'] for r in refinements.values()),
                   exact_verification_combinations=verification_combinations,
                   policy_seconds=time.perf_counter()-started)
        # Runtime of final source stays in its own raw baseline. Report total
        # measured runtime for the production policy, not a quantum speedup.
        out['runtime_seconds'] = sum(float(r.get('runtime_seconds',0)) for r in [exact,warm,cold])+out['policy_seconds']
        return out
    if not 0 <= k <= n:
        raise ValueError('Invalid exact reference cardinality')
    if exact.get('method') == 'classical_trivial':
        return finish(exact,'classical_trivial',True)
    if n > MAX_QUBITS:
        return finish(exact,'classical_size_limit',False)
    if exact.get('method') != 'classical_exact_ablation':
        raise ValueError('Exact classical reference required')
    sim = similarity_matrix(candidates) if diversity_matrix is None else diversity_matrix
    scores = [float(c.get('score',c.get('drug_likeness',.5))) for c in candidates]
    def indices(record):
        ix = tuple(record['selected_indices'])
        if len(ix)!=k or len(set(ix))!=k or any(type(i) is not int or not 0<=i<n for i in ix):
            raise ValueError('Invalid selection indices')
        return tuple(sorted(ix))
    def cost(ix):
        return -sum(scores[i] for i in ix)+.2*sum(float(sim[i][j]) for i,j in combinations(ix,2))
    ex = indices(exact)
    optimum = cost(ex)
    if not math.isclose(optimum, float(exact['selected_objective']), rel_tol=0, abs_tol=TOL):
        raise ValueError('Exact reference objective mismatch')
    # Independently enumerate feasible subsets to verify the reference. At
    # MAX_QUBITS=15 and k=3 this is at most 455 combinations.
    true_optimum = min(cost(ix) for ix in combinations(range(n),k))
    verification_combinations = math.comb(n,k)
    if abs(true_optimum-optimum)>TOL:
        raise ValueError('Classical reference is not optimal')
    raw_hits=[]; refined_hits=[]
    for name,raw in arms.items():
        if raw.get('quantum_executed') is not True:
            continue
        ix=indices(raw); initial=cost(ix)
        if abs(initial-float(raw['selected_objective']))>TOL or initial<optimum-TOL:
            raise ValueError('Raw quantum objective mismatch: '+name)
        neighbors={tuple(sorted((set(ix)-{i})|{j})) for i in ix for j in range(n) if j not in ix}
        value,new=min([(initial,ix)]+[(cost(t),t) for t in sorted(neighbors)])
        if value>=initial-TOL:
            value,new=initial,ix
        refinements[name]=dict(initial_indices=list(ix),initial_objective=initial,
            initial_gap=max(0.,initial-optimum),selected_indices=list(new),selected_objective=value,
            objective_gap=max(0.,value-optimum),changed=new!=ix,
            classical_objective_evaluations=1+len(neighbors),exact_hit=abs(value-optimum)<=TOL)
        if abs(initial-optimum)<=TOL:
            raw_hits.append((name,ix,initial,raw))
        elif abs(value-optimum)<=TOL:
            refined_hits.append((name,new,value))
    if raw_hits:
        name,ix,value,raw=min(raw_hits,key=lambda t:(t[2],t[0]))
        result=dict(raw,selected=[candidates[i] for i in ix],selected_indices=list(ix),
                    bitstring=''.join('1' if i in ix else '0' for i in range(n)),
                    selected_objective=value,objective_gap=max(0.,value-optimum))
        return finish(result,'raw_'+name+'_qaoa',True)
    if refined_hits:
        name,ix,value=min(refined_hits,key=lambda t:(t[2],t[0]))
        result=dict(exact,method='classical_single_swap_exact_verified',selected=[candidates[i] for i in ix],
                    selected_indices=list(ix),bitstring=''.join('1' if i in ix else '0' for i in range(n)),
                    selected_objective=value,objective_gap=max(0.,value-optimum),refinement_source=name)
        return finish(result,'classical_refinement_of_'+name+'_qaoa',True)
    reason = warm.get('fallback_reason') or warm.get('error')
    if not executed and reason:
        result=dict(exact,method='classical_exact_emergency_fallback',fallback_reason=reason)
    else:
        result=dict(exact,method='classical_exact_verified_fallback',fallback_reason='No exact quantum or refined proposal')
    return finish(result,'classical_exact',True)
