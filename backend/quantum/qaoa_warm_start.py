"""QDD_QUANTUM_AUDIT_V1: exact-cardinality warm-start QAOA statevector simulation.
The cost phase is diagonal in the computational basis, avoiding QUBO/Ising
coefficient convention errors. No claim of hardware execution or speedup.
"""
import itertools
import numpy as np
from scipy.optimize import minimize
from loguru import logger
from quantum.qaoa_optimizer import QAOAOptimizer

QUANTUM_METHOD = 'QAOA_warm_start_statevector'
MAX_QUBITS = 15


def similarity_matrix(candidates):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for c in candidates:
        mol = Chem.MolFromSmiles(c.get('smiles') or '')
        if mol is None or not mol.GetNumAtoms():
            raise ValueError('Valid molecular SMILES required for similarity matrix')
        fps.append(gen.GetFingerprint(mol))
    n = len(fps)
    sim = np.zeros((n,n))
    for i in range(n):
        for j in range(i+1,n):
            sim[i,j] = sim[j,i] = DataStructs.TanimotoSimilarity(fps[i],fps[j])
    return sim


def objective(x, scores, sim, weight=.2):
    return float(-np.dot(scores,x)+.5*weight*np.dot(x,sim@x))


def classical_warm_start(scores, max_select, diversity):
    scores, sim = np.asarray(scores,float), np.asarray(diversity,float)
    n = len(scores)
    if not n:
        return np.empty(0)
    k = max(0,min(n,int(max_select)))
    start = np.full(n,k/n)
    res = minimize(lambda x: objective(x,scores,sim),start,method='SLSQP',
                   jac=lambda x: -scores+.2*sim@x, bounds=[(0,1)]*n,
                   constraints=[{'type':'eq','fun':lambda x: np.sum(x)-k,
                                 'jac':lambda x: np.ones(n)}],
                   options={'maxiter':100,'ftol':1e-9})
    if not res.success or not np.isfinite(res.x).all() or abs(sum(res.x)-k)>1e-6:
        raise RuntimeError('Continuous warm-start relaxation failed')
    return np.clip(res.x,0,1)


def basis_objectives(scores, sim, k):
    n = len(scores)
    indices = np.arange(2**n,dtype=np.uint32)
    bits = ((indices[:,None] >> np.arange(n-1,-1,-1,dtype=np.uint32)) & 1).astype(float)
    costs = -np.sum(bits*scores,axis=1)
    for i in range(n):
        for j in range(i+1,n):
            costs += .2*sim[i,j]*bits[:,i]*bits[:,j]
    cardinality = bits.sum(axis=1)
    # Larger than the maximum cost change from a single bit flip.
    penalty = 2+.2*max(0,n-1)
    return costs, costs+penalty*(cardinality-k)**2, cardinality==k, penalty


def probabilities(params, phase_cost, angles, layers):
    """Simulate product RY initial state, diagonal cost phase, rotated X mixer."""
    n = len(angles)
    state = np.array([1.+0j])
    for theta in angles:
        state = np.kron(state,[np.cos(theta/2),np.sin(theta/2)])
    for p in range(layers):
        state *= np.exp(-1j*params[p]*phase_cost)
        beta = params[layers+p]
        for i,theta in enumerate(angles):
            # exp(+i beta (sin(theta) X + cos(theta) Z))
            c,s = np.cos(beta),1j*np.sin(beta)
            a,b,d = c+s*np.cos(theta),s*np.sin(theta),c-s*np.cos(theta)
            view = state.reshape(2**i,2,-1)
            x,y = view[:,0,:].copy(),view[:,1,:].copy()
            view[:,0,:],view[:,1,:] = a*x+b*y,b*x+d*y
    return np.abs(state)**2


class QAOAWarmStart(QAOAOptimizer):
    def __init__(self,n_layers=3,n_steps=60,step_size=.08,device='default.qubit'):
        self.n_layers,self.n_steps = int(n_layers),int(n_steps)
        if self.n_layers<1 or self.n_steps<1:
            raise ValueError('Positive QAOA layers and evaluation budget required')
        self.step_size,self.device = step_size,device

    def optimise(self,candidates,max_select=3,diversity_matrix=None):
        return self._select(candidates,max_select,diversity_matrix,True)

    def cold_optimise(self,candidates,max_select=3,diversity_matrix=None):
        return self._select(candidates,max_select,diversity_matrix,True,warm_start=False)

    def classical_select(self,candidates,max_select=3,diversity_matrix=None):
        return self._select(candidates,max_select,diversity_matrix,False)

    def _select(self,candidates,max_select,diversity_matrix,quantum,warm_start=True):
        n = len(candidates)
        k = min(n,max(0,int(max_select)))
        scores = np.array([c.get('score',c.get('drug_likeness',.5)) for c in candidates],float)
        if not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
            raise ValueError('Selection requires finite scores in [0,1]')
        sim = (similarity_matrix(candidates) if diversity_matrix is None else np.asarray(diversity_matrix,float)) if n else np.zeros((0,0))
        if sim.shape!=(n,n) or not np.isfinite(sim).all() or np.any((sim<0)|(sim>1)) or not np.allclose(sim,sim.T) or not np.allclose(np.diag(sim),0):
            raise ValueError('Expected symmetric similarity matrix in [0,1] with zero diagonal')
        base = dict(n_qubits=n,n_layers=self.n_layers,requested_count=int(max_select),target_count=k,
                    diversity_source='morgan_tanimoto' if diversity_matrix is None else 'supplied_similarity_matrix',
                    similarity_weight=.2,objective_kind='negative_score_plus_pair_similarity_exact_k',
                    warm_start=False,quantum_executed=False,qaoa_selected_count=0,
                    classical_selected_count=0,backend='classical',optimisation_steps=0)
        def pack(indices,method,**extra):
            indices = sorted(int(i) for i in indices)
            x = np.zeros(n); x[indices]=1
            return dict(base,method=method,selected=[candidates[i] for i in indices],
                        selected_indices=indices,bitstring=''.join(str(int(v)) for v in x),
                        selected_objective=objective(x,scores,sim),**extra)
        if k==0 or k==n:
            return pack(range(k),'classical_trivial',classical_count=k) | {'classical_selected_count':k,'objective_gap':0.0}
        if n>MAX_QUBITS:
            # Bounded deterministic classical fallback; no exact or quantum claim.
            chosen=[]
            for _ in range(k):
                chosen.append(min((i for i in range(n) if i not in chosen),
                                  key=lambda i:(-scores[i]+.2*sum(sim[i,j] for j in chosen),i)))
            return pack(chosen,'classical_greedy_size_limit',objective_gap=None) | {'classical_selected_count':k}
        costs, penalized, feasible, penalty = basis_objectives(scores,sim,k)
        ids = np.flatnonzero(feasible)
        opt_index = int(ids[np.argmin(costs[ids])]); optimum=float(costs[opt_index])
        def indices(index):
            return [i for i,b in enumerate(format(index,f'0{n}b')) if b=='1']
        exact = dict(exact_objective=optimum,exact_indices=indices(opt_index),cardinality_penalty=penalty)
        if not quantum:
            return pack(indices(opt_index),'classical_exact_ablation',objective_gap=0.,**exact) | {'classical_selected_count':k}
        try:
            warm = classical_warm_start(scores,k,sim) if warm_start else None
            angles=(2*np.arcsin(np.sqrt(np.clip(warm,.15,.85)))
                    if warm_start else np.full(n,np.pi/2))
            scale=max(1.,float(np.max(np.abs(penalized))))
            phase=penalized/scale
            init=np.concatenate([np.full(self.n_layers,.6),np.full(self.n_layers,.4)])
            calls=0
            best=[float('inf'),init.copy()]
            def loss(params):
                nonlocal calls
                calls+=1
                value=float(np.sum(probabilities(params,phase,angles,self.n_layers)*phase))
                if value<best[0]: best[:]=[value,params.copy()]
                return value
            result=minimize(loss,init,method='COBYLA',options={'maxiter':max(self.n_steps,2*self.n_layers+2),'rhobeg':.5})
            probs=probabilities(best[1],phase,angles,self.n_layers)
            if not np.isfinite(probs).all() or abs(float(probs.sum())-1)>1e-6:
                raise RuntimeError('Invalid statevector probabilities')
            feasible_mass=float(probs[ids].sum())
            if feasible_mass<=1e-12:
                raise RuntimeError('No nonzero feasible probability mass')
            selected=int(ids[np.argmax(probs[ids])])
            if probs[selected]<=1e-12:
                raise RuntimeError('No supported feasible state')
            return pack(indices(selected),QUANTUM_METHOD if warm_start else "QAOA_cold_start_statevector",objective_gap=max(0.,float(costs[selected]-optimum)),
                        feasible_probability=feasible_mass,selected_probability=float(probs[selected]),
                        optimal_probability=float(probs[ids[np.isclose(costs[ids],optimum,rtol=0,atol=1e-9)]].sum()),
                        final_cost=float(np.sum(probs*penalized)),optimizer_success=bool(result.success),
                        warm_relaxation=warm.tolist() if warm_start else None,parameters=best[1].tolist(),**exact) | {
                            'warm_start':bool(warm_start),'quantum_executed':True,'backend':'numpy_statevector_simulator',
                            'qaoa_selected_count':k,'optimisation_steps':calls}
        except Exception as exc:
            logger.warning(f'QAOA failed; exact classical fallback: {exc}')
            return pack(indices(opt_index),'classical_exact_qaoa_fallback',objective_gap=0.,fallback_reason=str(exc),**exact) | {'classical_selected_count':k}
