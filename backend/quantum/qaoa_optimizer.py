"""Cold-start QAOA using the same exact-k objective as the warm-start solver."""
import numpy as np

def build_drug_selection_qubo(scores, diversity, max_select=3, lambda_pen=.2):
    """Symmetric Q: x.T @ Q @ x + A*k*k = penalized objective.

    Off-diagonal entries carry half the pair coefficient. The constant is
    omitted from Q. The runtime solver uses explicit basis costs instead.
    """
    scores=np.asarray(scores,float)
    n=len(scores)
    sim=np.asarray(diversity,float).reshape((n,n))
    if not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
        raise ValueError("Expected finite scores in [0,1]")
    if not np.isfinite(sim).all() or np.any((sim<0)|(sim>1)) or not np.allclose(sim,sim.T) or not np.allclose(np.diag(sim),0):
        raise ValueError("Expected symmetric similarity matrix with zero diagonal")
    if not np.isfinite(lambda_pen) or lambda_pen<0:
        raise ValueError("Similarity penalty must be finite and nonnegative")
    k=max(0,min(n,int(max_select)))
    A=2+lambda_pen*max(0,n-1)
    Q=.5*lambda_pen*sim + A*np.ones((n,n))
    np.fill_diagonal(Q,-scores+A*(1-2*k))
    return Q

class QAOAOptimizer:
    """Cold-start statevector simulation; same objective and decoder as warm start."""
    def __init__(self,n_layers=3,n_steps=80,step_size=.1,device="default.qubit"):
        self.n_layers,self.n_steps,self.step_size,self.device=n_layers,n_steps,step_size,device

    def optimise(self,candidates,max_select=3,diversity_matrix=None):
        from quantum.qaoa_warm_start import QAOAWarmStart
        return QAOAWarmStart(self.n_layers,self.n_steps,self.step_size,self.device).cold_optimise(
            candidates,max_select,diversity_matrix)

    def _run_qaoa(self,candidates,scores,diversity_matrix,max_select):
        if len(candidates)!=len(scores):
            raise ValueError("Score count mismatch")
        result=self.optimise([dict(c,score=s) for c,s in zip(candidates,scores)],max_select,diversity_matrix)
        return dict(result,selected=[candidates[i] for i in result["selected_indices"]])
