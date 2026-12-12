"""QDD_QUANTUM_AUDIT_V1: dimensionless descriptor Hamiltonian, not electronic energy."""
import itertools
import numpy as np
from loguru import logger
from rdkit import Chem
from rdkit.Chem import Descriptors
try:
    from qiskit.circuit.library import EfficientSU2
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_algorithms import VQE
    from qiskit_algorithms.optimizers import COBYLA, SPSA, L_BFGS_B
    from qiskit.primitives import Estimator
    from qiskit_algorithms.utils import algorithm_globals
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False


def descriptor_terms(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Invalid SMILES')
    mw = Descriptors.MolWt(mol)/500
    logp = (Descriptors.MolLogP(mol)+5)/10
    rings = Descriptors.RingCount(mol)/6
    bonds = mol.GetNumBonds()/30
    return [('ZIII', -mw), ('IZII', -.5*logp), ('IIZI', -.3*rings),
            ('IIIZ', -.2*bonds), ('ZZII', .1*mw*logp),
            ('IZZI', .1*logp*rings), ('IIZZ', .05*rings*bonds),
            ('ZIZI', .05*mw*bonds)]


def exact_surrogate(terms):
    return float(min(sum(c*np.prod([z[i] for i,p in enumerate(s) if p=='Z'])
                         for s,c in terms) for z in itertools.product((1,-1), repeat=4)))


def build_molecular_hamiltonian(smiles, n_qubits=4):
    if n_qubits != 4:
        raise ValueError('Descriptor Hamiltonian requires exactly four qubits')
    terms = descriptor_terms(smiles)
    return SparsePauliOp.from_list(terms) if QISKIT_AVAILABLE else None


class VQEOptimizer:
    def __init__(self, n_qubits=4, reps=2, max_iter=100, optimizer='COBYLA',
                 backend='aer_simulator'):
        if n_qubits != 4:
            raise ValueError('Descriptor Hamiltonian requires exactly four qubits')
        self.n_qubits, self.reps, self.max_iter = n_qubits, reps, max_iter
        self.optimizer, self.backend = optimizer, backend

    def run(self, smiles):
        try:
            terms = descriptor_terms(smiles)
            exact = exact_surrogate(terms)
        except Exception as exc:
            return {'smiles': smiles, 'error': str(exc), 'ground_state_energy': None}
        base = dict(smiles=smiles, n_qubits=4, ground_state_energy=None,
                    energy_kind='descriptor_surrogate', energy_unit='dimensionless',
                    physical_energy=False, exact_surrogate_eigenvalue=exact,
                    convergence_tolerance=1e-3)
        if QISKIT_AVAILABLE:
            try:
                ansatz = EfficientSU2(num_qubits=4, reps=self.reps, entanglement='linear')
                opt = {'COBYLA': COBYLA, 'SPSA': SPSA, 'L_BFGS_B': L_BFGS_B}[self.optimizer](maxiter=self.max_iter)
                # Fixed initial point; exact expectation, no hardware claim.
                initial = np.random.default_rng(42).uniform(-0.1, 0.1, ansatz.num_parameters)
                algorithm_globals.random_seed = 42
                result = VQE(Estimator(), ansatz, opt, initial_point=initial).compute_minimum_eigenvalue(
                    SparsePauliOp.from_list(terms))
                value = float(np.real(result.eigenvalue))
                if not np.isfinite(value) or value < exact-1e-7:
                    raise RuntimeError('Invalid variational eigenvalue')
                gap = abs(value-exact)
                logger.info(f'VQE descriptor surrogate: {value:.6f}, exact={exact:.6f}, gap={gap:.6g} (dimensionless)')
                return dict(base, method='VQE_descriptor_surrogate', backend='qiskit_estimator_statevector',
                            surrogate_eigenvalue=value, absolute_error=gap, converged=gap<=1e-3,
                            circuit_depth=ansatz.decompose().depth(), n_parameters=ansatz.num_parameters,
                            optimizer_evals=getattr(result,'cost_function_evals',None), quantum_executed=True)
            except Exception as exc:
                error = str(exc)
        else:
            error = 'Qiskit unavailable'
        logger.warning(f'VQE unavailable: {error}; exact classical solution of same surrogate')
        return dict(base, method='exact_classical_descriptor_fallback', backend='numpy',
                    surrogate_eigenvalue=exact, absolute_error=0.0, converged=None,
                    quantum_executed=False, fallback_reason=error)

    def _classical_fallback(self, smiles):
        try:
            value = exact_surrogate(descriptor_terms(smiles))
            return dict(smiles=smiles, method='exact_classical_descriptor_fallback',
                        ground_state_energy=None, surrogate_eigenvalue=value,
                        exact_surrogate_eigenvalue=value, absolute_error=0.0,
                        energy_kind='descriptor_surrogate', energy_unit='dimensionless',
                        physical_energy=False, quantum_executed=False, n_qubits=4, converged=None)
        except Exception as exc:
            return dict(smiles=smiles, error=str(exc), ground_state_energy=None)

    def compare_molecules(self, smiles_list):
        # No physical stability or affinity ranking implied.
        results = [self.run(s) for s in smiles_list]
        return [r for r in results if 'error' not in r]

    def get_circuit_diagram(self, smiles=None):
        if not QISKIT_AVAILABLE:
            return None
        return str(EfficientSU2(num_qubits=4, reps=self.reps).decompose().draw(output='text'))
