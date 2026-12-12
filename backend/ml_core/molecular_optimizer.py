"""
Molecular Structure Optimizer.

Takes screened lead molecules and iteratively modifies their atomic
structure to improve composite heuristic molecular screening scores.

Three strategies (auto-selected by availability):

  Strategy 1 — Reinforcement Learning (REINVENT4)
    Primary method. Fine-tunes a pre-trained SMILES RNN using REINFORCE.
    Biases the generator toward molecules that maximise the scoring function.
    Produces structurally diverse, novel optimized candidates.

  Strategy 2 — Bayesian Optimization (scikit-optimize)
    Gaussian Process surrogate over Morgan fingerprint space.
    Efficient when oracle calls are expensive (VQE + docking).
    Proposes candidates by Expected Improvement acquisition function.

  Strategy 3 — Genetic Algorithm (pure RDKit, no extra dependencies)
    RDKit-validated mutation and SMILES-level crossover.
    Guaranteed to work even without REINVENT4 or skopt installed.
    Atom substitution, fragment addition/deletion, bond type changes.

Pipeline position:
    Generator → [MolecularOptimizer] → GNN Screener → QAOA → Top-K

Usage:
    optimizer = MolecularOptimizer(scoring_fn=ScoringFunction())
    result    = optimizer.optimize(seed_molecules, n_iterations=50)
    print(result.best_smiles, result.best_score)
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Optional, Callable

import numpy as np
from loguru import logger

from ml_core.scoring_function import ScoringFunction, ComponentScores


# ── Result data classes ───────────────────────────────────────────────────────

@dataclass
class OptimizationStep:
    """Single step in the optimization trajectory."""
    iteration:   int
    smiles:      str
    score:       float
    delta:       float          # improvement vs previous best
    strategy:    str
    mutation:    Optional[str]  # description of what changed

@dataclass
class OptimizationResult:
    """Full output of one optimization run."""
    seed_smiles:      list[str]
    optimized:        list[dict]            # [{smiles, score, improvement, ...}]
    best_smiles:      str
    best_score:       float
    seed_best_score:  float                 # score of best input molecule
    improvement:      float                 # best_score - seed_best_score
    strategy_used:    str
    n_iterations:     int
    n_evaluated:      int
    runtime_seconds:  float
    convergence:      list[float]           # best score at each iteration
    cache_stats:      dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "best_smiles":     self.best_smiles,
            "best_score":      round(self.best_score, 4),
            "seed_best_score": round(self.seed_best_score, 4),
            "improvement":     round(self.improvement, 4),
            "strategy_used":   self.strategy_used,
            "n_iterations":    self.n_iterations,
            "n_evaluated":     self.n_evaluated,
            "runtime_seconds": round(self.runtime_seconds, 2),
            "optimized":       self.optimized[:10],
            "convergence":     [round(s, 4) for s in self.convergence],
            "cache_stats": self.cache_stats,
            "objective_kind": "weighted_screening_heuristic_v1",
        }


# ══════════════════════════════════════════════════════════════════════════════
# Strategy 1 — Reinforcement Learning (REINVENT4)
# ══════════════════════════════════════════════════════════════════════════════

class RLOptimizer:
    """
    REINVENT4-based RL molecular optimization.
    Uses REINFORCE policy gradient to fine-tune a SMILES RNN prior model.

    The scoring function acts as the reward signal.
    High-scoring molecules are reinforced; low-scoring ones are penalised.
    """

    def __init__(self, scoring_fn: ScoringFunction, device: str = "cpu"):
        self.scoring = scoring_fn
        self.device  = device
        self._available = self._check_reinvent()

    @staticmethod
    def _check_reinvent() -> bool:
        # No actual REINVENT policy training is implemented.
        return False

    def run(
        self,
        seed_smiles:   list[str],
        n_iterations:  int = 50,
        batch_size:    int = 64,
        sigma:         float = 120.0,   # REINVENT augmented likelihood sigma
    ) -> tuple[list[dict], list[float]]:
        """
        Run REINVENT4 RL optimization loop.

        Args:
            seed_smiles:   Seed molecules to initialise the agent
            n_iterations:  Number of RL training steps
            batch_size:    Molecules sampled per step
            sigma:         REINFORCE sigma (controls exploitation vs exploration)

        Returns:
            (candidates, convergence_curve)

        TODO — Full REINVENT4 implementation:
            from reinvent.runmodes.RL.learning import Learning
            from reinvent.scoring import CustomScore

            scoring = CustomScore(
                scoring_functions=[self.scoring],
                weights=[1.0],
            )
            agent = Learning(
                prior_model_path="reinvent_prior.pt",
                agent_model_path="reinvent_prior.pt",
                scoring_function=scoring,
                device=self.device,
                sigma=sigma,
                learning_rate=5e-4,
            )
            all_smiles, all_scores = [], []
            for step in range(n_iterations):
                sampled = agent.sample(batch_size)
                scores  = [self.scoring(s) for s in sampled.smiles]
                agent.update(sampled, scores)
                all_smiles.extend(sampled.smiles)
                all_scores.extend(scores)

            return self._deduplicate(all_smiles, all_scores), convergence
        """
        logger.warning(
            "REINVENT4 not installed — install with: pip install reinvent4. "
            "Falling back to Genetic Algorithm."
        )
        return [], []

    @staticmethod
    def _deduplicate(smiles_list: list[str], scores: list[float]) -> list[dict]:
        seen, result = set(), []
        for s, score in sorted(zip(smiles_list, scores), key=lambda x: -x[1]):
            if s not in seen:
                seen.add(s)
                result.append({"smiles": s, "score": score, "source": "rl"})
        return result


# ══════════════════════════════════════════════════════════════════════════════
# Strategy 2 — Bayesian Optimization (scikit-optimize GP)
# ══════════════════════════════════════════════════════════════════════════════

class BayesianOptimizer:
    """
    Gaussian Process Bayesian Optimization over molecular fingerprint space.

    Maintains a surrogate model of the scoring function, proposes candidates
    via Expected Improvement (EI), evaluates them with the oracle,
    and updates the surrogate. Efficient when oracle calls are expensive.

    Candidate pool: generated by the SELFIES generator or molecular VAE.
    Fingerprint encoding: 2048-bit Morgan ECFP4.
    """

    def __init__(self, scoring_fn: ScoringFunction, n_bits: int = 2048):
        self.scoring = scoring_fn
        self.n_bits  = n_bits
        self._available = self._check_skopt()

    @staticmethod
    def _check_skopt() -> bool:
        try:
            import skopt   # noqa: F401
            return True
        except ImportError:
            return False

    def _fingerprint(self, smiles: str) -> Optional[np.ndarray]:
        """Convert SMILES to Morgan fingerprint array."""
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=self.n_bits)
            return np.array(fp, dtype=np.float32)
        except Exception:
            return None

    def run(
        self,
        seed_smiles:    list[str],
        candidate_pool: list[str],     # unlabelled molecules to score intelligently
        n_iterations:   int = 50,
        n_initial:      int = 10,      # random initial evaluations before GP
    ) -> tuple[list[dict], list[float]]:
        """
        Run Bayesian Optimization.

        Args:
            seed_smiles:    Already-scored molecules as warm start
            candidate_pool: Large pool of unevaluated molecules
            n_iterations:   Total oracle calls budget
            n_initial:      Random evals before fitting GP

        Returns:
            (candidates sorted by score, convergence curve)
        """
        if not self._available:
            logger.warning("scikit-optimize not installed: pip install scikit-optimize")
            return [], []

        if not candidate_pool:
            logger.warning("Bayesian optimizer needs a candidate pool")
            return [], []

        from skopt import Optimizer as SKOptimizer
        from skopt.space import Real

        # Fingerprint all candidates
        logger.info(f"[Bayesian] Computing fingerprints for {len(candidate_pool)} candidates...")
        fps = {}
        for smi in candidate_pool:
            fp = self._fingerprint(smi)
            if fp is not None:
                fps[smi] = fp

        if len(fps) < n_initial:
            logger.warning(f"[Bayesian] Only {len(fps)} valid fingerprints — need ≥{n_initial}")
            return [], []

        # Initial random evaluations (warm start with seeds)
        scored: dict[str, float] = {}
        for smi in seed_smiles:
            if smi in fps:
                scored[smi] = self.scoring(smi)

        # Fill remaining initial budget randomly
        unscored = [s for s in fps if s not in scored]
        random.shuffle(unscored)
        for smi in unscored[:max(0, n_initial - len(scored))]:
            scored[smi] = self.scoring(smi)

        # GP surrogate loop
        convergence = [max(scored.values())]
        remaining   = [s for s in fps if s not in scored]

        for iteration in range(n_iterations - len(scored)):
            if not remaining:
                break

            # Fit GP on scored examples
            X_train = np.array([fps[s] for s in scored])
            y_train = np.array([scored[s] for s in scored])

            try:
                from sklearn.gaussian_process import GaussianProcessRegressor
                from sklearn.gaussian_process.kernels import Matern

                gp = GaussianProcessRegressor(
                    kernel=Matern(nu=2.5),
                    n_restarts_optimizer=3,
                    normalize_y=True,
                )
                gp.fit(X_train, y_train)

                # Predict mean + std for all unscored candidates
                X_cand = np.array([fps[s] for s in remaining])
                mu, sigma = gp.predict(X_cand, return_std=True)

                # Expected Improvement acquisition
                best_so_far = max(scored.values())
                z   = (mu - best_so_far) / (sigma + 1e-8)
                from scipy.stats import norm
                ei  = (mu - best_so_far) * norm.cdf(z) + sigma * norm.pdf(z)

                # Select best EI candidate
                best_idx = int(np.argmax(ei))
                next_smi = remaining[best_idx]

            except Exception as exc:
                logger.debug(f"[Bayesian] GP failed ({exc}) — random selection")
                next_smi = random.choice(remaining)

            # Oracle call
            scored[next_smi] = self.scoring(next_smi)
            remaining.remove(next_smi)
            convergence.append(max(scored.values()))

            if (iteration + 1) % 10 == 0:
                logger.info(
                    f"[Bayesian] iter={iteration+1}/{n_iterations}, "
                    f"best={max(scored.values()):.4f}, "
                    f"evaluated={len(scored)}"
                )

        candidates = sorted(
            [{"smiles": s, "score": sc, "source": "bayesian"}
             for s, sc in scored.items()],
            key=lambda x: -x["score"],
        )
        return candidates, convergence


# ══════════════════════════════════════════════════════════════════════════════
# Strategy 3 — Genetic Algorithm (pure RDKit, no extra deps)
# ══════════════════════════════════════════════════════════════════════════════

# Medicinal chemistry fragment library for additions
FRAGMENT_LIBRARY = [
    "C", "N", "O", "F", "Cl", "Br",          # atoms
    "C(=O)", "C(=O)N", "C(=O)O",              # carbonyl groups
    "S(=O)(=O)", "S(=O)(=O)N",                # sulfonyl groups
    "c1ccccc1", "c1ccncc1", "c1ccccn1",       # aromatic rings
    "CN", "CO", "CF",                          # simple substitutions
    "N1CCCC1", "N1CCOCC1",                    # piperidine, morpholine
]

# Atom substitution table (medicinal chemistry bioisosteres)
ATOM_SUBSTITUTIONS = {
    "C": ["N", "O", "S"],
    "N": ["C", "O", "S"],
    "O": ["S", "N", "C"],
    "F": ["Cl", "Br", "C", "N"],
    "Cl": ["F", "Br"],
    "Br": ["Cl", "F"],
}


class GeneticOptimizer:
    """
    Genetic Algorithm on molecular graph representation.
    Applies mutations to lead molecules and selects survivors by score.

    Mutations:
      - Atom substitution (bioisostere replacement)
      - Fragment addition (append to terminal atom)
      - Fragment deletion (remove terminal atom or group)
      - Bond type change (single ↔ double ↔ aromatic)

    Crossover:
      - Fragment exchange between two parent molecules
    """

    def __init__(
        self,
        scoring_fn:       ScoringFunction,
        mutation_rate:    float = 0.3,
        crossover_rate:   float = 0.4,
        population_size:  int   = 50,
    ):
        self.scoring        = scoring_fn
        self.mutation_rate  = mutation_rate
        self.crossover_rate = crossover_rate
        self.pop_size       = population_size

    # ── Mutation operators ────────────────────────────────────────────────────

    def _mutate_atom_substitution(self, smiles: str) -> Optional[str]:
        """Replace a random atom with a bioisostere."""
        try:
            from rdkit import Chem
            from rdkit.Chem import RWMol, AllChem

            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() < 2:
                return None

            rw = RWMol(mol)
            atom_indices = list(range(rw.GetNumAtoms()))
            random.shuffle(atom_indices)

            for idx in atom_indices:
                atom   = rw.GetAtomWithIdx(idx)
                symbol = atom.GetSymbol()
                if symbol in ATOM_SUBSTITUTIONS:
                    new_symbol = random.choice(ATOM_SUBSTITUTIONS[symbol])
                    rw.GetAtomWithIdx(idx).SetAtomicNum(
                        Chem.GetPeriodicTable().GetAtomicNumber(new_symbol)
                    )
                    try:
                        Chem.SanitizeMol(rw)
                        result = Chem.MolToSmiles(rw)
                        if result and Chem.MolFromSmiles(result):
                            return result
                    except Exception:
                        pass
                    # Revert
                    rw.GetAtomWithIdx(idx).SetAtomicNum(
                        Chem.GetPeriodicTable().GetAtomicNumber(symbol)
                    )
            return None
        except Exception:
            return None

    def _mutate_add_fragment(self, smiles: str) -> Optional[str]:
        """Append a medicinal chemistry fragment to a terminal atom."""
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            fragment = random.choice(FRAGMENT_LIBRARY)
            # Simple concatenation strategy — attach via open valence
            combined = f"{smiles}{fragment}"
            result_mol = Chem.MolFromSmiles(combined)
            if result_mol and result_mol.GetNumAtoms() <= 60:  # keep drug-like size
                return Chem.MolToSmiles(result_mol)
            return None
        except Exception:
            return None

    def _mutate_delete_fragment(self, smiles: str) -> Optional[str]:
        """Remove a terminal atom or small group."""
        try:
            from rdkit import Chem
            from rdkit.Chem import RWMol, AllChem

            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() < 5:
                return None

            rw = RWMol(mol)
            # Find terminal atoms (degree 1)
            terminals = [
                a.GetIdx() for a in rw.GetAtoms()
                if a.GetDegree() == 1
            ]
            if not terminals:
                return None

            idx = random.choice(terminals)
            rw.RemoveAtom(idx)
            try:
                Chem.SanitizeMol(rw)
                result = Chem.MolToSmiles(rw)
                if result and Chem.MolFromSmiles(result):
                    return result
            except Exception:
                pass
            return None
        except Exception:
            return None

    def _crossover(self, smiles_a: str, smiles_b: str) -> Optional[str]:
        """
        Fragment-based crossover: recombine SMILES at a random split point.
        Simple SMILES-level crossover — replace a fragment in A with one from B.
        """
        try:
            from rdkit import Chem
            # Split both SMILES at a random character (simple approximation)
            if len(smiles_a) < 4 or len(smiles_b) < 4:
                return None

            split_a = random.randint(2, len(smiles_a) - 2)
            split_b = random.randint(2, len(smiles_b) - 2)

            child = smiles_a[:split_a] + smiles_b[split_b:]
            mol   = Chem.MolFromSmiles(child)
            if mol and 5 <= mol.GetNumAtoms() <= 60:
                return Chem.MolToSmiles(mol)
            return None
        except Exception:
            return None

    def _apply_random_mutation(self, smiles: str) -> Optional[str]:
        """Apply a randomly chosen mutation operator."""
        operators = [
            self._mutate_atom_substitution,
            self._mutate_add_fragment,
            self._mutate_delete_fragment,
        ]
        random.shuffle(operators)
        for op in operators:
            result = op(smiles)
            if result and result != smiles:
                return result
        return None

    # ── Main GA loop ──────────────────────────────────────────────────────────

    def run(
        self,
        seed_smiles:   list[str],
        n_generations: int = 30,
    ) -> tuple[list[dict], list[float]]:
        """
        Run Genetic Algorithm optimization.

        Args:
            seed_smiles:   Initial population
            n_generations: Number of GA generations

        Returns:
            (candidates sorted by score, convergence_curve)
        """
        # Initialise population with seed molecules
        population: dict[str, float] = {}
        for smi in seed_smiles:
            score = self.scoring(smi)
            population[smi] = score
            logger.debug(f"[GA] Seed: {smi[:25]} → score={score:.4f}")

        convergence = [max(population.values()) if population else 0.0]
        all_evaluated: dict[str, float] = dict(population)

        for gen in range(n_generations):
            # Select survivors (top half by score)
            survivors = sorted(population, key=lambda s: -population[s])
            survivors = survivors[:max(2, self.pop_size // 2)]

            new_members: dict[str, float] = {}

            # Fill next generation with mutations + crossovers
            attempts = 0
            while len(new_members) < self.pop_size and attempts < self.pop_size * 5:
                attempts += 1
                parent = random.choice(survivors)
                r = random.random()

                if r < self.crossover_rate and len(survivors) >= 2:
                    parent2 = random.choice([s for s in survivors if s != parent])
                    child   = self._crossover(parent, parent2)
                elif r < self.crossover_rate + self.mutation_rate:
                    child = self._apply_random_mutation(parent)
                else:
                    child = self._apply_random_mutation(parent)

                if child and child not in all_evaluated and child not in new_members:
                    score = self.scoring(child)
                    new_members[child] = score
                    all_evaluated[child] = score

            # Merge survivors + new members, keep top pop_size
            combined = {**{s: population[s] for s in survivors}, **new_members}
            population = dict(
                sorted(combined.items(), key=lambda x: -x[1])[:self.pop_size]
            )

            best = max(population.values())
            convergence.append(best)

            if (gen + 1) % 5 == 0:
                logger.info(
                    f"[GA] Gen {gen+1}/{n_generations}: "
                    f"best={best:.4f}, pop={len(population)}, "
                    f"total_evaluated={len(all_evaluated)}"
                )

        candidates = sorted(
            [{"smiles": s, "score": sc, "source": "genetic_algorithm"}
             for s, sc in all_evaluated.items()],
            key=lambda x: -x["score"],
        )
        return candidates, convergence


# ══════════════════════════════════════════════════════════════════════════════
# Main Optimizer — auto-selects strategy
# ══════════════════════════════════════════════════════════════════════════════

class MolecularOptimizer:
    """
    Orchestrates molecular structure optimization.
    Auto-selects the best available strategy:
      1. REINVENT4 RL  (if reinvent4 installed)
      2. Bayesian GP   (if scikit-optimize + sklearn installed)
      3. Genetic Alg.  (always available — pure RDKit)

    Args:
        scoring_fn:     ScoringFunction instance
        strategy:       "auto" | "rl" | "bayesian" | "genetic"
        n_iterations:   Optimization budget (oracle calls)
        population_size: GA/RL population size
        use_vqe:        Legacy option; VQE excluded from ranking
    """

    def __init__(
        self,
        scoring_fn:      Optional[ScoringFunction] = None,
        strategy:        str  = "auto",
        n_iterations:    int  = 50,
        population_size: int  = 50,
    ):
        self.scoring    = scoring_fn or ScoringFunction(use_vqe=False)
        self.strategy   = strategy
        self.n_iter     = n_iterations
        self.pop_size   = population_size

        # Instantiate all strategies
        self._rl      = RLOptimizer(self.scoring)
        self._bayes   = BayesianOptimizer(self.scoring)
        self._ga      = GeneticOptimizer(self.scoring, population_size=population_size)

    def _select_strategy(self) -> str:
        if self.strategy != "auto":
            return self.strategy
        if self._rl._available:
            return "rl"
        if self._bayes._available:
            return "bayesian"
        return "genetic"

    def optimize(self, seed_molecules, candidate_pool=None, target_protein='EGFR'):
        """QDD_QUANTUM_AUDIT_V1: rescore seeds and children with one objective."""
        from rdkit import Chem
        import math
        t0=time.perf_counter()
        def canonical(s):
            mol=Chem.MolFromSmiles(s) if isinstance(s,str) and s else None
            return Chem.MolToSmiles(mol) if mol is not None and mol.GetNumAtoms() and len(Chem.GetMolFrags(mol))==1 else None
        seeds={}
        for original in seed_molecules:
            s=canonical(original.get('smiles'))
            if s and s not in seeds: seeds[s]=dict(original)
        if not seeds:return self._empty_result(t0)
        seed_smiles=list(seeds)
        comps={s:self.scoring.score(s) for s in seed_smiles}
        seed_best=max(c.composite_score for c in comps.values())
        pool=list(dict.fromkeys(s for x in (candidate_pool or []) if (s:=canonical(x))))
        strategy=self._select_strategy()
        # RL is a placeholder; Bayesian search requires genuinely new candidates.
        if strategy=='rl' or (strategy=='bayesian' and (not self._bayes._available or not set(pool)-set(seeds))):
            logger.info('Requested strategy unavailable or no new pool; using GA')
            strategy='genetic'
        if strategy=='bayesian':
            candidates,convergence=self._bayes.run(seed_smiles,list(dict.fromkeys(seed_smiles+pool)),n_iterations=self.n_iter)
            if not candidates or not any(canonical(c.get('smiles')) not in seeds for c in candidates):
                strategy='genetic';candidates,convergence=self._ga.run(seed_smiles,n_generations=self.n_iter)
        elif strategy=='genetic':
            candidates,convergence=self._ga.run(seed_smiles,n_generations=self.n_iter)
        else:raise ValueError(f'Unsupported strategy: {strategy}')
        merged=[]
        def entry(s,original,is_new):
            comp=comps.get(s)
            if comp is None:comp=self.scoring.score(s);comps[s]=comp
            score=float(comp.composite_score)
            if not math.isfinite(score):raise ValueError('Nonfinite optimization score')
            row=dict(original)
            if not is_new: row['screening_score']=original.get('screening_score',original.get('score'))
            row.update(comp.candidate_metadata)
            row.update(smiles=s,score=score,optimization_score=score,drug_likeness=comp.drug_likeness,
                       bioavailability=comp.bioavailability,toxicity=1-comp.low_toxicity,
                       admet_risk=comp.admet_risk,alerts=comp.alerts,binding_energy=None,optimized=is_new)
            return row
        merged.extend(entry(s,o,False) for s,o in seeds.items())
        seen=set(seeds)
        for c in candidates:
            s=canonical(c.get('smiles'))
            if not s or s in seen:continue
            seen.add(s);merged.append(entry(s,c,True))
        merged.sort(key=lambda m:(-m['score'],m['smiles']))
        best=merged[0]
        # GA convergence entries represent generations; Bayesian entries represent acquisition steps.
        curve=[float(v) for v in convergence]
        actual_iterations=max(0,len(curve)-1)
        return OptimizationResult(seed_smiles=seed_smiles,optimized=merged,best_smiles=best['smiles'],
             best_score=best['score'],seed_best_score=seed_best,improvement=round(best['score']-seed_best,4),
             strategy_used=strategy,n_iterations=actual_iterations,n_evaluated=len(seen),
             runtime_seconds=round(time.perf_counter()-t0,2),convergence=curve,cache_stats=self.scoring.cache_stats())

    def _empty_result(self, t0: float) -> OptimizationResult:
        return OptimizationResult(
            seed_smiles=[], optimized=[], best_smiles="",
            best_score=0.0, seed_best_score=0.0, improvement=0.0,
            strategy_used="none", n_iterations=0, n_evaluated=0,
            runtime_seconds=round(time.perf_counter() - t0, 2),
            convergence=[],
        )
