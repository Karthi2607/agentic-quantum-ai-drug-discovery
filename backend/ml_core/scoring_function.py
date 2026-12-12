"""QDD_QUANTUM_AUDIT_V1: common heuristic screening objective, no fake binding energy."""
from __future__ import annotations
import time
from dataclasses import dataclass,field,replace
from numbers import Real
from typing import Optional
import numpy as np
from loguru import logger

SCORE_WEIGHTS={'low_toxicity':.40,'bioavailability':.25,'drug_likeness':.20,'solubility':.15}
# Deprecated compatibility constants; never applied to VQE.
BINDING_E_MIN=-12.0
BINDING_E_MAX=-5.0

@dataclass
class ComponentScores:
    smiles: str
    composite_score: float
    low_toxicity: float=0.
    bioavailability: float=0.
    drug_likeness: float=0.
    binding_energy_raw: Optional[float]=None
    binding_energy_norm: Optional[float]=None
    admet_risk: str='unknown'
    alerts: list=field(default_factory=list)
    from_cache: bool=False
    eval_time_ms: float=0.
    candidate_metadata: dict=field(default_factory=dict)
    def to_dict(self):
        return dict(self.candidate_metadata,smiles=self.smiles,composite_score=self.composite_score,
                    low_toxicity=self.low_toxicity,bioavailability=self.bioavailability,
                    drug_likeness=self.drug_likeness,binding_energy=None,admet_risk=self.admet_risk,
                    alerts=self.alerts)


def bounded(value):
    return float(np.clip(value,0,1)) if isinstance(value,Real) and np.isfinite(value) else None

class ScoringFunction:
    def __init__(self,ensemble_scorer=None,vqe_optimizer=None,weights=None,use_vqe=False,cache_scores=True):
        self.W=dict(SCORE_WEIGHTS if weights is None else weights)
        self.W.pop('binding_energy',None)
        if not self.W or any(k not in SCORE_WEIGHTS or not isinstance(v,Real) or not np.isfinite(v) or v<0 for k,v in self.W.items()) or sum(self.W.values())<=0:
            raise ValueError('Invalid optimization weights')
        self.use_vqe=False
        if use_vqe or vqe_optimizer is not None:
            logger.warning('VQE excluded from molecular ranking: descriptor eigenvalue is not binding energy')
        self._ensemble=ensemble_scorer
        self._vqe=None
        self._cache={} if cache_scores else None
        self._calls=self._cache_hits=0
    def _get_ensemble(self):
        if self._ensemble is None:
            from ml_core.ensemble_scorer import EnsembleScorer
            self._ensemble=EnsembleScorer()
        return self._ensemble
    def _get_vqe(self):
        return None
    def __call__(self,smiles):
        return self.score(smiles).composite_score
    def score(self,smiles):
        from rdkit import Chem
        mol=Chem.MolFromSmiles(smiles) if isinstance(smiles,str) and smiles else None
        if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol))!=1:
            return ComponentScores(smiles,0.,admet_risk='high',alerts=['invalid_or_multicomponent_smiles'])
        canonical=Chem.MolToSmiles(mol)
        if self._cache is not None and canonical in self._cache:
            self._cache_hits+=1
            return replace(self._cache[canonical],from_cache=True)
        t0=time.perf_counter();self._calls+=1
        scorer=self._get_ensemble();e=scorer.score(canonical)
        # Existing ADMET module provides a heuristic bioavailability, not a measurement.
        from ml_core.admet_predictor import ADMETPredictor
        admet=ADMETPredictor().predict(canonical)
        tox=bounded(e.toxicity);dl=bounded(e.drug_likeness)
        sol=bounded(getattr(e,'solubility',None));bio=bounded(admet.bioavailability)
        vals={'low_toxicity':None if tox is None else 1-tox,'bioavailability':bio,'drug_likeness':dl,'solubility':sol}
        weights={k:v for k,v in self.W.items() if vals[k] is not None and v>0}
        total=sum(weights.values())
        if total<=0: raise RuntimeError('No available objective components')
        weights={k:v/total for k,v in weights.items()}
        risk=e.admet_risk;penalty={'low':1.,'medium':.85,'high':.60}.get(risk,.9)
        composite=round(float(np.clip(sum(weights[k]*vals[k] for k in weights)*penalty,0,1)),4)
        sources=getattr(e,'property_sources',{})
        sources=dict(sources) if isinstance(sources,dict) else {}
        sources['bioavailability']='rdkit_admet_rule_heuristic'
        meta={'optimization_objective':'weighted_screening_heuristic_v1','optimization_weights':weights,
              'optimization_components':vals,'optimization_risk_multiplier':penalty,'property_sources':sources,
              'bioactivity':bounded(getattr(e,'bioactivity',None)),'solubility':sol,'toxicity':tox,
              'bioavailability':bio,'drug_likeness':dl,'binding_energy':None,
              'scoring_method':getattr(e,'method','unknown') if isinstance(getattr(e,'method',None),str) else 'unknown',
              'admet_risk_kind':'empirical_rule_heuristic','confidence_kind':'component_agreement_heuristic'}
        for key in ('gnn_available','trained_tasks','esol_raw','esol_logS','gnn_model_provenance','tox21_endpoints','gnn_score','rdkit_score','admet_score','confidence'):
            value=getattr(e,key,None)
            if isinstance(value,(bool,list,tuple,dict,Real)) or value is None: meta[key]=value
        alerts=e.alerts if isinstance(e.alerts,list) else []
        result=ComponentScores(canonical,composite,vals['low_toxicity'] if tox is not None else 0.,
                               bio if bio is not None else 0.,dl if dl is not None else 0.,
                               admet_risk=risk,alerts=alerts,eval_time_ms=round((time.perf_counter()-t0)*1000,1),
                               candidate_metadata=meta)
        if self._cache is not None:self._cache[canonical]=result
        return result
    def score_batch(self,smiles_list):
        return sorted((self.score(s) for s in smiles_list),key=lambda r:-r.composite_score)
    def cache_stats(self):
        return dict(total_calls=self._calls,cache_hits=self._cache_hits,cache_size=len(self._cache or {}),
                    hit_rate=round(self._cache_hits/max(1,self._calls+self._cache_hits),3))
