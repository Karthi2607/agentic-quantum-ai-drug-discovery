import React from "react";
import {Panel,Metric,Table,Note,Empty,Meter,finite,rankValue,number,vina} from "./Workbench.jsx";
export {finite,rankValue};
export function scoreBreakdown(c) {
  if(c?.optimization_objective!=="qdd_constrained_property_qed_v1") return null;
  const keys=["low_toxicity","bioavailability","drug_likeness","solubility"];
  const w=c.optimization_weights, x=c.optimization_components, r=c.optimization_risk_multiplier;
  if(!w || !x || !finite(r) || !finite(c.docking_rank_component) || !finite(c.score) || !finite(c.property_score) || keys.some(k=>!finite(w[k])||!finite(x[k]))) return null;
  const terms=keys.map(k=>({name:k, value:x[k],weight:w[k],contribution:0.4*r*w[k]*x[k]}));
  const prop=terms.reduce((sum,t)=>sum+t.contribution,0);
  terms.push({name:"reference-relative docking rank",value:c.docking_rank_component,weight:0.6,contribution:0.6*c.docking_rank_component});
  const total=terms.reduce((sum,t)=>sum+t.contribution,0);
  if(Math.abs(prop-0.4*c.property_score)>1e-6 || Math.abs(total-c.score)>1e-6)return null;
  return {terms,total,r};
}
const termLabels={low_toxicity:'Low-toxicity ranking',bioavailability:'Bioavailability heuristic',drug_likeness:'Drug-likeness (QED)',solubility:'ESOL ranking', 'reference-relative docking rank':'Reference-relative docking'};
const termColors=['#64c6bb','#7696cd','#a3a0d3','#c2ad76','#6fb9d8'];
export function ScoreEvidence({candidate}){
 const result=scoreBreakdown(candidate);
 if(!result)return <Panel title="Score evidence"><Empty title="No verified decomposition">The saved record does not reproduce the production scoring formula. Trained model attribution is evaluated separately below.</Empty></Panel>;
 const terms=result.terms;const max=Math.max(...terms.map(t=>Math.abs(t.contribution)),0.000001);const positive=terms.every(t=>t.contribution>=0)&&result.total>0&&result.total<=1;
 return <div className="wb-stack"><div className="wb-grid four"><Metric label="Composite score" value={number(candidate.score,6)} tone="accent"/><Metric label="Reconstructed score" value={number(result.total,6)} detail="Agrees within 1e−6"/><Metric label="Property score" value={number(candidate.property_score,6)}/><Metric label="Vina score" value={number(vina(candidate))} unit="kcal/mol"/></div>
 <div className="wb-grid lab"><Panel title="Contribution profile" subtitle="Additive terms in the actual ranking objective" action={<span className="wb-tag">Arithmetic audit</span>}>
 {positive&&<div className="wb-composite-track" role="img" aria-label={`Composite score ${number(result.total,6)}`}>{terms.map((t,i)=><span key={t.name} title={`${termLabels[t.name]??t.name}: ${number(t.contribution,6)}`} style={{width:`${100*t.contribution}%`,background:termColors[i]}}/>)}</div>}
 <div className="wb-axis-labels"><span>0</span><span>{positive?'Composite scale':'Contribution magnitude'}</span><span>{positive?'1.0':''}</span></div>
 <div className="wb-contribution-list">{terms.map((t,i)=><div key={t.name}><div><span><i style={{background:termColors[i]}}/>{termLabels[t.name]??t.name}</span><strong>{t.contribution>=0?'+':''}{number(t.contribution,6)}</strong></div><Meter value={Math.abs(t.contribution)/max} color={termColors[i]} label={t.name}/></div>)}</div><p className="wb-caption">Individual bars are scaled to the largest absolute term; signed values are shown.</p></Panel><Panel title="Objective specification" subtitle="Persisted weights and inputs"><div className="wb-equation">S = 0.40 P + 0.60 D</div><div className="wb-weight-grid"><div><strong>40%</strong><span>Property term</span></div><div><strong>60%</strong><span>Docking term</span></div></div><dl className="wb-definition"><div><dt>Property risk multiplier</dt><dd>{number(result.r)}</dd></div><div><dt>Docking ranking component</dt><dd>{number(candidate.docking_rank_component,6)}</dd></div><div><dt>Reconstruction residual</dt><dd>{Math.abs(result.total-candidate.score).toExponential(2)}</dd></div></dl><code className="wb-smiles">{candidate.smiles}</code><Note>These contributions explain the arithmetic ranking objective, not SHAP, causal feature attribution or biological efficacy.</Note></Panel></div>
 <Panel title="Audit ledger" subtitle="Full precision inputs, weights and weighted contributions"><Table headers={['Component','Input value','Within-objective weight','Final contribution']}>{terms.map(t=><tr key={t.name}><th scope="row">{termLabels[t.name]??t.name}</th><td>{number(t.value,6)}</td><td>{number(t.weight,3)}{t.name==='reference-relative docking rank'?' (final)':' (property)'}</td><td>{number(t.contribution,6)}</td></tr>)}</Table><p className="wb-caption">ESOL and Tox21 are uncalibrated ranking proxies; bioavailability is rule-based; QED is a descriptor.</p></Panel></div>;
}
export {GraphEvidence} from "./KnowledgeEvidence.jsx";
