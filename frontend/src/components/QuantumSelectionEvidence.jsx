import React from 'react';
import {Panel,Metric,Table,Note,Empty,finite,number,percent,Meter} from './Workbench.jsx';
import {selectionEvidence,validProbability,validBits} from './quantumSelectionEvidence.mjs';
const ms=v=>number(finite(v)&&v>=0?v*1000:null,3);
const probability=v=>percent(validProbability(v));
const indexText=v=>Array.isArray(v)?`[${v.join(', ')}]`:'—';
const yesNo=v=>v===true?'Yes':v===false?'No':'—';
export default function QuantumSelectionEvidence({selection}){
 const evidence=selectionEvidence(selection);
 if(!evidence)return <Panel title="Final selection"><Empty title="No selection diagnostics">The saved run does not contain selection metadata.</Empty></Panel>;
 const {selection:s,verifiedPolicy,exactVerified,label,arms,exact,refinements,poolRows,diagnosticsExecuted}=evidence;
 const bits=validBits(s.bitstring);
 const raw=arms.filter(a=>a.executed);
 const runtimeRows=[...arms.filter(a=>a.record).map(a=>[a.label,a.record]),...(exact?[['Classical baseline',exact]]:[])];
 const runtimeMax=Math.max(0,...runtimeRows.map(([,r])=>finite(r.runtime_seconds)?r.runtime_seconds:0));
 return <div className="wb-stack">
  <div className="wb-grid four">
   <Metric label="Retained candidates" value={Array.isArray(s.selected_indices)?s.selected_indices.length:null} detail="Final saved selection"/>
   <Metric label="Final objective" value={number(s.selected_objective,6)} detail="Lower is better"/>
   <Metric label="Final objective gap" value={number(s.objective_gap,6)} detail={exactVerified?'Exact verification recorded':'Saved baseline comparison'} tone={exactVerified?'accent':''}/>
   <Metric label="Exact verification" value={exactVerified?'Verified':verifiedPolicy?'Not verified':'Legacy'} detail={verifiedPolicy?'Recorded policy evidence':'No independent verification flag'} tone={exactVerified?'accent':''}/>
  </div>
  <div className="wb-grid lab">
   <Panel title="Final selection" subtitle="Saved result · separate from raw quantum proposals" action={<span className="wb-tag">{exactVerified?'Exact verified':verifiedPolicy?'Verification unavailable':'Historical record'}</span>}>
    <div className="wb-method">{label}<small>{s.method??'Unknown method'} · {s.backend??'Backend unavailable'}</small></div>
    {bits&&<div className="wb-register" aria-label="Final selection bitstring">{bits.split('').map((b,i)=><div className={b==='1'?'active':''} key={i}><small>{String(i).padStart(2,'0')}</small><strong>{b}</strong></div>)}</div>}
    <div className="wb-grid two compact"><Metric label="Raw QAOA selected" value={s.qaoa_selected_count}/><Metric label="Classical selected" value={s.classical_selected_count}/></div>
    <dl className="wb-definition"><div><dt>Selected pool indices (0-based)</dt><dd>{indexText(s.selected_indices)}</dd></div><div><dt>Quantum diagnostics executed</dt><dd>{verifiedPolicy?yesNo(s.quantum_diagnostics_executed):diagnosticsExecuted?'Yes':'Not established'}</dd></div><div><dt>Selection policy</dt><dd>{s.selection_policy??'Historical / not recorded'}</dd></div><div><dt>{verifiedPolicy?'Total selection runtime (ms)':'Saved selection runtime (ms)'}</dt><dd>{ms(s.runtime_seconds)}</dd></div></dl>
    {s.fallback_reason&&<Note>{s.fallback_reason}</Note>}
    <Note>Counts describe the final selection mechanism, not causal credit for individual molecules. Classical refinement and exact fallback do not acquire quantum-state probabilities. A zero objective gap is not a claim of biological efficacy.</Note>
   </Panel>
   <Panel title="Raw quantum probability and runtime" subtitle="Original warm/cold statevector diagnostics, not the final policy output">
    {raw.length?<><div className="wb-miniheading">Probability mass <span>0–100%</span></div><div className="wb-quant-legend"><i/> Feasible <i/> Exact optimum</div>{raw.map(({label,record:r})=><div className="wb-prob" key={label}><strong>{label}</strong>{[['Feasible',r.feasible_probability,'var(--wb-accent)'],['Optimal',r.optimal_probability,'var(--wb-blue)']].map(([name,v,color])=><div className="wb-inline-meter" key={name}><span>{name}</span><Meter value={validProbability(v)} color={color} label={`${label} ${name}`}/><b>{probability(v)}</b></div>)}</div>)}</>:<Empty title="No raw statevector diagnostics">No executed warm or cold quantum proposal is available.</Empty>}
    {runtimeRows.length>0&&<><div className="wb-miniheading ruled">Solver runtime <span>milliseconds</span></div>{runtimeRows.map(([name,r])=><div className="wb-inline-meter runtime" key={name}><span>{name}</span><Meter value={runtimeMax>0&&finite(r.runtime_seconds)&&r.runtime_seconds>=0?r.runtime_seconds/runtimeMax:null} color="var(--wb-blue)" label={`${name} runtime`}/><b>{ms(r.runtime_seconds)}</b></div>)}</>}
    <p className="wb-caption">Raw solver timings are separate from the total policy runtime. Missing probabilities are not zeros.</p>
   </Panel>
  </div>
  <Panel title="Solver comparison" subtitle="Same pool and objective · raw results retained without rewriting">
   <Table headers={['Solver','Execution','Bitstring','Objective','Gap','Feasible mass','Optimal mass','Selected mass','Runtime (ms)','Optimizer success']}>{[...arms,...(exact?[{mode:'exact',label:'Classical baseline',record:exact,executed:false}]:[])].map(({mode,label,record:r,executed})=><tr key={mode}><th scope="row">{label}</th><td>{!r?'Unavailable':mode==='exact'?'Classical':executed?'Statevector':'Not executed / fallback'}</td><td><code>{validBits(r?.bitstring)??'—'}</code></td><td>{number(r?.selected_objective,6)}</td><td className={r?.objective_gap===0?'wb-accent':''}>{number(r?.objective_gap,6)}</td><td>{probability(executed?r.feasible_probability:null)}</td><td>{probability(executed?r.optimal_probability:null)}</td><td>{probability(executed?r.selected_probability:null)}</td><td>{ms(r?.runtime_seconds)}</td><td>{executed?yesNo(r.optimizer_success):'—'}</td></tr>)}</Table>
   <Note>Statevector simulation only. Optimizer success, state probability and exact selection optimality are distinct. No quantum advantage is established.</Note>
  </Panel>
  {verifiedPolicy&&<Panel title="Classical refinement and verification" subtitle="Recorded single-swap audit and independent exact verification">
   <div className="wb-grid four"><Metric label="Quantum evaluations" value={s.total_quantum_evaluations}/><Metric label="Refinement evaluations" value={s.refinement_objective_evaluations}/><Metric label="Exact combinations checked" value={s.exact_verification_combinations}/><Metric label="Policy overhead (ms)" value={ms(s.policy_seconds)}/></div>
   {refinements.length>0?<Table headers={['Raw source','Initial indices','Refined indices','Initial gap','Refined gap','Changed','Exact hit','Classical evaluations']}>{refinements.map(({mode,record:r})=><tr key={mode}><th scope="row">{mode==='warm'?'Warm QAOA':'Cold QAOA'}</th><td>{indexText(r.initial_indices)}</td><td>{indexText(r.selected_indices)}</td><td>{number(r.initial_gap,6)}</td><td>{number(r.objective_gap,6)}</td><td>{yesNo(r.changed)}</td><td>{yesNo(r.exact_hit)}</td><td>{r.classical_objective_evaluations??'—'}</td></tr>)}</Table>:<p className="wb-caption">No refinement records were saved for this selection.</p>}
   <p className="wb-caption">Exact objective: {number(s.exact_objective,6)} · Exact indices: {indexText(s.exact_indices)}. Quantum and classical objective-evaluation counts are not interchangeable.</p>
  </Panel>}
  {poolRows.length>0&&<Panel title="Selection pool" subtitle="Original saved pool order · indices are not final candidate ranks"><Table headers={['Index (0-based)','SMILES','Final membership']}>{poolRows.map(r=><tr key={r.index}><th scope="row">{r.index}</th><td><code className="wb-table-smiles">{r.smiles}</code></td><td className={r.selected?'wb-accent':''}>{r.selected?'Selected':'Not selected'}</td></tr>)}</Table></Panel>}
 </div>;
}
