import React,{useState} from 'react';
import PhysicalVQEBenchmark from './PhysicalVQEBenchmark.jsx';
import LiHVQEBenchmark from './LiHVQEBenchmark.jsx';
import QuantumSelectionEvidence from './QuantumSelectionEvidence.jsx';
import {getSurrogateValue} from '../api/client.js';
import {Panel,Metric,Table,Note,Empty,finite,number,Meter} from './Workbench.jsx';
const sci=v=>finite(v)?v.toExponential(2):'—';
const countField=(rows,k)=>{const values=[...new Set(rows.map(r=>r[k]).filter(finite))];return values.length===1?values[0]:values.length?values.join(' / '):'—';};
export default function QuantumCircuitPanel({quantumResults=[],selection=null}){
 const results=Array.isArray(quantumResults)?quantumResults:[];
 const typed=results.filter(r=>r.energy_kind==='descriptor_surrogate');
 const executed=typed.filter(r=>r.quantum_executed===true);
 const errors=executed.map(r=>r.absolute_error).filter(v=>finite(v)&&v>=0);
 const [expanded,setExpanded]=useState(null);
 const [lab,setLab]=useState('selection');
 const validExpanded=Number.isInteger(expanded)&&expanded>=0&&expanded<results.length?results[expanded]:null;
 const tolerance=countField(executed,'convergence_tolerance');
 return <div className="wb-stack">
  <div className="wb-picker pv-tabs" aria-label="Quantum evidence section">{[['selection','Verified selection','Final result and raw QAOA evidence'],['descriptor','Descriptor VQE','Saved dimensionless surrogate'],['physical','Physical VQE · H₂','Standalone reference benchmark'],['lih','Physical VQE · LiH','Standalone active-space benchmark']].map(([key,label,detail])=><button type="button" key={key} aria-pressed={lab===key} className={lab===key?'is-selected':''} onClick={()=>setLab(key)}><span>{label}</span><small>{detail}</small></button>)}</div>
  {lab==='physical'&&<PhysicalVQEBenchmark/>}
  {lab==='lih'&&<LiHVQEBenchmark/>}
  {lab==='selection'&&<QuantumSelectionEvidence selection={selection}/>}
  {lab==='descriptor'&&<>
  <div className="wb-grid four"><Metric label="VQE qubits" value={countField(executed,'n_qubits')} detail="Per descriptor circuit"/><Metric label="Selection qubits" value={selection?.quantum_diagnostics_executed===true||selection?.quantum_executed===true?selection.n_qubits:'—'} detail="Simulated candidate variables"/><Metric label="Circuit depth" value={countField(executed,'circuit_depth')} detail="Reported VQE depth"/><Metric label="VQE tolerance met" value={executed.length?`${executed.filter(r=>r.converged===true).length}/${executed.length}`:'—'} detail="Numerical surrogate error" tone="accent"/></div>
  <div className="wb-grid lab"><Panel title="VQE numerical error" subtitle="Absolute error against exact surrogate eigenvalue">
   <div className="wb-grid two compact"><Metric label="Mean absolute error" value={sci(errors.length?errors.reduce((a,b)=>a+b,0)/errors.length:null)}/><Metric label="Tolerance (dimensionless)" value={finite(tolerance)?sci(tolerance):tolerance}/></div>
   <p className="wb-caption">Linear scale relative to each recorded tolerance (bars capped at 100%; exact error shown).</p>
   {results.map((r,i)=><button className="wb-error-row" key={i} onClick={()=>setExpanded(i)}><span>P{String(i+1).padStart(2,'0')}</span><Meter value={r.energy_kind==='descriptor_surrogate'&&finite(r.absolute_error)&&r.absolute_error>=0&&finite(r.convergence_tolerance)&&r.convergence_tolerance>0?Math.min(1,r.absolute_error/r.convergence_tolerance):null} color={r.converged===true?'var(--wb-accent)':'var(--wb-amber)'}/><b>{r.energy_kind==='descriptor_surrogate'?sci(r.absolute_error):'—'}</b></button>)}
   </Panel><Panel title="Circuit record" subtitle="Select an evaluated pool molecule to inspect"><div className="wb-picker small">{results.map((r,i)=><button key={i} aria-pressed={expanded===i} className={expanded===i?'is-selected':''} onClick={()=>setExpanded(i)}>P{String(i+1).padStart(2,'0')}</button>)}</div>{validExpanded?<><code className="wb-smiles">{validExpanded.smiles??'—'}</code><dl className="wb-definition">{[['Method',validExpanded.method],['Backend',validExpanded.backend],['Qubits',validExpanded.n_qubits],['Depth',validExpanded.circuit_depth],['Parameters',validExpanded.n_parameters],['Evaluations',validExpanded.optimizer_evals],['Surrogate',number(getSurrogateValue(validExpanded),6)],['Convergence',validExpanded.converged===true?'Tolerance met':validExpanded.converged===false?'Not met':'Unknown']].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v??'—'}</dd></div>)}</dl></>:<Empty title="Inspect a circuit record">Select any pool molecule above. Gate topology is not available in the saved run.</Empty>}</Panel></div>
  <Panel title="VQE diagnostics" subtitle="Dimensionless descriptor surrogate, not electronic energy or binding affinity"><Table headers={['Pool molecule / SMILES','Surrogate','Exact','Abs. error','Tolerance','Qubits / depth / evals / parameters']}>{results.map((r,i)=><tr key={i}><th scope="row"><button className="wb-link" onClick={()=>setExpanded(i)}>P{String(i+1).padStart(2,'0')}</button><code className="wb-table-smiles">{r.smiles??'—'}</code></th><td>{number(getSurrogateValue(r),6)}</td><td>{r.energy_kind==='descriptor_surrogate'?number(r.exact_surrogate_eigenvalue,6):'—'}</td><td>{r.energy_kind==='descriptor_surrogate'?sci(r.absolute_error):'—'}</td><td>{r.quantum_executed===true?(r.converged===true?'Met':r.converged===false?'Not met':'Unknown'):'Not executed'}</td><td>{r.quantum_executed===true?[r.n_qubits,r.circuit_depth,r.optimizer_evals,r.n_parameters].map(v=>v??'—').join(' / '):'—'}</td></tr>)}</Table>{!results.length&&<Empty title="No VQE records">Legacy untyped energy values are not displayed.</Empty>}</Panel>
  </>}
 </div>;
}
