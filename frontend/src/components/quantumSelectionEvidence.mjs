// Saved selection metadata only. Never infer a quantum origin from a zero gap.
const POLICY='qdd_exact_verified_hybrid_v1';
const METHODS={warm:'QAOA_warm_start_statevector',cold:'QAOA_cold_start_statevector'};
const ORIGINS={raw_warm_qaoa:'Raw warm-start QAOA',raw_cold_qaoa:'Raw cold-start QAOA',classical_refinement_of_warm_qaoa:'Classical refinement of warm QAOA',classical_refinement_of_cold_qaoa:'Classical refinement of cold QAOA',classical_exact:'Exact classical fallback',classical_trivial:'Trivial classical selection',classical_size_limit:'Classical size-limit fallback'};
const record=v=>v&&typeof v==='object'&&!Array.isArray(v)?v:null;
const num=v=>typeof v==='number'&&Number.isFinite(v);
export const validProbability=v=>num(v)&&v>=0&&v<=1?v:null;
export const validBits=v=>typeof v==='string'&&/^[01]+$/.test(v)?v:null;
export function selectionEvidence(value){
 const s=record(value);if(!s)return null;
 const verifiedPolicy=s.selection_policy===POLICY;
 const baseline=record(s.baselines)||{};
 const arms=['warm','cold'].map(mode=>{
  const raw=record(baseline[mode]);
  const candidate=raw||(!verifiedPolicy&&s.method===METHODS[mode]?s:null);
  const executed=candidate?.quantum_executed===true&&candidate.method===METHODS[mode];
  return {mode,label:mode==='warm'?'Warm-start QAOA':'Cold-start QAOA',record:candidate,executed};
 });
 const origin=verifiedPolicy?s.final_selection_origin:null;
 const exactVerified=verifiedPolicy&&s.exact_verified===true&&num(s.objective_gap)&&Math.abs(s.objective_gap)<=1e-9;
 const label=verifiedPolicy?(ORIGINS[origin]||'Unrecognized selection origin'):(s.method||'Legacy selection');
 const rawFinal=verifiedPolicy?((origin==='raw_warm_qaoa'&&s.method===METHODS.warm)||(origin==='raw_cold_qaoa'&&s.method===METHODS.cold)):Object.values(METHODS).includes(s.method);
 const refinements=['warm','cold'].map(mode=>({mode,record:record(s.refinements?.[mode])})).filter(x=>x.record);
 const pool=Array.isArray(s.selection_pool_smiles)?s.selection_pool_smiles:null;
 const indices=Array.isArray(s.selected_indices)?s.selected_indices:null;
 const poolRows=pool&&indices&&indices.every(i=>Number.isInteger(i)&&i>=0&&i<pool.length)&&new Set(indices).size===indices.length&&pool.every(x=>typeof x==='string')?pool.map((smiles,index)=>({index,smiles,selected:indices.includes(index)})):[];
 return {selection:s,verifiedPolicy,exactVerified,label,origin,arms,exact:record(baseline.exact),refinements,poolRows,rawFinal:rawFinal&&s.quantum_executed===true,diagnosticsExecuted:verifiedPolicy?s.quantum_diagnostics_executed===true:arms.some(a=>a.executed)};
}
