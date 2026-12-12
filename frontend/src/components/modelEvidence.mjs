export const TASKS=['NR-AR','NR-AR-LBD','NR-AhR','NR-Aromatase','NR-ER','NR-ER-LBD','NR-PPAR-gamma','SR-ARE','SR-ATAD5','SR-HSE','SR-MMP','SR-p53'];
const finite=v=>typeof v==='number'&&Number.isFinite(v);
export const savedModel=(candidate,task)=>candidate?.gnn_model_provenance?.[task]??null;
export function matchesBenchmark(candidate,task,hash){const p=savedModel(candidate,task);return Boolean(p&&typeof hash==='string'&&hash.length===64&&p.checkpoint_sha256===hash);}
export function endpointMean(candidate){const values=TASKS.map(t=>candidate?.tox21_endpoints?.[t]);return values.every(v=>finite(v)&&v>=0&&v<=1)?values.reduce((a,b)=>a+b,0)/values.length:null;}
export function attributionMatches(candidate,result){const task=result?.target==='solubility'?'esol':'tox21';const p=savedModel(candidate,task);if(!p)return true;return Boolean(result&&result.checkpoint_identity==='saved_checkpoint_hash_verified'&&p.checkpoint_sha256===result.checkpoint_sha256&&p.model_id===result.model_id&&p.graph_version===result.graph_version);}
export function summary(values){if(!values.length||!values.every(finite))return null;const mean=values.reduce((a,b)=>a+b,0)/values.length;return {mean,sd:values.length>1?Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/(values.length-1)):null,n:values.length};}
export function maskedRun(run){return run.loss==='equal_task_mean_observed_only_BCE_unweighted';}
export function finiteRun(run){return run.loss==='equal_task_mean_finite_only_BCE_unweighted';}
export const molarMicromolar=logS=>finite(logS)&&finite(10**logS*1e6)?10**logS*1e6:null;
