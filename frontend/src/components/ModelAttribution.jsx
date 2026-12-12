import React, {useEffect,useRef,useState} from "react";
import {Panel,Metric,Note,Table,Empty,number} from "./Workbench.jsx";
import "./model-attribution.css";
import {attributionMatches} from "./modelEvidence.mjs";

const targets=["solubility","NR-AR","NR-AR-LBD","NR-AhR","NR-Aromatase","NR-ER","NR-ER-LBD","NR-PPAR-gamma","SR-ARE","SR-ATAD5","SR-HSE","SR-MMP","SR-p53"];
const label=t=>t==="solubility"?"ESOL · raw output":`Tox21 · ${t}`;
const format=v=>Number.isFinite(v)?v.toFixed(6):"—";
const signed=v=>Number.isFinite(v)?`${v>=0?"+":""}${format(v)}`:"—";
import {authenticatedFetch} from "../api/client.js";

function AtomGraph({data,selected,onSelect}){
  const atoms=data.atoms, values=data.atom_values;
  const xs=atoms.map(a=>a.x),ys=atoms.map(a=>a.y);
  const left=Math.min(...xs),right=Math.max(...xs),bottom=Math.min(...ys),top=Math.max(...ys);
  const scale=Math.min(680/Math.max(right-left,1),300/Math.max(top-bottom,1));
  const x=a=>380+(a.x-(left+right)/2)*scale;
  const y=a=>190-(a.y-(bottom+top)/2)*scale;
  const max=Math.max(...values.map(Math.abs),1e-12);
  const color=v=>v>=0?"#7daeff":"#f3a86f";
  return <div className="xai-graph">
    <svg viewBox="0 0 760 380" role="img" aria-label="Atom-feature attribution graph with original molecular connectivity">
      {data.bonds.map((b,i)=>{const a=atoms[b.a],c=atoms[b.b];const dx=x(c)-x(a),dy=y(c)-y(a),l=Math.hypot(dx,dy)||1;const ox=-dy/l*3.5,oy=dx/l*3.5;
        const offsets=b.order===2?[-1,1]:b.order===3?[-1,0,1]:[0];
        return <g key={i}>{offsets.map((o,j)=><line key={j} x1={x(a)+ox*o} y1={y(a)+oy*o} x2={x(c)+ox*o} y2={y(c)+oy*o} stroke="#78909f" strokeWidth="2" strokeDasharray={b.order===1.5?"5 4":undefined}/>)}</g>;
      })}
      {atoms.map((a,i)=>{const v=values[i],strength=Math.abs(v)/max;return <g key={i} transform={`translate(${x(a)},${y(a)})`} onClick={()=>onSelect(i)} onKeyDown={e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();onSelect(i);}}} tabIndex={0} role="button" aria-label={`Atom ${i} ${a.element}, contribution ${signed(v)}`} className="xai-atom">
        <title>{`Atom ${i}: ${a.element} · ${signed(v)}`}</title>
        <circle r={13+8*strength} fill={color(v)} fillOpacity={0.13+0.68*strength} stroke={selected===i?"#fff":color(v)} strokeWidth={selected===i?3:1}/>
        <text textAnchor="middle" y="4" fill="#f5f8fb" fontSize="11" fontWeight="600">{a.element}{a.formal_charge?`${a.formal_charge>0?"+":""}${a.formal_charge}`:""}</text>
        <text textAnchor="middle" y="-22" fill="#b8c7d6" fontSize="9">{i}</text>
      </g>;})}
    </svg>
    <div className="xai-legend"><span><i style={{background:"#f3a86f"}}/> Decreases model output</span><span><i style={{background:"#7daeff"}}/> Increases model output</span><span>Magnitude relative to this explanation · dashed bonds: aromatic · labels: zero-based atom indices</span></div>
  </div>;
}

export default function ModelAttribution({runId,candidate,rank,status}){
  const [target,setTarget]=useState("solubility");
  const [method,setMethod]=useState("integrated_gradients");
  const [result,setResult]=useState(null);
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const [selected,setSelected]=useState(0);
  const request=useRef(null);
  useEffect(()=>()=>request.current?.abort(),[]);
  function reset(){request.current?.abort();request.current=null;setBusy(false);setResult(null);setError("");setSelected(0);}
  async function calculate(){
    reset();
    const controller=new AbortController();request.current=controller;setBusy(true);
    try{
      const query=new URLSearchParams({target,method});
      const response=await authenticatedFetch(`/api/v1/pipeline/${encodeURIComponent(runId)}/attribution/${rank}?${query}`,{signal:controller.signal,cache:"no-store"});
      const data=await response.json();
      if(!response.ok)throw Error(typeof data.detail==="string"?data.detail:`Attribution failed (${response.status})`);
      if(data.schema!=="qdd_model_attribution_v1"||data.run_id!==runId||data.rank!==rank||data.target!==target||data.method!==method||data.smiles!==candidate.smiles||!data.prediction_match)throw Error("Attribution identity mismatch.");
      if(!attributionMatches(candidate,data))throw Error("Attribution checkpoint provenance does not match the saved candidate.");
      if(!Array.isArray(data.atoms)||!data.atoms.length||data.atom_values?.length!==data.atoms.length||!data.atom_values.every(Number.isFinite))throw Error("Invalid atom attribution payload.");
      if(request.current===controller)setResult(data);
    }catch(e){if(request.current===controller&&!controller.signal.aborted)setError(e.message);}
    finally{if(request.current===controller){setBusy(false);request.current=null;}}
  }
  function download(){
    const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download=`attribution_${runId.slice(0,8)}_M${rank}_${target}_${method}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  const supported=Boolean(runId&&status==="completed"&&candidate?.gnn_available&&candidate?.trained_tasks?.includes(target==="solubility"?"esol":"tox21"));
  const rows=result?.atoms.map((a,i)=>({...a,value:result.atom_values[i],se:result.sampling_standard_error?.[i]})).sort((a,b)=>Math.abs(b.value)-Math.abs(a.value));
  return <Panel title="Trained model explainability" subtitle="On-demand fixed-graph attribution · separate from the composite ranking">
    <div className="xai-controls"><label>Prediction target<select value={target} disabled={busy} onChange={e=>{reset();setTarget(e.target.value);}}>{targets.map(t=><option key={t} value={t}>{label(t)}</option>)}</select></label>
      <label>Attribution method<select value={method} disabled={busy} onChange={e=>{reset();setMethod(e.target.value);}}><option value="integrated_gradients">Integrated Gradients</option><option value="atom_shapley">Atom-group permutation Shapley (32 samples)</option></select></label>
      <button className="wb-button primary" disabled={!supported||busy} onClick={calculate}>{busy?"Calculating…":"Calculate attribution"}</button>
      {result&&<button className="wb-button" onClick={download}>Export JSON</button>}
    </div>
    <Note>Zero-feature baseline on the original graph. This baseline is not a physical molecule. Masking an atom's features does not remove that atom or its bonds. Results describe model behavior, not causal biological effects or clinical safety.</Note>
    {!supported&&<Empty title="Trained saved prediction unavailable">Choose a completed experiment with the selected trained task.</Empty>}
    {busy&&<p role="status" className="xai-status">Evaluating the checkpoint resolved for this saved prediction and computing attributions on CPU. The original experiment will not change.</p>}
    {error&&<p role="alert" className="wb-error">{error}</p>}
    {result&&<div className="wb-stack xai-result">
      <div className="wb-grid four"><Metric label="Saved prediction" value={format(result.saved_prediction)}/><Metric label="Recomputed prediction" value={format(result.prediction)} detail="Matches saved output" tone="accent"/><Metric label="Zero-feature baseline" value={format(result.baseline)}/><Metric label="Attribution sum" value={signed(result.attribution_sum)} detail={`Output difference ${signed(result.difference)}`}/></div>
      <div className="xai-check"><strong>{result.completeness_pass?"Completeness within tolerance":"Completeness tolerance NOT met"}</strong><span>Residual {result.completeness_residual.toExponential(3)} · tolerance {result.completeness_tolerance.toExponential(3)} · {result.integration_steps?`${result.integration_steps} integration intervals`:`${result.permutations} independent permutations · seed ${result.seed}`}</span></div>
      {!result.completeness_pass&&<Note>Numerical completeness did not pass within the bounded computation budget. Atom values below are diagnostic only.</Note>}
      <AtomGraph data={result} selected={selected} onSelect={setSelected}/>
      <div className="wb-grid two">
        <div className="xai-scroll"><Table headers={["Atom","Signed contribution",...(result.sampling_standard_error?["Sampling SE"]:[])]}>{rows.map(a=><tr key={a.index} className={selected===a.index?"xai-selected":""}><th><button className="wb-button" onClick={()=>setSelected(a.index)}>{a.index} · {a.element}</button></th><td>{signed(a.value)}</td>{result.sampling_standard_error&&<td>{format(a.se)}</td>}</tr>)}</Table></div>
        <div><h3>Atom {selected} · {result.atoms[selected]?.element}</h3><p>Contribution: <strong>{signed(result.atom_values[selected])}</strong></p>
          {result.atom_feature_values?<div className="xai-scroll"><Table headers={["Input feature","Integrated contribution"]}>{result.feature_names.map((name,i)=>({name,v:result.atom_feature_values[selected][i]})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v)).map(a=><tr key={a.name}><td>{a.name}</td><td>{signed(a.v)}</td></tr>)}</Table></div>:<Note>Shapley groups all input features of each atom together. The standard error quantifies permutation sampling only, not model or biological uncertainty.</Note>}
        </div>
      </div>
      <dl className="wb-definition"><div><dt>Target scale</dt><dd>{result.output_scale}</dd></div><div><dt>Checkpoint</dt><dd>{result.checkpoint_file}</dd></div><div><dt>Checkpoint SHA-256</dt><dd className="xai-hash">{result.checkpoint_sha256}</dd></div><div><dt>Model ID</dt><dd>{result.model_id??"Not recorded"}</dd></div><div><dt>Graph version</dt><dd>{result.graph_version??"Not recorded"}</dd></div><div><dt>Prediction provenance</dt><dd>{result.checkpoint_identity==="saved_checkpoint_hash_verified"?"Saved checkpoint identity and hash verified":result.checkpoint_identity==="pinned_legacy_checkpoint_matches_saved_outputs_not_historical_hash"?"Pinned legacy checkpoint matches saved output; original run hash was not recorded.":"Saved prediction matches; original checkpoint identity not independently established."}</dd></div><div><dt>Method</dt><dd>{result.method==="atom_shapley"?"Monte Carlo grouped Shapley, not conditional SHAP":"PyTorch gradient integration, trapezoidal quadrature"}</dd></div></dl>
      <Note>ESOL attribution is on the model training-output scale, not the inverse-transformed logS scale. Tox21 endpoints use uncalibrated sigmoid outputs, not clinical toxicity probabilities. Bond connectivity is fixed; the trained GAT does not consume explicit bond features. Completeness does not establish attribution faithfulness or model accuracy.</Note>
    </div>}
  </Panel>;
}
