import React,{useEffect,useLayoutEffect,useRef,useState} from 'react';
import {RotateCcw,Maximize2,Download} from 'lucide-react';
import {Panel,Note,Empty,Table,number} from './Workbench.jsx';
import './docking-pose.css';
import {viewportSize,watchViewport,disposeViewer} from './viewerLifecycle.mjs';

import {authenticatedFetch} from '../api/client.js';
const displayResidue=r=>`${r.resn} ${r.chain||'–'}:${r.resi}${r.icode||''}`;
const xyz=a=>({x:a[0],y:a[1],z:a[2]});
function saveText(text,name){const url=URL.createObjectURL(new Blob([text],{type:'text/plain'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
async function getPose(runId,rank,mode,signal){
  const response=await authenticatedFetch(`/api/v1/pipeline/${encodeURIComponent(runId)}/docking/${rank}/${mode}`,{signal,cache:'no-store'});
  const d=await response.json().catch(()=>null);
  if(!response.ok)throw new Error(typeof d?.detail==='string'?d.detail:`Structure request failed (${response.status})`);
  if(!['5KIR','1M17'].includes(d?.pdb_id)||typeof d?.reference_label!=='string'||!d.reference_label.trim()||d?.schema!=='qdd_saved_docking_pose_v1'||d.run_id!==runId||d.rank!==rank||d.mode!==mode||!d.receptor_pdb||!d.ligand_sdf||!Array.isArray(d.contacts)||!Array.isArray(d.modes))throw new Error('Unexpected saved docking response.');
  return d;
}

function ComplexViewport({data,reference,protein,labels,activeContact}){
  const host=useRef(null), viewerRef=useRef(null), ligandRef=useRef(null);
  const [error,setError]=useState('');
  const controls=useRef({reference,protein,labels,activeContact}), loop=useRef(null);
  useLayoutEffect(()=>{
    controls.current={reference,protein,labels,activeContact};
    loop.current?.invalidate();
  },[reference,protein,labels,activeContact]);
  useLayoutEffect(()=>{
    const el=host.current;if(!el||!data)return;
    let v;
    let failed=false;
    setError('');
    const watcher=watchViewport(el,({changed,resized})=>{
      if(failed)return;
      if(!v){
        if(!window.$3Dmol?.createViewer)throw new Error('Local 3Dmol.js is unavailable.');
        v=window.$3Dmol.createViewer(el,{backgroundColor:'#0b141d',antialias:true});
        viewerRef.current=v;
      }else{
        if(resized)v.resize();
        if(!changed)return;
        ligandRef.current=null;v.clear();
      }
      const {reference,protein,labels,activeContact}=controls.current;
      const rec=v.addModel(data.receptor_pdb,'pdb');
      const ligand=v.addModel(data.ligand_sdf,'sdf');ligandRef.current=ligand;
      if(!rec.selectedAtoms({}).length||ligand.selectedAtoms({}).length!==data.ligand_heavy_atoms)throw new Error('Renderer atom count does not match saved coordinates.');
      if(protein==='cartoon')rec.setStyle({},{cartoon:{color:'#527383',opacity:.68}});
      else if(protein==='all')rec.setStyle({},{stick:{radius:.08,color:'#668492'}});
      else rec.setStyle({},{});
      // Highlight the actual residues identified by the backend distance calculation.
      for(const hit of data.contacts){
        const sel={chain:hit.chain,resi:hit.resi,resn:hit.resn,...(hit.icode?{icode:hit.icode}:{})};
        rec.setStyle(sel,{stick:{radius:.13,colorscheme:'Jmol'}},true);
        if(labels)v.addLabel(displayResidue(hit),{position:xyz(hit.receptor_xyz),fontSize:10,backgroundColor:'#162936',fontColor:'#e4eff6',backgroundOpacity:.85,inFront:true});
      }
      ligand.setStyle({},{stick:{radius:.22,colorscheme:'greenCarbon'},sphere:{scale:.22,colorscheme:'greenCarbon'}});
      if(reference){const ref=v.addModel(data.reference_pdb,'pdb');ref.setStyle({},{stick:{radius:.13,color:'#b5a2e6'}});}
      if(activeContact){
        v.addCylinder({start:xyz(activeContact.receptor_xyz),end:xyz(activeContact.ligand_xyz),radius:.06,color:'#f1cb88',dashed:true,fromCap:1,toCap:1});
        const middle=activeContact.receptor_xyz.map((x,i)=>(x+activeContact.ligand_xyz[i])/2);
        v.addLabel(`${activeContact.distance_angstrom.toFixed(2)} Å`,{position:xyz(middle),fontSize:12,backgroundColor:'#46371d',fontColor:'#fff0d1',inFront:true});
      }
      v.zoomTo({model:ligand.getID()});v.zoom(.78);v.render();
    },e=>{failed=true;ligandRef.current=null;setError(e.message||'Could not initialize 3D viewport');});
    loop.current=watcher;
    return()=>{
      watcher.dispose();loop.current=null;viewerRef.current=null;ligandRef.current=null;
      try{disposeViewer(v,el)}catch(e){console.warn('3D viewer cleanup failed',e)}
    };
  },[data]);
  const reset=()=>{const v=viewerRef.current,l=ligandRef.current;if(v&&l&&viewportSize(host.current)){v.zoomTo({model:l.getID()});v.zoom(.78);v.render()}};
  return <div className="dp-view-wrap"><div className="dp-viewport" ref={host}/>{error&&<div className="dp-view-error" role="alert">{error}</div>}<div className="dp-floating"><button className="wb-button" onClick={reset} title="Reset camera"><RotateCcw size={15}/></button><button className="wb-button" onClick={()=>host.current?.parentElement?.requestFullscreen?.()?.catch(()=>{})} title="Fullscreen"><Maximize2 size={15}/></button></div></div>;
}

export default function DockingPoseViewer({runId,candidate,rank,status}){
  const [mode,setMode]=useState(1),[data,setData]=useState(null),[error,setError]=useState(''),[loading,setLoading]=useState(false);
  const [reference,setReference]=useState(true),[protein,setProtein]=useState('cartoon'),[labels,setLabels]=useState(false),[active,setActive]=useState(null),[retry,setRetry]=useState(0);
  const allowed=Boolean(runId&&candidate&&status==='completed'&&candidate.docking_success===true&&candidate.docking_metadata?.simulated===false);
  useEffect(()=>{
    if(!allowed)return;
    const ac=new AbortController();setLoading(true);setError('');setData(null);setActive(null);
    getPose(runId,rank,mode,ac.signal).then(d=>{if(!ac.signal.aborted)setData(d)}).catch(e=>{if(!ac.signal.aborted)setError(e.message)}).finally(()=>{if(!ac.signal.aborted)setLoading(false)});
    return()=>ac.abort();
  },[runId,rank,mode,allowed,retry]);
  if(!allowed)return <Empty title="Saved docking coordinates unavailable">Select a completed candidate with a verified real docking record. Historical runs may not contain pose files.</Empty>;
  const shown=data?.modes?.find(p=>p.mode===mode);
  const poses=data?.modes??candidate.docking_poses??[];
  const current=active!==null?data?.contacts?.[active]:null;
  return <div className="dp-stack"><div className="dp-toolbar"><div><label htmlFor="dp-mode">Predicted pose</label><select id="dp-mode" value={mode} onChange={e=>setMode(Number(e.target.value))}>{(poses.length?poses:[{mode:1}]).map(p=><option key={p.mode} value={p.mode}>Pose {p.mode}{Number.isFinite(p.energy)?` · ${p.energy.toFixed(3)} kcal/mol`:''}</option>)}</select></div><div><label htmlFor="dp-protein">Receptor display</label><select id="dp-protein" value={protein} onChange={e=>setProtein(e.target.value)}><option value="cartoon">Cartoon + pocket</option><option value="pocket">Pocket residues only</option><option value="all">All receptor atoms</option></select></div><label className="dp-check"><input type="checkbox" checked={reference} onChange={e=>setReference(e.target.checked)}/> {data?.reference_label ?? "Experimental reference"}</label><label className="dp-check"><input type="checkbox" checked={labels} onChange={e=>setLabels(e.target.checked)}/> Residue labels</label></div>
  {loading&&<div className="dp-loading" role="status">Reading and validating saved coordinates…</div>}
  {error&&<div className="dp-loading" role="alert"><strong>Docked pose unavailable</strong><p>{error}</p><button className="wb-button" onClick={()=>setRetry(v=>v+1)}>Retry</button></div>}
  {data&&data.mode===mode&&<><div className="dp-metrics"><div><small>Vina score</small><strong>{number(shown?.energy,3)} <small>kcal/mol</small></strong></div><div><small>Contact residues ≤ 4 Å</small><strong>{data.contacts.length}</strong></div><div><small>Ligand heavy atoms</small><strong>{data.ligand_heavy_atoms}</strong></div><div><small>Closest contact</small><strong>{number(data.contacts[0]?.distance_angstrom,3)} <small>Å</small></strong></div></div><ComplexViewport data={data} reference={reference} protein={protein} labels={labels} activeContact={current}/><div className="dp-legend"><span><i style={{background:'#527383'}}/>Prepared {data.pdb_id} receptor</span><span><i style={{background:'#50af6e'}}/>Predicted ligand (element colors)</span>{reference&&<span><i style={{background:'#b5a2e6'}}/>{data.reference_label}</span>}</div><Note>Original saved docking coordinates; no conformer regeneration or alignment. Heavy atoms only. Proximity does not establish a hydrogen bond. Vina RMSD bounds refer to its best predicted pose, not the crystal ligand.</Note>
  <div className="dp-actions"><button className="wb-button" onClick={()=>saveText(data.ligand_sdf,`${runId.slice(0,8)}_M${rank}_pose${mode}.sdf`)}><Download size={14}/> Ligand SDF</button><button className="wb-button" onClick={()=>saveText(data.receptor_pdb,`${data.pdb_id}_prepared_heavy_atoms.pdb`)}><Download size={14}/> Receptor PDB</button><button className="wb-button" onClick={()=>saveText(data.reference_pdb,`${data.pdb_id}_${data.pdb_id==='5KIR'?'RCX':'AQ4'}_A_experimental.pdb`)}><Download size={14}/> Reference PDB</button></div>
  <Panel title="Binding-pocket contacts" subtitle="Closest heavy-atom pair for each residue · select a row to inspect the distance"><Table headers={['Residue','Receptor atom','Ligand serial','Distance (Å)','Inspect']}>{data.contacts.map((h,i)=><tr key={`${h.chain}:${h.resi}:${h.icode}`}><td>{displayResidue(h)}</td><td>{h.receptor_atom}</td><td>{h.ligand_atom_serial}</td><td>{number(h.distance_angstrom,3)}</td><td><button className={'wb-button '+(active===i?'primary':'')} aria-pressed={active===i} onClick={()=>setActive(active===i?null:i)}>{active===i?'Clear':'Show'}</button></td></tr>)}</Table>{!data.contacts.length&&<p>No residues within 4 Å.</p>}</Panel>
  <Panel title="Docking pose records" subtitle="Saved Vina output; RMSD lower and upper bounds relative to best predicted pose"><Table headers={['Pose','Score (kcal/mol)','RMSD lower (Å)','RMSD upper (Å)']}>{data.modes.map(p=><tr key={p.mode}><td><button className={'wb-button '+(mode===p.mode?'primary':'')} onClick={()=>setMode(p.mode)}>Pose {p.mode}</button></td><td>{number(p.energy,3)}</td><td>{number(p.rmsd_lb,3)}</td><td>{number(p.rmsd_ub,3)}</td></tr>)}</Table></Panel><details className="dp-provenance"><summary>Structure provenance and checksums</summary><p>{data.reference_label} · {data.receptor_heavy_atoms} receptor heavy atoms · {data.reference_heavy_atoms} reference heavy atoms.</p>{Object.entries(data.sha256??{}).map(([k,v])=><div key={k}><strong>{k}</strong><code>{v}</code></div>)}<p>{data.limitations}</p></details></>}
  </div>;
}
