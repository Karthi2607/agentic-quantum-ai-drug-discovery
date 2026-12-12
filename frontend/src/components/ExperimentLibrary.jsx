import React,{useEffect,useState} from 'react';
import {Search,RefreshCw,ArrowUpRight,ChevronLeft,ChevronRight} from 'lucide-react';
import {authenticatedFetch} from '../api/client.js';
import {Panel,Empty,number} from './Workbench.jsx';
import './experiment-library.css';
const PAGE_SIZE=12;
const labels={pending:'Queued',running:'Running',completed:'Completed',failed:'Failed'};
const date=v=>{if(!v)return '—';const d=new Date(/Z$|[+-]\d\d:\d\d$/.test(v)?v:v+'Z');return Number.isNaN(d.getTime())?'—':d.toLocaleString()};
export default function ExperimentLibrary({runId,busy,onOpen}){
 const [filters,setFilters]=useState({q:'',target:'',status:'',sort:'newest',page:1});
 const [result,setResult]=useState(null),[error,setError]=useState(null),[refresh,setRefresh]=useState(0),[loading,setLoading]=useState(true);
 const change=(k,v)=>{setLoading(true);setResult(null);setError(null);setFilters(f=>({...f,[k]:v,...(k==='page'?{}:{page:1})}))};
 useEffect(()=>{
   let alive=true;const controller=new AbortController();setLoading(true);setError(null);setResult(null);
   const timer=setTimeout(async()=>{try{
     const query=new URLSearchParams({...filters,page_size:String(PAGE_SIZE)});
     const response=await authenticatedFetch('/api/v1/experiments?'+query,{signal:controller.signal});
     if(!response.ok)throw new Error(`Could not load experiments (HTTP ${response.status}).`);
     const data=await response.json();
     if(!Array.isArray(data.items)||!Array.isArray(data.targets)||!Number.isInteger(data.total)||data.total<0||data.page!==filters.page||data.page_size!==PAGE_SIZE)throw new Error('Unexpected library response.');
     if(alive){const last=Math.max(1,Math.ceil(data.total/PAGE_SIZE));if(filters.page>last){setFilters(f=>({...f,page:last}));return}setResult(data);setLoading(false)}
   }catch(e){if(alive){setError(e.message);setLoading(false)}}},200);
   return()=>{alive=false;clearTimeout(timer);controller.abort()};
 },[filters,refresh]);
 // Preserve target options when changing page or filters, without retaining stale experiment cards.
 const [targets,setTargets]=useState([]);useEffect(()=>{if(result)setTargets(result.targets)},[result]);
 const pages=Math.max(1,Math.ceil((result?.total??0)/PAGE_SIZE));
 return <div className="wb-stack qdd-library">
  <Panel title="Saved experiments" subtitle="Automatically persisted · only your authorized account's runs" action={<button className="wb-button" disabled={loading} onClick={()=>{setLoading(true);setRefresh(x=>x+1)}}><RefreshCw size={15}/> Refresh</button>}>
   <div className="ql-filters"><label className="ql-search">Search experiments<div><Search size={16}/><input maxLength={120} placeholder="Compound, target, indication or run ID" value={filters.q} onChange={e=>change('q',e.target.value)}/></div></label>
    <label>Protein target<select value={filters.target} onChange={e=>change('target',e.target.value)}><option value="">All proteins</option>{targets.map(t=><option key={t}>{t}</option>)}</select></label>
    <label>Status<select value={filters.status} onChange={e=>change('status',e.target.value)}><option value="">All statuses</option>{Object.entries(labels).map(([v,l])=><option key={v} value={v}>{l}</option>)}</select></label>
    <label>Sort<select value={filters.sort} onChange={e=>change('sort',e.target.value)}><option value="newest">Newest first</option><option value="oldest">Oldest first</option></select></label></div>
   {busy&&<p className="ql-hint">You can browse saved runs now. Finish or restore the current experiment before switching to another.</p>}
   <p className="ql-hint" role="status" aria-live="polite">{loading?'Loading saved experiments…':result?`${result.total} matching experiments · Page ${filters.page} of ${pages}`:''}</p>
   {error&&<div className="wb-error" role="alert">{error}<button className="wb-button" onClick={()=>{setLoading(true);setRefresh(x=>x+1)}}>Retry</button></div>}
   {!loading&&!error&&result?.items.length===0&&<Empty title="No matching experiments">Try another search or clear the filters. No new experiment is required.</Empty>}
   {!loading&&!error&&result?.items.length>0&&<div className="ql-cards">{result.items.map(r=><article className={'ql-card '+(r.run_id===runId?'selected':'')} key={r.run_id}>
    <div className="ql-card-top"><div><h3>{r.drug_name||'Unknown compound'} / {r.target_protein||'Unknown target'}</h3><p>{r.disease||'Indication not recorded'}</p></div><span className={'ql-status '+r.status}>{labels[r.status]||r.status}</span></div>
    <code className="ql-id" title={r.run_id}>{r.run_id}</code><div className="ql-meta"><span>Seed <b>{r.seed??'—'}</b></span><span>Requested <b>{r.n_candidates??'—'}</b></span></div>
    <div className="ql-metrics"><div><small>Best Vina</small><strong>{number(r.best_vina)}</strong><small>kcal/mol</small></div><div><small>Composite</small><strong>{number(r.top_composite)}</strong></div><div><small>Retained</small><strong>{r.retained_candidates??'—'}</strong></div></div>
    <p className="ql-date">Started {date(r.started_at)}</p><button className={'wb-button '+(r.run_id===runId?'primary':'')} disabled={busy&&r.run_id!==runId} onClick={()=>onOpen(r.run_id)}>{r.run_id===runId?'Open current experiment':'Open experiment'}<ArrowUpRight size={15}/></button>
   </article>)}</div>}
   {!loading&&!error&&result&&<div className="ql-pagination"><button className="wb-button" disabled={filters.page<=1} onClick={()=>change('page',filters.page-1)}><ChevronLeft size={16}/> Previous</button><span>Page {filters.page} / {pages}</span><button className="wb-button" disabled={filters.page>=pages} onClick={()=>change('page',filters.page+1)}>Next <ChevronRight size={16}/></button></div>}
  </Panel><p className="ql-hint">Missing historical evidence is shown as —. Vina scores are predicted docking scores; comparisons between different receptors do not establish relative efficacy.</p>
 </div>
}
