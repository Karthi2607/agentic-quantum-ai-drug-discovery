import React,{useState,useEffect,useRef,useCallback} from "react";
import {Atom,Brain,Target,FileText,Play,Download,CheckCircle,Clock,Loader2,AlertCircle,Activity,Database,Network,Microscope,FlaskConical,Layers,ChevronRight,RefreshCw,Library} from "lucide-react";
import ExperimentLibrary from "./components/ExperimentLibrary.jsx";
import MoleculeViewer3D from "./components/MoleculeViewer3D.jsx";
import DockingPoseViewer from "./components/DockingPoseViewer.jsx";
import ModelValidation,{CandidateModelEvidence} from "./components/ModelEvidence.jsx";
import ModelAttribution from "./components/ModelAttribution.jsx";
import {ScoreEvidence,GraphEvidence} from "./components/ScientificEvidence.jsx";
import QuantumCircuitPanel from "./components/QuantumCircuitPanel.jsx";
import MoleculeComparison from "./components/MoleculeComparison.jsx";
import {Panel,Metric,Table,Note,Empty,CandidatePicker,CandidateInspector,DockingPlot,finite,number,vina,sourceName} from "./components/Workbench.jsx";
import api,{connectPipelineWS,normalizeRunStatus,getSurrogateValue} from "./api/client.js";
import "./workbench.css";
const AGENTS=[{id:"planner",label:"Plan",icon:Layers},{id:"research",label:"Research",icon:Database},{id:"knowledge",label:"Knowledge",icon:Network},{id:"screening",label:"Screen",icon:Microscope},{id:"optimization",label:"Optimize",icon:FlaskConical},{id:"quantum",label:"Quantum",icon:Atom},{id:"docking",label:"Docking",icon:Target},{id:"report",label:"Report",icon:FileText}];
const TABS=[{id:'library',label:'Experiment Library',icon:Library,description:'Browse, retrieve and organize saved experiments'},{id:'pipeline',label:'Run overview',icon:Activity,description:'Experiment control and agent execution'},{id:'candidates',label:'Candidate library',icon:FlaskConical,description:'Retained structures and measured docking results'},{id:'compare',label:'Comparison',icon:Layers,description:'Saved molecular property and docking comparisons'},{id:'viewer3d',label:'Molecular viewer',icon:Atom,description:'Saved receptor-bound poses and isolated conformers'},{id:'shap',label:'Score evidence',icon:Brain,description:'Trace the exact ranking objective'},{id:'models',label:'Model validation',icon:Microscope,description:'Archived GNN benchmarks and controlled training ablation'},{id:'quantum',label:'Quantum lab',icon:Atom,description:'VQE numerical records and QAOA selection benchmarks'},{id:'graph',label:'Knowledge evidence',icon:Network,description:'Historical literature and live graph readiness'},{id:'report',label:'Scientific report',icon:FileText,description:'Persisted experiment report and exports'}];
function AgentPipeline({layer,status}){return <div className="wb-stages">{AGENTS.map((a,i)=>{const done=status==='completed'||i<layer;const running=status==='running'&&i===layer;const Icon=a.icon;return <div key={a.id} className={'wb-stage '+(done?'done':running?'running':'')}><div className="wb-stage-top"><span>{String(i+1).padStart(2,'0')}</span>{done?<CheckCircle size={15}/>:running?<Loader2 size={15} className="wb-spin"/>:<Clock size={14}/>}</div><Icon size={23}/><strong>{a.label}</strong><small>{done?'Complete':running?'Active':'Pending'}</small></div>})}</div>}
function LogStream({logs}){const ref=useRef(null);useEffect(()=>{if(ref.current)ref.current.scrollTop=ref.current.scrollHeight;},[logs]);return <div className="wb-log" ref={ref}>{logs.map((l,i)=><div key={i}><time>{l.timestamp?.slice(11,19)||'—'}</time><span>{l.agent||'event'}</span><p>{l.message}</p></div>)}{!logs.length&&<p className="wb-caption">No recorded events.</p>}</div>}
function ReportBody({text}){if(typeof text!=='string'||!text.trim())return <Empty title="No persisted report text">The run returned no scientific report text.</Empty>;return <article className="wb-paper">{text.split(/\r?\n/).map((line,i)=>{if(!line.trim())return null;const h=line.match(/^#{1,6}\s+(.+)$/);return h?<h3 key={i}>{h[1]}</h3>:<p className={line.startsWith('- ')?'wb-report-bullet':''} key={i}>{line}</p>})}</article>}
export default function Dashboard() {
  // Read the persisted run once at mount. The backend remains authoritative
  // for the actual pipeline data; localStorage only identifies which run to
  // restore and preserves the user's UI context.
  const initialRunId = localStorage.getItem("qdd_run_id") || null;

  const [drug,       setDrug]       = useState(
    () => localStorage.getItem("qdd_drug") || "Aspirin"
  );
  const [target,     setTarget]     = useState(
    () => localStorage.getItem("qdd_target") || "COX-2"
  );
  const [disease,    setDisease]    = useState(
    () => localStorage.getItem("qdd_disease") || "Inflammation"
  );

  // A saved run starts in "queued" rather than "idle" so the dashboard
  // never renders as a brand-new/empty pipeline while restoration is running.
  const [runId, setRunId] = useState(initialRunId);
  const [status, setStatus] = useState(initialRunId ? "queued" : "idle");
  const [layer, setLayer] = useState(0);
  const [loadError, setLoadError] = useState(null);
  const activeRun = useRef(initialRunId);
  const runRevision=useRef(0);
  const [restoreVersion,setRestoreVersion]=useState(0);
  const [logs,       setLogs]       = useState([]);
  const [candidates, setCandidates] = useState([]);
  const [report,     setReport]     = useState(null);
  const [selected,   setSelected]   = useState(
    () => Math.max(0,parseInt(localStorage.getItem("qdd_selected_candidate") || "0",10)||0)
  );
  const [tab,        setTab]        = useState(
    () => localStorage.getItem("qdd_active_tab") || "pipeline"
  );
  const [wsStatus,   setWsStatus]   = useState("disconnected");
  const [quantumRes, setQuantumRes] = useState([]);
  const [quantumSelection, setQuantumSelection] = useState(null);
  const wsRef = useRef(null);

  const pollResults = useCallback(async (id) => {
    const revision=runRevision.current;
    try {
      const d = await api.pipeline.status(id);
      if (activeRun.current !== id || runRevision.current!==revision) return null;
      if(d.run_id!==id)throw new Error("Unexpected experiment identity");
      setLoadError(null);
      setStatus(normalizeRunStatus(d.status));
      setLayer(Number.isInteger(d.current_layer) ? Math.max(0, Math.min(8,d.current_layer)) : 0);
      setReport(d.report ?? null);
      setLogs(d.agent_logs || []);

      // Backend is authoritative after every restore/poll.
      if (d.run_id) localStorage.setItem("qdd_run_id", d.run_id);
      if (d.drug_name) {
        setDrug(d.drug_name);
        localStorage.setItem("qdd_drug", d.drug_name);
      }
      if (d.target_protein) {
        setTarget(d.target_protein);
        localStorage.setItem("qdd_target", d.target_protein);
      }
      if (d.disease) {
        setDisease(d.disease);
        localStorage.setItem("qdd_disease", d.disease);
      }

      const restoredCandidates = d.final_candidates || [];
      setCandidates(restoredCandidates);

      // Clamp a persisted selection to the candidates returned by the backend.
      setSelected(prev => {
        const next = restoredCandidates.length
          ? Math.min(Math.max(prev, 0), restoredCandidates.length - 1)
          : 0;
        localStorage.setItem("qdd_selected_candidate", String(next));
        return next;
      });

      const qr = d.quantum_results || [];
      setQuantumRes(qr);
      setQuantumSelection(d.quantum_selection ?? null);
      return normalizeRunStatus(d.status);
    } catch (e) { if (activeRun.current === id && runRevision.current===revision) setLoadError(e.message); return null; }
  }, []);

  const connectWS = useCallback((id) => {
    wsRef.current?.close?.();
    const revision=runRevision.current;
    const current=()=>activeRun.current===id&&runRevision.current===revision;
    const conn = connectPipelineWS(id, {
      onOpen:    () => {if(current())setWsStatus("connected")},
      onClose:   () => {if(current())setWsStatus("disconnected")},
      onMessage: msg => {
        if (!current()) return;
        if (["completed","failed","cancelled","canceled"].includes(normalizeRunStatus(msg.status ?? msg.type))) pollResults(id);
      },
    });
    wsRef.current = conn;
  }, [pollResults]);

  // Restore the saved pipeline after a browser refresh / Ctrl+F5.
  // The backend owns the run data; localStorage only remembers which run
  // should be displayed and the UI state associated with it.
  useEffect(() => {
    if (!runId) return;
    activeRun.current = runId;

    const savedDrug = localStorage.getItem("qdd_drug");
    const savedTarget = localStorage.getItem("qdd_target");
    const savedDisease = localStorage.getItem("qdd_disease");
    const savedTab = localStorage.getItem("qdd_active_tab");
    const savedSelected = localStorage.getItem("qdd_selected_candidate");

    if (savedDrug) setDrug(savedDrug);
    if (savedTarget) setTarget(savedTarget);
    if (savedDisease) setDisease(savedDisease);
    if (savedTab) setTab(savedTab);

    if (savedSelected !== null) {
      const index = Number(savedSelected);
      if (Number.isInteger(index) && index >= 0) setSelected(index);
    }

    // Immediately mark the dashboard as restoring, then fetch the
    // authoritative state from the backend. This prevents Ctrl+F5 from
    // showing an empty/idle pipeline during the async restore.
    setStatus("queued");

    let cancelled = false;

    const restore = async () => {
      try {
        const restoredStatus = await pollResults(runId);
        if (!cancelled && ["queued", "running"].includes(restoredStatus)) {
          connectWS(runId);
        } else if (!cancelled) {
          setWsStatus("disconnected");
          if(restoredStatus===null)setStatus("unavailable");
        }
      } catch (e) {
        if (!cancelled) {
          console.error("Failed to restore pipeline:", e);
          setStatus("failed");
        }
      }
    };

    restore();

    return () => {
      cancelled = true;
      wsRef.current?.close?.();
    };
  }, [runId, restoreVersion, pollResults, connectWS]);

  // Poll active pipelines while they are running.
  useEffect(() => {
    if (!runId || status === "idle" || status === "unavailable") return;
    if (["completed", "failed", "cancelled", "canceled"].includes(status)) {
      wsRef.current?.close?.();
      wsRef.current = null;
      setWsStatus("disconnected");
      return;
    }

    const iv = setInterval(() => {
      pollResults(runId);
    }, 3000);

    return () => clearInterval(iv);
  }, [runId, status, pollResults]);

  const startPipeline = async () => {
    if (["queued","running","unavailable"].includes(status)) return;
    runRevision.current++;
    setLoadError(null); setLayer(0); activeRun.current = null;
    setStatus("queued"); setLogs([]); setCandidates([]); setReport(null); setQuantumRes([]); setQuantumSelection(null);
    try {
      const d = await api.pipeline.start(drug, target, disease);

      // Persist the new run and its UI context so Ctrl+F5/browser refresh
      // restores the same pipeline instead of starting from a blank dashboard.
      localStorage.setItem("qdd_run_id", d.run_id);
      localStorage.setItem("qdd_drug", drug);
      localStorage.setItem("qdd_target", target);
      localStorage.setItem("qdd_disease", disease);
      localStorage.setItem("qdd_active_tab", "pipeline");
      localStorage.setItem("qdd_selected_candidate", "0");

      activeRun.current = d.run_id;
      setRunId(d.run_id);
      setSelected(0);
      setStatus(normalizeRunStatus(d.status));
      setTab("pipeline");
    } catch (err) {
      const code = String(err.message || "").match(/(\d{3})$/)?.[1];
      if (code === "403") alert("Your account is Viewer-only. Ask an admin to grant Researcher access to start pipeline runs.");
      else if (code === "401") alert("Your session has expired. Please sign in again.");
      else if (code === "429") alert("Rate limit reached — you can start up to 5 runs per minute.");
      else alert("API connection failed. Is the backend running on port 8000?");
      setStatus("idle");
    }
  };

  const fetchReport = async () => {
    if (!runId) return;
    try {
      const d = await api.pipeline.report(runId);
      if (activeRun.current !== runId) return;
      setReport(d);
      setTab("report");
    } catch(e) { setLoadError(e.message); }
  };

  const exportReport = async (fmt) => {
    if (!runId) return;
    try { await api.reports.download(runId, fmt); }
    catch (e) { window.alert(e.message); }
  };

  const [structureView,setStructureView]=useState("docked");
  const topCandidate = candidates[selected] || candidates[0];
  const currentIndex = Math.max(0,candidates.indexOf(topCandidate));
  const completedLayers = status === "completed" ? 8 : layer;
  const realDockings = candidates.map(vina).filter(finite);
  const bestVina = realDockings.length ? Math.min(...realDockings) : null;
  const bestScore = candidates.filter(c=>finite(c.score)).reduce((m,c)=>m===null?c.score:Math.max(m,c.score),null);
  const counts=report?.optimization_result?.counts ?? [...logs].reverse().find(l=>l.agent==='optimization'&&l.data?.counts)?.data?.counts;
  const screening=[...logs].reverse().find(l=>l.agent==='screening'&&l.data?.generation)?.data?.generation;
  const reference=report?.optimization_result?.reference_control;
  const refScore=vina(reference) ?? [...logs].reverse().find(l=>l.agent==='optimization'&&finite(l.data?.reference_vina))?.data?.reference_vina;
  const go=(id)=>{setTab(id);localStorage.setItem('qdd_active_tab',id);};
  const openSavedRun=(id)=>{
    if(!/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id))return;
    if(id===runId&&status!=="unavailable"){go('pipeline');return;}
    if(['queued','running'].includes(status))return;
    runRevision.current++; activeRun.current=id; wsRef.current?.close?.();wsRef.current=null;
    setWsStatus('disconnected');setLoadError(null);setLayer(0);setLogs([]);setCandidates([]);setReport(null);setQuantumRes([]);setQuantumSelection(null);setSelected(0);setStructureView('docked');
    localStorage.setItem('qdd_run_id',id);localStorage.setItem('qdd_selected_candidate','0');
    setStatus('queued');setRunId(id);setRestoreVersion(v=>v+1);go('pipeline');
  };
  const choose=(i)=>{setSelected(i);localStorage.setItem('qdd_selected_candidate',String(i));};
  const activeTab=TABS.find(t=>t.id===tab)||TABS.find(t=>t.id==='pipeline');
  const displayTab=activeTab.id;
  const busy=['queued','running'].includes(status);
  const runLabel=({idle:'Not started',queued:'Queued / restoring',running:'Running',completed:'Completed',failed:'Failed',cancelled:'Cancelled',unavailable:'Unavailable'})[status]||status;
  return <div className="qdd-workbench">
    <aside className="wb-sidebar">
      <div className="wb-brand"><div className="wb-brand-mark"><Atom size={24}/></div><div><strong>QDD <span>Workbench</span></strong><small>RESEARCH PLATFORM</small></div></div>
      <div className="wb-side-label">EXPERIMENT</div>
      <nav aria-label="Experiment navigation">{TABS.slice(0,5).map(({id,label,icon:Icon})=><button key={id} className={displayTab===id?'active':''} aria-current={displayTab===id?'page':undefined} onClick={()=>go(id)}><Icon size={18}/><span>{label}</span>{displayTab===id&&<ChevronRight size={14}/>}</button>)}</nav>
      <div className="wb-side-label">EVIDENCE & ANALYSIS</div>
      <nav aria-label="Evidence navigation">{TABS.slice(5).map(({id,label,icon:Icon})=><button key={id} className={displayTab===id?'active':''} aria-current={displayTab===id?'page':undefined} onClick={()=>go(id)}><Icon size={18}/><span>{label}</span>{displayTab===id&&<ChevronRight size={14}/>}</button>)}</nav>
      <div className="wb-side-bottom"><span className="wb-kicker">ACTIVE EXPERIMENT</span><strong>{runId?runId.slice(0,8):'No run selected'}</strong><span className={'wb-status '+(status==='completed'?'complete':'')}><i/>{runLabel}</span><small>Scientific Workbench v4</small></div>
    </aside>
    <main className="wb-main">
      <header className="wb-top"><div className="wb-breadcrumb">Research workspace <ChevronRight size={14}/> <strong>{activeTab.label}</strong></div><div className="wb-top-right"><span className="wb-connection"><i className={wsStatus==='connected'?'connected':''}/> Stream {wsStatus}</span><button className="wb-icon-button" aria-label="Refresh current run" disabled={!runId} onClick={()=>runId&&(status==='unavailable'?openSavedRun(runId):pollResults(runId))}><RefreshCw size={16}/></button></div></header>
      <div className="wb-content">
        <div className="wb-page-head"><div><div className="wb-kicker">{runId?`EXPERIMENT / ${runId.slice(0,8).toUpperCase()}`:'EXPERIMENT WORKSPACE'}</div><h1>{activeTab.label}</h1><p>{activeTab.description}</p></div>{runId&&<div className="wb-run-chip"><span className={'wb-status '+(status==='completed'?'complete':'')}><i/>{runLabel}</span><small>{report?.drug??drug} / {report?.target??target}</small></div>}</div>
        {loadError&&<div className="wb-error" role="alert"><AlertCircle size={17}/>{loadError}<button className="wb-button" onClick={()=>runId&&(status==='unavailable'?openSavedRun(runId):pollResults(runId))}>Retry</button></div>}
        {displayTab==='library'&&<ExperimentLibrary runId={runId} busy={busy} onOpen={openSavedRun}/>}
        {displayTab==='pipeline'&&<div className="wb-stack">
          <Panel title="Experiment configuration" subtitle="Reference compound, molecular target and indication" action={<span className="wb-tag">Controlled discovery</span>}>
            <form className="wb-config" onSubmit={e=>{e.preventDefault();startPipeline();}}>{[['Reference compound',drug,setDrug,'qdd_drug'],['Target protein',target,setTarget,'qdd_target'],['Indication',disease,setDisease,'qdd_disease']].map(([label,val,set,key])=><label key={key}>{label}<input value={val} required disabled={busy} onChange={e=>{set(e.target.value);localStorage.setItem(key,e.target.value)}}/></label>)}<button className="wb-button primary" type="submit" disabled={busy||status==='unavailable'}>{busy?<Loader2 size={16} className="wb-spin"/>:<Play size={16}/>} {busy?'In progress':'Launch experiment'}</button></form>
          </Panel>
          <div className="wb-grid four"><Metric label="Retained candidates" value={candidates.length} detail="Persisted selection"/><Metric label="Best Vina score" value={number(bestVina)} unit="kcal/mol" detail="Among retained candidates" tone="accent"/><Metric label="Top composite score" value={number(bestScore)} detail="Ranking objective · not efficacy"/><Metric label="Agent completion" value={`${completedLayers}/8`} detail="Backend-reported stages"/></div>
          <Panel title="Agent execution" subtitle="Eight-stage workflow · authoritative backend status" action={<span className="wb-tag">{completedLayers} of 8 complete</span>}><AgentPipeline layer={completedLayers} status={status}/><div className="wb-progress"><span style={{width:`${completedLayers/8*100}%`}}/></div></Panel>
          <div className="wb-grid lab"><Panel title="Discovery funnel" subtitle="Recorded counts, not inferred outcomes"><div className="wb-funnel">{[['Initial screening',counts?.screened],['Additional graph structures',counts?.graph_generated],['Candidate docking attempts',counts?.docked],['Successful candidate dockings',counts?.docking_success],['Eligible selection pool',counts?.selection_pool],['Retained candidates',status==='completed'?candidates.length:null]].map(([k,v],i)=><div key={k}><span>{String(i+1).padStart(2,'0')}</span><strong>{k}</strong><b>{v??'—'}</b></div>)}</div>{screening&&<div className="wb-generation"><span>Initial generation</span><strong>{screening.vae_accepted??'—'} VAE</strong><strong>{screening.graph_accepted??'—'} graph</strong></div>}</Panel><Panel title="Reference-relative docking" subtitle="Saved, non-simulated Vina calculations" action={<button className="wb-link" onClick={()=>go('candidates')}>Inspect <ChevronRight size={14}/></button>}><DockingPlot candidates={candidates} reference={refScore}/></Panel></div>
          <Panel title="Execution journal" subtitle={`${logs.length} recorded events · UTC timestamps where provided`} action={<span className="wb-tag">Run log</span>}><LogStream logs={logs}/></Panel>
        </div>}
        {displayTab==='candidates'&&<div className="wb-stack">{candidates.length?<><div className="wb-grid candidate-layout"><Panel title="Retained structures" subtitle="Saved rank · select a row to inspect"><div className="wb-candidate-list">{candidates.map((c,i)=><button key={i} onClick={()=>choose(i)} aria-pressed={currentIndex===i} className={'wb-candidate '+(currentIndex===i?'selected':'')}><span className="wb-candidate-id">M{String(i+1).padStart(2,'0')}</span><div><strong>{sourceName(c.source)}</strong><code>{c.smiles}</code><small>QED {number(c.qed??c.drug_likeness)} · similarity {number(c.reference_similarity)}</small></div><div className="wb-candidate-numeric"><b>{number(vina(c))}</b><small>kcal/mol</small><span>{number(c.score)}</span></div><ChevronRight size={17}/></button>)}</div><DockingPlot candidates={candidates} reference={refScore} selected={currentIndex} onSelect={choose}/></Panel><Panel title="Candidate inspector" subtitle="Stored molecular and scoring evidence"><CandidateInspector candidate={topCandidate} index={currentIndex} onView={()=>go('viewer3d')} onExplain={()=>go('shap')}/></Panel></div><Panel title="Saved diagnostic records" subtitle="Quantum surrogates are dimensionless"><Table headers={['Candidate','Generation source','Reference gap (kcal/mol)','Composite score','VQE surrogate','Selection method']}>{candidates.map((c,i)=><tr key={i}><th scope="row">M{String(i+1).padStart(2,'0')}</th><td>{sourceName(c.source)}</td><td>{number(c.docking_gap_vs_reference)}</td><td>{number(c.score,6)}</td><td>{number(getSurrogateValue(c),6)}</td><td>{c.selection_method??'—'}</td></tr>)}</Table></Panel></>:<Panel><Empty title="No retained candidates">Complete an experiment to inspect saved molecular results.</Empty></Panel>}</div>}
        {displayTab==='compare'&&<MoleculeComparison candidates={candidates} reference={refScore}/>}
        {displayTab==='viewer3d'&&<div className="wb-stack"><Panel title="Choose a molecule"><CandidatePicker candidates={candidates} selected={currentIndex} onSelect={choose}/></Panel><Panel title="Structural evidence" subtitle="Saved docking coordinates and independent conformer preview"><div className="dp-view-switch"><button className={'wb-button '+(structureView==='docked'?'primary':'')} onClick={()=>setStructureView('docked')}>Protein–ligand complex</button><button className={'wb-button '+(structureView==='conformer'?'primary':'')} onClick={()=>setStructureView('conformer')}>Isolated conformer</button></div>{topCandidate?(structureView==='docked'?<DockingPoseViewer key={`${runId}:${topCandidate.rank??currentIndex+1}`} runId={runId} candidate={topCandidate} rank={topCandidate.rank??currentIndex+1} status={status}/>:<><Note>Independent SMILES conformer only. Not the docked ligand coordinates.</Note><div className="wb-viewport"><MoleculeViewer3D smiles={topCandidate.smiles} height={480}/></div></>):<Empty title="No molecule selected">Complete an experiment to inspect saved structures.</Empty>}</Panel><Panel title="Structure record"><CandidateInspector candidate={topCandidate} index={currentIndex} viewLabel="Back to candidate library" onView={()=>go('candidates')} onExplain={()=>go('shap')}/></Panel></div>}
        {displayTab==='shap'&&<div className="wb-stack"><Panel title="Choose a molecule" subtitle="Saved score decomposition and on-demand trained model attribution"><CandidatePicker candidates={candidates} selected={currentIndex} onSelect={choose}/></Panel><ScoreEvidence candidate={topCandidate}/><CandidateModelEvidence candidate={topCandidate}/>{topCandidate&&<ModelAttribution key={`${runId}:${topCandidate.rank??currentIndex+1}`} runId={runId} candidate={topCandidate} rank={topCandidate.rank??currentIndex+1} status={status}/>}</div>}
        {displayTab==='models'&&<ModelValidation/>}
        {displayTab==='quantum'&&<QuantumCircuitPanel quantumResults={quantumRes} selection={quantumSelection}/>}
        {displayTab==='graph'&&<GraphEvidence report={report}/>}
        {displayTab==='report'&&<div className="wb-stack">{report?<><Panel title="Experiment dossier" subtitle={report.report_method??'Stored report'} action={<div className="wb-actions">{['pdf','docx','csv','json'].map(f=><button key={f} className="wb-button" onClick={()=>exportReport(f)}><Download size={14}/>{f.toUpperCase()}</button>)}</div>}><dl className="wb-definition wb-report-meta">{[['Reference',report.drug],['Target',report.target],['Indication',report.disease],['Initial screening',report.total_screened],['Graph generated',report.total_optimized],['Successful prescreen dockings',counts?.docking_success],['Retained candidates',candidates.length],['Best Vina score',finite(report.best_binding)?`${number(report.best_binding)} kcal/mol`:'—'],['Run ID',report.run_id??runId]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v??'—'}</dd></div>)}</dl></Panel><Panel title="Scientific report" subtitle="Persisted narrative · not regenerated on page load"><ReportBody text={report.llm_report}/></Panel></>:<Panel><Empty title="No report loaded">{status==='completed'?'Fetch the persisted report for this run.':'Complete an experiment to obtain a report.'}</Empty>{status==='completed'&&<button className="wb-button primary" onClick={fetchReport}>Load report</button>}</Panel>}</div>}
        <footer className="wb-footer"><span>QDD Research Workbench</span><span>Computational research only · not a clinical recommendation</span></footer>
      </div>
    </main>
  </div>;
}
