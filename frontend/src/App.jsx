import { useState, useEffect, useRef, useCallback, createContext, useContext } from "react";
import { api, createWS } from "./api/client.js";
import QuantumField3D from "./components/QuantumField3D.jsx";

// ── Theme context ─────────────────────────────────────────────────────────────
const ThemeCtx = createContext({ dark: true, toggle: () => {} });
const useTheme = () => useContext(ThemeCtx);

// ── Colour tokens ─────────────────────────────────────────────────────────────
const C = {
  bg:     "#08111F", card:  "rgba(255,255,255,0.04)",
  cyan:   "#00E5FF", dim:   "rgba(0,229,255,0.12)",
  green:  "#10B981", amber: "#F59E0B", red: "#EF4444", purple: "#8B5CF6",
  text:   "#E2E8F0", muted: "#64748B",
};

// ── Agent definitions ─────────────────────────────────────────────────────────
const AGENTS = [
  { id:"planner",      label:"Planner",      icon:"🧠", color:C.purple },
  { id:"research",     label:"Research",     icon:"📚", color:"#3B82F6" },
  { id:"knowledge",    label:"Knowledge Graph",icon:"🕸️", color:"#06B6D4" },
  { id:"screening",    label:"Screening",    icon:"🔬", color:C.cyan },
  { id:"optimization", label:"Optimization", icon:"⚡", color:C.amber },
  { id:"quantum",      label:"Quantum",      icon:"⚛️", color:C.purple },
  { id:"docking",      label:"Docking",      icon:"🎯", color:C.green },
  { id:"report",       label:"Report",       icon:"📄", color:"#F472B6" },
];

// ─────────────────────────────────────────────────────────────────────────────
// Ambient background — real WebGL 3D quantum/molecular lattice.
// (Previously a flat 2D canvas of drifting dots; kept the same component
// name so every existing call site below needs no changes.)
// ─────────────────────────────────────────────────────────────────────────────
function ParticleCanvas(props) {
  return <QuantumField3D {...props} />;
}

// ─────────────────────────────────────────────────────────────────────────────
// Glass card
// ─────────────────────────────────────────────────────────────────────────────
function Card({ children, style, glow, className }) {
  return (
    <div className={`glass ${className||""}`} style={{
      padding:20, marginBottom:16,
      boxShadow: glow ? `0 0 24px rgba(0,229,255,0.2)` : "0 4px 24px rgba(0,0,0,0.3)",
      transition:"all 0.3s ease",
      ...style,
    }}>
      {children}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Metric card
// ─────────────────────────────────────────────────────────────────────────────
function MetricCard({ label, value, icon, color, sub }) {
  return (
    <div className="glass glass-hover" style={{
      padding:"18px 20px", flex:"1 1 140px", minWidth:120,
      background:`linear-gradient(135deg, rgba(0,0,0,0.3), ${color}15)`,
      borderColor:`${color}30`, cursor:"default",
    }}>
      <div style={{ fontSize:20, marginBottom:8, opacity:0.9 }}>{icon}</div>
      <div style={{ fontSize:10, color:C.muted, textTransform:"uppercase", letterSpacing:"0.14em", fontWeight:600 }}>{label}</div>
      <div className="font-display" style={{ fontSize:25, fontWeight:700, color, marginTop:4 }}>{value ?? "—"}</div>
      {sub && <div style={{ fontSize:10, color:C.muted, marginTop:3 }}>{sub}</div>}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Health indicators
// ─────────────────────────────────────────────────────────────────────────────
function HealthBar({ services }) {
  const items = [
    { key:"postgres", label:"DB" },
    { key:"neo4j",    label:"Neo4j" },
    { key:"redis",    label:"Redis" },
    { key:"quantum",  label:"Quantum" },
    { key:"mlflow",   label:"MLflow" },
    { key:"faiss",    label:"FAISS" },
    { key:"rag",      label:"RAG" },
  ];
  return (
    <div style={{ display:"flex", gap:8, flexWrap:"wrap", alignItems:"center" }}>
      {items.map(({ key, label }) => {
        const ok = services?.[key]?.ok;
        const color = ok === undefined ? C.muted : ok ? C.green : C.red;
        const dot   = ok === undefined ? "◌" : ok ? "●" : "●";
        return (
          <div key={key} style={{
            display:"flex", alignItems:"center", gap:4,
            background:"rgba(255,255,255,0.04)", border:`1px solid ${color}30`,
            borderRadius:20, padding:"3px 10px", fontSize:11,
          }}>
            <span style={{ color, fontSize:8 }}>{dot}</span>
            <span style={{ color: ok ? C.text : C.muted }}>{label}</span>
          </div>
        );
      })}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Circular progress
// ─────────────────────────────────────────────────────────────────────────────
function CircularProgress({ pct, label, size=90 }) {
  const r = (size - 12) / 2;
  const circ = 2 * Math.PI * r;
  const offset = circ - (pct / 100) * circ;
  return (
    <div style={{ position:"relative", width:size, height:size, flexShrink:0 }}>
      <svg width={size} height={size} style={{ transform:"rotate(-90deg)" }}>
        <circle cx={size/2} cy={size/2} r={r} fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth={6}/>
        <circle cx={size/2} cy={size/2} r={r} fill="none" stroke={C.cyan} strokeWidth={6}
          strokeDasharray={circ} strokeDashoffset={offset}
          style={{ transition:"stroke-dashoffset 0.6s ease", filter:`drop-shadow(0 0 6px ${C.cyan})` }}/>
      </svg>
      <div style={{ position:"absolute", inset:0, display:"flex", flexDirection:"column",
        alignItems:"center", justifyContent:"center" }}>
        <span style={{ fontSize:18, fontWeight:800, color:C.cyan }}>{pct}%</span>
        {label && <span style={{ fontSize:9, color:C.muted, textAlign:"center", lineHeight:1.2 }}>{label}</span>}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Agent pipeline (animated)
// ─────────────────────────────────────────────────────────────────────────────
function AgentPipeline({ currentAgent, logs }) {
  const doneIdx = AGENTS.findIndex(a => a.id === currentAgent);
  return (
    <Card>
      <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:12 }}>
        ⚡ 8-Agent Pipeline
      </div>
      <div style={{ display:"flex", flexWrap:"wrap", gap:8 }}>
        {AGENTS.map((agent, i) => {
          const isDone    = doneIdx > i;
          const isActive  = doneIdx === i;
          const isPending = doneIdx < i;
          const color     = isDone ? C.green : isActive ? agent.color : C.muted;
          return (
            <div key={agent.id} style={{ flex:"1 1 80px", minWidth:70 }}>
              <div style={{
                background: isDone ? `${C.green}15` : isActive ? `${agent.color}20` : "rgba(255,255,255,0.02)",
                border:`1.5px solid ${color}${isDone?"50":isActive?"90":"20"}`,
                borderRadius:12, padding:"10px 8px", textAlign:"center",
                transition:"all 0.4s ease",
                boxShadow: isActive ? `0 0 16px ${agent.color}40` : "none",
                transform: isActive ? "scale(1.04)" : "scale(1)",
              }}>
                <div style={{ fontSize:20, marginBottom:2,
                  animation: isActive ? "float 1.5s ease-in-out infinite" : "none",
                }}>
                  {isDone ? "✅" : agent.icon}
                </div>
                <div style={{ fontSize:9, color, fontWeight:600, lineHeight:1.2 }}>{agent.label}</div>
                {isActive && (
                  <div style={{ marginTop:4, display:"flex", justifyContent:"center", gap:2 }}>
                    {[0,1,2].map(d => (
                      <div key={d} style={{
                        width:4, height:4, borderRadius:"50%", background:agent.color,
                        animation:`float ${0.8+d*0.2}s ease-in-out infinite`,
                      }}/>
                    ))}
                  </div>
                )}
              </div>
              {i < AGENTS.length - 1 && (
                <div style={{ width:"100%", height:2, marginTop:6,
                  background: isDone ? C.green : "rgba(255,255,255,0.06)",
                  transition:"background 0.4s", borderRadius:1,
                }}/>
              )}
            </div>
          );
        })}
      </div>
    </Card>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Live log stream
// ─────────────────────────────────────────────────────────────────────────────
function LiveLogs({ logs }) {
  const endRef = useRef();
  useEffect(() => endRef.current?.scrollIntoView({ behavior:"smooth" }), [logs]);
  const agentColor = (agent) =>
    AGENTS.find(a => a.id === agent)?.color || C.muted;
  return (
    <Card style={{ padding:0 }}>
      <div style={{ padding:"12px 16px", borderBottom:`1px solid ${C.dim}`,
        display:"flex", justifyContent:"space-between", alignItems:"center" }}>
        <span style={{ fontSize:12, fontWeight:700, color:C.cyan }}>📡 Live Agent Logs</span>
        <span style={{ fontSize:10, color:C.muted }}>{logs.length} entries</span>
      </div>
      <div style={{ height:200, overflowY:"auto", padding:12,
        fontFamily:"'JetBrains Mono','Fira Code',monospace", fontSize:10 }}>
        {logs.length === 0 ? (
          <div style={{ color:C.muted, textAlign:"center", paddingTop:60 }}>
            Waiting for pipeline to start...
          </div>
        ) : (
          logs.map((log, i) => (
            <div key={i} className="log-entry" style={{
              display:"flex", gap:8, marginBottom:3, alignItems:"flex-start",
            }}>
              <span style={{ color:C.muted, flexShrink:0, fontSize:9 }}>
                {log.ts ? new Date(log.ts).toLocaleTimeString() : "--:--:--"}
              </span>
              <span style={{
                color: agentColor(log.agent), fontWeight:700,
                minWidth:80, fontSize:9, flexShrink:0,
              }}>
                [{(log.agent||"system").toUpperCase()}]
              </span>
              <span style={{ color:C.text, lineHeight:1.5 }}>{log.msg || log.message}</span>
            </div>
          ))
        )}
        <div ref={endRef}/>
      </div>
    </Card>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Top candidate cards
// ─────────────────────────────────────────────────────────────────────────────
function CandidateCard({ c, rank }) {
  const score = c.overall_score ?? c.score ?? 0;
  const bind  = c.binding_score ?? c.binding_energy ?? null;
  const dl    = c.drug_likeness ?? null;
  return (
    <div className="glass glass-hover" style={{
      padding:14, marginBottom:10,
      borderLeft:`3px solid ${rank===1?C.cyan:rank===2?C.purple:C.green}`,
      position:"relative",
    }}>
      <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start", gap:8 }}>
        <div style={{ flex:1 }}>
          <div style={{ display:"flex", alignItems:"center", gap:6, marginBottom:6 }}>
            <span style={{ fontSize:11, fontWeight:800, color:C.cyan }}>#{rank}</span>
            {c.optimized && <span style={{ fontSize:9, background:`${C.amber}20`, color:C.amber,
              padding:"1px 6px", borderRadius:4, fontWeight:600 }}>OPTIMIZED</span>}
          </div>
          <div style={{ fontSize:9, color:C.muted, fontFamily:"monospace",
            wordBreak:"break-all", marginBottom:8, lineHeight:1.5 }}>
            {(c.smiles||"").slice(0,80)}{(c.smiles||"").length>80?"...":""}
          </div>
          <div style={{ display:"flex", gap:12, flexWrap:"wrap" }}>
            {bind  && <span style={{fontSize:10}}><span style={{color:C.muted}}>Vina score </span>
              <span style={{color:C.green,fontWeight:700}}>{bind} kcal/mol</span></span>}
            {dl    && <span style={{fontSize:10}}><span style={{color:C.muted}}>DL </span>
              <span style={{color:C.cyan,fontWeight:700}}>{(dl*100).toFixed(0)}%</span></span>}
          </div>
        </div>
        <div style={{ textAlign:"center", flexShrink:0 }}>
          <div style={{ fontSize:18, fontWeight:900, color:C.cyan }}>{(score*100).toFixed(0)}</div>
          <div style={{ fontSize:9, color:C.muted }}>Score</div>
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Execution timeline
// ─────────────────────────────────────────────────────────────────────────────
function ExecutionTimeline({ logs }) {
  if (!logs?.length) return null;
  return (
    <Card>
      <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:12 }}>
        🕐 Execution Timeline
      </div>
      <div style={{ position:"relative", paddingLeft:20 }}>
        <div style={{ position:"absolute", left:7, top:8, bottom:8,
          width:2, background:`linear-gradient(${C.cyan}, ${C.purple})`,
          borderRadius:1, opacity:0.4 }}/>
        {logs.slice(-10).map((log, i) => (
          <div key={i} style={{ display:"flex", gap:10, marginBottom:14, position:"relative" }}>
            <div style={{ position:"absolute", left:-13, top:3, width:8, height:8,
              borderRadius:"50%", background: AGENTS.find(a=>a.id===log.agent)?.color || C.cyan,
              boxShadow:`0 0 6px ${AGENTS.find(a=>a.id===log.agent)?.color||C.cyan}`,
              flexShrink:0 }}/>
            <div style={{ paddingLeft:4 }}>
              <div style={{ fontSize:9, color:C.muted }}>
                {log.ts ? new Date(log.ts).toLocaleTimeString() : ""}
              </div>
              <div style={{ fontSize:11, color:C.text, lineHeight:1.4 }}>
                {log.msg || log.message}
              </div>
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Run history list
// ─────────────────────────────────────────────────────────────────────────────
function RunHistory({ runs, onSelect }) {
  return (
    <Card>
      <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:12 }}>
        📋 Run History
      </div>
      {!runs?.length && <div style={{ color:C.muted, fontSize:12, textAlign:"center", padding:20 }}>
        No runs yet. Start your first discovery below.
      </div>}
      {(runs||[]).map(r => (
        <div key={r.run_id} className="glass-hover" onClick={() => onSelect(r.run_id)}
          style={{ padding:"10px 12px", borderRadius:10, cursor:"pointer", marginBottom:6,
            borderLeft:`2px solid ${r.status==="completed"?C.green:r.status==="running"?C.cyan:r.status==="failed"?C.red:C.amber}` }}>
          <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center" }}>
            <div>
              <div style={{ fontSize:12, fontWeight:600 }}>
                {r.drug_name||r.drug} → {r.target_protein||r.target}
              </div>
              <div style={{ fontSize:10, color:C.muted, marginTop:2 }}>
                {r.run_id?.slice(0,12)}... · {r.status}
              </div>
            </div>
            <span style={{ fontSize:9, padding:"2px 8px", borderRadius:10,
              background: r.status==="completed"?`${C.green}20`:r.status==="running"?`${C.cyan}20`:`${C.red}20`,
              color: r.status==="completed"?C.green:r.status==="running"?C.cyan:C.red,
              fontWeight:700, textTransform:"uppercase" }}>
              {r.status}
            </span>
          </div>
        </div>
      ))}
    </Card>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// New run form
// ─────────────────────────────────────────────────────────────────────────────
const DEMO_PRESETS = [
  { drug:"Aspirin",     target:"COX-2",   disease:"Inflammation" },
  { drug:"Ibuprofen",   target:"COX-2",   disease:"Inflammation" },
  { drug:"Imatinib",    target:"BCR-ABL", disease:"CML" },
  { drug:"Osimertinib", target:"EGFR",    disease:"NSCLC" },
];

function NewRunForm({ onStart, loading }) {
  const [form, setForm] = useState({ drug_name:"", target_protein:"", disease:"NSCLC" });
  const set = (k,v) => setForm(p => ({ ...p, [k]:v }));
  const handle = (e) => { e.preventDefault(); onStart(form); };
  return (
    <Card glow>
      <div style={{ fontSize:14, fontWeight:700, color:C.cyan, marginBottom:14 }}>
        🚀 Start New Discovery
      </div>
      {/* Demo presets */}
      <div style={{ marginBottom:12 }}>
        <div style={{ fontSize:10, color:C.muted, marginBottom:6 }}>Quick presets:</div>
        <div style={{ display:"flex", gap:6, flexWrap:"wrap" }}>
          {DEMO_PRESETS.map(p => (
            <button key={p.drug} onClick={() => setForm({ drug_name:p.drug, target_protein:p.target, disease:p.disease })}
              style={{ fontSize:10, padding:"4px 10px", borderRadius:6, border:`1px solid ${C.dim}`,
                background:"rgba(0,229,255,0.05)", color:C.cyan, cursor:"pointer" }}>
              {p.drug} → {p.target}
            </button>
          ))}
        </div>
      </div>
      <form onSubmit={handle}>
        {[
          ["drug_name",      "Reference Drug",     "e.g. Osimertinib"],
          ["target_protein", "Target Protein",     "e.g. EGFR"],
          ["disease",        "Disease Area",       "e.g. NSCLC"],
        ].map(([k,label,ph]) => (
          <div key={k} style={{ marginBottom:10 }}>
            <label style={{ fontSize:10, color:C.muted, display:"block", marginBottom:4 }}>{label}</label>
            <input value={form[k]} onChange={e=>set(k,e.target.value)} placeholder={ph}
              style={{ width:"100%", background:"rgba(255,255,255,0.06)", border:`1px solid ${C.dim}`,
                borderRadius:8, padding:"8px 12px", color:C.text, fontSize:12, outline:"none" }}/>
          </div>
        ))}
        <button type="submit" disabled={loading || !form.drug_name || !form.target_protein}
          style={{ width:"100%", padding:"12px", borderRadius:10, border:"none",
            background: loading ? "rgba(0,229,255,0.2)" : `linear-gradient(135deg, ${C.cyan}, ${C.purple})`,
            color: loading ? C.muted : "#000", fontWeight:800, fontSize:13, cursor: loading?"wait":"pointer",
            transition:"all 0.3s", boxShadow: loading?"none":`0 0 20px rgba(0,229,255,0.3)` }}>
          {loading ? "🔄 Pipeline Running..." : "⚡ Launch Pipeline"}
        </button>
      </form>
    </Card>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Loading screen
// ─────────────────────────────────────────────────────────────────────────────
function LoadingScreen({ stage }) {
  const stages = [
    "Initialising quantum circuits...",
    "Connecting to Neo4j knowledge graph...",
    "Loading GNN model checkpoints...",
    "Warming up RAG pipeline...",
    "Platform ready ✓",
  ];
  return (
    <div style={{ position:"fixed", inset:0, background:C.bg, display:"flex",
      flexDirection:"column", alignItems:"center", justifyContent:"center", zIndex:100 }}>
      <ParticleCanvas intensity={1.3}/>
      <div style={{ position:"relative", zIndex:1, textAlign:"center" }}>
        <div style={{ fontSize:44, marginBottom:18, animation:"float 2s ease-in-out infinite" }}>⚛️</div>
        <div className="eyebrow" style={{ marginBottom:10 }}>Broaden the search space</div>
        <div className="font-display gradient-text" style={{ fontSize:24, fontWeight:700, marginBottom:8 }}>
          Quantum Drug Discovery
        </div>
        <div style={{ color:C.muted, fontSize:12, marginBottom:32, letterSpacing:"0.02em" }}>Agentic AI Platform</div>
        <div style={{ width:280, height:2, background:"rgba(255,255,255,0.08)", borderRadius:1, margin:"0 auto 16px" }}>
          <div className="progress-bar" style={{ height:"100%", width:`${(stage/stages.length)*100}%`,
            borderRadius:1, transition:"width 0.6s ease" }}/>
        </div>
        <div style={{ fontSize:11, color:C.cyan }}>{stages[Math.min(stage, stages.length-1)]}</div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// AI Assistant
// ─────────────────────────────────────────────────────────────────────────────
function AIAssistant({ runData }) {
  const [open, setOpen] = useState(false);
  const [msg, setMsg]   = useState("");
  const [chat, setChat] = useState([]);
  const canned = [
    "What is the best candidate?",
    "Explain the docking score",
    "What does QAOA optimise?",
    "Why was this molecule selected?",
  ];
  const answer = (q) => {
    const candidates = runData?.top_candidates || runData?.final_candidates || [];
    const best = candidates[0];
    const answers = {
      "What is the best candidate?":
        best ? `Top candidate: ${best.smiles?.slice(0,40)}... with Vina docking score ${best.binding_score??best.binding_energy??'N/A'} kcal/mol and score ${best.overall_score??best.score??'N/A'}.`
             : "No candidates yet — run the pipeline first.",
      "Explain the docking score":
        "The Vina docking score is an empirical scoring-function estimate in kcal/mol. More negative scores rank better under the same docking setup; they are not measured binding affinities.",
      "What does QAOA optimise?":
        "QAOA (Quantum Approximate Optimisation Algorithm) solves the combinatorial problem of selecting the optimal subset of candidates by balancing screening scores and structural similarity under an exact candidate-count constraint.",
      "Why was this molecule selected?":
        best ? `This molecule scored ${best.overall_score??best.score??'N/A'} on the reported heuristic molecular ranking objective. This does not establish biological activity.`
             : "Run the pipeline to see candidate selection rationale.",
    };
    return answers[q] || "I can help explain docking scores, ADMET predictions, quantum results, and candidate selection. Ask me anything about your run!";
  };
  const send = (q) => {
    const text = q || msg;
    if (!text) return;
    setChat(p => [...p, { role:"user", text }, { role:"ai", text: answer(text) }]);
    setMsg("");
  };
  return (
    <>
      <button onClick={() => setOpen(p=>!p)} style={{
        position:"fixed", bottom:24, right:24, width:52, height:52, borderRadius:"50%",
        background:`linear-gradient(135deg, ${C.cyan}, ${C.purple})`, border:"none",
        fontSize:22, cursor:"pointer", zIndex:50,
        boxShadow:`0 4px 20px rgba(0,229,255,0.4)`,
        transition:"transform 0.2s", transform: open?"scale(1.1)":"scale(1)",
      }}>🤖</button>
      {open && (
        <div className="glass" style={{ position:"fixed", bottom:84, right:24, width:300,
          zIndex:50, overflow:"hidden" }}>
          <div style={{ padding:"12px 14px", borderBottom:`1px solid ${C.dim}`,
            fontSize:12, fontWeight:700, color:C.cyan }}>
            🤖 AI Assistant
          </div>
          <div style={{ height:220, overflowY:"auto", padding:12 }}>
            {!chat.length && (
              <div>
                <div style={{ fontSize:11, color:C.muted, marginBottom:8 }}>Quick questions:</div>
                {canned.map(q => (
                  <button key={q} onClick={() => send(q)} style={{
                    display:"block", width:"100%", textAlign:"left", marginBottom:6,
                    background:"rgba(0,229,255,0.06)", border:`1px solid ${C.dim}`,
                    borderRadius:8, padding:"6px 10px", color:C.text, fontSize:11, cursor:"pointer",
                  }}>{q}</button>
                ))}
              </div>
            )}
            {chat.map((m, i) => (
              <div key={i} style={{
                textAlign: m.role==="user"?"right":"left", marginBottom:8,
              }}>
                <span style={{ display:"inline-block", padding:"6px 10px", borderRadius:10, fontSize:11,
                  background: m.role==="user"?`${C.cyan}20`:"rgba(255,255,255,0.05)",
                  color: m.role==="user"?C.cyan:C.text, maxWidth:"90%" }}>
                  {m.text}
                </span>
              </div>
            ))}
          </div>
          <div style={{ padding:10, borderTop:`1px solid ${C.dim}`, display:"flex", gap:6 }}>
            <input value={msg} onChange={e=>setMsg(e.target.value)}
              onKeyDown={e=>e.key==="Enter"&&send()}
              placeholder="Ask about the results..."
              style={{ flex:1, background:"rgba(255,255,255,0.05)", border:`1px solid ${C.dim}`,
                borderRadius:8, padding:"6px 10px", color:C.text, fontSize:11, outline:"none" }}/>
            <button onClick={()=>send()} style={{ background:C.cyan, border:"none", borderRadius:8,
              width:32, fontSize:14, cursor:"pointer" }}>→</button>
          </div>
        </div>
      )}
    </>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Nav
// ─────────────────────────────────────────────────────────────────────────────
const NAV = [
  { id:"dashboard",  icon:"🏠", label:"Dashboard"  },
  { id:"pipeline",   icon:"⚡", label:"Pipeline"   },
  { id:"molecules",  icon:"🔬", label:"Molecules"  },
  { id:"quantum",    icon:"⚛️", label:"Quantum"    },
  { id:"reports",    icon:"📄", label:"Reports"    },
];

function Nav({ active, setActive, dark, toggleTheme }) {
  return (
    <div style={{ position:"fixed", left:0, top:0, bottom:0, width:72,
      background:"rgba(8,17,31,0.85)", backdropFilter:"blur(24px)",
      borderRight:`1px solid ${C.dim}`, display:"flex", flexDirection:"column",
      alignItems:"center", paddingTop:20, paddingBottom:18, zIndex:30, gap:6 }}>
      {/* Brand mark */}
      <div style={{
        width:38, height:38, borderRadius:"50%", display:"flex", alignItems:"center",
        justifyContent:"center", fontSize:19, marginBottom:22,
        background:`radial-gradient(circle, ${C.cyan}22, transparent 70%)`,
        border:`1px solid ${C.cyan}40`, boxShadow:`0 0 18px ${C.cyan}30`,
      }}>⚛️</div>

      {NAV.map(n => {
        const isActive = active === n.id;
        return (
          <button key={n.id} onClick={() => setActive(n.id)} className="nav-item" style={{
            width:56, height:44, borderRadius:12, border:"none", position:"relative",
            background: isActive ? `${C.cyan}16` : "transparent",
            cursor:"pointer", transition:"all 0.25s ease",
            display:"flex", alignItems:"center", justifyContent:"center",
          }}>
            {isActive && (
              <span style={{ position:"absolute", left:-13, top:"50%", transform:"translateY(-50%)",
                width:3, height:20, borderRadius:2,
                background:`linear-gradient(180deg, ${C.cyan}, ${C.purple})`,
                boxShadow:`0 0 8px ${C.cyan}` }} />
            )}
            <span style={{ fontSize:18, filter: isActive ? "none" : "grayscale(0.15) opacity(0.75)" }}>{n.icon}</span>
            <span className="nav-tooltip" style={{
              position:"absolute", left:"calc(100% + 10px)", top:"50%", transform:"translateY(-50%)",
              background:"rgba(8,17,31,0.96)", border:`1px solid ${C.dim}`, borderRadius:8,
              padding:"5px 10px", fontSize:10.5, fontWeight:700, letterSpacing:"0.14em",
              textTransform:"uppercase", color:C.cyan, whiteSpace:"nowrap",
              opacity:0, pointerEvents:"none", transition:"opacity 0.15s ease, transform 0.15s ease" }}>
              {n.label}
            </span>
          </button>
        );
      })}
      <div style={{ flex:1 }}/>
      <button title={dark?"Light mode":"Dark mode"} onClick={toggleTheme} style={{
        width:40, height:40, borderRadius:12, border:`1px solid ${C.dim}`,
        background:"transparent", fontSize:15, cursor:"pointer", color:C.muted,
        transition:"all 0.2s",
      }}>{dark ? "☀️" : "🌙"}</button>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Main App
// ─────────────────────────────────────────────────────────────────────────────
export default function App() {
  const [dark, setDark]       = useState(true);
  const [tab,  setTab]        = useState("dashboard");
  const [health, setHealth]   = useState({});
  const [runs,   setRuns]     = useState([]);
  const [active, setActive]   = useState(null);   // current run data
  const [logs,   setLogs]     = useState([]);
  const [loading, setLoading] = useState(false);
  const [initStage, setInit]  = useState(0);
  const wsRef = useRef(null);
  useEffect(() => () => wsRef.current?.close?.(), []);

  // Boot sequence
  useEffect(() => {
    let s = 0;
    const t = setInterval(() => { s++; setInit(s); if (s >= 4) clearInterval(t); }, 600);
    api.health().then(h => setHealth(h.services || {})).catch(() => {});
    api.listRuns().then(r => setRuns(r||[])).catch(() => {});
    return () => clearInterval(t);
  }, []);

  const loadRun = useCallback(async (id) => {
    try {
      const data = await api.getRun(id);
      setActive(data);
      setLogs(data.agent_logs || data.recent_logs || []);
      setTab("pipeline");
    } catch(e) {}
  }, []);

  const subscribeWS = useCallback((runId) => {
    if (wsRef.current) wsRef.current.close();
    const ws = createWS(runId);
    ws.onmessage = (e) => {
      try {
        const ev = JSON.parse(e.data);
        if (ev.type === "layer" || ev.type === "status" || ev.type === "completed" || ev.type === "error") {
          loadRun(runId);
        }
        if (ev.type === "log" || ev.agent) {
          setLogs(p => [...p, ev]);
        }
      } catch(err) {}
    };
    ws.onclose = () => {};
    wsRef.current = ws;
  }, [loadRun]);

  const startRun = async (form) => {
    setLoading(true);
    setLogs([]);
    try {
      const r = await api.startRun(form);
      subscribeWS(r.run_id);
      await loadRun(r.run_id);
      api.listRuns().then(rs => setRuns(rs||[]));
      setTab("pipeline");
    } catch(e) { alert(`Failed to start: ${e.message}`); }
    finally { setLoading(false); }
  };

  if (initStage < 4) return <LoadingScreen stage={initStage}/>;

  const run = active;
  const candidates = run?.top_candidates || run?.final_candidates || [];
  const currentAgent = run?.current_agent?.replace("_done","").replace("_failed","") || "planner";
  const pct = Math.round(((AGENTS.findIndex(a=>a.id===currentAgent)+1)/AGENTS.length)*100) || 0;
  const allLogs = [...(run?.agent_logs||[]), ...logs].filter((l,i,a)=>
    a.findIndex(x=>(x.ts===l.ts&&x.msg===l.msg))===i
  );

  const VIEWS = {
    dashboard: (
      <div>
        {/* Hero */}
        <Card glow className="animate-fade-up" style={{ textAlign:"center", padding:"40px 26px 30px",
          background:`radial-gradient(ellipse at 50% 0%, rgba(0,229,255,0.09), transparent 60%), linear-gradient(135deg, rgba(0,229,255,0.05), rgba(139,92,246,0.05))`,
          position:"relative", overflow:"hidden" }}>
          <div className="eyebrow" style={{ marginBottom:14 }}>Autonomous Discovery Pipeline</div>
          <h1 className="font-display gradient-text" style={{ fontSize:30, lineHeight:1.08, fontWeight:700, marginBottom:10 }}>
            Quantum‑AI Drug<br/>Discovery
          </h1>
          <div className="hairline" style={{ width:56, margin:"0 auto 16px" }}/>
          <p style={{ fontSize:12, color:C.muted, marginBottom:20, lineHeight:1.7, maxWidth:340, marginLeft:"auto", marginRight:"auto" }}>
            An 8‑agent pipeline uniting graph neural networks, a live knowledge graph,
            VQE / QAOA quantum optimisation, and SHAP‑explained candidate selection.
          </p>
          <HealthBar services={health}/>
        </Card>
        {/* Metrics */}
        <div style={{ display:"flex", gap:10, flexWrap:"wrap", marginBottom:16 }}>
          <MetricCard label="Total Runs"   value={runs.length}                          icon="🔁" color={C.cyan}/>
          <MetricCard label="Completed"    value={runs.filter(r=>r.status==="completed").length} icon="✅" color={C.green}/>
          <MetricCard label="Running"      value={runs.filter(r=>r.status==="running").length}   icon="⚡" color={C.amber}/>
          <MetricCard label="Best docking score"      value={candidates[0]?.binding_score!=null?`${candidates[0].binding_score} kcal/mol`:"—"} icon="🎯" color={C.purple}/>
        </div>
        <NewRunForm onStart={startRun} loading={loading}/>
        <RunHistory runs={runs.slice(0,8)} onSelect={loadRun}/>
      </div>
    ),
    pipeline: (
      <div>
        {run ? (
          <>
            {/* Progress header */}
            <Card style={{ display:"flex", alignItems:"center", gap:16, padding:"16px 20px",
              background:`linear-gradient(135deg, rgba(0,229,255,0.06), rgba(139,92,246,0.06))` }}>
              <CircularProgress pct={pct} label={currentAgent}/>
              <div style={{ flex:1 }}>
                <div style={{ fontSize:14, fontWeight:800, marginBottom:2 }}>
                  {run.drug_name || run.drug} → {run.target_protein || run.target}
                </div>
                <div style={{ fontSize:11, color:C.muted, marginBottom:6 }}>{run.disease}</div>
                <div style={{ display:"flex", gap:8, flexWrap:"wrap" }}>
                  <span style={{ fontSize:10, padding:"2px 8px", borderRadius:6,
                    background:`${run.status==="completed"?C.green:run.status==="running"?C.cyan:C.red}20`,
                    color:run.status==="completed"?C.green:run.status==="running"?C.cyan:C.red }}>
                    {run.status?.toUpperCase()}
                  </span>
                  <span style={{ fontSize:10, color:C.muted }}>ID: {run.run_id?.slice(0,12)}...</span>
                </div>
              </div>
            </Card>
            <AgentPipeline currentAgent={currentAgent} logs={allLogs}/>
            <LiveLogs logs={allLogs}/>
            {/* Metrics */}
            <div style={{ display:"flex", gap:10, flexWrap:"wrap", marginBottom:16 }}>
              <MetricCard label="Screened"   value={run.total_screened||0}        icon="🔬" color={C.cyan}  sub="molecules"/>
              <MetricCard label="Optimized"  value={run.total_optimized||0}       icon="⚡" color={C.amber} sub="structures"/>
              <MetricCard label="Candidates" value={candidates.length}             icon="🎯" color={C.green} sub="top results"/>
              <MetricCard label="Papers"     value={run.pubmed_count||run.pubmed_count||0} icon="📚" color={C.purple} sub="PubMed"/>
            </div>
            <ExecutionTimeline logs={allLogs}/>
            {candidates.length > 0 && (
              <Card>
                <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:12 }}>
                  🏆 Top Candidates
                </div>
                {candidates.slice(0,5).map((c,i) => (
                  <CandidateCard key={i} c={c} rank={i+1}/>
                ))}
              </Card>
            )}
          </>
        ) : (
          <Card style={{ textAlign:"center", padding:40 }}>
            <div style={{ fontSize:32, marginBottom:12 }}>⚡</div>
            <div style={{ color:C.muted, fontSize:13 }}>
              No active run. Start a discovery or select from history.
            </div>
            <button onClick={()=>setTab("dashboard")} style={{
              marginTop:16, padding:"8px 20px", background:`${C.cyan}20`,
              border:`1px solid ${C.cyan}40`, borderRadius:8, color:C.cyan, cursor:"pointer", fontSize:12,
            }}>Go to Dashboard</button>
          </Card>
        )}
      </div>
    ),
    molecules: (
      <div>
        <Card>
          <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:12 }}>🔬 Molecule Explorer</div>
          {candidates.length ? candidates.map((c,i)=><CandidateCard key={i} c={c} rank={i+1}/>) :
            <div style={{color:C.muted,textAlign:"center",padding:40,fontSize:12}}>
              Complete a pipeline run to explore candidates.
            </div>}
        </Card>
      </div>
    ),
    quantum: (
      <div>
        <Card>
          <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:12 }}>⚛️ Quantum Results</div>
          <div style={{ display:"flex", gap:10, flexWrap:"wrap", marginBottom:14 }}>
            <MetricCard label="Execution" value="Simulation" icon="💻" color={C.cyan}/>
            <MetricCard label="VQE objective" value="Surrogate" icon="⚛️" color={C.amber}/>
          </div>
          <div style={{ color:C.muted, fontSize:12, lineHeight:1.7 }}>
            <p>VQE evaluates a dimensionless descriptor Hamiltonian, not physical binding energy.</p>
            <p>QAOA simulates candidate selection using screening scores and molecular similarity.</p>
            <p>Actual execution method, convergence and fallback status are available when the run returns typed diagnostics. No quantum advantage is implied.</p>
          </div>
          {run?.optimization_result?.strategy_used && (
            <div style={{ marginTop:14, padding:12, background:"rgba(0,229,255,0.06)",
              borderRadius:10, border:`1px solid ${C.dim}` }}>
              <div style={{ fontSize:11, fontWeight:700, color:C.cyan, marginBottom:6 }}>
                Molecular Optimization
              </div>
              <div style={{ fontSize:11, color:C.muted, lineHeight:1.7 }}>
                Strategy: <span style={{color:C.text}}>{run.optimization_result.strategy_used}</span><br/>
                Structures evaluated: <span style={{color:C.text}}>{run.optimization_result.n_evaluated}</span><br/>
                Improvement: <span style={{color:C.green}}>{run.optimization_result.improvement > 0 ? "+" : ""}{run.optimization_result.improvement?.toFixed(4)}</span>
              </div>
            </div>
          )}
        </Card>
      </div>
    ),
    reports: (
      <div>
        <Card>
          <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:12 }}>📄 Reports</div>
          {run?.report ? (
            <div>
              <div style={{ padding:14, background:"rgba(0,229,255,0.04)",
                borderRadius:10, border:`1px solid ${C.dim}`, marginBottom:12 }}>
                <div style={{ fontSize:11, color:C.muted, marginBottom:8 }}>Executive Summary</div>
                <div style={{ fontSize:12, color:C.text, lineHeight:1.7 }}>
                  {run.report.llm_report?.slice(0,600) || "Report generated."}
                  {run.report.llm_report?.length > 600 && "..."}
                </div>
              </div>
              <div style={{ display:"flex", gap:8 }}>
                <button onClick={() => api.reports.download(run.run_id, "pdf").catch(e => window.alert(e.message))}
                  style={{ flex:1, textAlign:"center", padding:10, background:`${C.red}20`,
                    border:`1px solid ${C.red}40`, borderRadius:8, color:C.red,
                    textDecoration:"none", fontSize:12, fontWeight:700 }}>
                  ⬇ Download PDF
                </button>
                <button onClick={() => api.reports.download(run.run_id, "docx").catch(e => window.alert(e.message))}
                  style={{ flex:1, textAlign:"center", padding:10, background:`${C.cyan}20`,
                    border:`1px solid ${C.cyan}40`, borderRadius:8, color:C.cyan,
                    textDecoration:"none", fontSize:12, fontWeight:700 }}>
                  ⬇ Download DOCX
                </button>
              </div>
            </div>
          ) : (
            <div style={{ color:C.muted, textAlign:"center", padding:40, fontSize:12 }}>
              Complete a pipeline run to generate a report.
            </div>
          )}
        </Card>
      </div>
    ),
  };

  return (
    <ThemeCtx.Provider value={{ dark, toggle: ()=>setDark(p=>!p) }}>
      <div style={{ background: dark ? C.bg : "#f0f4ff", minHeight:"100vh",
        color: dark ? C.text : "#1e293b", transition:"background 0.3s" }}>
        <ParticleCanvas/>
        <Nav active={tab} setActive={setTab} dark={dark} toggleTheme={()=>setDark(p=>!p)}/>
        <main style={{ marginLeft:72, padding:"28px 20px 40px", maxWidth:800, position:"relative", zIndex:1 }}>
          <div className="animate-slide-in" key={tab}>
            {VIEWS[tab] || VIEWS.dashboard}
          </div>
        </main>
        <AIAssistant runData={run}/>
      </div>
    </ThemeCtx.Provider>
  );
}
