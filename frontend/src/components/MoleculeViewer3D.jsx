/**
 * MoleculeViewer3D.jsx
 * Layer 8 – 3D molecular visualisation using locally hosted 3Dmol.js.
 * Renders independent SDF conformers obtained from the backend.
 */
import { useLayoutEffect, useRef, useState } from "react";
import {viewportSize,watchViewport,disposeViewer} from "./viewerLifecycle.mjs";
import { molecules as moleculesApi } from "../api/client.js";
import { Loader2, RotateCcw, Maximize2, Download } from "lucide-react";

const C = {
  bg:      "#060d1a",
  panel:   "#121f35",
  border:  "#1e3050",
  cyan:    "#00d4ff",
  muted:   "#4a6080",
  white:   "#f0f6ff",
};

// Style presets for 3Dmol
const STYLES = {
  stick:   { stick:    { radius: 0.15, colorscheme: "Jmol" } },
  sphere:  { sphere:   { scale: 0.4,   colorscheme: "Jmol" } },
  cartoon: { cartoon:  { color: "spectrum" } },
  surface: { stick: { radius: 0.1 }, surface: { opacity: 0.7, colorscheme: "Jmol" } },
};

const STYLE_LABELS = ["stick", "sphere", "surface"];

export default function MoleculeViewer3D({ smiles, pdbUrl, width = "100%", height = 320 }) {
  const viewerRef  = useRef(null);
  const containerRef = useRef(null);
  const [style,   setStyle]   = useState("stick");
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState(null);

  const styleRef=useRef(style), loop=useRef(null);
  useLayoutEffect(()=>{styleRef.current=style;loop.current?.invalidate();},[style]);
  useLayoutEffect(()=>{
    const container=containerRef.current;
    if(!container||(!smiles&&!pdbUrl)){setLoading(false);setError(null);return;}
    let active=true, viewer, payload, failed=false;
    const ac=new AbortController();
    setLoading(true);setError(null);
    const fail=e=>{if(active){failed=true;setError(e.message||'Could not render molecule in 3D.');setLoading(false);}};
    const watcher=watchViewport(container,({changed,resized})=>{
      if(!active||failed||!payload)return;
      if(!viewer){
        if(!window.$3Dmol?.createViewer)throw new Error('Local 3Dmol.js is unavailable.');
        viewer=window.$3Dmol.createViewer(container,{backgroundColor:C.bg,antialias:true});
        viewerRef.current=viewer;
        const model=viewer.addModel(payload.text,payload.format);
        if(!model.selectedAtoms({}).length)throw new Error('No atoms in conformer data.');
        viewer.setStyle({},STYLES[styleRef.current]);viewer.zoomTo();viewer.render();setLoading(false);
      }else{
        if(resized)viewer.resize();
        if(changed){viewer.setStyle({},STYLES[styleRef.current]);viewer.render();}
      }
    },fail);
    loop.current=watcher;
    async function load(){
      try{
        let data;
        if(pdbUrl){const r=await fetch(pdbUrl,{signal:ac.signal});if(!r.ok)throw new Error(`PDB load failed (${r.status})`);data={text:await r.text(),format:'pdb'};}
        else{const r=await moleculesApi.toSdf(smiles);if(typeof r?.sdf!=='string'||!r.sdf.trim())throw new Error('Independent SDF conformer unavailable.');data={text:r.sdf,format:'sdf'};}
        if(!active)return;
        payload=data;watcher.invalidate();
      }catch(e){if(active)fail(e);}
    }
    load();
    return()=>{
      active=false;ac.abort();watcher.dispose();loop.current=null;viewerRef.current=null;
      try{disposeViewer(viewer,container)}catch(e){console.warn('3D viewer cleanup failed',e)}
    };
  },[smiles,pdbUrl]);
  const handleReset=()=>{const viewer=viewerRef.current;if(viewer&&viewportSize(containerRef.current)){viewer.zoomTo();viewer.render();}};

  const handleFullscreen = () => {
    if (containerRef.current) {
      containerRef.current.requestFullscreen?.();
    }
  };

  return (
    <div style={{ background: C.panel, borderRadius: 12, overflow: "hidden",
                  border: `1px solid ${C.border}` }}>

      {/* Toolbar */}
      <div style={{
        display: "flex", alignItems: "center", justifyContent: "space-between",
        padding: "8px 12px", borderBottom: `1px solid ${C.border}`,
        background: C.bg,
      }}>
        <div style={{ display: "flex", gap: 4 }}>
          {STYLE_LABELS.map(s => (
            <button key={s} onClick={() => setStyle(s)} style={{
              padding:    "3px 10px", borderRadius: 6, fontSize: 11,
              border:     `1px solid ${s === style ? C.cyan : C.border}`,
              background: s === style ? `${C.cyan}18` : "transparent",
              color:      s === style ? C.cyan : C.muted,
              cursor:     "pointer", fontFamily: "monospace",
              transition: "all 0.15s",
            }}>{s}</button>
          ))}
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button onClick={handleReset} title="Reset view" style={{
            background: "transparent", border: "none", color: C.muted,
            cursor: "pointer", padding: 4,
          }}><RotateCcw size={14} /></button>
          <button onClick={handleFullscreen} title="Fullscreen" style={{
            background: "transparent", border: "none", color: C.muted,
            cursor: "pointer", padding: 4,
          }}><Maximize2 size={14} /></button>
        </div>
      </div>

      {/* 3D Viewport */}
      <div style={{ position: "relative", width, height }}>
        {loading && (
          <div style={{
            position: "absolute", inset: 0, display: "flex",
            alignItems: "center", justifyContent: "center",
            background: C.bg, zIndex: 10,
          }}>
            <Loader2 size={28} color={C.cyan} className="spin" />
          </div>
        )}
        {error && (
          <div style={{
            position: "absolute", inset: 0, display: "flex", flexDirection: "column",
            alignItems: "center", justifyContent: "center",
            background: C.bg, color: C.muted, fontSize: 12, padding: 20, textAlign: "center",
          }}>
            <span style={{ marginBottom: 8 }}>⚠️ {error}</span>
            {smiles && (
              <code style={{ fontSize: 10, color: C.cyan, wordBreak: "break-all" }}>{smiles}</code>
            )}
          </div>
        )}
        {!smiles && !pdbUrl && !loading && (
          <div style={{
            position: "absolute", inset: 0, display: "flex",
            alignItems: "center", justifyContent: "center",
            background: C.bg, color: C.muted, fontSize: 12,
          }}>
            Select a molecule to visualise in 3D
          </div>
        )}
        <div ref={containerRef} style={{ width: "100%", height: "100%" }} />
      </div>

      {/* SMILES label */}
      {smiles && (
        <div style={{
          padding: "6px 12px", background: C.bg,
          borderTop: `1px solid ${C.border}`,
          fontFamily: "monospace", fontSize: 10, color: C.muted,
          wordBreak: "break-all",
        }}>
          {smiles.length > 80 ? smiles.slice(0, 80) + "…" : smiles}
        </div>
      )}
    </div>
  );
}
