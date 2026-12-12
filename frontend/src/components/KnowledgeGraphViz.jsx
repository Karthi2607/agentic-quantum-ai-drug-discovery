/**
 * KnowledgeGraphViz.jsx
 * Layer 2 – Interactive D3 force-directed graph for the Neo4j knowledge graph.
 * Nodes: Drug (cyan), Protein (violet), Disease (rose), Gene (amber).
 * Edges: TARGETS, TREATS, ASSOCIATED_WITH, ENCODES.
 */
import { useEffect, useRef, useState, useCallback } from "react";
import * as d3 from "d3";
import { Network, RefreshCw, ZoomIn, ZoomOut, Maximize2 } from "lucide-react";
import { graph as graphApi } from "../api/client.js";

const C = {
  bg:      "#060d1a",
  panel:   "#121f35",
  border:  "#1e3050",
  cyan:    "#00d4ff",
  violet:  "#9b6dff",
  emerald: "#00e5a0",
  rose:    "#ff4d6d",
  amber:   "#ffb300",
  muted:   "#4a6080",
  white:   "#f0f6ff",
  text:    "#cdd9f0",
};

const NODE_COLORS = {
  Drug:    C.cyan,
  Protein: C.violet,
  Disease: C.rose,
  Gene:    C.amber,
};

const EDGE_COLORS = {
  TARGETS:          C.cyan,
  TREATS:           C.emerald,
  ASSOCIATED_WITH:  C.rose,
  ENCODES:          C.amber,
};

// ── Mock / Demo data (replace with /api/graph/stats + real Neo4j query) ───────
function buildDemoGraph(drugName = "Aspirin", disease = "Inflammation") {
  const nodes = [
    { id: "drug_1",    label: drugName,           type: "Drug",    size: 14 },
    { id: "prot_1",    label: "COX-2 (PTGS2)",    type: "Protein", size: 10 },
    { id: "prot_2",    label: "COX-1 (PTGS1)",    type: "Protein", size: 10 },
    { id: "gene_1",    label: "PTGS2",             type: "Gene",    size: 8  },
    { id: "gene_2",    label: "PTGS1",             type: "Gene",    size: 8  },
    { id: "dis_1",     label: disease,             type: "Disease", size: 13 },
    { id: "dis_2",     label: "Pain",              type: "Disease", size: 11 },
    { id: "dis_3",     label: "Fever",             type: "Disease", size: 11 },
    { id: "drug_2",    label: "Ibuprofen",         type: "Drug",    size: 10 },
    { id: "drug_3",    label: "Celecoxib",         type: "Drug",    size: 10 },
  ];
  const links = [
    { source: "drug_1",  target: "prot_1", label: "TARGETS" },
    { source: "drug_1",  target: "prot_2", label: "TARGETS" },
    { source: "drug_2",  target: "prot_1", label: "TARGETS" },
    { source: "drug_2",  target: "prot_2", label: "TARGETS" },
    { source: "drug_3",  target: "prot_1", label: "TARGETS" },
    { source: "gene_1",  target: "prot_1", label: "ENCODES" },
    { source: "gene_2",  target: "prot_2", label: "ENCODES" },
    { source: "prot_1",  target: "dis_1",  label: "ASSOCIATED_WITH" },
    { source: "prot_1",  target: "dis_2",  label: "ASSOCIATED_WITH" },
    { source: "prot_2",  target: "dis_3",  label: "ASSOCIATED_WITH" },
    { source: "drug_1",  target: "dis_1",  label: "TREATS" },
    { source: "drug_1",  target: "dis_2",  label: "TREATS" },
    { source: "drug_1",  target: "dis_3",  label: "TREATS" },
    { source: "drug_2",  target: "dis_1",  label: "TREATS" },
    { source: "drug_3",  target: "dis_1",  label: "TREATS" },
  ];
  return { nodes, links };
}

// ── D3 Graph ──────────────────────────────────────────────────────────────────
function useD3Graph(svgRef, graphData, width, height) {
  useEffect(() => {
    if (!svgRef.current || !graphData?.nodes?.length) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const g = svg.append("g");

    // Zoom behaviour
    const zoom = d3.zoom()
      .scaleExtent([0.3, 3])
      .on("zoom", e => g.attr("transform", e.transform));
    svg.call(zoom);

    // Arrow markers for each edge type
    const defs = svg.append("defs");
    Object.entries(EDGE_COLORS).forEach(([rel, color]) => {
      defs.append("marker")
        .attr("id",         `arrow-${rel}`)
        .attr("viewBox",    "0 -5 10 10")
        .attr("refX",       22)
        .attr("refY",       0)
        .attr("markerWidth",  6)
        .attr("markerHeight", 6)
        .attr("orient",     "auto")
        .append("path")
        .attr("d", "M0,-5L10,0L0,5")
        .attr("fill", color)
        .attr("fill-opacity", 0.7);
    });

    // Force simulation
    const sim = d3.forceSimulation(graphData.nodes)
      .force("link",   d3.forceLink(graphData.links).id(d => d.id).distance(90))
      .force("charge", d3.forceManyBody().strength(-220))
      .force("center", d3.forceCenter(width / 2, height / 2))
      .force("x",      d3.forceX(width  / 2).strength(0.04))
      .force("y",      d3.forceY(height / 2).strength(0.04))
      .force("collide",d3.forceCollide(28));

    // Edges
    const link = g.append("g").selectAll("line")
      .data(graphData.links).enter().append("line")
      .attr("stroke",          d => EDGE_COLORS[d.label] || C.muted)
      .attr("stroke-opacity",  0.55)
      .attr("stroke-width",    1.5)
      .attr("marker-end",      d => `url(#arrow-${d.label})`);

    // Edge labels
    const edgeLabel = g.append("g").selectAll("text")
      .data(graphData.links).enter().append("text")
      .attr("font-size",   8)
      .attr("font-family", "monospace")
      .attr("fill",        d => EDGE_COLORS[d.label] || C.muted)
      .attr("text-anchor", "middle")
      .attr("opacity",     0.7)
      .text(d => d.label);

    // Node groups
    const node = g.append("g").selectAll("g")
      .data(graphData.nodes).enter().append("g")
      .call(d3.drag()
        .on("start", (event, d) => {
          if (!event.active) sim.alphaTarget(0.3).restart();
          d.fx = d.x; d.fy = d.y;
        })
        .on("drag", (event, d) => { d.fx = event.x; d.fy = event.y; })
        .on("end",  (event, d) => {
          if (!event.active) sim.alphaTarget(0);
          d.fx = null; d.fy = null;
        }));

    // Node circles
    node.append("circle")
      .attr("r",    d => d.size || 10)
      .attr("fill", d => `${NODE_COLORS[d.type] || C.muted}22`)
      .attr("stroke",        d => NODE_COLORS[d.type] || C.muted)
      .attr("stroke-width",  1.8)
      .style("cursor", "pointer")
      .on("mouseover", function(event, d) {
        d3.select(this)
          .attr("fill",   `${NODE_COLORS[d.type] || C.muted}44`)
          .attr("stroke-width", 2.5);
      })
      .on("mouseout", function(event, d) {
        d3.select(this)
          .attr("fill",   `${NODE_COLORS[d.type] || C.muted}22`)
          .attr("stroke-width", 1.8);
      });

    // Node type icon ring
    node.append("circle")
      .attr("r",    3)
      .attr("fill", d => NODE_COLORS[d.type] || C.muted)
      .attr("cx",   d => (d.size || 10) * 0.6)
      .attr("cy",   d => -(d.size || 10) * 0.6);

    // Node labels
    node.append("text")
      .attr("dy",          "0.35em")
      .attr("text-anchor", "middle")
      .attr("font-size",   9)
      .attr("font-family", "monospace")
      .attr("fill",        d => NODE_COLORS[d.type] || C.text)
      .attr("pointer-events", "none")
      .text(d => d.label.length > 14 ? d.label.slice(0, 13) + "…" : d.label);

    // Tick update
    sim.on("tick", () => {
      link
        .attr("x1", d => d.source.x)
        .attr("y1", d => d.source.y)
        .attr("x2", d => d.target.x)
        .attr("y2", d => d.target.y);

      edgeLabel
        .attr("x", d => (d.source.x + d.target.x) / 2)
        .attr("y", d => (d.source.y + d.target.y) / 2);

      node.attr("transform", d => `translate(${d.x},${d.y})`);
    });

    return () => sim.stop();
  }, [svgRef, graphData, width, height]);
}

// ── Main Component ────────────────────────────────────────────────────────────
export default function KnowledgeGraphViz({ drugName = "Aspirin", disease = "Inflammation" }) {
  const svgRef      = useRef(null);
  const containerRef = useRef(null);
  const [graphData, setGraphData] = useState(null);
  const [loading,   setLoading]   = useState(false);
  const [stats,     setStats]     = useState(null);
  const [selected,  setSelected]  = useState(null);
  const [dims,      setDims]      = useState({ w: 600, h: 380 });

  // Measure container
  useEffect(() => {
    if (!containerRef.current) return;
    const ro = new ResizeObserver(entries => {
      const { width, height } = entries[0].contentRect;
      setDims({ w: width, h: Math.max(height, 320) });
    });
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  const loadGraph = useCallback(async () => {
    setLoading(true);
    try {
      // Try live Neo4j stats
      try {
        const s = await graphApi.stats();
        if (!s.error) setStats(s);
      } catch (_) {}
    } catch (_) {}

    // Use demo graph (swap for real API when Neo4j is populated)
    setGraphData(buildDemoGraph(drugName, disease));
    setLoading(false);
  }, [drugName, disease]);

  useEffect(() => { loadGraph(); }, [loadGraph]);

  useD3Graph(svgRef, graphData, dims.w, dims.h);

  const legend = Object.entries(NODE_COLORS);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>

      {/* Stats bar */}
      {stats && !stats.error && (
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          {Object.entries(stats).map(([k, v]) => (
            <div key={k} style={{
              background: `${C.cyan}10`, border: `1px solid ${C.border}`,
              borderRadius: 8, padding: "5px 12px", fontSize: 11,
              fontFamily: "monospace",
            }}>
              <span style={{ color: C.muted }}>{k}: </span>
              <span style={{ color: C.cyan, fontWeight: 700 }}>{v.toLocaleString()}</span>
            </div>
          ))}
        </div>
      )}

      {/* Graph canvas */}
      <div ref={containerRef} style={{
        background:   C.bg,
        border:       `1px solid ${C.border}`,
        borderRadius: 12,
        position:     "relative",
        overflow:     "hidden",
        height:       380,
      }}>
        {loading && (
          <div style={{
            position: "absolute", inset: 0, display: "flex",
            alignItems: "center", justifyContent: "center",
            background: C.bg, zIndex: 5,
          }}>
            <RefreshCw size={24} color={C.cyan} className="spin" />
          </div>
        )}

        <svg ref={svgRef} width={dims.w} height={dims.h}
             style={{ display: "block" }} />

        {/* Controls */}
        <div style={{
          position: "absolute", top: 10, right: 10,
          display: "flex", flexDirection: "column", gap: 6,
        }}>
          {[
            { icon: RefreshCw, title: "Reload", action: loadGraph },
          ].map(({ icon: Icon, title, action }) => (
            <button key={title} onClick={action} title={title} style={{
              background: C.panel, border: `1px solid ${C.border}`,
              borderRadius: 6, padding: 6, cursor: "pointer",
              color: C.muted,
            }}>
              <Icon size={13} />
            </button>
          ))}
        </div>

        {/* Legend */}
        <div style={{
          position: "absolute", bottom: 10, left: 12,
          display: "flex", gap: 10, flexWrap: "wrap",
        }}>
          {legend.map(([type, color]) => (
            <div key={type} style={{
              display: "flex", alignItems: "center", gap: 5,
              fontSize: 10, fontFamily: "monospace", color: C.muted,
            }}>
              <div style={{
                width: 10, height: 10, borderRadius: "50%",
                border: `2px solid ${color}`, background: `${color}20`,
              }} />
              {type}
            </div>
          ))}
          <div style={{ fontSize: 10, color: C.muted, fontFamily: "monospace" }}>
            (drag nodes · scroll to zoom)
          </div>
        </div>
      </div>

      {/* Edge legend */}
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
        {Object.entries(EDGE_COLORS).map(([rel, color]) => (
          <div key={rel} style={{
            display: "flex", alignItems: "center", gap: 5,
            fontSize: 10, fontFamily: "monospace", color: C.muted,
          }}>
            <div style={{ width: 20, height: 2, background: color, opacity: 0.7 }} />
            {rel}
          </div>
        ))}
      </div>
    </div>
  );
}
