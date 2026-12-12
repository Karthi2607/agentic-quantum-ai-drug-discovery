/**
 * SHAPExplainer.jsx
 * Layer 7 – SHAP feature importance waterfall chart.
 * Fetches SHAP values from /api/molecule/explain and renders them
 * as a colour-coded horizontal bar chart.
 */
import { useState, useEffect } from "react";
import { molecules as moleculesApi } from "../api/client.js";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid,
         Tooltip, Cell, ResponsiveContainer, ReferenceLine } from "recharts";
import { Loader2, HelpCircle } from "lucide-react";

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

const FEATURE_LABELS = {
  MolWt:             "Mol. Weight",
  MolLogP:           "LogP",
  NumHDonors:        "H-Bond Donors",
  NumHAcceptors:     "H-Bond Acceptors",
  TPSA:              "Polar Surface Area",
  NumRotatableBonds: "Rotatable Bonds",
  RingCount:         "Ring Count",
  NumAromaticRings:  "Aromatic Rings",
  FractionCSP3:      "Frac. sp3 Carbon",
  MaxPartialCharge:  "Max Partial Charge",
};

function CustomTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div style={{
      background: C.panel, border: `1px solid ${C.border}`,
      borderRadius: 8, padding: "10px 14px", fontSize: 12,
    }}>
      <div style={{ color: C.white, fontWeight: 700, marginBottom: 4 }}>{d.label}</div>
      <div style={{ color: C.muted }}>Feature value: <span style={{ color: C.cyan }}>{d.value?.toFixed(3)}</span></div>
      <div style={{ color: C.muted }}>SHAP impact: <span style={{ color: d.shap >= 0 ? C.emerald : C.rose }}>{d.shap >= 0 ? "+" : ""}{d.shap?.toFixed(4)}</span></div>
      <div style={{ color: C.muted, fontSize: 10, marginTop: 4 }}>
        {d.shap >= 0 ? "↑ Increases" : "↓ Decreases"} predicted activity
      </div>
    </div>
  );
}

export default function SHAPExplainer({ smiles }) {
  const [data,    setData]    = useState(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState(null);

  useEffect(() => {
    if (!smiles) { setData(null); return; }
    setLoading(true);
    setError(null);

    moleculesApi.explain(smiles)
      .then(json => { setData(json); setLoading(false); })
      .catch(e   => { setError(String(e)); setLoading(false); });
  }, [smiles]);

  if (!smiles) {
    return (
      <div style={{ color: C.muted, fontSize: 12, textAlign: "center", padding: 24 }}>
        Select a molecule to see SHAP feature importance
      </div>
    );
  }

  if (loading) {
    return (
      <div style={{ display: "flex", justifyContent: "center", padding: 32 }}>
        <Loader2 size={24} color={C.cyan} className="spin" />
      </div>
    );
  }

  if (error) {
    return (
      <div style={{ color: C.rose, fontSize: 12, padding: 16 }}>
        ⚠️ SHAP error: {error}
      </div>
    );
  }

  if (!data) return null;

  // Build chart data from SHAP values — sorted by absolute impact
  // Backend returns:
// features:   { MolWt: 180.16, MolLogP: 1.31, ... }
// shap_values:{ MolWt: 15.4808, MolLogP: -2.4042, ... }
//
// Normalize those two maps into the structure used by the chart.
const featureValues = data.features || {};
const shapValues = data.shap_values || {};

const chartData = Object.entries(shapValues)
  .map(([feat, shap]) => ({
    feature: feat,
    label: FEATURE_LABELS[feat] || feat,
    value: Number(featureValues[feat]),
    shap: Number(shap),
    absShap: Math.abs(Number(shap)),
  }))
  .filter(d => Number.isFinite(d.shap))
  .sort((a, b) => b.absShap - a.absShap);

const prediction =
  data.prediction !== undefined && data.prediction !== null
    ? Number(data.prediction)
    : null;

const maxAbs = Math.max(
  ...chartData.map(d => d.absShap),
  0.001
);
  

  return (
    <div>
      {/* Prediction badge */}
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 14 }}>
        <div style={{
          background: `${C.violet}20`, border: `1px solid ${C.violet}40`,
          borderRadius: 8, padding: "6px 14px",
          fontSize: 13, color: C.violet, fontFamily: "monospace",
        }}>
          Predicted Score: <strong>{prediction?.toFixed(3)}</strong>
        </div>
        <div style={{ fontSize: 11, color: C.muted }}>
          (SHAP sum = base value + feature contributions)
        </div>
      </div>

      {/* SHAP waterfall bar chart */}
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={chartData} layout="vertical" margin={{ left: 0, right: 24, top: 4, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={C.border} horizontal={false} />
          <XAxis type="number" domain={[-maxAbs * 1.1, maxAbs * 1.1]}
                 tick={{ fill: C.muted, fontSize: 10 }}
                 label={{ value: "SHAP value (impact on prediction)", position: "insideBottom",
                          fill: C.muted, fontSize: 10, dy: 8 }} />
          <YAxis type="category" dataKey="label" width={130}
                 tick={{ fill: C.text, fontSize: 11 }} />
          <ReferenceLine x={0} stroke={C.border} strokeWidth={1.5} />
          <Tooltip content={<CustomTooltip />} />
          <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
            {chartData.map((d, i) => (
              <Cell key={i} fill={d.shap >= 0 ? C.emerald : C.rose} fillOpacity={0.75} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      {/* Feature value table */}
      <div style={{ marginTop: 12, fontSize: 11, color: C.muted }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "3px 12px",
                      fontFamily: "monospace" }}>
          <span style={{ color: C.white, fontWeight: 600 }}>Feature</span>
          <span style={{ color: C.white, fontWeight: 600 }}>Value</span>
          <span style={{ color: C.white, fontWeight: 600 }}>SHAP</span>
          {chartData.slice(0, 6).flatMap(d => [
            <span key={`${d.feature}-l`}>{d.label}</span>,
            <span key={`${d.feature}-v`} style={{ color: C.cyan }}>{d.value?.toFixed(2)}</span>,
            <span key={`${d.feature}-s`} style={{ color: d.shap >= 0 ? C.emerald : C.rose }}>
              {d.shap >= 0 ? "+" : ""}{d.shap?.toFixed(4)}
            </span>,
          ])}
        </div>
      </div>
    </div>
  );
}
