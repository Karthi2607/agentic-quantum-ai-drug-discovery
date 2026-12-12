import {managedPipelineSocket} from "./pipelineSocket.mjs";
import {browserSession} from "./sessionBrowser.mjs";
const BASE = import.meta.env?.VITE_API_URL || "http://localhost:8000";
export const authenticatedFetch = (path, init) => browserSession().request(path, init);
export const sessionId = () => browserSession().sessionId();
export const subscribeSession = fn => browserSession().subscribe(fn);
export const logoutSession = () => browserSession().logout();

async function req(method, path, body) {
  const init = {method, headers:{"Content-Type":"application/json"}, ...(body ? {body:JSON.stringify(body)} : {})};
  const res = ["/health","/auth/register"].includes(path)
    ? await browserSession().publicRequest(path, init)
    : await authenticatedFetch(path, init);

  if (!res.ok) {
    throw new Error(`${method} ${path} → ${res.status}`);
  }

  return res.json();
}

// Only typed dimensionless diagnostics are accepted; historical energy fields
// cannot be safely reinterpreted.
export function normalizeRunStatus(value) {
  const status = String(value ?? "").toLowerCase().split(".").pop();
  return ({pending:"queued", complete:"completed", error:"failed"})[status] ?? status;
}

export function normalizeReport(d) {
  if (!d?.report || typeof d.report !== "object" || Array.isArray(d.report)) return null;
  return {...d.report, run_id: d.run_id ?? d.report.run_id,
    drug: d.report.drug ?? d.drug_name, target: d.report.target ?? d.target_protein,
    disease: d.report.disease ?? d.disease};
}

export function getSurrogateValue(r) {
  if (r?.energy_kind !== "descriptor_surrogate" &&
      r?.quantum_energy_kind !== "descriptor_surrogate") return null;
  const v = r.surrogate_eigenvalue ?? r.quantum_surrogate_eigenvalue;
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

export function readQuantumDiagnostics(d) {
  const logs = [...(Array.isArray(d.agent_logs) ? d.agent_logs : []),
                ...(Array.isArray(d.recent_logs) ? d.recent_logs : [])];
  const event = logs.reverse().find(l => l?.data?.quantum_schema === "qdd_quantum_v2");
  const direct = Array.isArray(d.quantum_results) ? d.quantum_results : [];
  const stored = event?.data?.quantum_results;
  const results = (direct.length ? direct : Array.isArray(stored) ? stored : [])
    .filter(r => r && (r.energy_kind === "descriptor_surrogate" || r.error));
  const selection = d.quantum_selection ?? (event ? Object.fromEntries(
    Object.entries(event.data).filter(([k]) => !["quantum_results","quantum_schema"].includes(k))
  ) : null);
  return {results, selection};
}

function attachQuantum(candidates, results) {
  const bySmiles = new Map(results.map(r => [r.smiles, r]));
  return candidates.map(c => {
    const r = bySmiles.get(c.smiles);
    return {...c, quantum_energy: null, quantum_score: null,
      quantum_energy_kind: r?.energy_kind ?? c.quantum_energy_kind ?? null,
      quantum_surrogate_eigenvalue: r ? getSurrogateValue(r) : getSurrogateValue(c),
      quantum_method: r?.method ?? c.quantum_method ?? null};
  });
}

export const api = {
  health: () => req("GET", "/health"),

  startRun: (body) => req("POST", "/api/pipeline/start", body),
  getRun: (id) => req("GET", `/api/pipeline/${id}`),
  listRuns: () => req("GET", "/api/pipeline"),

  getProperties: (smiles) =>
    req("POST", "/api/molecule/properties", { smiles }),

  explain: (smiles) =>
    req("POST", "/api/molecule/explain", { smiles }),

  login: (email, password) =>
    browserSession().login(email, password),

  vectorStats: () =>
    req("GET", "/api/v1/vector-store/stats"),

  // ── Authentication ─────────────────────────────────────────────────────
  auth: {
    login: (email, password) =>
      browserSession().login(email, password),

    register: (email, password, full_name) =>
      req("POST", "/auth/register", {
        email,
        password,
        full_name,
      }),

    me: () =>
      req("GET", "/auth/me"),
  },

  // ── Authenticated Pipeline API ─────────────────────────────────────────
  pipeline: {
    start: async (drug, target, disease) => {
      return req(
        "POST",
        "/api/v1/pipeline/start",
        {
          drug_name: drug,
          target_protein: target,
          disease,
        }
      );
    },

    status: async (id) => {
      const d = await req(
        "GET",
        `/api/v1/pipeline/${id}`
      );

      // Convert backend v1 candidates into the format
      // expected by Dashboard.jsx.
      const candidates = (d.top_candidates || []).map((c) => ({
        ...c,

        // Legacy/frontend names
        score:
          c.overall_score ??
          c.score ??
          null,

        binding_energy:
          c.binding_score ??
          c.binding_energy ??
          null,

        drug_likeness:
          c.drug_likeness ??
          null,

        toxicity:
          c.toxicity_score ??
          c.toxicity ??
          null,

        // Backend/v1 names
        overall_score:
          c.overall_score ??
          c.score ??
          null,

        binding_score:
          c.binding_score ??
          c.binding_energy ??
          null,

        toxicity_score:
          c.toxicity_score ??
          c.toxicity ??
          null,

        shap_values:
          c.shap_values || {},
      }));

      // Normalize logs.
      const logs = (
        (d.agent_logs?.length ? d.agent_logs : d.recent_logs) ||
        []
      ).map((l) => ({
        ...l,

        timestamp:
          l.timestamp ??
          l.ts ??
          null,

        message:
          l.message ??
          l.msg ??
          "",

        agent:
          l.agent ??
          l.current_agent ??
          null,
      }));

      const quantum = readQuantumDiagnostics(d);
      return {
        ...d,
        status: normalizeRunStatus(d.status),
        report: normalizeReport(d),
        agent_logs: logs,
        final_candidates: attachQuantum(candidates, quantum.results),
        quantum_results: quantum.results,
        quantum_selection: quantum.selection,
      };
    },

    report: async (id) => {
      const d = await req("GET", `/api/v1/pipeline/${id}`);
      const report = normalizeReport(d);
      if (!report) throw new Error("No persisted scientific report for this run.");
      return report;
    },
  },

  // ── Report exports ─────────────────────────────────────────────────────
  reports: {
    download: async (runId, format) => {
      if (!["pdf", "docx", "csv", "json"].includes(format)) throw new Error("Unsupported format");
      const id = encodeURIComponent(runId);
      const path = ["csv", "json"].includes(format)
        ? `/api/report/${format}/${id}`
        : `/api/pipeline/${id}/report?format=${format}`;
      const response = await authenticatedFetch(path);
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(typeof detail.detail === "string" ? detail.detail : `Report download failed: ${response.status}`);
      }
      const url = URL.createObjectURL(await response.blob());
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `report_${runId.slice(0,8)}.${format}`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
  },
};


// ── Molecule helpers ────────────────────────────────────────────────────────

export const molecules = {
  toSdf: (smiles) =>
    req(
      "POST",
      "/api/molecule/to_sdf",
      { smiles }
    ),

  explain: (smiles) =>
    req(
      "POST",
      "/api/molecule/explain",
      { smiles }
    ),
getProperties: (smiles) =>
  req("POST", "/api/molecule/properties", { smiles }),
};


// ── Knowledge graph helpers ─────────────────────────────────────────────────

export const graph = {
  stats: () =>
    req(
      "GET",
      "/api/graph/stats"
    ),

  drugTargets: (drugName) =>
    req(
      "GET",
      `/api/graph/drug/${encodeURIComponent(drugName)}`
    ),

  path: (drug, disease) =>
    req(
      "GET",
      `/api/graph/path/${encodeURIComponent(drug)}/${encodeURIComponent(disease)}`
    ),
};


// ── Authenticated WebSocket ─────────────────────────────────────────────────

export function createWS(runId) {
  return managedPipelineSocket(runId, {
    session: browserSession(), base: BASE, WebSocketImpl: globalThis.WebSocket,
  });
}


export function connectPipelineWS(
  runId,
  {
    onOpen,
    onClose,
    onMessage,
  } = {}
) {
  const ws =
    createWS(runId);

  ws.onopen = () =>
    onOpen?.();

  ws.onclose = () =>
    onClose?.();

  ws.onmessage = (e) => {
    try {
      onMessage?.(
        JSON.parse(e.data)
      );
    } catch {
      // Ignore malformed frames.
    }
  };

  return ws;
}


export default api;
