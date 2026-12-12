/**
 * Login.jsx
 * Minimal email/password login + register screen.
 *
 * This did not exist before the C-6 fix — the app only ever talked to
 * unauthenticated legacy routes, so there was nowhere to sign in. It's
 * intentionally small (no password-reset flow, no OAuth) — just enough
 * for the authenticated /api/v1 pipeline routes to be reachable at all.
 */
import { useState } from "react";
import api from "../api/client.js";

const C = {
  bg: "#060d1a", panel: "#121f35", border: "#1e3050",
  cyan: "#00d4ff", violet: "#9b6dff", rose: "#ff4d6d",
  text: "#cdd9f0", muted: "#4a6080", white: "#f0f6ff",
};

export default function Login({ onAuthenticated, notice }) {
  const [mode, setMode] = useState("login"); // "login" | "register"
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      if (mode === "register") {
        await api.auth.register(email, password, fullName || undefined);
      }
      await api.auth.login(email, password);
      onAuthenticated?.();
    } catch (err) {
      const status = String(err.message || "").match(/(\d{3})$/)?.[1];
      if (status === "401") setError("Incorrect email or password.");
      else if (status === "400") setError("That email is already registered — try logging in instead.");
      else if (status === "403") setError("Account is deactivated. Contact an admin.");
      else if (String(err.message).includes("coordination unavailable")) setError("Browser session coordination unavailable. Use a supported browser.");
      else setError("Could not reach the backend. Is it running?");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{
      minHeight: "100vh", background: C.bg, color: C.text,
      display: "flex", alignItems: "center", justifyContent: "center",
      fontFamily: "'Inter','Segoe UI',sans-serif", padding: 20,
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Space+Grotesk:wght@600;700&display=swap');
        .qdd-input:focus{border-color:${C.cyan}!important;box-shadow:0 0 0 2px ${C.cyan}20;}
      `}</style>

      <form onSubmit={submit} style={{
        width: "100%", maxWidth: 360, background: "rgba(18,31,53,0.85)",
        backdropFilter: "blur(20px)", border: `1px solid ${C.border}`,
        borderRadius: 16, padding: "32px 28px",
      }}>
        <div style={{ textAlign: "center", marginBottom: 24 }}>
          <div style={{
            width: 44, height: 44, borderRadius: "50%", margin: "0 auto 14px",
            display: "flex", alignItems: "center", justifyContent: "center",
            background: `radial-gradient(circle, ${C.cyan}20, transparent 70%)`,
            border: `1px solid ${C.cyan}40`,
          }}>⚛️</div>
          <div style={{ fontFamily: "'Space Grotesk',sans-serif", fontSize: 18, fontWeight: 700, color: C.white }}>
            Quantum Drug Discovery
          </div>
          <div style={{ fontSize: 11, color: C.muted, marginTop: 4 }}>
            {mode === "login" ? "Sign in to continue" : "Create a researcher account"}
          </div>
        </div>

        {mode === "register" && (
          <input
            className="qdd-input"
            placeholder="Full name (optional)"
            value={fullName}
            onChange={e => setFullName(e.target.value)}
            style={inputStyle}
          />
        )}
        <input
          className="qdd-input"
          type="email"
          required
          placeholder="Email"
          value={email}
          onChange={e => setEmail(e.target.value)}
          style={inputStyle}
        />
        <input
          className="qdd-input"
          type="password"
          required
          minLength={8}
          placeholder="Password (min. 8 characters)"
          value={password}
          onChange={e => setPassword(e.target.value)}
          style={{ ...inputStyle, marginBottom: 6 }}
        />

        {(error || notice) && (
          <div style={{ fontSize: 11.5, color: C.rose, marginBottom: 12, lineHeight: 1.5 }}>{error || notice}</div>
        )}

        <button type="submit" disabled={loading} style={{
          width: "100%", padding: "11px", borderRadius: 10, border: "none",
          background: loading ? "rgba(0,229,255,0.2)" : `linear-gradient(135deg, ${C.cyan}, ${C.violet})`,
          color: loading ? C.muted : "#000", fontWeight: 800, fontSize: 13,
          cursor: loading ? "wait" : "pointer", marginTop: 6,
        }}>
          {loading ? "…" : mode === "login" ? "Sign In" : "Create Account"}
        </button>

        <div style={{ textAlign: "center", marginTop: 16, fontSize: 11.5, color: C.muted }}>
          {mode === "login" ? (
            <>No account? <button type="button" onClick={() => { setMode("register"); setError(null); }} style={linkStyle}>Register</button></>
          ) : (
            <>Already registered? <button type="button" onClick={() => { setMode("login"); setError(null); }} style={linkStyle}>Sign in</button></>
          )}
        </div>

        {mode === "register" && (
          <div style={{ textAlign: "center", marginTop: 10, fontSize: 10.5, color: C.muted, lineHeight: 1.6 }}>
            New accounts start as <b>Viewer</b>. Ask an admin to grant Researcher
            access before you can launch pipeline runs.
          </div>
        )}
      </form>
    </div>
  );
}

const inputStyle = {
  width: "100%", background: "#0d1829", border: `1px solid ${C.border}`,
  borderRadius: 8, color: C.text, padding: "10px 12px", fontSize: 13,
  outline: "none", fontFamily: "inherit", boxSizing: "border-box", marginBottom: 10,
};

const linkStyle = {
  background: "none", border: "none", color: C.cyan, cursor: "pointer",
  fontSize: 11.5, fontWeight: 700, padding: 0, fontFamily: "inherit",
};
