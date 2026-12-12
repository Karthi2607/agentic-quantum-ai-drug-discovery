/**
 * AuthGate.jsx
 * Wraps the app: shows Login until a valid session exists, then renders
 * children plus a small floating user/logout chip. Deliberately does not
 * touch Dashboard.jsx's internals — auth is layered on top of it.
 */
import { useState, useEffect, useCallback, useRef, Fragment } from "react";
import api, { sessionId, subscribeSession, logoutSession } from "../api/client.js";
import Login from "./Login.jsx";

const C = { bg:"#060d1a", border:"#1e3050", cyan:"#00d4ff", muted:"#4a6080", rose:"#ff4d6d" };

export default function AuthGate({ children }) {
  const [status, setStatus] = useState("checking");
  const [user, setUser] = useState(null);
  const [identity, setIdentity] = useState(null);
  const [notice, setNotice] = useState(null);
  const revision = useRef(0);
  const observed = useRef(undefined);
  const checkSession = useCallback(async (force = false) => {
    let id;
    try { id = sessionId(); } catch { setStatus("error"); return; }
    if (!force && observed.current === id) return;
    const previous = observed.current;
    observed.current = id;
    if (previous && !id) setNotice("Session ended. Sign in again.");
    const seq = ++revision.current;
    setIdentity(id); setUser(null);
    if (!id) { setStatus("anon"); return; }
    setStatus("checking");
    try {
      const me = await api.auth.me();
      if (seq !== revision.current || sessionId() !== id) return;
      setUser(me); setNotice(null); setStatus("authed");
    } catch {
      if (seq !== revision.current) return;
      try { setStatus(sessionId() === id ? "error" : "anon"); }
      catch { setStatus("error"); }
    }
  }, []);

  useEffect(() => {
    let unsubscribe;
    try { unsubscribe = subscribeSession(() => checkSession()); checkSession(true); }
    catch { setStatus("error"); }
    return () => { revision.current++; unsubscribe?.(); };
  }, [checkSession]);

  const handleLogout = async () => {
    ++revision.current; setUser(null); setStatus("checking");
    try {
      const result = await logoutSession();
      if (!result.revoked && !result.absent && !result.changed)
        setNotice("Signed out locally. Server revocation could not be confirmed.");
    } catch { setNotice("Logout could not be completed. Retry or check the connection."); }
    finally { checkSession(true); }
  };

  if (status === "error") return <div style={{minHeight:"100vh",background:C.bg,color:C.cyan,padding:32}}>
    <p>{notice || "Session verification unavailable. Check the backend and browser security settings."}</p>
    <button onClick={() => checkSession(true)}>Retry session check</button>
    <button onClick={handleLogout}>Sign out</button>
  </div>;

  if (status === "checking") {
    return (
      <div style={{ minHeight:"100vh", background:C.bg, display:"flex",
        alignItems:"center", justifyContent:"center", color:C.muted,
        fontFamily:"'Inter',sans-serif", fontSize:13 }}>
        Checking session…
      </div>
    );
  }

  if (status === "anon") {
    return <Login notice={notice} />;
  }

  return (
    <Fragment key={identity}>
      {children}
      <div style={{
        position:"fixed", top:14, right:18, zIndex:50, display:"flex",
        alignItems:"center", gap:10, background:"rgba(8,17,31,0.9)",
        backdropFilter:"blur(16px)", border:`1px solid ${C.border}`,
        borderRadius:20, padding:"6px 8px 6px 14px",
      }}>
        <span style={{ fontSize:11, color:C.muted, fontFamily:"monospace" }}>
          {user?.email} · <span style={{ color:C.cyan, textTransform:"uppercase" }}>{user?.role}</span>
        </span>
        <button onClick={handleLogout} style={{
          fontSize:10.5, fontWeight:700, letterSpacing:"0.06em", textTransform:"uppercase",
          padding:"5px 10px", borderRadius:14, border:"none", cursor:"pointer",
          background:"rgba(255,77,109,0.15)", color:C.rose,
        }}>
          Logout
        </button>
      </div>
    </Fragment>
  );
}
