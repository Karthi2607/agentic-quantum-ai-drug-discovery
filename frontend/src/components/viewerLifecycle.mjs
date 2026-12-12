// Application-owned rendering lifecycle. No assumptions about private 3Dmol state.
export function viewportSize(host) {
  if (!host?.isConnected) return null;
  const w = host.clientWidth, h = host.clientHeight;
  return Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0 ? [w,h] : null;
}
export function watchViewport(host, update, onError, env=globalThis) {
  let active=true, frame=null, dirty=true, size=null, observer;
  function schedule() {
    if (!active || frame !== null) return;
    frame=env.requestAnimationFrame(()=>{
      frame=null;
      if (!active) return;
      const next=viewportSize(host);
      if (!next) { size=null; return; }
      const resized=!size || next[0]!==size[0] || next[1]!==size[1];
      if (!dirty && !resized) return;
      const changed=dirty; dirty=false; size=next;
      try { update({changed,resized}); } catch(e) { onError(e); }
    });
  }
  if (typeof env.ResizeObserver==='function') {
    observer=new env.ResizeObserver(schedule); observer.observe(host);
  }
  env.addEventListener('resize',schedule);
  schedule();
  return {
    invalidate(){ if(active){dirty=true;schedule();} },
    dispose(){ if(!active)return;active=false;observer?.disconnect();env.removeEventListener('resize',schedule);if(frame!==null)env.cancelAnimationFrame(frame);frame=null; }
  };
}
export function disposeViewer(viewer,host) {
  try {
    if (!viewer) return;
    if (typeof viewer.destroy==='function') viewer.destroy();
    else {
      viewer.stopAnimate?.();
      // Older versions lack destroy. Do not deliberately render a detached/zero-size canvas.
      if (viewportSize(host)) viewer.clear();
    }
  } finally { host?.replaceChildren(); }
}
