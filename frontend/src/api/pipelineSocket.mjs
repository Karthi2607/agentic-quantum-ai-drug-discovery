// A closeable WebSocket facade with session-bound ticket acquisition.
export function managedPipelineSocket(runId, {
  session, base, WebSocketImpl, setTimer = setTimeout, clearTimer = clearTimeout,
  now = Date.now, maxRetries = 4,
}) {
  const terminal = new Set(['completed','complete','failed','error','cancelled','canceled']);
  const status = value => String(value ?? '').toLowerCase().split('.').pop();
  const handle = {onopen:null,onclose:null,onmessage:null,onerror:null,close:()=>stop(false)};
  const id = session.sessionId();
  let stopped = false, socket = null, timer = null, controller = null, unsubscribe = null;
  let failures = 0, openedAt = null;
  const alive = () => !stopped && !!id && session.sessionId() === id;
  const call = (name, ev) => { try { handle[name]?.(ev); } catch { /* isolate UI callbacks */ } };
  function stop(notify) {
    if (stopped) return;
    stopped = true;
    if (timer !== null) clearTimer(timer);
    timer = null;
    controller?.abort(); controller = null;
    unsubscribe?.(); unsubscribe = null;
    const old = socket; socket = null;
    if (old) { old.onopen = old.onclose = old.onmessage = old.onerror = null; try { old.close(); } catch {} }
    if (notify) call('onclose', {code:1000});
  }
  function retry(minDelay = 0) {
    if (!alive()) { stop(true); return; }
    if (openedAt !== null && now() - openedAt >= 30000) failures = 0;
    openedAt = null;
    if (failures >= maxRetries) { stop(false); return; }
    const delay = Math.max(minDelay, Math.min(8000, 500 * 2 ** failures++));
    timer = setTimer(() => {timer=null; void connect();}, delay);
  }
  async function connect() {
    if (!alive()) { stop(true); return; }
    controller = new AbortController();
    const signal = controller.signal;
    const timeout = setTimer(() => controller?.abort(), 10000);
    try {
      const path = `/api/v1/ws/ticket/${encodeURIComponent(runId)}`;
      const request = () => session.request(path, {method:'POST',signal,cache:'no-store'});
      let response = await request();
      // Existing session transport renews on 401 but never retries POST itself.
      // Only this ticket endpoint can be explicitly retried, after an exact 401.
      if (response.status === 401 && alive()) response = await request();
      if (!alive() || signal.aborted) { if (!alive()) stop(true); else retry(); return; }
      if ([401,403,404].includes(response.status)) { stop(true); return; }
      if (response.status === 429) {
        // Retry-After is exposed by CORS; use a conservative fallback if absent.
        const raw = response.headers?.get('Retry-After') ?? '';
        const seconds = /^\d{1,2}$/.test(raw) && Number(raw) >= 1 && Number(raw) <= 60
          ? Number(raw) : 60;
        call('onclose', {code:1006}); retry(seconds * 1000); return;
      }
      if (!response.ok) throw Error('Ticket unavailable');
      const data = await response.json();
      if (!alive()) { stop(true); return; }
      if (signal.aborted) throw Error('Ticket request timed out');
      if (data?.terminal === true) { stop(true); return; }
      if (!/^[A-Za-z0-9_-]{43}$/.test(data?.ticket ?? '')) throw Error('Invalid ticket response');
      const url = new URL(base);
      if (!['http:','https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash || url.pathname !== '/') throw Error('Invalid API base');
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
      url.pathname = `/ws/pipeline/${encodeURIComponent(runId)}`;
      const ws = new WebSocketImpl(url.href, ['qdd.pipeline.v1', `qdd.ticket.${data.ticket}`]);
      socket = ws;
      // Opening a socket must also be bounded, including failed handshakes.
      timer = setTimer(() => {
        if (socket !== ws || stopped) return;
        socket = null;
        ws.onopen = ws.onmessage = ws.onclose = ws.onerror = null;
        try { ws.close(); } catch {}
        call('onclose', {code:1006}); retry();
      }, 10000);
      ws.onopen = ev => {
        if (socket !== ws || !alive()) {stop(true);return;}
        if (timer !== null) clearTimer(timer); timer=null;
        if (ws.protocol !== 'qdd.pipeline.v1') {stop(true);return;}
        openedAt = now(); call('onopen', ev);
      };
      ws.onmessage = ev => {
        if (socket !== ws || !alive()) {stop(true);return;}
        let data; try {data=JSON.parse(ev.data);} catch {return;}
        if (!data || typeof data !== 'object' || Array.isArray(data) || (data.run_id && data.run_id !== runId)) return;
        call('onmessage', ev);
        if (terminal.has(status(data.status)) || (!data.status && ['completed','failed','cancelled','canceled'].includes(status(data.type)))) stop(true);
      };
      ws.onerror = ev => {if(socket===ws && alive()) call('onerror',ev);};
      ws.onclose = ev => {
        if (socket !== ws || stopped) return;
        socket = null;
        if(timer!==null)clearTimer(timer);timer=null;
        call('onclose',ev);
        // Normal close means a terminal run or a graceful server close; REST remains authoritative.
        if (ev.code === 1000) stop(false); else retry();
      };
    } catch {
      if (alive()) {call('onclose',{code:1006});retry();} else stop(true);
    } finally {clearTimer(timeout);controller=null;}
  }
  if (id) unsubscribe = session.subscribe(() => { if (!alive()) stop(true); });
  // Return facade before starting, so legacy consumers can attach handlers synchronously.
  Promise.resolve().then(connect);
  return handle;
}
