// Inactive, dependency-injected session transport. No browser globals at import time.
// All session writers must share the same origin-wide lock in the integration.
export function createSessionTransport({base, store, withLock, fetchImpl, allowLegacyRefresh=false, timeoutMs=10000, onExpired=()=>{}}) {
  const origin = new URL(base);
  if (!['http:','https:'].includes(origin.protocol) || origin.username || origin.password || origin.pathname !== '/' || origin.search || origin.hash) throw new Error('Invalid API origin');
  if (typeof withLock !== 'function' || typeof fetchImpl !== 'function') throw new Error('Session coordination unavailable');
  const valid = s => s && ['id','accessToken','refreshToken'].every(k => typeof s[k]==='string' && s[k].trim() && !/[\s\x00-\x1f\x7f]/.test(s[k]));
  const read = () => { const s=store.read(); return valid(s)?{...s}:null; };
  const same = (a,b) => !!a && !!b && a.id===b.id && a.accessToken===b.accessToken && a.refreshToken===b.refreshToken;
  const expired = () => new Error('Session expired; sign in again.');
  const changed = () => new Error('Session changed; request discarded.');
  const checkId = expected => {const s=read();if (!s || s.id!==expected.id) throw changed();return s;};
  function invalidate(expected) {
    if (same(read(),expected)) {store.clear();onExpired();}
  }
  function checkedPath(path) {
    if (typeof path!=='string' || !path.startsWith('/') || path.startsWith('//') || /[\\\x00-\x20\x7f]/.test(path)) throw new Error('Invalid API path');
    const url=new URL(path,origin);
    if(url.origin!==origin.origin || url.hash || !(url.pathname.startsWith('/api/') || url.pathname==='/auth/me')) throw new Error('Invalid protected API path');
    return url.href;
  }
  async function renew(expected) {
    return withLock(async()=>{
      const current=checkId(expected);
      if (!same(current,expected)) return current;
      const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),timeoutMs);
      try {
        const response=await fetchImpl(new URL('/auth/refresh',origin).href,{
          method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({refresh_token:current.refreshToken}),
          cache:'no-store',redirect:'error',credentials:'omit',signal:controller.signal
        });
        if(response.status!==200) throw expired();
        const result=await response.json();
        if(!result || typeof result!=='object' || Array.isArray(result) || typeof result.access_token!=='string') throw expired();
        const hasReplacement=Object.prototype.hasOwnProperty.call(result,'refresh_token');
        if(!hasReplacement && !allowLegacyRefresh) throw expired();
        if(hasReplacement && result.refresh_token===current.refreshToken) throw expired();
        const next={id:current.id,accessToken:result.access_token,refreshToken:hasReplacement?result.refresh_token:current.refreshToken};
        if(!valid(next)) throw expired();
        if(!same(read(),current)) throw changed();
        store.write(next); // one atomic pair replacement; never write individual token keys here
        return next;
      } catch {
        // An ambiguous network/commit result may have consumed the old refresh token.
        // Never automatically resend it. Never clear a newer login or renewal.
        invalidate(current);throw expired();
      } finally {clearTimeout(timer);}
    });
  }
  async function request(path, init={}) {
    const url=checkedPath(path);
    const first=read();if(!first) throw expired();
    const method=String(init.method||'GET').toUpperCase();
    const safe=['GET','HEAD'].includes(method);
    const send=async s=>{
      init.signal?.throwIfAborted();checkId(s);
      const headers=new Headers(init.headers);headers.set('Authorization',`Bearer ${s.accessToken}`);
      const response=await fetchImpl(url,{...init,method,headers,redirect:'error',credentials:'omit'});
      checkId(s);return response;
    };
    const initial=await send(first);
    if(initial.status!==401) return initial;
    init.signal?.throwIfAborted();
    const next=await renew(first);
    init.signal?.throwIfAborted();checkId(next);
    // Never silently repeat mutations or compute POSTs, even after an authentication error.
    if(!safe) return initial;
    const retried=await send(next);
    if(retried.status===401) await withLock(()=>invalidate(next));
    return retried;
  }
  return {request};
}

// The real browser adapter is a later integration boundary. Fail closed rather than
// silently downgrade to per-tab locks when browser-wide coordination is unavailable.
export function browserSessionLock(locks, timeoutMs=15000) {
  if(!locks || typeof locks.request!=='function') throw new Error('Browser session coordination unavailable');
  return async fn=>{
    const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),timeoutMs);
    try{return await locks.request('qdd-session-v1',{mode:'exclusive',signal:controller.signal},fn);}
    finally{clearTimeout(timer);}
  };
}
