import {createSessionTransport,browserSessionLock} from './sessionTransport.mjs';

export const SESSION_KEY='qdd_session_v1';
const EVENT='qdd:session-change';
const validPart=x=>typeof x==='string'&&x.length>0&&!/[\s\x00-\x1f\x7f]/.test(x);
const valid=s=>s&&['id','accessToken','refreshToken'].every(k=>validPart(s[k]));

export function createBrowserSession({base,storage,events,locks,fetchImpl,newId,timeoutMs=10000}) {
  const url=new URL(base);
  if(!['http:','https:'].includes(url.protocol)||url.username||url.password||url.pathname!=='/'||url.search||url.hash)throw Error('Invalid API origin');
  const withLock=fn=>browserSessionLock(locks)(fn);
  const notify=()=>events.dispatchEvent(new Event(EVENT));
  const store={
    read(){const raw=storage.getItem(SESSION_KEY);if(!raw)return null;try{const s=JSON.parse(raw);return valid(s)?{id:s.id,accessToken:s.accessToken,refreshToken:s.refreshToken}:null;}catch{return null;}},
    write(s){if(!valid(s))throw Error('Invalid session pair');storage.setItem(SESSION_KEY,JSON.stringify(s));notify();},
    clear(){storage.removeItem(SESSION_KEY);notify();}
  };
  const core=createSessionTransport({base,store,withLock,fetchImpl,timeoutMs}); // strict rotation
  async function publicRequest(path,init={}){
    if(!['/auth/login','/auth/register','/health'].includes(path))throw Error('Invalid public API path');
    const method=String(init.method||'GET').toUpperCase();
    if(method!==(path==='/health'?'GET':'POST'))throw Error('Invalid public API method');
    const headers=new Headers(init.headers);headers.delete('Authorization');
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),timeoutMs);
    try{return await fetchImpl(new URL(path,url).href,{...init,method,headers,signal:controller.signal,cache:'no-store',redirect:'error',credentials:'omit'});}
    finally{clearTimeout(timer);}
  }
  async function login(email,password){
    return withLock(async()=>{
      const res=await publicRequest('/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email,password})});
      if(!res.ok)throw Error(`POST /auth/login → ${res.status}`);
      const pair=await res.json(),next={id:newId(),accessToken:pair?.access_token,refreshToken:pair?.refresh_token};
      if(!valid(next))throw Error('Invalid login response');
      store.write(next);
      // No legacy fallback: require a fresh login at rollout.
      storage.removeItem('qdd_token');storage.removeItem('qdd_refresh_token');
      return {authenticated:true};
    });
  }
  async function logout(){
    const expected=store.read();if(!expected)return {revoked:false,absent:true};
    return withLock(async()=>{
      const current=store.read();
      if(!current||current.id!==expected.id)return {revoked:false,changed:true};
      // Clear under the same lock as refresh; revoke the latest successor, not a stale token.
      store.clear();
      const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),timeoutMs);
      try{
        const res=await fetchImpl(new URL('/auth/logout',url).href,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({refresh_token:current.refreshToken}),signal:controller.signal,cache:'no-store',redirect:'error',credentials:'omit'});
        return {revoked:res.status===204};
      }catch{return {revoked:false};}finally{clearTimeout(timer);}
    });
  }
  function subscribe(fn){
    const own=()=>fn();const cross=e=>{if(e.key===SESSION_KEY||e.key===null)fn();};
    events.addEventListener(EVENT,own);events.addEventListener('storage',cross);
    return ()=>{events.removeEventListener(EVENT,own);events.removeEventListener('storage',cross);};
  }
  return {sessionId:()=>store.read()?.id??null,accessToken:()=>store.read()?.accessToken??null,request:(path,init)=>core.request(path,{cache:'no-store',...init}),publicRequest,login,logout,subscribe};
}

let instance;
export function browserSession(){
  if(!instance)instance=createBrowserSession({base:import.meta.env?.VITE_API_URL||'http://localhost:8000',storage:globalThis.localStorage,events:globalThis.window,locks:globalThis.navigator?.locks,fetchImpl:(...args)=>globalThis.fetch(...args),newId:()=>globalThis.crypto.randomUUID()});
  return instance;
}
