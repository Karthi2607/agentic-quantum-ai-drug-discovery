export const kinds=['Drug','Protein','Structure','Activity','Article'];
export const colors={Drug:'#79d1bd',Protein:'#91b6e7',Structure:'#a3a0d3',Activity:'#e0ba7b',Article:'#8fb7bb'};
export function evidenceGraph(kg){
 const g=kg?.evidence_graph;
 if(kg?.graph_available!==true||!Array.isArray(g?.nodes)||!Array.isArray(g?.edges)||!g.nodes.length)return null;
 const byId=new Map();
 for(const n of g.nodes){if(!n||typeof n.id!=='string'||!n.id||byId.has(n.id)||!kinds.includes(n.kind)||!n.props?.source||!n.props?.source_url||!n.props?.retrieved_at)return null;byId.set(n.id,n);}
 const seen=new Set();
 for(const e of g.edges){if(!e||!byId.has(e.a)||!byId.has(e.b)||typeof e.relation!=='string'||!e.relation||!e.source||!e.url)return null;const k=JSON.stringify([e.a,e.b,e.relation]);if(seen.has(k))return null;seen.add(k);}
 if(kg.stats?.graph_nodes!==g.nodes.length||kg.stats?.graph_edges!==g.edges.length)return null;
 return {...g,byId};
}
export function safeUrl(value){try{const u=new URL(value);return u.protocol==='https:'&&['pubmed.ncbi.nlm.nih.gov','pubchem.ncbi.nlm.nih.gov','www.ebi.ac.uk','www.rcsb.org','www.uniprot.org','doi.org'].includes(u.hostname)&&!u.username&&!u.password?u.href:null;}catch{return null;}}
export function graphLayout(nodes){
 // Deterministic type lanes; actual nodes only. Positions have no biological meaning.
 const groups=kinds.map(k=>nodes.filter(n=>n.kind===k).sort((a,b)=>a.id.localeCompare(b.id)));
 const xy=new Map(); const lanes=[{x:105,y:90,w:0,c:1,step:64},{x:895,y:90,w:0,c:1,step:64},{x:500,y:55,w:0,c:1,step:64},{x:260,y:175,w:480,c:12,step:34},{x:200,y:455,w:600,c:10,step:40}];
 groups.forEach((group,i)=>{const l=lanes[i];group.forEach((n,j)=>xy.set(n.id,{x:l.x+(l.c===1?0:(j%l.c)*l.w/(l.c-1)),y:l.y+Math.floor(j/l.c)*l.step}));});
 const height=Math.max(535,...Array.from(xy.values(),p=>p.y+35));return {xy,height};
}
export function filterGraph(g,kind='All',query=''){
 const q=query.trim().toLowerCase();return g.nodes.filter(n=>(kind==='All'||n.kind===kind)&&(!q||[n.id,n.kind,n.props?.name,n.props?.standard_type,n.props?.assay_chembl_id,n.props?.pmid].some(v=>String(v??'').toLowerCase().includes(q))));
}
