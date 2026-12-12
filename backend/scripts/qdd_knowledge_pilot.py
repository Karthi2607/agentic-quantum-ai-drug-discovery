"""Bounded, explicit Rofecoxib / human PTGS2 evidence ingestion.
Prepare does not touch the live graph or FAISS index. Publish requires exclusive
access (stop backend and worker); refuses to overwrite any existing live index.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
import httpx
import numpy as np

SCHEMA = 'qdd_knowledge_pilot_v1'
DRUG = 'CHEMBL122'
TARGET = 'CHEMBL230'
ACCESSION = 'P35354'
CID = 5090
PDB = '5KIR'
LIGAND = 'RCX'
INCHIKEY = 'RZJQGNCSTQAWON-UHFFFAOYSA-N'
MODEL = 'all-MiniLM-L6-v2'
DIM = 384
CHEMBL = 'https://www.ebi.ac.uk/chembl/api/data'
PC = 'https://pubchem.ncbi.nlm.nih.gov/rest/pug'
RCSB = 'https://data.rcsb.org/rest/v1/core'
NCBI = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils'
QUERY = '(rofecoxib[Title/Abstract] OR Vioxx[Title/Abstract]) AND (COX-2[Title/Abstract] OR cyclooxygenase-2[Title/Abstract] OR PTGS2[Title/Abstract])'
DEFAULT_OUTPUT = '/app/data/knowledge_pilot_v1'
QUERY_TEXT = 'Rofecoxib binding and inhibition of human cyclooxygenase-2 PTGS2'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def get_json(client, url, **params):
    response = client.get(url, params=params)
    response.raise_for_status()
    return response.json()


def fetch(client):
    """Fixed IDs, bounded first page only; errors propagate, never synthetic rows."""
    pc = get_json(client, f'{PC}/compound/cid/{CID}/property/InChIKey,CanonicalSMILES,IsomericSMILES/JSON')['PropertyTable']['Properties'][0]
    drug = get_json(client, f'{CHEMBL}/molecule/{DRUG}.json')
    target = get_json(client, f'{CHEMBL}/target/{TARGET}.json')
    page = get_json(client, f'{CHEMBL}/activity.json', molecule_chembl_id=DRUG, target_chembl_id=TARGET, limit=100, order_by='activity_id')
    entry = get_json(client, f'{RCSB}/entry/{PDB}')
    ids = entry['rcsb_entry_container_identifiers']
    polymers = [get_json(client, f'{RCSB}/polymer_entity/{PDB}/{i}') for i in ids.get('polymer_entity_ids', [])]
    ligands = [get_json(client, f'{RCSB}/nonpolymer_entity/{PDB}/{i}') for i in ids.get('non_polymer_entity_ids', [])]
    search = get_json(client, f'{NCBI}/esearch.fcgi', db='pubmed', term=QUERY, retmax=20, retmode='json', sort='relevance', tool='qdd_knowledge_pilot')
    pmids = search['esearchresult']['idlist']
    primary = (entry.get('rcsb_primary_citation') or {}).get('pdbx_database_id_PubMed')
    if primary:
        pmids = list(dict.fromkeys([str(primary)] + pmids))
    require(pmids and all(re.fullmatch(r'[1-9][0-9]*', x) for x in pmids), 'No valid PubMed IDs')
    time.sleep(0.4)  # bounded NCBI request rate
    response = client.get(f'{NCBI}/efetch.fcgi', params={'db':'pubmed', 'id':','.join(pmids), 'retmode':'xml', 'tool':'qdd_knowledge_pilot'})
    response.raise_for_status()
    articles = parse_pubmed(response.text, set(pmids))
    return {'pubchem':pc, 'drug':drug, 'target':target, 'activities':page['activities'], 'activity_page_total':page.get('page_meta',{}).get('total_count'), 'entry':entry, 'polymers':polymers, 'ligands':ligands, 'articles':articles, 'primary_pmid':str(primary) if primary else None, 'requested_pmids':pmids, 'retrieved_at':now()}


def parse_pubmed(xml, requested):
    rows = {}
    for element in ET.fromstring(xml).findall('./PubmedArticle'):
        citation = element.find('MedlineCitation')
        if citation is None:
            continue
        pmid = citation.findtext('PMID', '')
        if pmid not in requested:
            continue
        article = citation.find('Article')
        if article is None:
            continue
        title = article.find('ArticleTitle')
        title = ''.join(title.itertext()).strip() if title is not None else ''
        abstract = '\n'.join(''.join(el.itertext()).strip() for el in article.findall('Abstract/AbstractText')).strip()
        if not title or not abstract:
            continue
        doi = next((el.text for el in element.findall('PubmedData/ArticleIdList/ArticleId') if el.get('IdType') == 'doi'), None)
        rows[pmid] = {'pmid':pmid, 'title':title, 'abstract':abstract, 'doi':doi, 'year':article.findtext('Journal/JournalIssue/PubDate/Year'), 'url':f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/'}
    return [rows[k] for k in sorted(rows, key=int)]


def validate(raw):
    """Fail closed on inconsistent identity; keep assay relations and units verbatim."""
    from rdkit import Chem
    pc, drug, target = (raw[k] for k in ('pubchem','drug','target'))
    require(pc.get('CID') == CID and pc.get('InChIKey') == INCHIKEY, 'PubChem identity mismatch')
    require(drug.get('molecule_chembl_id') == DRUG, 'ChEMBL molecule ID mismatch')
    structures = drug.get('molecule_structures') or {}
    require(structures.get('standard_inchi_key') == INCHIKEY, 'ChEMBL InChIKey mismatch')
    smiles = structures.get('canonical_smiles')
    for s in (smiles, pc.get('SMILES') or pc.get('IsomericSMILES') or pc.get('CanonicalSMILES') or pc.get('ConnectivitySMILES')):
        mol = Chem.MolFromSmiles(s) if isinstance(s,str) and s else None
        require(mol is not None and Chem.MolToInchiKey(mol) == INCHIKEY, 'SMILES identity mismatch')
    require(target.get('target_chembl_id') == TARGET and target.get('organism') == 'Homo sapiens' and target.get('target_type') == 'SINGLE PROTEIN', 'Target identity mismatch')
    require(ACCESSION in {c.get('accession') for c in target.get('target_components', [])}, 'UniProt accession mismatch')
    require(raw['entry'].get('rcsb_id','').upper() == PDB, 'PDB ID mismatch')
    require(any(any(ref.get('database_name') == 'UniProt' and ref.get('database_accession') == ACCESSION for ref in p.get('rcsb_polymer_entity_container_identifiers',{}).get('reference_sequence_identifiers',[])) for p in raw['polymers']), 'PDB polymer accession mismatch')
    require(any(l.get('pdbx_entity_nonpoly',{}).get('comp_id') == LIGAND or l.get('rcsb_nonpolymer_entity_container_identifiers',{}).get('nonpolymer_comp_id') == LIGAND for l in raw['ligands']), 'PDB ligand mismatch')
    activities = {}
    for a in raw['activities']:
        require(a.get('molecule_chembl_id') == DRUG and a.get('target_chembl_id') == TARGET, 'Out-of-scope activity returned')
        aid = str(a.get('activity_id',''))
        if not re.fullmatch(r'[1-9][0-9]*',aid):
            continue
        if not a.get('standard_type') or a.get('standard_value') is None or not a.get('standard_units') or not a.get('standard_relation'):
            continue
        # Do not silently discard inequality, validity comment or assay context.
        row = {k:a.get(k) for k in ('standard_type','standard_value','standard_units','standard_relation','pchembl_value','assay_chembl_id','assay_description','assay_type','document_chembl_id','data_validity_comment','activity_comment','potential_duplicate','target_organism')}
        row['activity_id'] = aid
        if aid in activities:
            require(activities[aid] == row, 'Conflicting duplicate activity ID')
        activities[aid] = row
    require(bool(activities), 'No usable reported ChEMBL activities')
    articles = raw['articles']
    require(bool(articles), 'No PubMed abstracts returned')
    require(len({a['pmid'] for a in articles}) == len(articles), 'Duplicate PMID')
    require(all(a['pmid'] in raw['requested_pmids'] and re.fullmatch(r'[1-9][0-9]*',a['pmid']) and a['title'] and a['abstract'] and a['url'] == f"https://pubmed.ncbi.nlm.nih.gov/{a['pmid']}/" for a in articles), 'Invalid article record')
    return smiles, list(activities.values()), articles


def graph_plan(raw):
    smiles, activities, articles = validate(raw)
    nodes, edges = [], []
    def node(kind, ident, source, url, **props):
        nodes.append({'kind':kind,'id':ident,'props':{'name':props.pop('name',ident),'source':source,'source_url':url,'retrieved_at':raw['retrieved_at'], **{k:v for k,v in props.items() if v is not None}}})
    def edge(a, relation, b, source, url):
        edges.append({'a':a,'b':b,'relation':relation,'source':source,'url':url})
    d, t, p = f'chembl:{DRUG}',f'uniprot:{ACCESSION}',f'pdb:{PDB}'
    pu, tu, su = f'https://www.ebi.ac.uk/chembl/explore/compound/{DRUG}', f'https://www.ebi.ac.uk/chembl/explore/target/{TARGET}',f'https://www.rcsb.org/structure/{PDB}'
    node('Drug',d,'chembl',pu,name='Rofecoxib',chembl_id=DRUG,pubchem_cid=CID,inchikey=INCHIKEY,smiles=smiles,pubchem_url=f'https://pubchem.ncbi.nlm.nih.gov/compound/{CID}')
    node('Protein',t,'chembl',tu,name='COX-2',chembl_id=TARGET,uniprot=ACCESSION,organism='Homo sapiens',gene='PTGS2')
    node('Structure',p,'rcsb',su,name=PDB,pdb_id=PDB,ligand_code=LIGAND,title=raw['entry'].get('struct',{}).get('title'))
    edge(d,'OBSERVED_IN_STRUCTURE',p,'rcsb',su)
    edge(p,'CONTAINS_TARGET',t,'rcsb',su)
    for a in activities:
        aid = a['activity_id']; ident = f'chembl_activity:{aid}'
        url = f'{CHEMBL}/activity/{aid}.json'
        node('Activity',ident,'chembl',url,**a)
        edge(d,'HAS_REPORTED_ACTIVITY',ident,'chembl',url)
        edge(ident,'MEASURED_AGAINST',t,'chembl',url)
    for a in articles:
        ident = f"pubmed:{a['pmid']}"
        node('Article',ident,'pubmed',a['url'],name=a['title'],pmid=a['pmid'],doi=a.get('doi'),year=a.get('year'),retrieval_query=QUERY)
        edge(d,'LITERATURE_SEARCH_HIT',ident,'pubmed',a['url'])
        if a['pmid'] == raw.get('primary_pmid'):
            edge(p,'PRIMARY_CITATION',ident,'rcsb',su)
    return nodes, edges


def chunks(article, fits):
    """Keep verbatim abstract word windows; reject truncation, overlap 12 words."""
    words = article['abstract'].split()
    start = 0; out = []
    while start < len(words):
        end = min(start+90,len(words))
        prefix = article['title']+'\n'
        while end > start and not fits(prefix+' '.join(words[start:end])):
            end -= 1
        require(end > start, 'Title/word exceeds embedding token budget')
        text = prefix+' '.join(words[start:end])
        out.append((start,end,text))
        if end == len(words):
            break
        start = max(start+1,end-12)
    return out


def prepare(output):
    from sentence_transformers import SentenceTransformer
    from vector_store.faiss_store import FAISSStore, VectorMetadata
    require(not output.exists(), 'Output exists; choose a new --output directory')
    output.mkdir(parents=True)
    with httpx.Client(timeout=35, headers={'User-Agent':'QDDKnowledgePilot/1.0', 'Accept':'application/json, application/xml'}) as client:
        raw = fetch(client)
    write_json(output/'source_records.json',raw)
    nodes, edges = graph_plan(raw)
    write_json(output/'graph_plan.json',{'nodes':nodes,'edges':edges})
    model = SentenceTransformer(MODEL,device='cpu')
    require(model.get_sentence_embedding_dimension()==DIM, 'Unexpected embedding dimension')
    fits = lambda text: len(model.tokenizer.encode(text,add_special_tokens=True,truncation=False)) <= model.max_seq_length
    metas = []
    for a in raw['articles']:
        for start,end,text in chunks(a,fits):
            ident = f"pubmed:{a['pmid']}:{start}:{end}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"
            metas.append(VectorMetadata(chunk_id=ident,text=text,title=a['title'],doi=a.get('doi'),source='pubmed',url=a['url'],extra={'pmid':a['pmid'],'year':a.get('year'),'model':MODEL,'scope':SCHEMA,'word_start':start,'word_end':end,'retrieved_at':raw['retrieved_at']}))
    require(len({m.chunk_id for m in metas})==len(metas) and bool(metas), 'No unique chunks')
    vectors = np.asarray(model.encode([m.text for m in metas],normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
    require(vectors.shape==(len(metas),DIM) and np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4), 'Invalid embeddings')
    store = FAISSStore(index_dir=str(output/'faiss'),dimension=DIM,index_type='flat')
    store.add(vectors,metas)
    store2 = FAISSStore(index_dir=str(output/'faiss'),dimension=DIM,index_type='flat')
    require(store2.load() and store2.total_vectors==len(metas) and len(store2._metadata)==len(metas), 'Persisted vector/metadata mismatch')
    q = model.encode([QUERY_TEXT],normalize_embeddings=True,show_progress_bar=False)[0]
    require(np.isfinite(q).all() and np.isclose(np.linalg.norm(q),1,atol=1e-4),'Invalid query embedding')
    results = store2.search(q,top_k=5)
    require(bool(results), 'No retrieval results')
    self_result = store2.search(vectors[0],top_k=1)[0]
    require(self_result.score < 1e-5, 'Vector self-retrieval failed')
    report = {'schema':SCHEMA,'status':'prepared_not_published','retrieved_at':raw['retrieved_at'],'graph_nodes':len(nodes),'graph_edges':len(edges),'activity_records':sum(n['kind']=='Activity' for n in nodes),'activity_page_total':raw['activity_page_total'],'activity_rows_fetched':len(raw['activities']),'article_count':len(raw['articles']),'pmids':[a['pmid'] for a in raw['articles']],'vector_count':len(metas),'embedding_model':MODEL,'dimension':DIM,'distance':'squared_l2_lower_is_nearer','query':QUERY_TEXT,'retrieval':[{'rank':r.rank,'distance':r.score,'pmid':r.metadata.extra['pmid'],'title':r.metadata.title,'url':r.metadata.url,'chunk_id':r.chunk_id,'excerpt':r.metadata.text[:300]} for r in results],'self_retrieval_distance':self_result.score,'limitations':['First ChEMBL page only (100 max); no potency pooling or efficacy claims','PubMed search results are not proof of causal relationships','Self-retrieval checks index integrity, not biomedical retrieval accuracy','Live stores unchanged']}
    report['sha256']={f:sha(output/f) for f in ('source_records.json','graph_plan.json','faiss/faiss.index','faiss/faiss.index.meta')}
    write_json(output/'preparation_report.json',report)
    print(json.dumps(report,indent=2,ensure_ascii=True))


LABELS={'Drug','Protein','Structure','Activity','Article'}
RELATIONS={'OBSERVED_IN_STRUCTURE','CONTAINS_TARGET','HAS_REPORTED_ACTIVITY','MEASURED_AGAINST','LITERATURE_SEARCH_HIT','PRIMARY_CITATION'}


def write_graph(tx,nodes,edges):
    for label in sorted(LABELS):
        rows=[n for n in nodes if n['kind']==label]
        if rows:
            tx.run(f'UNWIND $rows AS row MERGE (n:QDDKnowledge:{label} {{qdd_id:row.id, qdd_scope:$scope}}) SET n += row.props',rows=rows,scope=SCHEMA).consume()
    for relation in sorted(RELATIONS):
        rows=[e for e in edges if e['relation']==relation]
        if rows:
            tx.run(f'UNWIND $rows AS row MATCH (a:QDDKnowledge {{qdd_id:row.a, qdd_scope:$scope}}), (b:QDDKnowledge {{qdd_id:row.b, qdd_scope:$scope}}) MERGE (a)-[r:{relation} {{qdd_scope:$scope}}]->(b) SET r.source=row.source, r.source_url=row.url',rows=rows,scope=SCHEMA).consume()
    record=tx.run('MATCH (n:QDDKnowledge {qdd_scope:$scope}) RETURN count(n) AS n',scope=SCHEMA).single()
    require(record['n']==len(nodes),'Graph node count mismatch (existing pilot data may differ)')
    record=tx.run('MATCH (:QDDKnowledge)-[r {qdd_scope:$scope}]->(:QDDKnowledge) RETURN count(r) AS n',scope=SCHEMA).single()
    require(record['n']==len(edges),'Graph edge count mismatch')


def publish(output):
    """Run in one maintenance process, no API/worker/other vector writers running."""
    import faiss
    from config import settings
    from data_storage.neo4j_manager import Neo4jManager
    report=json.loads((output/'preparation_report.json').read_text(encoding='utf-8'))
    require(report['schema']==SCHEMA and report['status']=='prepared_not_published','Invalid preparation report')
    for name in ('source_records.json','graph_plan.json','faiss/faiss.index','faiss/faiss.index.meta'):
        require(sha(output/name)==report['sha256'][name],f'Prepared file changed: {name}')
    raw=json.loads((output/'source_records.json').read_text(encoding='utf-8'))
    nodes,edges=graph_plan(raw)
    require(len(nodes)==report['graph_nodes'] and len(edges)==report['graph_edges'],'Graph plan mismatch')
    require(json.loads((output/'graph_plan.json').read_text(encoding='utf-8'))=={'nodes':nodes,'edges':edges},'Graph plan content mismatch')
    source=output/'faiss'
    index=faiss.read_index(str(source/'faiss.index'))
    meta=json.loads((source/'faiss.index.meta').read_text(encoding='utf-8'))
    require(index.d==DIM and index.ntotal==len(meta)==report['vector_count'] and index.ntotal>0,'Prepared index mismatch')
    live=Path(settings.MODEL_CHECKPOINT_DIR)/'faiss'
    # No overwrite of ANY existing index or sidecar, including an empty persisted index.
    require(not live.exists() or (live.is_dir() and not any(live.iterdir())),f'Live FAISS directory not empty: {live}; refusing overwrite')
    live.parent.mkdir(parents=True,exist_ok=True)
    staged=Path(tempfile.mkdtemp(prefix='.qdd-knowledge-',dir=live.parent))
    graph_committed=False
    try:
        for name in ('faiss.index','faiss.index.meta'):
            shutil.copy2(source/name,staged/name)
            require(sha(staged/name)==sha(source/name),'Staged index copy mismatch')
        manager=Neo4jManager()
        try:
            manager.driver.verify_connectivity()
            with manager.driver.session() as session:
                session.execute_write(write_graph,nodes,edges)
            graph_committed=True
        finally:
            manager.close()
        if live.exists():
            live.rmdir()  # only succeeds if still empty
        staged.rename(live)
        write_json(output/'publication_report.json',{'schema':SCHEMA,'status':'published','published_at':now(),'graph_nodes':len(nodes),'graph_edges':len(edges),'vector_count':index.ntotal,'live_faiss':str(live),'sha256':{name:sha(live/name) for name in ('faiss.index','faiss.index.meta')}})
        print('KNOWLEDGE PUBLISHED:',len(nodes),'nodes,',len(edges),'edges,',index.ntotal,'vectors')
    except Exception:
        if graph_committed:
            print('GRAPH COMMITTED; FAISS PUBLICATION MAY BE INCOMPLETE. Inspect before retrying. No automatic deletion.')
        raise
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--publish',action='store_true')
    parser.add_argument('--exclusive-maintenance-confirmed',action='store_true')
    parser.add_argument('--output',type=Path,default=Path(DEFAULT_OUTPUT))
    args=parser.parse_args()
    if args.prepare:
        prepare(args.output)
    else:
        require(args.exclusive_maintenance_confirmed,'Stop API and worker and confirm exclusive maintenance before publication')
        publish(args.output)


if __name__=='__main__':
    main()
