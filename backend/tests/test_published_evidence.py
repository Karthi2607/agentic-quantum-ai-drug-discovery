import asyncio
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from knowledge_graph import published_evidence as e
from knowledge_graph import node2vec_embedder as n2v
from scripts import download_data as downloader


def meta(pmid,idx=0):
    return dict(chunk_id=f'pubmed:{pmid}:{idx}', title=f'Article {pmid}', text='Excerpt', source='pubmed', url=f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/', extra=dict(pmid=pmid,model=e.MODEL,scope=e.SCOPE))


def test_scope():
    assert e.in_scope(' Rofecoxib ','COX-2') and e.in_scope('rofecoxib','PTGS2')
    assert not e.in_scope('aspirin','COX-2') and not e.in_scope('rofecoxib','COX-1')


def test_dedup_rank_and_provenance():
    hits=e.unique_hits([meta('1'),meta('1',1),meta('2')],[.1,.2,.3],[0,1,2],2)
    assert [h['pmid'] for h in hits]==['1','2']
    assert [h['chunk_rank'] for h in hits]==[1,3]
    assert hits[1]['distance_squared_l2']==.3
    assert hits[1]['url']=='https://pubmed.ncbi.nlm.nih.gov/2/'


def test_bad_hit_rejected():
    with pytest.raises(ValueError): e.unique_hits([meta('1')],[float('nan')],[0],1)
    with pytest.raises(ValueError): e.unique_hits([meta('1')],[.1],[-1],1)
    m=meta('1');m['url']='https://example.com'
    with pytest.raises(ValueError): e.unique_hits([m],[.1],[0],1)


def test_metadata_provenance():
    m=meta('1');raw={'articles':[dict(pmid='1',title=m['title'],url=m['url'])]}
    e.validate_metadata([m],raw,1)
    m['extra']['model']='other'
    with pytest.raises(ValueError): e.validate_metadata([m],raw,1)


def make_graph():
    nodes=[{'id':'a','kind':'Drug','props':{'name':'A','source':'chembl'}}, {'id':'b','kind':'Protein','props':{'name':'B','source':'chembl'}}]
    edges=[{'a':'a','b':'b','relation':'MEASURED_AGAINST','source':'chembl','url':'example'}]
    rows=[dict(id=n['id'],labels=['QDDKnowledge',n['kind']],props=dict(n['props'],qdd_id=n['id'],qdd_scope=e.SCOPE)) for n in nodes]
    return dict(nodes=nodes,edges=edges),rows,[dict(x) for x in edges]


def test_graph_exact():
    plan,rows,edges=make_graph();e.compare_graph(plan,rows,edges)
    rows[0]['props']['source']='fake'
    with pytest.raises(ValueError):e.compare_graph(plan,rows,edges)


def test_graph_missing_duplicate_or_wrong_edge():
    plan,rows,edges=make_graph()
    with pytest.raises(ValueError):e.compare_graph(plan,rows,[])
    with pytest.raises(ValueError):e.compare_graph(plan,rows,edges*2)
    edges[0]['url']='wrong'
    with pytest.raises(ValueError):e.compare_graph(plan,rows,edges)


def test_published_hash_guard(tmp_path):
    plan,_,_=make_graph();raw={'drug':{},'articles':[]}
    def save(name,val):
        p=tmp_path/name;p.write_text(json.dumps(val),encoding='utf-8');return hashlib.sha256(p.read_bytes()).hexdigest()
    sh={'source_records.json':save('source_records.json',raw),'graph_plan.json':save('graph_plan.json',plan),'faiss/faiss.index':'a','faiss/faiss.index.meta':'b'}
    base=dict(schema=e.SCOPE,graph_nodes=2,graph_edges=1,vector_count=1)
    save('preparation_report.json',dict(base,status='prepared_not_published',embedding_model=e.MODEL,dimension=e.DIM,distance='squared_l2_lower_is_nearer',sha256=sh))
    save('publication_report.json',dict(base,status='published',sha256={'faiss.index':'a','faiss.index.meta':'b'}))
    assert e.load_publication(tmp_path)[3]==plan
    save('graph_plan.json',{})
    with pytest.raises(ValueError,match='checksum mismatch'):e.load_publication(tmp_path)


def test_graph_manager_closes_and_no_embedding(monkeypatch):
    plan,rows,edges=make_graph()
    raw={'drug':{'withdrawn_flag':True},'retrieved_at':'date'}
    monkeypatch.setattr(e,'load_publication',lambda *_:({'sha256':{'graph_plan.json':'a'}},{},raw,plan))
    manager=Mock(); manager.driver.session.return_value.__enter__=Mock(return_value=SimpleNamespace(execute_read=lambda _: (rows,edges)))
    manager.driver.session.return_value.__exit__=Mock(return_value=False)
    monkeypatch.setitem(sys.modules,'data_storage.neo4j_manager',SimpleNamespace(Neo4jManager=lambda:manager))
    result=e.graph_evidence('rofecoxib','COX-2')
    assert result['graph_available'] and not result['embedding_available'] and result['repurposing_score'] is None
    assert result['regulatory']['withdrawn_flag'] is True and result['stats']['graph_edges']==1
    manager.close.assert_called_once()


def test_node2vec_unavailable_no_fake(tmp_path,monkeypatch):
    monkeypatch.setattr(n2v,'N2V_OK',False)
    model=n2v.KnowledgeGraphEmbedder(checkpoint_dir=str(tmp_path)); model._embeddings={'old':1}
    with pytest.raises(RuntimeError,match='refusing random'): model.train(SimpleNamespace(number_of_nodes=lambda:1))
    assert model._embeddings=={} and not list(tmp_path.iterdir())


def test_download_failure_no_fabricated_file(tmp_path,monkeypatch):
    import httpx
    def fail(*args,**kwargs):raise RuntimeError('offline')
    monkeypatch.setattr(httpx,'get',fail)
    p=tmp_path/'chembl_cox2.csv'
    assert downloader._fallback_chembl_download('COX2','CHEMBL230',p)==0 and not p.exists()


def test_legacy_stub_cannot_enter_combined_training(tmp_path):
    (tmp_path/'chembl_cox2.csv').write_text('canonical_smiles,active,pchembl_value\nCC,1,7.2\n')
    dest=tmp_path/'combined.csv'
    with pytest.raises(ValueError,match='Unverified'):downloader.write_combined_training_csv(dest,tmp_path)
    assert not dest.exists()


def agent_function(name, **namespace):
    # Execute actual agent function bodies with lightweight external service mocks.
    # Full LangGraph integration is covered by the container regression suite.
    import ast
    source=Path(__file__).resolve().parents[1]/'agents'/'orchestrator.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name==name)
    ns=dict(DrugDiscoveryState=dict,AIMessage=lambda **k:k,HumanMessage=lambda **k:k,
            _log=lambda *a,**k:None,logger=Mock(),json=json,**namespace)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
    return ns[name]


def test_kg_ablation_and_error(monkeypatch):
    fn=agent_function('knowledge_agent')
    mock=Mock(side_effect=ValueError('graph mismatch'));monkeypatch.setattr(e,'graph_evidence',mock)
    state=dict(drug_name='rofecoxib',target_protein='COX-2',use_kg=False)
    disabled=asyncio.run(fn(state))['kg_features'];mock.assert_not_called()
    assert disabled['status']=='disabled' and disabled['repurposing_score'] is None
    state['use_kg']=True
    failed=asyncio.run(fn(state))['kg_features'];mock.assert_called_once()
    assert not failed['graph_available'] and not failed['embedding_available'] and failed['error']=='graph mismatch'


def test_rag_independent_of_pubmed_failure_and_ablation(monkeypatch):
    class Ingestion:
        async def ingest(self,*a):
            return SimpleNamespace(name='Rofecoxib',smiles='CC',molecular_weight=1,cid=5090,chembl_id='CHEMBL122',alogp=1,max_phase=4,source=['pubchem'],pdb_entries=[],bioassays=[])
        async def close(self):pass
    class PubMed:
        async def search_and_fetch(self,*a,**k):raise RuntimeError('offline')
        async def close(self):pass
    evidence={'available':True,'unique_publications':1,'index_vectors':55,'hits':[],'regulatory':{}}
    retrieve=Mock(return_value=evidence);monkeypatch.setattr(e,'retrieve',retrieve)
    fn=agent_function('research_agent',IngestionPipeline=Ingestion,PubMedClient=PubMed,get_llm=Mock(side_effect=RuntimeError('offline')))
    state=dict(drug_name='rofecoxib',target_protein='COX-2',disease='research',errors=[],use_rag=False)
    result=asyncio.run(fn(state));retrieve.assert_not_called()
    assert not result['rag_context'] and result['ingestion_data']['published_rag_evidence']['status']=='disabled'
    state['use_rag']=True
    result=asyncio.run(fn(state));retrieve.assert_called_once()
    assert result['rag_context'] and result['ingestion_data']['published_rag_evidence']==evidence and result['pubmed_articles']==[]
