"""Offline contract tests. All biomedical fixture values are synthetic test data."""
import copy
import pytest
from scripts import qdd_knowledge_pilot as p

SMILES='CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1'

@pytest.fixture
def raw():
    return {'pubchem':{'CID':p.CID,'InChIKey':p.INCHIKEY,'SMILES':SMILES},
            'drug':{'molecule_chembl_id':p.DRUG,'molecule_structures':{'standard_inchi_key':p.INCHIKEY,'canonical_smiles':SMILES}},
            'target':{'target_chembl_id':p.TARGET,'organism':'Homo sapiens','target_type':'SINGLE PROTEIN','target_components':[{'accession':p.ACCESSION}]},
            'entry':{'rcsb_id':p.PDB},'polymers':[{'rcsb_polymer_entity_container_identifiers':{'reference_sequence_identifiers':[{'database_name':'UniProt','database_accession':p.ACCESSION}]}}],
            'ligands':[{'pdbx_entity_nonpoly':{'comp_id':p.LIGAND}}],
            'activities':[{'activity_id':1,'molecule_chembl_id':p.DRUG,'target_chembl_id':p.TARGET,'standard_type':'IC50','standard_value':'123','standard_units':'nM','standard_relation':'>','data_validity_comment':'test only'}],
            'articles':[{'pmid':'1','title':'Synthetic fixture','abstract':'Synthetic fixture text','url':'https://pubmed.ncbi.nlm.nih.gov/1/'}],
            'primary_pmid':'1','requested_pmids':['1'],'retrieved_at':'2000-01-01T00:00:00+00:00'}


def test_plan_provenance(raw):
    n,e=p.graph_plan(raw)
    assert len(n)==5 and len(e)==6
    assert len({row['id'] for row in n})==len(n)
    a=next(row['props'] for row in n if row['kind']=='Activity')
    assert a['standard_relation']=='>' and a['standard_units']=='nM' and a['standard_value']=='123'
    assert a['data_validity_comment']=='test only'
    assert all(row['props']['source_url'].startswith('https://') for row in n)
    assert all(row['url'].startswith('https://') for row in e)
    assert 'INHIBITS' not in {row['relation'] for row in e}

@pytest.mark.parametrize('field,value',[('CID',1),('InChIKey','wrong'),('SMILES','CC')])
def test_reject_mismatched_compound(raw,field,value):
    raw['pubchem'][field]=value
    with pytest.raises(ValueError):p.validate(raw)

@pytest.mark.parametrize('mutation',[lambda r:r['target'].update(organism='Mus musculus'),lambda r:r['target'].update(target_components=[]),lambda r:r.update(polymers=[]),lambda r:r.update(ligands=[]),lambda r:r['activities'][0].update(target_chembl_id='OTHER'),lambda r:r.update(articles=[]),lambda r:r['activities'][0].update(standard_relation=None)])
def test_fail_closed(raw,mutation):
    mutation(raw)
    with pytest.raises(ValueError):p.validate(raw)


def test_dedup_and_conflict(raw):
    raw['activities'].append(copy.deepcopy(raw['activities'][0]))
    assert len(p.validate(raw)[1])==1
    raw['activities'][1]['standard_value']='999'
    with pytest.raises(ValueError):p.validate(raw)


def test_pubmed_parser():
    xml='<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article><ArticleTitle>A <i>test</i></ArticleTitle><Abstract><AbstractText>First</AbstractText><AbstractText>Second</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle><PubmedArticle><MedlineCitation><PMID>2</PMID><Article><ArticleTitle>Other</ArticleTitle><Abstract><AbstractText>Other</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>'
    rows=p.parse_pubmed(xml,{'1'})
    assert len(rows)==1 and rows[0]['title']=='A test' and rows[0]['abstract']=='First\nSecond'
    assert p.parse_pubmed(xml,{'3'})==[]


def test_token_budget_and_complete_coverage():
    words=[f'w{i}' for i in range(200)]
    rows=p.chunks({'title':'test','abstract':' '.join(words)},lambda s:len(s.split())<=40)
    assert rows[0][0]==0 and rows[-1][1]==len(words)
    assert set(i for start,end,_ in rows for i in range(start,end))==set(range(len(words)))
    assert all(len(text.split())<=40 for _,_,text in rows)
    with pytest.raises(ValueError):p.chunks({'title':'long','abstract':'test'},lambda s:False)


def test_no_silent_network_fallback():
    import httpx
    with httpx.Client(transport=httpx.MockTransport(lambda req:httpx.Response(503))) as client:
        with pytest.raises(httpx.HTTPStatusError):p.fetch(client)


def test_graph_writer_scope(raw):
    nodes,edges=p.graph_plan(raw)
    class Result:
        def __init__(self,n=0):self.n=n
        def consume(self):pass
        def single(self):return {'n':self.n}
    class Tx:
        def __init__(self):self.queries=[]
        def run(self,query,**kwargs):
            self.queries.append((query,kwargs))
            return Result(len(nodes) if 'count(n)' in query else len(edges))
    tx=Tx();p.write_graph(tx,nodes,edges)
    assert all(kwargs['scope']==p.SCHEMA for _,kwargs in tx.queries)
    assert all('DELETE' not in q for q,_ in tx.queries)
    assert any('MERGE' in q for q,_ in tx.queries)


def test_real_faiss_roundtrip_if_installed(tmp_path):
    pytest.importorskip('faiss')
    import numpy as np
    from vector_store.faiss_store import FAISSStore,VectorMetadata
    vectors=np.zeros((2,p.DIM),dtype=np.float32);vectors[0,0]=1;vectors[1,1]=1
    store=FAISSStore(index_dir=str(tmp_path),dimension=p.DIM,index_type='flat')
    store.add(vectors,[VectorMetadata(chunk_id='fixture-1',text='synthetic fixture one',source='test'),VectorMetadata(chunk_id='fixture-2',text='synthetic fixture two',source='test')])
    restored=FAISSStore(index_dir=str(tmp_path),dimension=p.DIM,index_type='flat')
    assert restored.load() and restored.total_vectors==2
    result=restored.search(vectors[1],top_k=1)[0]
    assert result.chunk_id=='fixture-2' and result.score==pytest.approx(0)
