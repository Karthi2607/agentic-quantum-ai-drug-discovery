"""Offline reference recovery; no HTTP or real docking in these tests."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from data_ingestion import verified_reference as v
from data_ingestion.ingestion_pipeline import IngestionPipeline
from ml_core.constrained_workflow import verify_reference


@pytest.fixture
def source(monkeypatch, tmp_path):
    # Minimal fixture exercises schema/identity and checksum logic; not external evidence.
    raw = {'pubchem': {'CID': 5090, 'SMILES': v.REFERENCE, 'ConnectivitySMILES': v.REFERENCE, 'InChIKey': v.INCHIKEY},
           'drug': {'molecule_chembl_id': 'CHEMBL122', 'molecule_structures': {'canonical_smiles': v.REFERENCE, 'standard_inchi_key': v.INCHIKEY},
                    'molecule_properties': {'full_molformula': 'C17H14O4S', 'full_mwt': '314.36'}, 'withdrawn_flag': True},
           'target': {'target_chembl_id': 'CHEMBL230', 'target_components': [{'accession': 'P35354'}]},
           'entry': {'rcsb_id': '5KIR'}, 'ligands': [{'pdbx_entity_nonpoly': {'comp_id': 'RCX'}}],
           'retrieved_at': 'fixture-only'}
    path = tmp_path/'source_records.json'; path.write_text(json.dumps(raw))
    monkeypatch.setattr(v, 'SOURCE', path)
    monkeypatch.setattr(v, 'SOURCE_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def make_pipeline(pc=None, ch=None):
    pipe = IngestionPipeline.__new__(IngestionPipeline)
    pipe.pubchem = SimpleNamespace(get_compound_by_name=AsyncMock(return_value=pc), get_bioassay_data=AsyncMock(return_value=[]))
    pipe.chembl = SimpleNamespace(search_molecules=AsyncMock(return_value=[] if ch is None else ch))
    pipe.pdb = SimpleNamespace(search_by_protein=AsyncMock(return_value=[{'pdb_id':'5KIR'}]))
    return pipe


def as_data(rec):
    return dict(smiles=rec.smiles, cid=rec.cid, chembl_id=rec.chembl_id,
                sources=rec.source, reference_provenance=rec.reference_provenance)


@pytest.mark.asyncio
@pytest.mark.parametrize('pc,ch', [(None, None), ({'cid':5090}, [{'chembl_id':'CHEMBL122'}]), ({'canonical_smiles':v.REFERENCE}, None)])
async def test_fallback(source, pc, ch):
    pipe = make_pipeline(pc,ch); rec = await pipe.ingest('Rofecoxib','COX-2')
    assert rec.source == [v.LOCAL_SOURCE,'pdb'] and rec.bioassays == []
    pipe.pubchem.get_bioassay_data.assert_not_awaited()
    assert rec.pdb_entries == [{'pdb_id':'5KIR'}]
    data = as_data(rec)
    assert verify_reference('Rofecoxib','COX-2',data)['identity_verified']
    assert verify_reference('Rofecoxib','COX-2',data)['identity_policy'] == 'known_rofecoxib_pinned_local_reference_v1'


@pytest.mark.asyncio
async def test_transport_exceptions(source):
    p = make_pipeline(); p.pubchem.get_compound_by_name.side_effect = TimeoutError('offline'); p.chembl.search_molecules.side_effect = RuntimeError('offline')
    rec = await p.ingest('Rofecoxib','PTGS2')
    assert rec.reference_provenance['mode']=='local_snapshot'


@pytest.mark.asyncio
@pytest.mark.parametrize('pc,ch,live', [({'cid':5090,'canonical_smiles':v.REFERENCE},None,'pubchem'), (None,[{'chembl_id':'CHEMBL122','canonical_smiles':v.REFERENCE}],'chembl')])
async def test_live_preferred(source,pc,ch,live):
    source.unlink() # no dependency on local snapshot for live valid identity
    rec = await make_pipeline(pc,ch).ingest('Rofecoxib','COX-2')
    assert live in rec.source and v.LOCAL_SOURCE not in rec.source and not rec.reference_provenance
    assert verify_reference('Rofecoxib','COX-2',as_data(rec))['identity_verified']


@pytest.mark.asyncio
@pytest.mark.parametrize('pc,ch', [({'cid':123},None), ({'cid':5090,'canonical_smiles':'CCO'},None), (None,[{'chembl_id':'CHEMBL123'}]), (None,[{'chembl_id':'CHEMBL122','canonical_smiles':'CCO'}]), ({'cid':5090,'canonical_smiles':v.REFERENCE},[{'chembl_id':'CHEMBL122','canonical_smiles':'CCO'}]), ({'cid':5090,'inchikey':'WRONG'},None), ({'canonical_smiles':v.REFERENCE,'isomeric_smiles':'CCO'},None)])
async def test_conflicts_fail_closed(source,pc,ch):
    with pytest.raises(ValueError,match='Conflicting live'):
        await make_pipeline(pc,ch).ingest('Rofecoxib','COX-2')


@pytest.mark.asyncio
@pytest.mark.parametrize('name,target',[('Aspirin','COX-2'),('Rofecoxib','EGFR'),('Rofecoxib',None)])
async def test_outside_scope(source,name,target):
    rec=await make_pipeline().ingest(name,target)
    assert rec.smiles is None and v.LOCAL_SOURCE not in rec.source


@pytest.mark.asyncio
@pytest.mark.parametrize('damage',['missing','corrupt'])
async def test_snapshot_integrity(source,damage):
    if damage=='missing': source.unlink()
    else: source.write_bytes(b'corrupt')
    with pytest.raises((ValueError,FileNotFoundError)):
        await make_pipeline().ingest('Rofecoxib','COX-2')


@pytest.mark.asyncio
@pytest.mark.parametrize('damage',['provenance','live_label','observations','after_ingestion'])
async def test_validation_rejects_tampering(source,damage):
    data=as_data(await make_pipeline().ingest('Rofecoxib','COX-2'))
    if damage=='provenance': data['reference_provenance']['source_sha256']='0'*64
    elif damage=='live_label': data['sources'].append('pubchem')
    elif damage=='observations': data['reference_provenance']['live_observations']['pubchem']='verified_live'
    else: source.write_bytes(b'corrupted after ingest')
    with pytest.raises(ValueError): verify_reference('Rofecoxib','COX-2',data)
