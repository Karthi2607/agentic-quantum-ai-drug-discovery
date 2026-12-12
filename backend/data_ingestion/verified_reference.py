"""Scope-limited, fail-closed reference identity recovery from pinned source evidence."""
import hashlib
import json
import re
from pathlib import Path
from rdkit import Chem

SOURCE = Path('/app/data/knowledge_pilot_v1/source_records.json')
SOURCE_SHA256 = 'effd6af48c7963f0fe12302de9351e5b819fc79bff55b05a376bc20d8fda1b5b'
REFERENCE = 'CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1'
INCHIKEY = 'RZJQGNCSTQAWON-UHFFFAOYSA-N'
LOCAL_SOURCE = 'local_verified_reference'


def in_scope(name, target):
    return str(name).strip().casefold() == 'rofecoxib' and re.sub(r'[^A-Z0-9]', '', str(target).upper()) in {
        'COX2', '5KIR', 'PTGS2', 'CYCLOOXYGENASE2', 'PROSTAGLANDINENDOPEROXIDESYNTHASE2'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def same_structure(value):
    mol = Chem.MolFromSmiles(value) if isinstance(value, str) and value else None
    return mol is not None and Chem.MolToSmiles(mol, isomericSmiles=True) == REFERENCE and Chem.MolToInchiKey(mol) == INCHIKEY


def snapshot():
    raw = SOURCE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA256, 'Local reference snapshot checksum mismatch')
    data = json.loads(raw)
    pc, ch = data['pubchem'], data['drug']
    structure = ch['molecule_structures']
    require(str(pc['CID']) == '5090' and ch['molecule_chembl_id'] == 'CHEMBL122', 'Local reference identifiers mismatch')
    require(all(same_structure(s) for s in (pc['SMILES'], pc['ConnectivitySMILES'], structure['canonical_smiles'])), 'Local reference structures mismatch')
    require(pc['InChIKey'] == structure['standard_inchi_key'] == INCHIKEY, 'Local reference InChIKey mismatch')
    require(data['target']['target_chembl_id'] == 'CHEMBL230' and any(c['accession'] == 'P35354' for c in data['target']['target_components']), 'Local reference target mismatch')
    require(data['entry']['rcsb_id'] == '5KIR' and any(l['pdbx_entity_nonpoly']['comp_id'] == 'RCX' for l in data['ligands']), 'Local reference complex mismatch')
    require(ch['withdrawn_flag'] is True, 'Local reference withdrawal provenance mismatch')
    return dict(smiles=REFERENCE, cid=5090, chembl_id='CHEMBL122', inchikey=INCHIKEY,
                molecular_formula=ch['molecule_properties']['full_molformula'],
                molecular_weight=float(ch['molecule_properties']['full_mwt']),
                provenance=dict(schema='qdd_verified_reference_v1', mode='local_snapshot',
                    source_sha256=SOURCE_SHA256, retrieved_at=data['retrieved_at'],
                    pubchem_url='https://pubchem.ncbi.nlm.nih.gov/compound/5090',
                    chembl_url='https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL122',
                    pdb_url='https://www.rcsb.org/structure/5KIR', inchikey=INCHIKEY,
                    target_uniprot='P35354', receptor_pdb_id='5KIR', withdrawn_flag=True))


def observe(raw, source):
    """Distinguish no returned data from conflicting data; never overwrite a conflict."""
    if isinstance(raw, BaseException) and not isinstance(raw, Exception):
        raise raw
    if raw is None or isinstance(raw, Exception) or raw == {}:
        return 'unavailable_or_empty'
    require(isinstance(raw, dict), 'Malformed live reference record: '+source)
    id_key, expected = ('cid', '5090') if source == 'pubchem' else ('chembl_id', 'CHEMBL122')
    ident = raw.get(id_key)
    require(ident is None or str(ident) == expected, 'Conflicting live reference identifier: '+source)
    structures = [raw.get(k) for k in ('canonical_smiles','isomeric_smiles') if raw.get(k) not in (None, '')]
    require(all(same_structure(s) for s in structures), 'Conflicting live reference structure: '+source)
    require(raw.get('inchikey') in (None, '', INCHIKEY), 'Conflicting live reference InChIKey: '+source)
    return 'verified_live' if ident is not None and structures else 'incomplete'


def resolve(name, target, pc, ch):
    if not in_scope(name, target):
        return None
    if isinstance(ch, BaseException) and not isinstance(ch, Exception):
        raise ch
    if isinstance(ch, list):
        require(len(ch) <= 1, 'Unexpected multiple ChEMBL reference records')
        ch = ch[0] if ch else None
    elif ch is not None and not isinstance(ch, Exception):
        raise ValueError('Malformed ChEMBL reference response')
    observed = {'pubchem': observe(pc, 'pubchem'), 'chembl': observe(ch, 'chembl')}
    if 'verified_live' in observed.values():
        return None
    local = snapshot()
    local['provenance']['live_observations'] = observed
    return local


def verify_local(data):
    local = snapshot()
    p = data.get('reference_provenance')
    require(isinstance(p, dict), 'Missing local reference provenance')
    observations = p.get('live_observations')
    require(isinstance(observations, dict) and set(observations) == {'pubchem','chembl'} and all(v in ('incomplete','unavailable_or_empty') for v in observations.values()), 'Invalid local reference observations')
    require(p == dict(local['provenance'], live_observations=observations), 'Local reference provenance mismatch')
    require(data.get('sources') is not None and not {'pubchem','chembl'}.intersection(data['sources']), 'Local identity mislabeled as live')
    require(str(data.get('cid')) == '5090' and data.get('chembl_id') == 'CHEMBL122' and same_structure(data.get('smiles')), 'Local reference identity mismatch')
    return True
