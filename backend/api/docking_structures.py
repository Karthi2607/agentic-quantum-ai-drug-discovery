"""Read-only verified 5KIR and 1M17 structure access. No coordinate generation or alignment."""
from pathlib import Path
import hashlib
import json
import math
import re
import numpy as np
from rdkit import Chem

DATA = Path('/app/data')
RECEPTOR = 'docking_test/5KIR_receptor.pdbqt'
REFERENCE = 'docking_test/5KIR_RCX_A.pdb'
REFERENCE_HASHES = {
    RECEPTOR: '5342271cb57624d2618e8c7e2c7809e983368ba89f0d5509584360c9326f2db8',
    REFERENCE: 'a2f12f778012975900634b3531e7e2a2940cc6ff9da9815be4c631ffa8cdabc9',
}
EGFR_RECEPTOR = 'egfr_receptor_prep_v1_1_20261208T034230_190367Z/1M17_receptor.pdbqt'
EGFR_REFERENCE = 'egfr_receptor_prep_v1_1_20261208T034230_190367Z/AQ4_crystal.pdb'
TARGETS = {
    '5KIR': (RECEPTOR, REFERENCE, REFERENCE_HASHES[RECEPTOR], REFERENCE_HASHES[REFERENCE], 'Experimental RCX, chain A, residue 601'),
    '1M17': (EGFR_RECEPTOR, EGFR_REFERENCE, '935a898ec8e25d3aa69519b6fda132110b456f6c55cc8473089ea22308f9fc76', '62b9002ac00b80bd0f7e3a28a0c954b01573f523f9165653272dc338e28322e5', 'Experimental AQ4 (erlotinib), chain A'),
}
ELEMENT = {'A':'C','C':'C','N':'N','NA':'N','NS':'N','O':'O','OA':'O','OS':'O','S':'S','SA':'S','P':'P','F':'F','Cl':'Cl','CL':'Cl','Br':'Br','BR':'Br','I':'I','H':'H','HD':'H','HS':'H'}

class StructureError(ValueError):
    pass


def read_saved(root, relative, limit, expected_hash=None):
    root = Path(root).resolve()
    p = root / relative
    if not p.is_relative_to(root) or p.resolve() != p or not p.is_file():
        raise StructureError('Saved structure file missing or unsafe')
    with p.open('rb') as f:
        raw = f.read(limit + 1)
    if not raw or len(raw) > limit:
        raise StructureError('Saved structure file has invalid size')
    digest = hashlib.sha256(raw).hexdigest()
    if expected_hash and digest != expected_hash:
        raise StructureError('Reference structure checksum mismatch')
    return raw.decode('ascii'), digest


def canonical(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        raise StructureError('Invalid molecular identity')
    return Chem.MolToSmiles(m)


def atoms(text, pdbqt=True):
    result = []
    for line in text.splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        try:
            element = ELEMENT.get(line.split()[-1]) if pdbqt else line[76:78].strip().capitalize()
            xyz = tuple(float(line[i:i+8]) for i in (30,38,46))
            serial = int(line[6:11])
            resi = int(line[22:26])
            if not element or not all(math.isfinite(v) and abs(v)<10000 for v in xyz):
                raise ValueError()
        except (ValueError, IndexError):
            raise StructureError('Malformed or unsupported atom record') from None
        result.append({'serial':serial,'element':element,'xyz':xyz,'name':line[12:16].strip(),
                       'chain':line[21:22].strip(),'resi':resi,'icode':line[26:27].strip(),
                       'resn':line[17:20].strip(),'line':line})
    if not result or len({a['serial'] for a in result}) != len(result):
        raise StructureError('Empty or duplicate atom records')
    return result


def heavy(records):
    return [a for a in records if a['element'] != 'H']


def pdb_block(records):
    # Strip PDBQT charges/types, supply correct element; do not move atoms.
    return '\n'.join(a['line'][:66].ljust(76)+a['element'].rjust(2) for a in records)+'\nEND\n'


def models(text):
    result = {}
    current = None
    for line in text.splitlines():
        if line.startswith('MODEL '):
            if current is not None:
                raise StructureError('Nested docking model')
            try: current = int(line.split()[1])
            except (ValueError, IndexError): raise StructureError('Invalid model number') from None
            if current < 1 or current in result: raise StructureError('Invalid/duplicate model number')
            buf = []
        elif line.startswith('ENDMDL'):
            if current is None: raise StructureError('Unexpected ENDMDL')
            result[current] = '\n'.join(buf)+'\n'
            current = None
        elif current is not None:
            buf.append(line)
    if current is not None or not result or len(result)>50:
        raise StructureError('Incomplete or unsupported pose file')
    return result


def pose_record(block):
    vals = [line.split()[3:] for line in block.splitlines() if line.startswith('REMARK VINA RESULT:')]
    if len(vals)!=1 or len(vals[0])!=3:
        raise StructureError('Missing Vina pose scores')
    try: e,lb,ub = map(float,vals[0])
    except ValueError: raise StructureError('Invalid Vina pose scores') from None
    if not all(math.isfinite(v) for v in (e,lb,ub)) or lb<0 or ub<lb:
        raise StructureError('Invalid Vina pose scores')
    return {'energy':e,'rmsd_lb':lb,'rmsd_ub':ub}


def ligand_sdf(block, expected_smiles):
    lines = block.splitlines()
    ss = [l[len('REMARK SMILES '):] for l in lines if l.startswith('REMARK SMILES ') and not l.startswith('REMARK SMILES IDX ')]
    if len(ss)!=1 or canonical(ss[0])!=canonical(expected_smiles):
        raise StructureError('Saved ligand identity mismatch')
    m = Chem.MolFromSmiles(ss[0])
    if m.GetNumAtoms()>256:
        raise StructureError('Ligand exceeds pilot atom limit')
    if any(a.GetAtomicNum()==1 for a in m.GetAtoms()):
        raise StructureError('Explicit hydrogen SMILES not supported by pilot')
    mapping = {}
    try:
        for l in lines:
            if not l.startswith('REMARK SMILES IDX '): continue
            nums = list(map(int,l[len('REMARK SMILES IDX '):].split()))
            if len(nums)%2: raise ValueError()
            for idx, serial in zip(nums[::2], nums[1::2]):
                if idx in mapping: raise ValueError()
                mapping[idx]=serial
    except ValueError: raise StructureError('Invalid Meeko atom mapping') from None
    rec = heavy(atoms(block))
    by_serial = {a['serial']:a for a in rec}
    if set(mapping)!=set(range(1,m.GetNumAtoms()+1)) or set(mapping.values())!=set(by_serial) or len(mapping)!=len(by_serial):
        raise StructureError('Incomplete Meeko heavy-atom mapping')
    conf = Chem.Conformer(m.GetNumAtoms())
    conf.Set3D(True)
    ordered = []
    for i,a in enumerate(m.GetAtoms()):
        record=by_serial[mapping[i+1]]
        if a.GetSymbol()!=record['element']: raise StructureError('Mapped atom element mismatch')
        conf.SetAtomPosition(i,record['xyz'])
        ordered.append(record)
    m.AddConformer(conf,assignId=True)
    # No optimization, hydrogen generation, fitting, or bond inference.
    return Chem.MolToMolBlock(m)+'\n$$$$\n', ordered


def contacts(receptor, ligand, cutoff=4.0):
    r=np.array([a['xyz'] for a in receptor]); l=np.array([a['xyz'] for a in ligand])
    d2=((r[:,None,:]-l[None,:,:])**2).sum(axis=2)
    hits={}
    for i,j in np.argwhere(d2<=cutoff**2):
        a,b=receptor[i],ligand[j]
        key=(a['chain'],a['resi'],a['icode'],a['resn'])
        distance=float(np.sqrt(d2[i,j]))
        if key not in hits or distance<hits[key]['distance_angstrom']:
            hits[key]={'chain':key[0],'resi':key[1],'icode':key[2],'resn':key[3],
                       'distance_angstrom':distance,'receptor_atom':a['name'], 'ligand_atom_serial':b['serial'],
                       'receptor_xyz':a['xyz'],'ligand_xyz':b['xyz']}
    return sorted(hits.values(),key=lambda h:(h['distance_angstrom'],h['chain'],h['resi']))


def cache_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def verify_saved_cache(root, candidate, meta, relative, pose_hash, receptor_hash, target):
    # Preserve the legacy non-cache COX-2 path; require cache provenance for EGFR.
    cache = meta.get('cache') or {}
    if not isinstance(cache, dict):
        raise StructureError('Invalid saved cache metadata')
    hit = cache.get('status') == 'hit'
    stored = cache.get('status') in ('miss', 'invalidated_miss') and cache.get('stored') is True
    if not (hit or stored):
        if target == '5KIR':
            return False
        raise StructureError('Verified EGFR cache evidence required')
    key = cache.get('key')
    if cache.get('schema') != 'qdd_docking_cache_v1' or not isinstance(key, str) or not re.fullmatch('[a-f0-9]{64}', key):
        raise StructureError('Invalid saved cache identity')
    prefix = 'docking_cache_v1/' + key + '/'
    try:
        manifest_text, _ = read_saved(root, prefix+'manifest.json', 100_000)
        envelope = json.loads(manifest_text)
        payload = envelope['payload']; spec = payload['spec']
        if (envelope['sha256'] != cache_digest(payload) or key != cache_digest(spec)
                or payload['schema'] != 'qdd_docking_cache_v1' or spec['schema'] != 'qdd_docking_cache_v1'
                or spec['receptor_sha256'] != receptor_hash or spec['smiles'] != candidate['smiles']
                or payload['poses'] != candidate['docking_poses'] or payload['pose_sha256'] != pose_hash
                or payload['origin'] not in ('live_vina', 'verified_historical_import')):
            raise StructureError('Saved cache provenance mismatch')
        if hit and (cache.get('physical_docking_executed') is not False or cache.get('origin') != payload['origin'] or cache.get('pose_sha256') != pose_hash or cache.get('ligand_sha256') != payload['ligand_sha256']):
            raise StructureError('Saved cache hit mismatch')
        c = spec['config']; pm = payload['metadata']; prep = meta['ligand_preparation']
        settings = dict(box_center=[c['center_x'], c['center_y'], c['center_z']], box_size=[c['size_x'], c['size_y'], c['size_z']], seed=c['seed'], cpu=c['cpu'], exhaustiveness=c['exhaustiveness'], n_poses=c['n_poses'], energy_range=c['energy_range'], simulated=False)
        if (any(meta.get(k) != v or pm.get(k) != v for k,v in settings.items())
                or pm['smiles'] != spec['smiles'] or pm['rmsd_reference'] != 'best_predicted_pose'
                or prep != pm['ligand_preparation'] or prep['pdbqt_sha256'] != payload['ligand_sha256']
                or prep['success'] is not True or prep['schema'] != spec['preparation'] or prep['seed'] != c['seed']):
            raise StructureError('Saved cache settings mismatch')
        read_saved(root, prefix+'poses.pdbqt', 2_000_000, pose_hash)
        read_saved(root, prefix+'ligand.pdbqt', 2_000_000, payload['ligand_sha256'])
        read_saved(root, str(Path(relative).with_name('ligand.pdbqt')), 2_000_000, payload['ligand_sha256'])
    except StructureError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError, UnicodeError, OverflowError):
        raise StructureError('Saved cache evidence invalid or unavailable') from None
    return True


def load_structure(candidate, mode, root=DATA):
    meta=candidate.get('docking_metadata') or {}
    target = candidate.get('docking_receptor_pdb_id')
    if not isinstance(target, str) or target not in TARGETS or candidate.get('docking_success') is not True or meta.get('simulated') is not False or candidate.get('docking_method')!='AutoDock Vina':
        raise StructureError('No supported real docking record')
    receptor_path, reference_path, receptor_hash, reference_hash, reference_label = TARGETS[target]
    if meta.get('receptor')!='/app/data/'+receptor_path or meta.get('rmsd_reference')!='best_predicted_pose':
        raise StructureError('Unsupported docking receptor or RMSD reference')
    if canonical(meta.get('smiles'))!=canonical(candidate.get('smiles')):
        raise StructureError('Docking metadata identity mismatch')
    path=meta.get('pose_file')
    if not isinstance(path,str) or not re.fullmatch(r'/app/data/docking_runs/vina_[A-Za-z0-9_-]+/poses\.pdbqt',path):
        raise StructureError('Unsupported saved pose location')
    relative=path[len('/app/data/'): ]
    raw,pose_hash=read_saved(root,relative,2_000_000)
    verified_cache=verify_saved_cache(root,candidate,meta,relative,pose_hash,receptor_hash,target)
    blocks=models(raw)
    saved=candidate.get('docking_poses') or []
    if len(saved)!=len(blocks) or len({p.get('mode') for p in saved})!=len(saved) or set(blocks)!=set(p.get('mode') for p in saved):
        raise StructureError('Saved pose count/model mismatch')
    modes=[]
    for p in sorted(saved,key=lambda v:v['mode']):
        rec=pose_record(blocks[p['mode']])
        if any(not isinstance(p.get(k),(int,float)) or not math.isfinite(p[k]) or abs(p[k]-v)>0.00051 for k,v in rec.items()):
            raise StructureError('Pose scores differ from persisted result')
        modes.append({'mode':p['mode'],**rec})
    if mode not in blocks: raise StructureError('Requested pose mode unavailable')
    sdf, ligand=ligand_sdf(blocks[mode],candidate['smiles'])
    receptor,rhash=read_saved(root,receptor_path,3_000_000,receptor_hash)
    ref,refhash=read_saved(root,reference_path,100_000,reference_hash)
    rec=heavy(atoms(receptor)); crystal=heavy(atoms(ref,False))
    return {'schema':'qdd_saved_docking_pose_v1','mode':mode,'modes':modes,'smiles':candidate['smiles'],
            'pdb_id':target,'receptor_pdb':pdb_block(rec),'ligand_sdf':sdf,'reference_pdb':pdb_block(crystal),
            'reference_label':reference_label,'receptor_heavy_atoms':len(rec),'ligand_heavy_atoms':len(ligand),
            'reference_heavy_atoms':len(crystal),'contacts':contacts(rec,ligand),'contact_cutoff_angstrom':4.0,
            'rmsd_reference':'best_predicted_pose','sha256':{'receptor':rhash,'experimental_reference':refhash,'pose_file':pose_hash},
            'limitations':'Distance-only heavy-atom proximity; not assigned hydrogen bonds or binding affinity. Reference overlay not aligned or RMSD-scored. '+('Pose and prepared ligand verified against saved cache evidence.' if verified_cache else 'Pose hash calculated at read time, not recorded at docking time.')}
