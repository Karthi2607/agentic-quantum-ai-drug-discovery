"""Offline regression checks; no database writes or external network."""
import hashlib
import numpy as np
import pytest
from rdkit import Chem
from api import docking_structures as ds


def atom(serial,name,element,xyz,chain='A',resi=1,resn='GLY'):
    x,y,z=xyz
    return f'ATOM  {serial:5d} {name:4s} {resn:3s} {chain}{resi:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00     0.000 {element}'


@pytest.fixture
def case(tmp_path,monkeypatch):
    receptor=atom(1,'CA','C',(0,0,0))+ '\n'+atom(2,'O','OA',(10,0,0),resi=2)+'\n'
    reference=ds.pdb_block(ds.atoms(atom(1,'C','C',(3,0,0),resn='RCX')))
    for path,txt in [(ds.RECEPTOR,receptor),(ds.REFERENCE,reference)]:
        p=tmp_path/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(txt)
    monkeypatch.setattr(ds,'REFERENCE_HASHES',{p:hashlib.sha256((tmp_path/p).read_bytes()).hexdigest() for p in (ds.RECEPTOR,ds.REFERENCE)})
    raw='MODEL 1\nREMARK VINA RESULT: -8.0 0.0 0.0\nREMARK SMILES CO\nREMARK SMILES IDX 1 2 2 1\n'+atom(1,'O','OA',(4,0,0),resn='UNL')+'\n'+atom(2,'C','C',(2.6,0,0),resn='UNL')+'\nENDMDL\n'
    p=tmp_path/'docking_runs/vina_test/poses.pdbqt';p.parent.mkdir(parents=True);p.write_text(raw)
    candidate={'rank':1,'smiles':'CO','docking_success':True,'docking_receptor_pdb_id':'5KIR','docking_method':'AutoDock Vina','docking_metadata':{'simulated':False,'receptor':'/app/data/'+ds.RECEPTOR,'pose_file':'/app/data/docking_runs/vina_test/poses.pdbqt','smiles':'CO','rmsd_reference':'best_predicted_pose'},'docking_poses':[{'mode':1,'energy':-8.,'rmsd_lb':0.,'rmsd_ub':0.}]}
    return tmp_path,p,candidate


def test_exact_coordinates_and_bonds(case):
    root,p,c=case;d=ds.load_structure(c,1,root)
    m=Chem.MolFromMolBlock(d['ligand_sdf'].split('$$$$')[0],removeHs=False)
    assert Chem.MolToSmiles(m)=='CO'
    assert np.allclose(m.GetConformer().GetPositions(),[[2.6,0,0],[4,0,0]],atol=1e-5)
    assert d['ligand_heavy_atoms']==2 and len(d['contacts'])==1
    assert d['contacts'][0]['distance_angstrom']==pytest.approx(2.6)
    assert d['contacts'][0]['ligand_atom_serial']==2
    assert d['sha256']['pose_file']==hashlib.sha256(p.read_bytes()).hexdigest()


def test_reject_missing_pose(case):
    root,p,c=case;p.unlink()
    with pytest.raises(ds.StructureError):ds.load_structure(c,1,root)


def test_reject_path_traversal(case):
    root,p,c=case;c['docking_metadata']['pose_file']='/app/data/docking_runs/vina_test/../../private.txt'
    with pytest.raises(ds.StructureError):ds.load_structure(c,1,root)


def test_reject_symlink(case):
    root,p,c=case;other=p.with_name('other.pdbqt');p.rename(other);p.symlink_to(other)
    with pytest.raises(ds.StructureError):ds.load_structure(c,1,root)


def test_reject_changed_receptor(case):
    root,p,c=case;(root/ds.RECEPTOR).write_text('changed')
    with pytest.raises(ds.StructureError,match='checksum'):ds.load_structure(c,1,root)


def test_reject_scores(case):
    root,p,c=case;c['docking_poses'][0]['energy']=-9
    with pytest.raises(ds.StructureError,match='scores'):ds.load_structure(c,1,root)


def test_reject_wrong_smiles(case):
    root,p,c=case;c['smiles']='CC';c['docking_metadata']['smiles']='CC'
    with pytest.raises(ds.StructureError,match='identity'):ds.load_structure(c,1,root)


def test_reject_missing_mapping(case):
    root,p,c=case;p.write_text(p.read_text().replace('1 2 2 1','1 2'))
    with pytest.raises(ds.StructureError,match='mapping'):ds.load_structure(c,1,root)


def test_reject_duplicate_models(case):
    root,p,c=case;p.write_text(p.read_text()*2)
    with pytest.raises(ds.StructureError,match='duplicate'):ds.load_structure(c,1,root)


def test_reject_unknown_mode(case):
    root,p,c=case
    with pytest.raises(ds.StructureError,match='mode'):ds.load_structure(c,2,root)


def test_reject_simulated(case):
    root,p,c=case;c['docking_metadata']['simulated']=True
    with pytest.raises(ds.StructureError,match='real'):ds.load_structure(c,1,root)
