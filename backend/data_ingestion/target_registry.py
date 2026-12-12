"""Pinned Erlotinib/EGFR profile; raw Vina candidate scoring is exploratory."""
import hashlib
import re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors
ROOT = Path(__file__).resolve().parents[1]
SMILES = "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"
INCHIKEY = "AAKJLRGGTJKAMG-UHFFFAOYSA-N"
SOURCE = "local_verified_egfr_reference"
ARTIFACTS = {'data/egfr_reference_audit_v1_20261208T033517_603604Z/1M17.pdb': '5b020cd186307d657de80611793554b074f6936a3443d33f81d9b1a58004962e', 'data/egfr_reference_audit_v1_20261208T033517_603604Z/1M17_entry.json': 'fd0c60f0e838d264d1049b6a0a751ddfc71b48eb87215fd35d57cdaaf8d92e12', 'data/egfr_reference_audit_v1_20261208T033517_603604Z/1M17_polymer_1.json': 'e3a2b60293cbd6ea9cd900e4f28bd66173f499786a469ad7b353de4d34389d9a', 'data/egfr_reference_audit_v1_20261208T033517_603604Z/AQ4_ideal.sdf': 'ca37d8bf0aaab94e2e0d6fdbe1c74b9399038e29fbf37a34ed773c12fa0a77b9', 'data/egfr_reference_audit_v1_20261208T033517_603604Z/pubchem_176870.json': '2bafa117178cc8031db2f25b7e7e674446e5bb593fe97d2b7a047a4ea766a1c3', 'data/egfr_receptor_prep_v1_1_20261208T034230_190367Z/1M17_core_clean.pdb': '00fdea096f47087d8074bf6a0024d4dfc5ac3871375b8e9430cdcf1a43359713', 'data/egfr_receptor_prep_v1_1_20261208T034230_190367Z/1M17_core_fixed.pdb': '5f0f545c327edc4f6b03bddec96b8484d52b14885a387cf9b16a97cdd995b6e7', 'data/egfr_receptor_prep_v1_1_20261208T034230_190367Z/1M17_core_meeko_names.pdb': '0171958c1f98b28af9d8626a79d2da5801ce722dc3f66153833068506291a8e7', 'data/egfr_receptor_prep_v1_1_20261208T034230_190367Z/1M17_receptor.pdbqt': '935a898ec8e25d3aa69519b6fda132110b456f6c55cc8473089ea22308f9fc76', 'data/egfr_receptor_prep_v1_1_20261208T034230_190367Z/AQ4_crystal.pdb': '62b9002ac00b80bd0f7e3a28a0c954b01573f523f9165653272dc338e28322e5', 'data/egfr_receptor_prep_v1_1_20261208T034230_190367Z/meeko.log': 'c5e0ac1a4db922dc66cf5a91c746fb581755378339b17c8b4dcda110a333630a', 'data/egfr_reference_audit_v1_20261208T033517_603604Z/reference_audit.json': '2c8afb16e161c358665652e815c7ba54b3bab685b5e6ee4278f07db179c2895c', 'data/egfr_receptor_prep_v1_1_20261208T034230_190367Z/receptor_prep.json': '9ebba881ebed7fda6717fad15a574e6ab11d86cc26d5880264528b8dc393f7fa', 'data/egfr_hinge_prospective_v1_20261208T041428_171580Z/prospective.json': '542d69f233fcdad538979536f2b2d2bd6b620094ed91f3bf5c434fd0e49ab100'}
RECEPTOR = 'data/egfr_receptor_prep_v1_1_20261208T034230_190367Z/1M17_receptor.pdbqt'
CENTER = (21.6975, 0.303, 52.0925)
SIZE = (25.709, 20.0, 20.0)
PROSPECTIVE_SHA = '542d69f233fcdad538979536f2b2d2bd6b620094ed91f3bf5c434fd0e49ab100'

def is_egfr_target(target):
    return re.sub(r"[^A-Z0-9]", "", str(target).upper()) in {"EGFR", "1M17", "ERBB1", "HER1", "P00533", "EPIDERMALGROWTHFACTORRECEPTOR"}

def require_pair(name, target):
    if not is_egfr_target(target) or str(name).strip().casefold() != "erlotinib":
        raise ValueError("EGFR profile supports only Erlotinib/EGFR (1M17)")

def verify_artifacts(root=None):
    root = ROOT if root is None else Path(root)
    for rel, expected in ARTIFACTS.items():
        path = root / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("EGFR evidence checksum mismatch: " + rel)
    return True

def snapshot(name, target):
    require_pair(name, target)
    verify_artifacts()
    mol = Chem.MolFromSmiles(SMILES)
    if mol is None or mol.GetNumHeavyAtoms() != 29 or Chem.MolToInchiKey(mol) != INCHIKEY:
        raise ValueError("EGFR reference chemistry mismatch")
    return dict(smiles=Chem.MolToSmiles(mol), cid=176870, inchikey=INCHIKEY,
                molecular_formula="C22H23N3O4", molecular_weight=float(Descriptors.MolWt(mol)),
                provenance=dict(schema="qdd_target_registry_v1", mode="pinned_egfr_snapshot",
                  receptor_pdb_id="1M17", target_uniprot="P00533", ligand_ccd="AQ4",
                  receptor_sha256=ARTIFACTS[RECEPTOR], reference_validation_sha256=PROSPECTIVE_SHA,
                  pubchem_url="https://pubchem.ncbi.nlm.nih.gov/compound/176870",
                  pdb_url="https://www.rcsb.org/structure/1M17",
                  reference_pose_validation="same_complex_hinge_selection_new_seeds_4_of_4",
                  raw_vina_top1_validation="failed_strict_gate", candidate_ranking="exploratory_raw_vina"))

def verify_egfr(name, target, data):
    local = snapshot(name, target)
    mol = Chem.MolFromSmiles(data.get("smiles") or "")
    if (mol is None or Chem.MolToInchiKey(mol) != INCHIKEY or
        Chem.MolToSmiles(mol) != local["smiles"] or str(data.get("cid")) != "176870" or
        data.get("chembl_id") is not None or data.get("sources") != [SOURCE] or
        data.get("reference_provenance") != local["provenance"] or data.get("error")):
        raise ValueError("EGFR reference identity or provenance mismatch")
    return dict(data, canonical_smiles=local["smiles"], identity_verified=True,
                identity_policy="pinned_egfr_reference_v1", receptor_pdb_id="1M17")

def configure_target(pipeline, target):
    if not is_egfr_target(target):
        from docking.docking_pipeline import configure_reference_target
        return configure_reference_target(pipeline, target)
    verify_artifacts()
    pipeline.set_binding_site(center=CENTER, size=SIZE)
    return str(ROOT / RECEPTOR)

def limitations_for(target, legacy):
    if not is_egfr_target(target):
        return list(legacy)
    return ["Exploratory Erlotinib/EGFR (1M17) workflow; single docking seed.",
            "Raw Vina top-1 reference pose gate failed; hinge-aware reference selection passed 4/4 new seeds for the same complex only.",
            "Candidate ranking and reference score use unmodified raw Vina; hinge-aware selection is not validated for novel molecules and is not applied.",
            "Published COX-2-specific KG/RAG snapshot is not used for EGFR."] + list(legacy[1:])
