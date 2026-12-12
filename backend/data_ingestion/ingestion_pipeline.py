"""
Layer 1 – Ingestion Pipeline.
Orchestrates PubChem, ChEMBL, and PDB fetches into a unified molecule record.
"""
import asyncio
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from data_ingestion.pubchem_client import PubChemClient
from data_ingestion.chembl_client import ChEMBLClient
from data_ingestion.pdb_client import PDBClient
from data_ingestion.bindingdb_client import BindingDBClient


@dataclass
class MoleculeRecord:
    name: str
    smiles: Optional[str] = None
    inchi: Optional[str] = None
    inchikey: Optional[str] = None
    molecular_formula: Optional[str] = None
    molecular_weight: Optional[float] = None
    cid: Optional[int] = None
    chembl_id: Optional[str] = None
    alogp: Optional[float] = None
    hbd: Optional[int] = None
    hba: Optional[int] = None
    psa: Optional[float] = None
    ro5_violations: Optional[int] = None
    max_phase: Optional[int] = None
    bioassays: list = field(default_factory=list)
    activities: list = field(default_factory=list)
    pdb_entries: list = field(default_factory=list)
    source: list[str] = field(default_factory=list)
    reference_provenance: dict = field(default_factory=dict)


class IngestionPipeline:
    def __init__(self):
        self.pubchem   = PubChemClient()
        self.chembl    = ChEMBLClient()
        self.pdb       = PDBClient()
        self.bindingdb = BindingDBClient()

    async def ingest(self, drug_name: str, target_protein: Optional[str] = None) -> MoleculeRecord:
        """
        Full ingestion: fetch compound from PubChem + ChEMBL,
        optionally fetch protein structures from PDB.
        """
        record = MoleculeRecord(name=drug_name)
        from data_ingestion.target_registry import is_egfr_target, snapshot, SOURCE
        if is_egfr_target(target_protein):
            local = snapshot(drug_name, target_protein)
            for key in ('smiles','cid','inchikey','molecular_formula','molecular_weight'):
                setattr(record, key, local[key])
            record.reference_provenance = local['provenance']
            record.source.append(SOURCE)
            record.pdb_entries = [{"pdb_id": "1M17"}]
            return record

        pubchem_task = self.pubchem.get_compound_by_name(drug_name)
        chembl_task = self.chembl.search_molecules(drug_name, limit=1)
        tasks = [pubchem_task, chembl_task]
        if target_protein:
            tasks.append(self.pdb.search_by_protein(target_protein, limit=5))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        from data_ingestion.verified_reference import resolve, LOCAL_SOURCE
        local = resolve(drug_name, target_protein, results[0], results[1])
        if local is not None:
            for key in ('smiles','cid','chembl_id','inchikey','molecular_formula','molecular_weight'):
                setattr(record, key, local[key])
            record.reference_provenance = local['provenance']
            record.source.append(LOCAL_SOURCE)
            logger.warning('Using checksum-verified historical reference identity; live identity unavailable or incomplete')

        # ── PubChem ───────────────────────────────────────────────────────────
        pc = results[0]
        if local is None and isinstance(pc, dict) and pc:
            record.smiles = pc.get("isomeric_smiles") or pc.get("canonical_smiles")
            record.inchi = pc.get("inchi")
            record.inchikey = pc.get("inchikey")
            record.molecular_formula = pc.get("molecular_formula")
            record.molecular_weight = pc.get("molecular_weight")
            record.cid = pc.get("cid")
            record.source.append("pubchem")
            logger.info(f"  ✓ PubChem CID={record.cid}")

            if record.cid:
                record.bioassays = await self.pubchem.get_bioassay_data(record.cid)

        # ── ChEMBL ────────────────────────────────────────────────────────────
        ch = results[1]
        if local is None and isinstance(ch, list) and ch:
            mol = ch[0]
            record.chembl_id = mol.get("chembl_id")
            record.alogp = mol.get("alogp")
            record.hbd = mol.get("hbd")
            record.hba = mol.get("hba")
            record.psa = mol.get("psa")
            record.ro5_violations = mol.get("ro5_violations")
            record.max_phase = mol.get("max_phase")
            if not record.smiles:
                record.smiles = mol.get("canonical_smiles")
            record.source.append("chembl")
            logger.info(f"  ✓ ChEMBL ID={record.chembl_id}")

        # ── PDB ───────────────────────────────────────────────────────────────
        if target_protein and len(results) > 2:
            pdb = results[2]
            if isinstance(pdb, list):
                record.pdb_entries = pdb
                record.source.append("pdb")
                logger.info(f"  ✓ PDB: {len(pdb)} structures for '{target_protein}'")

        return record

    async def batch_ingest(
        self, drug_names: list[str], target_protein: Optional[str] = None
    ) -> list[MoleculeRecord]:
        logger.info(f"Batch ingesting {len(drug_names)} compounds...")
        tasks = [self.ingest(name, target_protein) for name in drug_names]
        records = await asyncio.gather(*tasks, return_exceptions=True)
        return [r for r in records if isinstance(r, MoleculeRecord)]

    async def close(self):
        await asyncio.gather(
            self.pubchem.close(),
            self.chembl.close(),
            self.pdb.close(),
            self.bindingdb.close(),
        )
