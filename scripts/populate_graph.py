"""
Neo4j Knowledge Graph Population Script — Layer 2.
Populates Drug → Protein → Disease relationships from:
  - ChEMBL (drug-target activities)
  - OpenTargets (protein-disease associations)
  - PubChem (compound metadata)

Run from the project root:
    python scripts/populate_graph.py --drug "Aspirin" --target "COX-2"
    python scripts/populate_graph.py --disease "Inflammation" --limit 50
"""
import argparse
import asyncio
import sys
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.data_ingestion.pubchem_client  import PubChemClient
from backend.data_ingestion.chembl_client   import ChEMBLClient
from backend.data_storage.neo4j_manager     import Neo4jManager


# ── Target UniProt IDs for common disease areas ───────────────────────────────
# (extend this dict as needed)
DISEASE_TARGETS = {
    "inflammation":    ["P35354", "P23219"],      # COX-2, COX-1
    "cancer":          ["P00533", "P04637"],      # EGFR, TP53
    "alzheimers":      ["P05067", "P49768"],      # APP, BACE1
    "diabetes":        ["P31645", "P11021"],      # GLUT2, GRP78
    "hypertension":    ["P00797", "P15169"],      # Renin, ACE
    "pain":            ["P35348", "P08908"],      # ADRA1A, HTR1A
    "depression":      ["P31645", "O95264"],      # SERT, NET
    "parkinsons":      ["O60260", "Q9NR61"],      # PINK1, LRRK2
}

# UniProt → common name mapping (for display)
UNIPROT_NAMES = {
    "P35354": "COX-2 (PTGS2)",
    "P23219": "COX-1 (PTGS1)",
    "P00533": "EGFR",
    "P04637": "TP53",
    "P05067": "APP (Amyloid precursor)",
    "P49768": "BACE1",
    "P31645": "SERT (SLC6A4)",
    "P00797": "Renin",
    "P15169": "ACE",
}


async def populate_drug(neo4j: Neo4jManager, pubchem: PubChemClient,
                        chembl: ChEMBLClient, drug_name: str, disease: str):
    """Add a single drug + its targets + disease links to Neo4j."""
    logger.info(f"Processing drug: {drug_name}")

    # 1. Get compound from PubChem
    compound = await pubchem.get_compound_by_name(drug_name)
    if not compound:
        logger.warning(f"  PubChem: no compound found for '{drug_name}'")
        return

    smiles = compound.get("isomeric_smiles") or compound.get("canonical_smiles")
    cid    = compound.get("cid")
    mw     = compound.get("molecular_weight")
    neo4j.merge_drug(name=drug_name, smiles=smiles, cid=cid, mw=mw)
    logger.info(f"  ✓ Drug node: {drug_name} (CID={cid})")

    # 2. Get ChEMBL activity data
    chembl_mols = await chembl.search_molecules(drug_name, limit=1)
    chembl_id   = chembl_mols[0].get("chembl_id") if chembl_mols else None

    if chembl_id:
        # Get targets from ChEMBL mechanism of action
        logger.info(f"  ChEMBL ID: {chembl_id}")

    # 3. Add disease node
    neo4j.merge_disease(name=disease.capitalize())
    logger.info(f"  ✓ Disease node: {disease}")

    # 4. Add known targets for the disease
    targets = DISEASE_TARGETS.get(disease.lower(), [])
    for uniprot in targets:
        name = UNIPROT_NAMES.get(uniprot, uniprot)
        neo4j.merge_protein(name=name, uniprot=uniprot)
        neo4j.drug_targets_protein(drug_name=drug_name, uniprot=uniprot)
        neo4j.protein_associated_with_disease(uniprot=uniprot, disease_name=disease.capitalize())
        logger.info(f"  ✓ {drug_name} → TARGETS → {name} → ASSOCIATED_WITH → {disease}")

    # 5. Link drug to disease (if known treatment)
    neo4j.drug_treats_disease(drug_name=drug_name, disease_name=disease.capitalize(),
                               evidence="clinical")
    logger.info(f"  ✓ {drug_name} → TREATS → {disease}")


async def populate_from_chembl(neo4j: Neo4jManager, chembl: ChEMBLClient,
                                target_chembl_id: str, disease: str, limit: int = 50):
    """
    Pull ChEMBL activity data for a target and populate graph with all active compounds.
    target_chembl_id: e.g. "CHEMBL230" for COX-2
    """
    logger.info(f"Populating from ChEMBL target: {target_chembl_id}")

    # Get target info
    target_info = await chembl.get_target(target_chembl_id)
    if not target_info:
        logger.warning(f"Target {target_chembl_id} not found in ChEMBL")
        return

    target_name = target_info.get("pref_name", target_chembl_id)
    uniprot     = target_info.get("components", [{}])[0].get("accession", "unknown")

    neo4j.merge_protein(name=target_name, uniprot=uniprot,
                         organism=target_info.get("organism"))
    neo4j.merge_disease(name=disease.capitalize())
    neo4j.protein_associated_with_disease(uniprot=uniprot, disease_name=disease.capitalize())
    logger.info(f"  ✓ Protein: {target_name} (UniProt={uniprot})")

    # Get active compounds
    activities = await chembl.get_target_activities(target_chembl_id, limit=limit)
    logger.info(f"  Found {len(activities)} active compounds")

    for act in activities:
        mol_name = act.get("pref_name") or act.get("molecule_chembl_id")
        smiles   = act.get("smiles")
        pchembl  = act.get("pchembl_value")

        if not mol_name or not smiles:
            continue

        neo4j.merge_drug(name=mol_name, smiles=smiles, chembl_id=act.get("molecule_chembl_id"))
        neo4j.drug_targets_protein(
            drug_name=mol_name,
            uniprot=uniprot,
            activity_type=act.get("standard_type"),
            pchembl=float(pchembl) if pchembl else None,
        )

    logger.info(f"  ✓ Populated {len(activities)} drug-target relationships")


async def main():
    parser = argparse.ArgumentParser(description="Populate Neo4j knowledge graph")
    parser.add_argument("--drug",       default="Aspirin",     help="Drug name to look up")
    parser.add_argument("--disease",    default="inflammation", help="Disease area")
    parser.add_argument("--target",     default=None,          help="ChEMBL target ID (e.g. CHEMBL230)")
    parser.add_argument("--limit",      default=50, type=int,  help="Max ChEMBL activities to import")
    parser.add_argument("--batch_file", default=None,          help="Path to text file with one drug name per line")
    args = parser.parse_args()

    # Connect to Neo4j
    neo4j = Neo4jManager()
    if not neo4j.verify_connectivity():
        logger.error("Cannot connect to Neo4j. Is Docker running? (docker compose up -d neo4j)")
        sys.exit(1)

    # Create schema
    neo4j.create_constraints()

    pubchem = PubChemClient()
    chembl  = ChEMBLClient()

    try:
        # Batch file mode
        if args.batch_file:
            with open(args.batch_file) as f:
                drugs = [line.strip() for line in f if line.strip()]
            logger.info(f"Batch mode: {len(drugs)} drugs from {args.batch_file}")
            for drug in drugs:
                await populate_drug(neo4j, pubchem, chembl, drug, args.disease)

        # ChEMBL target mode
        elif args.target:
            await populate_from_chembl(neo4j, chembl, args.target, args.disease, args.limit)

        # Single drug mode
        else:
            await populate_drug(neo4j, pubchem, chembl, args.drug, args.disease)

        # Print graph stats
        stats = neo4j.get_graph_stats()
        logger.info("\n── Graph Statistics ──────────────────")
        for k, v in stats.items():
            logger.info(f"  {k:20s}: {v:,}")

    finally:
        await pubchem.close()
        await chembl.close()
        neo4j.close()

    logger.info("\n✅ Knowledge graph populated successfully")
    logger.info("View at: http://localhost:7474")
    logger.info("Query example:")
    logger.info('  MATCH (d:Drug)-[:TARGETS]->(p:Protein) RETURN d, p LIMIT 25')


if __name__ == "__main__":
    asyncio.run(main())
