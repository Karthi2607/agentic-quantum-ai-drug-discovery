import asyncio
from data_ingestion.pubchem_client import PubChemClient

async def main():
    client = PubChemClient()
    try:
        result = await client.get_compound_by_name("RCX")
        print("CID:", result.get("cid"))
        print("CANONICAL SMILES:", result.get("canonical_smiles"))
        print("ISOMERIC SMILES:", result.get("isomeric_smiles"))
    finally:
        await client.close()

asyncio.run(main())
