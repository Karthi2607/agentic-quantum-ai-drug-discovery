import asyncio
from data_ingestion.pdb_client import PDBClient

async def main():
    p = PDBClient()
    try:
        results = await p.search_by_protein("COX-2", limit=5)
        print("COUNT:", len(results))
        for r in results:
            print(r)
    finally:
        await p.close()

asyncio.run(main())
