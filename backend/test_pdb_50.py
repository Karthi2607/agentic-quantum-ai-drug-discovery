import asyncio
from data_ingestion.pdb_client import PDBClient

async def main():
    p = PDBClient()
    try:
        results = await p.search_by_protein("COX-2", limit=50)
        print("COUNT:", len(results))
        for i, r in enumerate(results, 1):
            print(
                f"{i:02d}. {r.get('pdb_id')} | "
                f"{r.get('resolution')} A | "
                f"{r.get('title')}"
            )
    finally:
        await p.close()

asyncio.run(main())
