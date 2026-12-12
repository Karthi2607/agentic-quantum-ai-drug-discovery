import asyncio
from data_ingestion.pdb_client import PDBClient

async def main():
    p = PDBClient()
    try:
        result = await p.get_entry("5F1A")
        print("RESULT:")
        print(result)
    finally:
        await p.close()

asyncio.run(main())
