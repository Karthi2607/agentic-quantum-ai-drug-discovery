import asyncio

from data_ingestion.pdb_client import PDBClient
from data_ingestion.pdb_target_selector import PDBTargetSelector


async def main():
    p = PDBClient()
    selector = PDBTargetSelector(p)

    try:
        entry = await p.get_entry("5F19")

        print("ENTRY:")
        print(entry)

        score, reasons = selector._score("COX-2", entry)

        print()
        print("SCORE:", score)
        print("REASONS:", reasons)

    finally:
        await p.close()


asyncio.run(main())
