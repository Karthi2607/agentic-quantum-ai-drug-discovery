import asyncio
from data_ingestion.pdb_client import PDBClient

async def main():
    p = PDBClient()

    try:
        ids = [
            "1CX2", "6BL3", "5F1A", "5COX", "6BL4",
            "6COX", "5F19", "3PGH", "4COX", "3MDL",
            "5KIR", "4RRX", "3HS5", "3HS6", "3HS7",
            "3LN0", "3MQE", "3QH0", "3QMO", "4E1G",
            "4OTY", "4PH9", "4RRW", "4RRY", "4RRZ"
        ]

        for i, pdb_id in enumerate(ids, 1):
            r = await p.get_entry(pdb_id)

            if r:
                print(
                    f"{i:02d}. {r['pdb_id']} | "
                    f"{r.get('resolution')} A | "
                    f"{r.get('method')} | "
                    f"{r.get('title')}"
                )

    finally:
        await p.close()

asyncio.run(main())
