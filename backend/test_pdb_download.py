import asyncio
from pathlib import Path

from data_ingestion.pdb_client import PDBClient


async def main():
    pdb_id = "5KIR"
    out = Path("/tmp/docking_test/5KIR.pdb")
    out.parent.mkdir(parents=True, exist_ok=True)

    p = PDBClient()

    try:
        url = p.pdb_file_url(pdb_id)

        print("PDB ID:", pdb_id)
        print("URL:", url)

        response = await p.client.get(url)
        print("STATUS:", response.status_code)
        print("BYTES:", len(response.content))

        response.raise_for_status()
        out.write_bytes(response.content)

        print("SAVED:", out)
    finally:
        await p.close()


asyncio.run(main())
