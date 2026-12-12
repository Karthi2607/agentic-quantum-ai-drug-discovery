import asyncio
import httpx
from data_ingestion.pdb_client import PDB_SEARCH

async def main():
    payload = {
        "query": {
            "type": "terminal",
            "service": "full_text",
            "parameters": {
                "value": '"cyclooxygenase-2"'
            }
        },
        "return_type": "entry",
        "request_options": {
            "results_verbosity": "compact",
            "paginate": {"start": 0, "rows": 25},
            "sort": [{"sort_by": "score", "direction": "desc"}]
        }
    }

    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(PDB_SEARCH, json=payload)
        print("STATUS:", r.status_code)
        data = r.json()
        print("RESULTS:")
        for i, item in enumerate(data.get("result_set", []), 1):
            print(i, item)

asyncio.run(main())
