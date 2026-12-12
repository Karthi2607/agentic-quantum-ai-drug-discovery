import asyncio
import httpx

async def main():
    cid = 69758595
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/CanonicalSMILES,IsomericSMILES/JSON"

    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(url)
        print("STATUS:", r.status_code)
        print("JSON:", r.json())

asyncio.run(main())
