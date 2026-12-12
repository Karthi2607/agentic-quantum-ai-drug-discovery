"""
Layer 1 – Data Ingestion: PubChem REST API client.
Fetches compound data, SMILES, properties, and bioassays.
"""
import asyncio
from typing import Optional
import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential


PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


class PubChemClient:
    def __init__(self):
        self.base_url = PUBCHEM_BASE
        self.client = httpx.AsyncClient(timeout=30.0)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_compound_by_name(self, name: str) -> Optional[dict]:
        """Fetch full compound data by drug/molecule name."""
        try:
            url = f"{self.base_url}/compound/name/{name}/JSON"
            resp = await self.client.get(url)
            resp.raise_for_status()
            data = resp.json()
            compounds = data.get("PC_Compounds", [])
            if not compounds:
                return None
            compound = compounds[0]
            props = self._parse_properties(compound)

            # PubChem's compound JSON does not reliably expose computed
            # SMILES in the `props` array. Fetch them explicitly by CID.
            cid = props.get("cid")
            if cid:
                try:
                    smiles_url = (
                        f"{self.base_url}/compound/cid/{cid}/property/"
                        "CanonicalSMILES,IsomericSMILES/JSON"
                    )
                    smiles_resp = await self.client.get(smiles_url)
                    smiles_resp.raise_for_status()
                    smiles_data = smiles_resp.json()

                    properties = (
                        smiles_data
                        .get("PropertyTable", {})
                        .get("Properties", [])
                    )

                    if properties:
                        prop = properties[0]
                        props["canonical_smiles"] = prop.get("SMILES")
                        props["isomeric_smiles"] = prop.get(
                            "IsomericSMILES"
                        ) or prop.get("SMILES")

                except Exception as e:
                    logger.warning(
                        f"PubChem SMILES lookup failed for CID={cid}: {e}"
                    )

            logger.info(
                f"PubChem: fetched compound '{name}' "
                f"(CID={props.get('cid')}, "
                f"SMILES={'yes' if props.get('canonical_smiles') or props.get('isomeric_smiles') else 'no'})"
            )
            return props
        except Exception as e:
            logger.error(f"PubChem error for '{name}': {e}")
            return None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_compound_by_cid(self, cid: int) -> Optional[dict]:
        """Fetch compound by PubChem CID."""
        try:
            url = f"{self.base_url}/compound/cid/{cid}/JSON"
            resp = await self.client.get(url)
            resp.raise_for_status()
            data = resp.json()
            compounds = data.get("PC_Compounds", [])
            if not compounds:
                return None
            return self._parse_properties(compounds[0])
        except Exception as e:
            logger.error(f"PubChem CID={cid} error: {e}")
            return None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_smiles(self, name: str) -> Optional[str]:
        """Get canonical SMILES for a compound name."""
        try:
            url = f"{self.base_url}/compound/name/{name}/property/IsomericSMILES/JSON"
            resp = await self.client.get(url)
            resp.raise_for_status()
            data = resp.json()
            props = data.get("PropertyTable", {}).get("Properties", [])
            if props:
                return props[0].get("IsomericSMILES")
        except Exception as e:
            logger.error(f"PubChem SMILES error for '{name}': {e}")
        return None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def search_by_structure(self, smiles: str, max_results: int = 20) -> list[dict]:
        """Similarity search using a SMILES string."""
        try:
            url = f"{self.base_url}/compound/fastsimilarity_2d/smiles/{smiles}/cids/JSON"
            params = {"Threshold": 90, "MaxRecords": max_results}
            resp = await self.client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            cids = data.get("IdentifierList", {}).get("CID", [])
            results = []
            for cid in cids[:max_results]:
                compound = await self.get_compound_by_cid(cid)
                if compound:
                    results.append(compound)
            logger.info(f"PubChem similarity search: {len(results)} results for '{smiles[:30]}...'")
            return results
        except Exception as e:
            logger.error(f"PubChem similarity search error: {e}")
            return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_bioassay_data(self, cid: int) -> list[dict]:
        """Get bioassay activity data for a compound."""
        try:
            url = f"{self.base_url}/compound/cid/{cid}/assaysummary/JSON"
            resp = await self.client.get(url)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
            table = data.get("Table", {})
            columns = table.get("Columns", {}).get("Column", [])
            rows = table.get("Row", [])
            assays = []
            for row in rows[:50]:  # cap at 50 assays
                cells = row.get("Cell", [])
                if len(cells) >= len(columns):
                    assay = dict(zip(columns, cells))
                    assays.append(assay)
            return assays
        except Exception as e:
            logger.error(f"PubChem bioassay error for CID={cid}: {e}")
            return []

    def _parse_properties(self, compound: dict) -> dict:
        """Extract key properties from raw PubChem compound JSON."""
        props_raw = compound.get("props", [])
        parsed = {"cid": compound.get("id", {}).get("id", {}).get("cid")}
        prop_map = {
            ("IUPAC Name", "Preferred"): "iupac_name",
            ("Molecular Formula", ""): "molecular_formula",
            ("Molecular Weight", ""): "molecular_weight",
            ("SMILES", "Canonical"): "canonical_smiles",
            ("SMILES", "Isomeric"): "isomeric_smiles",
            ("InChI", "Standard"): "inchi",
            ("InChIKey", "Standard"): "inchikey",
            ("Charge", ""): "charge",
        }
        for prop in props_raw:
            urn = prop.get("urn", {})
            label = urn.get("label", "")
            name = urn.get("name", "")
            val = prop.get("value", {})
            key = (label, name)
            if key in prop_map:
                for v_type in ["sval", "fval", "ival", "binary"]:
                    if v_type in val:
                        parsed[prop_map[key]] = val[v_type]
                        break
        return parsed

    async def close(self):
        await self.client.aclose()


# ── Convenience functions ─────────────────────────────────────────────────────

async def fetch_compound(name: str) -> Optional[dict]:
    client = PubChemClient()
    try:
        return await client.get_compound_by_name(name)
    finally:
        await client.close()


async def batch_fetch(names: list[str]) -> list[dict]:
    client = PubChemClient()
    try:
        tasks = [client.get_compound_by_name(n) for n in names]
        results = await asyncio.gather(*tasks)
        return [r for r in results if r is not None]
    finally:
        await client.close()
