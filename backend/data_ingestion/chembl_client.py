"""
Layer 1 – Data Ingestion: ChEMBL REST API client.
Fetches molecules, targets, activities, and mechanisms of action.
"""
import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential
from typing import Optional


CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"


class ChEMBLClient:
    def __init__(self):
        self.base_url = CHEMBL_BASE
        self.client = httpx.AsyncClient(
            timeout=30.0,
            headers={"Accept": "application/json"},
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_molecule(self, chembl_id: str) -> Optional[dict]:
        """Fetch molecule data by ChEMBL ID (e.g. CHEMBL25 = Aspirin)."""
        try:
            url = f"{self.base_url}/molecule/{chembl_id}.json"
            resp = await self.client.get(url)
            resp.raise_for_status()
            data = resp.json()
            mol = data.get("molecule_structures", {})
            props = data.get("molecule_properties", {})
            return {
                "chembl_id": chembl_id,
                "pref_name": data.get("pref_name"),
                "canonical_smiles": mol.get("canonical_smiles") if mol else None,
                "inchi": mol.get("standard_inchi") if mol else None,
                "mw": props.get("mw_freebase") if props else None,
                "alogp": props.get("alogp") if props else None,
                "hbd": props.get("hbd") if props else None,
                "hba": props.get("hba") if props else None,
                "psa": props.get("psa") if props else None,
                "ro5_violations": props.get("num_ro5_violations") if props else None,
                "max_phase": data.get("max_phase"),
                "molecule_type": data.get("molecule_type"),
            }
        except Exception as e:
            logger.error(f"ChEMBL molecule error for '{chembl_id}': {e}")
            return None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def search_molecules(self, query: str, limit: int = 25) -> list[dict]:
        """Full-text search for molecules by name or synonym."""
        try:
            url = f"{self.base_url}/molecule/search.json"
            params = {"q": query, "limit": limit}
            resp = await self.client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            molecules = data.get("molecules", [])
            results = []
            for m in molecules:
                mol = m.get("molecule_structures", {})
                props = m.get("molecule_properties", {})
                results.append({
                    "chembl_id": m.get("molecule_chembl_id"),
                    "pref_name": m.get("pref_name"),
                    "canonical_smiles": mol.get("canonical_smiles") if mol else None,
                    "mw": props.get("mw_freebase") if props else None,
                    "alogp": props.get("alogp") if props else None,
                    "max_phase": m.get("max_phase"),
                })
            logger.info(f"ChEMBL search '{query}': {len(results)} results")
            return results
        except Exception as e:
            logger.error(f"ChEMBL search error for '{query}': {e}")
            return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_target_activities(
        self, target_chembl_id: str, limit: int = 100
    ) -> list[dict]:
        """Get bioactivity data for a specific protein target."""
        try:
            url = f"{self.base_url}/activity.json"
            params = {
                "target_chembl_id": target_chembl_id,
                "limit": limit,
                "pchembl_value__isnull": False,
            }
            resp = await self.client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            activities = data.get("activities", [])
            return [
                {
                    "molecule_chembl_id": a.get("molecule_chembl_id"),
                    "pref_name": a.get("molecule_pref_name"),
                    "smiles": a.get("canonical_smiles"),
                    "standard_type": a.get("standard_type"),
                    "standard_value": a.get("standard_value"),
                    "standard_units": a.get("standard_units"),
                    "pchembl_value": a.get("pchembl_value"),
                    "activity_comment": a.get("activity_comment"),
                }
                for a in activities
            ]
        except Exception as e:
            logger.error(f"ChEMBL activity error for target '{target_chembl_id}': {e}")
            return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_target(self, target_chembl_id: str) -> Optional[dict]:
        """Fetch protein target information."""
        try:
            url = f"{self.base_url}/target/{target_chembl_id}.json"
            resp = await self.client.get(url)
            resp.raise_for_status()
            data = resp.json()
            return {
                "chembl_id": target_chembl_id,
                "pref_name": data.get("pref_name"),
                "target_type": data.get("target_type"),
                "organism": data.get("organism"),
                "tax_id": data.get("tax_id"),
                "components": [
                    {
                        "accession": c.get("accession"),
                        "component_type": c.get("component_type"),
                    }
                    for c in data.get("target_components", [])
                ],
            }
        except Exception as e:
            logger.error(f"ChEMBL target error for '{target_chembl_id}': {e}")
            return None

    async def close(self):
        await self.client.aclose()
