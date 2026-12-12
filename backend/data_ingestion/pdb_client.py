"""
Layer 1 – Data Ingestion: RCSB PDB REST API client.
Fetches protein structures, entry metadata, and ligand data.
"""
import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential
from typing import Optional


PDB_BASE = "https://data.rcsb.org/rest/v1"
PDB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
PDB_FILES = "https://files.rcsb.org/download"


class PDBClient:
    def __init__(self):
        self.client = httpx.AsyncClient(timeout=60.0)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_entry(self, pdb_id: str) -> Optional[dict]:
        """Fetch PDB entry metadata for a given 4-character PDB ID."""
        try:
            url = f"{PDB_BASE}/core/entry/{pdb_id.upper()}"
            resp = await self.client.get(url)
            resp.raise_for_status()
            data = resp.json()
            struct = data.get("struct", {})
            cell = data.get("cell", {})
            return {
                "pdb_id": pdb_id.upper(),
                "title": struct.get("title"),
                "method": data.get("exptl", [{}])[0].get("method"),
                "resolution": data.get("refine", [{}])[0].get("ls_d_res_high"),
                "deposited": data.get("rcsb_accession_info", {}).get("deposit_date"),
                "organism": data.get("rcsb_entry_info", {}).get("source_organism_names"),
                "polymer_entity_count": data.get("rcsb_entry_info", {}).get(
                    "polymer_entity_count"
                ),
                "nonpolymer_entity_count": data.get("rcsb_entry_info", {}).get(
                    "nonpolymer_entity_count_no_water"
                ),
            }
        except Exception as e:
            logger.error(f"PDB entry error for '{pdb_id}': {e}")
            return None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def search_by_protein(self, protein_name: str, limit: int = 10) -> list[dict]:
        """
        Search RCSB PDB for structures relevant to a target protein.

        Uses an exact-phrase full-text search first because broad searches
        can return unrelated structures. Falls back to the original broad
        search if the exact phrase produces no results.
        """
        try:
            search_terms = [
                f'"{protein_name}"',
                protein_name,
            ]

            for search_value in search_terms:
                query_payload = {
                    "query": {
                        "type": "terminal",
                        "service": "full_text",
                        "parameters": {
                            "value": search_value,
                        },
                    },
                    "return_type": "entry",
                    "request_options": {
                        "results_verbosity": "compact",
                        "paginate": {
                            "start": 0,
                            "rows": limit,
                        },
                        "sort": [
                            {
                                "sort_by": "score",
                                "direction": "desc",
                            }
                        ],
                    },
                }

                resp = await self.client.post(
                    PDB_SEARCH,
                    json=query_payload,
                )
                resp.raise_for_status()

                data = resp.json()
                results = data.get("result_set", [])

                if not results:
                    continue

                entries = []

                for r in results:
                    if isinstance(r, str):
                        identifier = r
                    elif isinstance(r, dict):
                        identifier = r.get("identifier")
                    else:
                        continue

                    if identifier:
                        entry = await self.get_entry(identifier)

                        if entry:
                            entries.append(entry)

                if entries:
                    search_type = (
                        "exact phrase"
                        if search_value != protein_name
                        else "broad search"
                    )

                    logger.info(
                        f"PDB search '{protein_name}' using "
                        f"{search_type}: {len(entries)} entries found"
                    )

                    return entries

            logger.warning(
                f"PDB search '{protein_name}': no matching structures found"
            )
            return []

        except Exception as e:
            logger.error(
                f"PDB search error for '{protein_name}': {e}"
            )
            return []

    async def get_ligands(self, pdb_id: str) -> list[dict]:
        """Get non-polymer ligands in a PDB structure."""
        try:
            url = f"{PDB_BASE}/core/entry/{pdb_id.upper()}/nonpolymer_entity"
            resp = await self.client.get(url)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
            ligands = []
            for item in data if isinstance(data, list) else [data]:
                chem = item.get("chem_comp", {})
                ligands.append({
                    "pdb_id": pdb_id.upper(),
                    "comp_id": chem.get("id"),
                    "name": chem.get("name"),
                    "formula": chem.get("formula"),
                    "formula_weight": chem.get("formula_weight"),
                    "type": chem.get("type"),
                })
            return ligands
        except Exception as e:
            logger.error(f"PDB ligand error for '{pdb_id}': {e}")
            return []

    def pdb_file_url(self, pdb_id: str) -> str:
        """Return the download URL for a PDB structure file."""
        return f"{PDB_FILES}/{pdb_id.upper()}.pdb"

    async def close(self):
        await self.client.aclose()
