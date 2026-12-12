"""
Layer 1 – Data Ingestion: BindingDB REST API client.
Fetches measured binding affinities (Ki, Kd, IC50, EC50) for drug-target pairs.
BindingDB has 2.8M+ measured binding data points — ideal for docking validation.
"""
import asyncio
from typing import Optional
import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

BINDINGDB_BASE = "https://bindingdb.org/rest"


class BindingDBClient:
    def __init__(self):
        self.base_url = BINDINGDB_BASE
        self.client   = httpx.AsyncClient(timeout=30.0)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_by_smiles(self, smiles: str, cutoff: float = 10.0) -> list[dict]:
        """
        Fetch binding affinities for a compound by SMILES.
        cutoff: max IC50/Ki in µM to include (default 10 µM = active compounds only).
        """
        try:
            url    = f"{self.base_url}/getLigandsBySmiles"
            params = {
                "smiles":        smiles,
                "cutoff":        cutoff,
                "response_type": "application/json",
            }
            resp = await self.client.get(url, params=params)
            resp.raise_for_status()
            data     = resp.json()
            affinities = data.get("affinities", [])
            results  = []
            for a in affinities:
                results.append({
                    "bindingdb_monomer_id": a.get("monomerid"),
                    "smiles":               a.get("smile"),
                    "target_name":          a.get("target_name"),
                    "uniprot":              a.get("uniprot_id"),
                    "ki_nm":                self._parse_value(a.get("affinity_type"), a.get("affinity"), "Ki"),
                    "ic50_nm":              self._parse_value(a.get("affinity_type"), a.get("affinity"), "IC50"),
                    "kd_nm":                self._parse_value(a.get("affinity_type"), a.get("affinity"), "Kd"),
                    "ec50_nm":              self._parse_value(a.get("affinity_type"), a.get("affinity"), "EC50"),
                    "affinity_type":        a.get("affinity_type"),
                    "affinity_value":       a.get("affinity"),
                    "pchembl":              self._to_pchembl(a.get("affinity"), a.get("affinity_type")),
                    "source":               "bindingdb",
                })
            logger.info(f"BindingDB: {len(results)} affinities for SMILES")
            return results
        except Exception as e:
            logger.error(f"BindingDB SMILES error: {e}")
            return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_by_target(self, uniprot_id: str, limit: int = 100) -> list[dict]:
        """
        Fetch all ligands with measured affinity against a UniProt target.
        Returns compounds ranked by pChEMBL value (higher = more potent).
        """
        try:
            url    = f"{self.base_url}/getLigandsByUniprots"
            params = {
                "uniprot":       uniprot_id,
                "cutoff":        10000,   # nM — return everything, filter downstream
                "response_type": "application/json",
            }
            resp = await self.client.get(url, params=params)
            resp.raise_for_status()
            data       = resp.json()
            affinities = data.get("affinities", [])[:limit]

            results = []
            for a in affinities:
                pchembl = self._to_pchembl(a.get("affinity"), a.get("affinity_type"))
                results.append({
                    "smiles":        a.get("smile"),
                    "target_name":   a.get("target_name"),
                    "uniprot":       uniprot_id,
                    "affinity_type": a.get("affinity_type"),
                    "affinity_nm":   a.get("affinity"),
                    "pchembl":       pchembl,
                    "source":        "bindingdb",
                })

            # Sort by pChEMBL descending (most potent first)
            results.sort(key=lambda x: x.get("pchembl") or 0, reverse=True)
            logger.info(f"BindingDB: {len(results)} ligands for UniProt {uniprot_id}")
            return results
        except Exception as e:
            logger.error(f"BindingDB target error ({uniprot_id}): {e}")
            return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def get_by_name(self, drug_name: str) -> list[dict]:
        """Fetch binding data for a compound by its common name."""
        try:
            url    = f"{self.base_url}/getLigandsByName"
            params = {
                "ligandname":    drug_name,
                "response_type": "application/json",
                "cutoff":        10000,
            }
            resp = await self.client.get(url, params=params)
            resp.raise_for_status()
            data    = resp.json()
            entries = data.get("affinities", [])
            results = []
            for e in entries:
                results.append({
                    "drug_name":     drug_name,
                    "smiles":        e.get("smile"),
                    "target_name":   e.get("target_name"),
                    "uniprot":       e.get("uniprot_id"),
                    "affinity_type": e.get("affinity_type"),
                    "affinity_nm":   e.get("affinity"),
                    "pchembl":       self._to_pchembl(e.get("affinity"), e.get("affinity_type")),
                    "source":        "bindingdb",
                })
            logger.info(f"BindingDB: {len(results)} records for '{drug_name}'")
            return results
        except Exception as e:
            logger.error(f"BindingDB name error for '{drug_name}': {e}")
            return []

    def _parse_value(self, affinity_type: str, value: str, target_type: str) -> Optional[float]:
        """Return numeric value only if affinity_type matches target_type."""
        if affinity_type and affinity_type.upper() == target_type.upper():
            try:
                return float(str(value).replace(">", "").replace("<", "").strip())
            except (ValueError, TypeError):
                return None
        return None

    def _to_pchembl(self, value_nm: str, affinity_type: str) -> Optional[float]:
        """Convert nM affinity to pChEMBL (-log10 of molar concentration)."""
        if not value_nm or affinity_type not in ("Ki", "IC50", "Kd", "EC50"):
            return None
        try:
            nm = float(str(value_nm).replace(">", "").replace("<", "").strip())
            if nm <= 0:
                return None
            molar    = nm * 1e-9     # convert nM → M
            import math
            pchembl  = -math.log10(molar)
            return round(pchembl, 3)
        except (ValueError, TypeError):
            return None

    async def close(self):
        await self.client.aclose()


async def fetch_target_actives(uniprot_id: str, limit: int = 50) -> list[dict]:
    """Convenience function: get top active compounds for a UniProt target."""
    client = BindingDBClient()
    try:
        return await client.get_by_target(uniprot_id, limit=limit)
    finally:
        await client.close()
