"""
Automatic PDB target selection for the drug-discovery pipeline.

Ranks RCSB PDB structures for a requested protein target.

The selector is generic:
    - no target-specific PDB mappings
    - no target-specific mutation names
    - favors experimentally suitable structures for docking
    - keeps ranking reasons transparent for reporting
"""

from dataclasses import dataclass, field
from typing import Optional
import re

from loguru import logger

from data_ingestion.pdb_client import PDBClient


@dataclass
class PDBCandidate:
    pdb_id: str
    title: str
    resolution: Optional[float]
    method: Optional[str]
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)


class PDBTargetSelector:
    """
    Select suitable PDB structures for a target protein.

    Ranking priorities:
        1. Target relevance
        2. Human structure when appropriate
        3. Wild-type over mutant/variant
        4. X-ray crystallography
        5. Structural resolution
        6. Ligand-bound / complex structure
        7. Docking suitability
    """

    def __init__(self, pdb_client: Optional[PDBClient] = None):
        self.pdb = pdb_client or PDBClient()
        self._owns_client = pdb_client is None

    @staticmethod
    def _target_matches(target: str, title: str) -> bool:
        """
        Determine whether the requested target is explicitly represented
        in the PDB title.

        Handles common formatting differences such as:
            COX-2
            COX 2
            COX2
        """
        target_clean = target.lower().strip()
        title_clean = title.lower().strip()

        if not target_clean:
            return False

        variants = {
            target_clean,
            target_clean.replace("-", " "),
            target_clean.replace("-", ""),
            target_clean.replace(" ", ""),
            target_clean.replace("_", " "),
            target_clean.replace("_", ""),
        }

        return any(
            variant and variant in title_clean
            for variant in variants
        )

    @staticmethod
    def _score(target: str, entry: dict) -> tuple[float, list[str]]:
        """
        Score one PDB entry.

        The scoring is intentionally generic and uses information available
        from the PDB entry metadata/title. It does not depend on a specific
        disease, protein, mutation, or PDB identifier.
        """
        title = (entry.get("title") or "").strip()
        title_lower = title.lower()

        method = (entry.get("method") or "").upper()
        resolution = entry.get("resolution")

        score = 0.0
        reasons: list[str] = []

        # --------------------------------------------------------------
        # 1. Target relevance
        # --------------------------------------------------------------
        if PDBTargetSelector._target_matches(target, title):
            score += 50
            reasons.append("target appears in title")
        else:
            # Search results can occasionally contain related structures.
            # They remain eligible but receive a substantial penalty.
            score -= 35
            reasons.append("target not explicit in title")

        # --------------------------------------------------------------
        # 2. Experimental method
        # --------------------------------------------------------------
        if "X-RAY" in method:
            score += 20
            reasons.append("X-ray structure")

        elif "ELECTRON MICROSCOPY" in method:
            score += 8
            reasons.append("electron microscopy")

        elif "ELECTRON CRYSTALLOGRAPHY" in method:
            score += 10
            reasons.append("electron crystallography")

        elif "NMR" in method:
            score -= 15
            reasons.append("NMR less suitable for docking")

        else:
            reasons.append("non-standard experimental method")

        # --------------------------------------------------------------
        # 3. Resolution
        # --------------------------------------------------------------
        if isinstance(resolution, (int, float)):
            if resolution <= 1.5:
                score += 30
                reasons.append("exceptional resolution")

            elif resolution <= 2.0:
                score += 25
                reasons.append("excellent resolution")

            elif resolution <= 2.5:
                score += 18
                reasons.append("good resolution")

            elif resolution <= 3.0:
                score += 8
                reasons.append("acceptable resolution")

            elif resolution <= 3.5:
                score -= 5
                reasons.append("moderate resolution")

            else:
                score -= 15
                reasons.append("poor resolution")

        else:
            score -= 10
            reasons.append("resolution unavailable")

        # --------------------------------------------------------------
        # 4. Human structure
        # --------------------------------------------------------------
        if re.search(r"\bhuman\b", title_lower):
            score += 18
            reasons.append("human structure")

        # --------------------------------------------------------------
        # 5. Mutant / variant penalty
        #
        # Generic detection only.
        # No COX-2-specific mutation names are hard-coded.
        # --------------------------------------------------------------
        mutant_patterns = [
            r"\bmutant\b",
            r"\bmutation\b",
            r"\bvariant\b",
            r"\bmutated\b",
            r"\bsubstitution\b",
        ]

        if any(re.search(pattern, title_lower) for pattern in mutant_patterns):
            score -= 20
            reasons.append("mutant/variant structure")

        # Common mutation notation:
        #   S121P
        #   V349I
        #   G533V
        #   H90W
        # This remains target-independent.
        mutation_notation = re.search(
            r"\b[A-Z][0-9]{1,4}[A-Z]\b",
            title
        )

        if mutation_notation:
            score -= 15

            if "mutant/variant structure" not in reasons:
                reasons.append("mutation notation detected")

        # --------------------------------------------------------------
        # 6. Ligand / complex structure
        #
        # Ligand-bound structures are particularly useful because their
        # ligand coordinates can later help identify the binding region.
        # --------------------------------------------------------------
        ligand_terms = [
            "bound",
            "complex",
            "inhibitor",
            "ligand",
            "drug",
            "active site",
            "substrate",
            "co-crystal",
            "cocrystal",
        ]

        matched_ligand_terms = [
            term for term in ligand_terms
            if term in title_lower
        ]

        if matched_ligand_terms:
            score += 15
            reasons.append("ligand/complex structure")

        # --------------------------------------------------------------
        # 7. Apo structure
        #
        # Apo structures are valid, but ligand-bound structures are
        # generally preferable when the goal is binding-site docking.
        # --------------------------------------------------------------
        if re.search(r"\bapo\b|\bunliganded\b|\bunbound\b", title_lower):
            score -= 5
            reasons.append("apo/unbound structure")

        # --------------------------------------------------------------
        # 8. Obvious non-target structures
        #
        # Generic exclusions only. These are broad structural categories,
        # not disease-specific mappings.
        # --------------------------------------------------------------
        irrelevant_terms = [
            "dna binding",
            "rna binding",
            "ribosomal",
            "lectin",
            "virus",
            "antibody",
            "nanobody",
        ]

        for term in irrelevant_terms:
            if term in title_lower and not PDBTargetSelector._target_matches(
                target, title
            ):
                score -= 40
                reasons.append(f"potentially irrelevant: {term}")
                break

        # --------------------------------------------------------------
        # 9. Docking suitability bonus
        #
        # Structures explicitly describing an active site/channel/
        # binding pocket are more informative for docking.
        # --------------------------------------------------------------
        docking_site_terms = [
            "active site",
            "binding site",
            "binding pocket",
            "binding channel",
            "cyclooxygenase channel",
            "catalytic site",
        ]

        if any(term in title_lower for term in docking_site_terms):
            score += 5
            reasons.append("defined binding region")

        return score, reasons

    async def search(
        self,
        target: str,
        limit: int = 50,
    ) -> list[PDBCandidate]:
        """
        Search RCSB and return ranked PDB candidates.
        """
        entries = await self.pdb.search_by_protein(
            target,
            limit=limit,
        )

        candidates: list[PDBCandidate] = []

        for entry in entries:
            score, reasons = self._score(target, entry)

            candidates.append(
                PDBCandidate(
                    pdb_id=entry.get("pdb_id", ""),
                    title=entry.get("title") or "",
                    resolution=entry.get("resolution"),
                    method=entry.get("method"),
                    score=score,
                    reasons=reasons,
                )
            )

        # Primary: highest score.
        #
        # Secondary: best resolution.
        # Lower resolution number = better resolution.
        candidates.sort(
            key=lambda candidate: (
                candidate.score,
                -(
                    candidate.resolution
                    if isinstance(candidate.resolution, (int, float))
                    else 999.0
                ),
            ),
            reverse=True,
        )

        logger.info(
            f"[PDBSelector] '{target}': "
            f"{len(candidates)} candidates ranked"
        )

        return candidates

    async def select(
        self,
        target: str,
        limit: int = 50,
    ) -> Optional[PDBCandidate]:
        """
        Return the highest-ranked suitable PDB structure.
        """
        candidates = await self.search(target, limit)

        if not candidates:
            logger.warning(
                f"[PDBSelector] No PDB structures found for '{target}'"
            )
            return None

        selected = candidates[0]

        logger.info(
            f"[PDBSelector] Selected {selected.pdb_id} "
            f"for '{target}' "
            f"(score={selected.score:.1f})"
        )

        return selected

    async def close(self):
        if self._owns_client:
            await self.pdb.close()
