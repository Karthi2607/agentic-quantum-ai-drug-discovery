import asyncio

from data_ingestion.pdb_target_selector import PDBTargetSelector


async def main():
    selector = PDBTargetSelector()

    try:
        candidates = await selector.search("COX-2", limit=50)

        print()
        print("=" * 80)
        print("TOP PDB CANDIDATES FOR COX-2")
        print("=" * 80)

        for i, candidate in enumerate(candidates[:10], 1):
            print(
                f"{i:02d}. {candidate.pdb_id} | "
                f"score={candidate.score:.1f} | "
                f"resolution={candidate.resolution} | "
                f"{candidate.title}"
            )
            print(f"    reasons: {', '.join(candidate.reasons)}")

        selected = await selector.select("COX-2", limit=50)

        print()
        print("=" * 80)
        print("SELECTED STRUCTURE")
        print("=" * 80)

        if selected:
            print("PDB ID:       ", selected.pdb_id)
            print("Score:        ", selected.score)
            print("Resolution:   ", selected.resolution)
            print("Method:       ", selected.method)
            print("Title:        ", selected.title)
            print("Reasons:      ", ", ".join(selected.reasons))
        else:
            print("NO STRUCTURE SELECTED")

    finally:
        await selector.close()


asyncio.run(main())
