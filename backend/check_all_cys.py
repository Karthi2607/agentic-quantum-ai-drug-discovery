from Bio.PDB import PDBParser

structure = PDBParser(QUIET=True).get_structure(
    "5KIR",
    "/app/data/docking_test/5KIR_protein_only.pdb"
)

cys = [
    r for r in structure.get_residues()
    if r.resname == "CYS"
]

for r in cys:
    sg = r["SG"]
    bonded = []

    for other in cys:
        if other is r:
            continue

        distance = sg - other["SG"]

        if distance < 2.3:
            bonded.append(
                (
                    other.get_parent().id,
                    other.id[1],
                    round(distance, 2)
                )
            )

    chain = r.get_parent().id
    resid = r.id[1]

    print(
        f"{chain}:{resid} -> "
        f"{bonded if bonded else 'NO DISULFIDE PARTNER'}"
    )
