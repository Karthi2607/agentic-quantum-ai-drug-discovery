from collections import defaultdict

p = "/app/data/docking_test/5KIR_receptor.pdbqt"

d = defaultdict(set)

with open(p, errors="ignore") as f:
    for x in f:
        if not (x.startswith("ATOM") or x.startswith("HETATM")):
            continue

        if x[17:20].strip() != "CYS":
            continue

        key = (x[21].strip(), x[22:26].strip())
        d[key].add(x[12:16].strip())

targets = [
    ("A", 36), ("A", 37), ("A", 41), ("A", 47), ("A", 57),
    ("A", 59), ("A", 69), ("A", 159), ("A", 569), ("A", 575),
    ("B", 36), ("B", 37), ("B", 41), ("B", 47), ("B", 57),
    ("B", 59), ("B", 69), ("B", 159), ("B", 569), ("B", 575),
]

for chain, resid in targets:
    atoms = d[(chain, str(resid))]
    print(
        f"{chain}:{resid} -> "
        f"{'HG PRESENT' if 'HG' in atoms else 'NO HG'} "
        f"({len(atoms)} PDBQT records)"
    )
