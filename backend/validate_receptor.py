from pathlib import Path
from collections import Counter

pdb = Path("/app/data/docking_test/5KIR_protein_clean_atoms.pdb")
pdbqt = Path("/app/data/docking_test/5KIR_receptor.pdbqt")

pdb_atoms = []
with pdb.open(errors="ignore") as f:
    for line in f:
        if line.startswith("ATOM") or line.startswith("HETATM"):
            pdb_atoms.append(line)

hydrogens = [
    x for x in pdb_atoms
    if x[12:16].strip().startswith("H")
]

heavy = len(pdb_atoms) - len(hydrogens)

pdbqt_atoms = [
    x for x in pdbqt.open(errors="ignore")
    if x.startswith("ATOM") or x.startswith("HETATM")
]

print("========== RECEPTOR VALIDATION ==========")
print("PDB atoms:          ", len(pdb_atoms))
print("PDB hydrogens:      ", len(hydrogens))
print("PDB heavy atoms:    ", heavy)
print("PDBQT atom records: ", len(pdbqt_atoms))
print("PDBQT reduction:    ", len(pdb_atoms) - len(pdbqt_atoms))
print("=========================================")
print("PDBQT parsed atoms: ", len(pdbqt_atoms))
print("Valid PDBQT:", len(pdbqt_atoms) > 0)
