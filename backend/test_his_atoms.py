from pathlib import Path
from collections import defaultdict

pdb = Path("/tmp/docking_test/5KIR_clean.pdb")

residues = defaultdict(list)

with pdb.open("r", errors="ignore") as f:
    for line in f:
        if line.startswith("ATOM"):
            resname = line[17:20].strip()
            if resname == "HIS":
                chain = line[21].strip()
                resid = line[22:26].strip()
                atom = line[12:16].strip()
                residues[(chain, resid)].append(atom)

print("HIS RESIDUES:")
for (chain, resid), atoms in residues.items():
    print(f"{chain}:{resid} -> {', '.join(atoms)}")
