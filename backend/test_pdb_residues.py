from collections import Counter

pdb = "/tmp/docking_test/5KIR.pdb"

atom = Counter()
hetatm = Counter()

with open(pdb, "r", errors="ignore") as f:
    for line in f:
        if line.startswith("ATOM"):
            atom[line[17:20].strip()] += 1
        elif line.startswith("HETATM"):
            hetatm[line[17:20].strip()] += 1

print("ATOM RESIDUES:")
for name, count in atom.most_common():
    print(f"{name}: {count}")

print("\nHETATM RESIDUES:")
for name, count in hetatm.most_common():
    print(f"{name}: {count}")
