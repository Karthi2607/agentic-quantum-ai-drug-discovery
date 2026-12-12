from collections import Counter

pdb = "/tmp/docking_test/5KIR.pdb"
counts = Counter()

with open(pdb, "r", errors="ignore") as f:
    for line in f:
        if line.startswith("HETATM"):
            residue = line[17:20].strip()
            counts[residue] += 1

print("HETATM COMPONENTS:")
for residue, count in counts.most_common():
    print(f"{residue}: {count}")
