from pathlib import Path

src = Path("/app/data/docking_test/5KIR_protein_only.pdb")
dst = Path("/app/data/docking_test/5KIR_protein_clean_atoms.pdb")

targets = {
    ("A", "ASN", "34"),
    ("B", "ASN", "34"),
}

remove = {"H2", "H3"}

removed = []

with src.open(errors="ignore") as fin, dst.open("w") as fout:
    for line in fin:
        if line.startswith("ATOM"):
            key = (
                line[21].strip(),
                line[17:20].strip(),
                line[22:26].strip(),
            )
            atom = line[12:16].strip()

            if key in targets and atom in remove:
                removed.append((key, atom))
                continue

        fout.write(line)

print("Removed:", removed)
print("Saved:", dst)
print("Bytes:", dst.stat().st_size)
