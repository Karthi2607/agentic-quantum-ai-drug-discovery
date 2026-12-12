from pathlib import Path

src = Path("/app/data/docking_test/5KIR_protein_clean_atoms.pdb")
dst = Path("/app/data/docking_test/5KIR_protein_disulfide_clean.pdb")

targets = {
    ("A", 36), ("A", 37), ("A", 41), ("A", 47), ("A", 57),
    ("A", 59), ("A", 69), ("A", 159), ("A", 569), ("A", 575),

    ("B", 36), ("B", 37), ("B", 41), ("B", 47), ("B", 57),
    ("B", 59), ("B", 69), ("B", 159), ("B", 569), ("B", 575),
}

converted = []

with src.open(errors="ignore") as fin, dst.open("w") as fout:
    for line in fin:
        if line.startswith("ATOM"):
            chain = line[21].strip()
            resname = line[17:20].strip()

            try:
                resid = int(line[22:26].strip())
            except ValueError:
                resid = None

            if resname == "CYS" and (chain, resid) in targets:
                line = line[:17] + "CYSD" + line[20:]
                converted.append((chain, resid))

        fout.write(line)

print("Converted:", len(set(converted)), "residues")
print("Residues:", sorted(set(converted)))
print("Saved:", dst)
print("Bytes:", dst.stat().st_size)
