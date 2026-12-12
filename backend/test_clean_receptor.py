from pathlib import Path

src = Path("/tmp/docking_test/5KIR.pdb")
dst = Path("/tmp/docking_test/5KIR_clean.pdb")

# Keep only standard protein ATOM records.
# Remove HETATM records such as water, glycans, buffer molecules,
# ions and crystallographic ligands.
with src.open("r", errors="ignore") as fin, dst.open("w") as fout:
    for line in fin:
        if line.startswith("ATOM"):
            fout.write(line)

    fout.write("END\n")

print("SOURCE:", src)
print("CLEAN :", dst)
print("BYTES :", dst.stat().st_size)
