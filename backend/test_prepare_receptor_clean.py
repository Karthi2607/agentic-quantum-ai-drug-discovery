from pathlib import Path

source = Path("/app/data/docking_test/5KIR_fixed.pdb")
output = Path("/app/data/docking_test/5KIR_receptor_clean.pdb")

remove = {"RCX", "NAG", "MAN", "NH4", "GOL", "PO4", "HOH"}

atom_count = 0
kept_hetatm = {}
removed_hetatm = {}

with source.open("r", errors="ignore") as f, output.open("w") as out:
    for line in f:
        if line.startswith("ATOM"):
            out.write(line)
            atom_count += 1

        elif line.startswith("HETATM"):
            resname = line[17:20].strip()

            if resname in remove:
                removed_hetatm[resname] = removed_hetatm.get(resname, 0) + 1
            else:
                out.write(line)
                kept_hetatm[resname] = kept_hetatm.get(resname, 0) + 1

        elif line.startswith(("TER", "END")):
            out.write(line)

print("SOURCE:", source)
print("OUTPUT:", output)
print("ATOM records kept:", atom_count)
print("HETATM kept:", kept_hetatm)
print("HETATM removed:", removed_hetatm)
print("BYTES:", output.stat().st_size)
