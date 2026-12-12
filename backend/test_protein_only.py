from pathlib import Path

source = Path("/app/data/docking_test/5KIR_prepared.pdb")
output = Path("/app/data/docking_test/5KIR_protein_only.pdb")

remove = {"COH", "RCX", "NAG", "MAN", "NH4", "GOL", "PO4", "HOH"}

kept_atom = 0
removed = {}

with source.open("r", errors="ignore") as f, output.open("w") as out:
    for line in f:

        if line.startswith("ATOM"):
            out.write(line)
            kept_atom += 1

        elif line.startswith("HETATM"):
            resname = line[17:20].strip()

            if resname in remove:
                removed[resname] = removed.get(resname, 0) + 1
            else:
                out.write(line)

        elif line.startswith(("TER", "END")):
            out.write(line)

print("SOURCE:", source)
print("OUTPUT:", output)
print("PROTEIN ATOMS:", kept_atom)
print("REMOVED:", removed)
print("BYTES:", output.stat().st_size)
