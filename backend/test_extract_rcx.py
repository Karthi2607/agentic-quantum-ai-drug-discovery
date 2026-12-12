from pathlib import Path

source = Path("/tmp/docking_test/5KIR.pdb")
ligand = Path("/tmp/docking_test/5KIR_RCX.pdb")

lines = []

with source.open("r", errors="ignore") as f:
    for line in f:
        if line.startswith("HETATM") and line[17:20].strip() == "RCX":
            lines.append(line)

ligand.write_text("".join(lines))

print("RCX atoms:", len(lines))
print("SAVED:", ligand)
