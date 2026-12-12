from pathlib import Path

source = Path("/tmp/docking_test/5KIR.pdb")
ligand = Path("/tmp/docking_test/5KIR_RCX_A.pdb")

lines = []

with source.open("r", errors="ignore") as f:
    for line in f:
        if (
            line.startswith("HETATM")
            and line[17:20].strip() == "RCX"
            and line[21].strip() == "A"
            and line[22:26].strip() == "601"
        ):
            lines.append(line)

ligand.write_text("".join(lines))

print("RCX chain A atoms:", len(lines))
print("SAVED:", ligand)

xs = [float(line[30:38]) for line in lines]
ys = [float(line[38:46]) for line in lines]
zs = [float(line[46:54]) for line in lines]

cx = sum(xs) / len(xs)
cy = sum(ys) / len(ys)
cz = sum(zs) / len(zs)

print(f"CENTER: {cx:.3f} {cy:.3f} {cz:.3f}")
