from pathlib import Path

source = Path("/app/data/docking_test/5KIR.pdb")
output = Path("/app/data/docking_test/5KIR_clean.pdb")

kept = 0

with source.open("r", errors="ignore") as f, output.open("w") as out:
    for line in f:
        if line.startswith(("ATOM", "TER", "END")):
            out.write(line)
            if line.startswith("ATOM"):
                kept += 1

print("SOURCE:", source)
print("OUTPUT:", output)
print("ATOM RECORDS:", kept)
print("BYTES:", output.stat().st_size)
