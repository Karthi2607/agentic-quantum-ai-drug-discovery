from pathlib import Path

src = Path("/app/data/docking_test/5KIR.pdb")
dst = Path("/app/data/docking_test/5KIR_RCX_A.pdb")

target_chain = "A"
target_resid = 601
kept = []

with src.open(errors="ignore") as fin, dst.open("w") as fout:
    for line in fin:
        if not line.startswith("HETATM"):
            continue

        resname = line[17:20].strip()
        chain = line[21].strip()

        try:
            resid = int(line[22:26].strip())
        except ValueError:
            continue

        if resname == "RCX" and chain == target_chain and resid == target_resid:
            fout.write(line)
            kept.append(line)

print("Saved:", dst)
print("RCX atoms:", len(kept))
print("Bytes:", dst.stat().st_size)
