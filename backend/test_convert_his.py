from pathlib import Path

source = Path("/tmp/docking_test/5KIR_clean.pdb")
output = Path("/tmp/docking_test/5KIR_meeko.pdb")

# Collect hydrogen names for each HIS residue.
his_hydrogens = {}

with source.open("r", errors="ignore") as f:
    for line in f:
        if line.startswith("ATOM") and line[17:20].strip() == "HIS":
            key = (line[21].strip(), line[22:26].strip())
            atom = line[12:16].strip()

            if atom in {"HD1", "HE2"}:
                his_hydrogens.setdefault(key, set()).add(atom)

# Determine the correct Meeko residue name.
mapping = {}

for key, hydrogens in his_hydrogens.items():
    if "HD1" in hydrogens and "HE2" in hydrogens:
        new_name = "HIP"
    elif "HD1" in hydrogens:
        new_name = "HID"
    elif "HE2" in hydrogens:
        new_name = "HIE"
    else:
        raise RuntimeError(f"Cannot determine HIS protonation for {key}")

    mapping[key] = new_name

print("HIS CONVERSION:")
for key, new_name in mapping.items():
    print(f"{key[0]}:{key[1]} HIS -> {new_name}")

converted = 0

with source.open("r", errors="ignore") as f:
    lines = f.readlines()

out_lines = []

for line in lines:
    if line.startswith("ATOM") and line[17:20].strip() == "HIS":
        key = (line[21].strip(), line[22:26].strip())
        new_name = mapping[key]

        # Replace columns 18-20 with the Meeko-compatible residue name.
        line = line[:17] + f"{new_name:>3}" + line[20:]
        converted += 1

    out_lines.append(line)

output.write_text("".join(out_lines))

print()
print("TOTAL ATOMS CONVERTED:", converted)
print("SAVED:", output)
