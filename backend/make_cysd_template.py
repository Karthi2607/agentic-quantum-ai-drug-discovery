import json
from pathlib import Path

src = Path("/usr/local/lib/python3.10/site-packages/meeko/data/residue_params.json")
out = Path("/app/data/docking_test/residue_params_test.json")

with src.open() as f:
    d = json.load(f)

cys = d["CYS"].copy()

keep = [i for i, name in enumerate(cys["atom_names"]) if name != "HG"]

for key, value in list(cys.items()):
    if isinstance(value, list):
        if key == "bonds":
            # Keep all bonds except the SG-HG bond.
            cys[key] = [
                bond for bond in value
                if not (bond[0] == 9 and bond[1] == 10)
            ]
        elif len(value) == len(cys["atom_names"]):
            cys[key] = [value[i] for i in keep]

cys["atom_names"] = [cys["atom_names"][i] for i in keep]

d["CYSD"] = cys

with out.open("w") as f:
    json.dump(d, f, indent=2)

print("Created:", out)
print("CYSD atom_names:", d["CYSD"]["atom_names"])
print("CYSD bonds:", d["CYSD"]["bonds"])
