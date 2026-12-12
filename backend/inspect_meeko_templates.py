import json
from pathlib import Path

p = Path("/usr/local/lib/python3.10/site-packages/meeko/data/residue_params.json")
with p.open() as f:
    d = json.load(f)

for name in ["ASN", "CYS", "NCYS", "CCYS", "HIE", "HID", "HIP"]:
    print(f"{name}:")
    print("  atom_names:", d[name]["atom_names"])
