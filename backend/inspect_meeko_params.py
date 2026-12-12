import json
from pathlib import Path

p = Path("/usr/local/lib/python3.10/site-packages/meeko/data/residue_params.json")

with p.open() as f:
    d = json.load(f)

for name in ["CYS", "ASN"]:
    print()
    print("=" * 70)
    print(name)

    for key, value in d[name].items():
        print(key, ":", value)
