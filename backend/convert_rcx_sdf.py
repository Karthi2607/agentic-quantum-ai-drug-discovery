from pathlib import Path
from rdkit import Chem

src = Path("/app/data/docking_test/5KIR_RCX_A.pdb")
dst = Path("/app/data/docking_test/5KIR_RCX_A.sdf")

mol = Chem.MolFromPDBFile(
    str(src),
    sanitize=False,
    removeHs=False,
)

if mol is None:
    raise RuntimeError("RDKit could not read RCX PDB")

# Sanitize after reading, but report failures clearly.
try:
    Chem.SanitizeMol(mol)
except Exception as e:
    print("Sanitize warning:", e)

mol.SetProp("_Name", "5KIR_RCX_A")

writer = Chem.SDWriter(str(dst))
writer.write(mol)
writer.close()

print("Saved:", dst)
print("Atoms:", mol.GetNumAtoms())
print("Conformers:", mol.GetNumConformers())
print("Bytes:", dst.stat().st_size)
