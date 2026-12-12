from pathlib import Path
from rdkit import Chem

src = Path("/app/data/docking_test/5KIR_RCX_A.sdf")
dst = Path("/app/data/docking_test/5KIR_RCX_A_explicitH.sdf")

supplier = Chem.SDMolSupplier(
    str(src),
    removeHs=False,
    sanitize=True
)

mol = next(supplier)

if mol is None:
    raise RuntimeError("Failed to load RCX SDF")

print("Original atoms:", mol.GetNumAtoms())
print("Original bonds:", mol.GetNumBonds())

# Convert implicit H to explicit H atoms.
mol_h = Chem.AddHs(mol, addCoords=True)

print("After AddHs atoms:", mol_h.GetNumAtoms())
print("After AddHs bonds:", mol_h.GetNumBonds())
print("Conformers:", mol_h.GetNumConformers())

writer = Chem.SDWriter(str(dst))
writer.write(mol_h)
writer.close()

print("Saved:", dst)
print("Bytes:", dst.stat().st_size)
