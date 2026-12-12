from pdbfixer import PDBFixer
from openmm.app import PDBFile

source = "/app/data/docking_test/5KIR.pdb"
output = "/app/data/docking_test/5KIR_fixed.pdb"

print("Loading:", source)

fixer = PDBFixer(filename=source)

print("Finding missing residues...")
fixer.findMissingResidues()

print("Finding missing atoms...")
fixer.findMissingAtoms()

print("Missing residues:", fixer.missingResidues)
print("Missing atoms:")

for key, atoms in fixer.missingAtoms.items():
    print(" ", key, "->", atoms)

print("Adding missing atoms...")
fixer.addMissingAtoms()

print("Adding missing hydrogens...")
fixer.addMissingHydrogens(7.0)

with open(output, "w") as f:
    PDBFile.writeFile(
        fixer.topology,
        fixer.positions,
        f,
        keepIds=True
    )

print()
print("FIXED:", output)
print("DONE")
