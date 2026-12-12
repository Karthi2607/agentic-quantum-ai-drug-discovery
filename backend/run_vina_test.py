from vina import Vina
from pathlib import Path

receptor = "/app/data/docking_test/5KIR_receptor.pdbqt"
ligand = "/app/data/docking_test/5KIR_RCX_A.pdbqt"
output = "/app/data/docking_test/5KIR_RCX_A_docked.pdbqt"

print("=== VINA DOCKING TEST ===")
print("Receptor:", Path(receptor).exists())
print("Ligand:", Path(ligand).exists())

v = Vina(
    sf_name="vina",
    cpu=1,
    verbosity=1,
)

print("Setting receptor...")
v.set_receptor(receptor)

print("Setting ligand...")
v.set_ligand_from_file(ligand)

print("Computing maps...")
v.compute_vina_maps(
    center=[23.206, 1.318, 34.259],
    box_size=[22, 22, 22],
)

print("Starting docking...")
v.dock(
    exhaustiveness=8,
    n_poses=9,
)

print("Writing poses...")
v.write_poses(
    output,
    n_poses=9,
    overwrite=True,
)

print("DONE")
print("Output:", output)
print("Exists:", Path(output).exists())
print("Size:", Path(output).stat().st_size if Path(output).exists() else 0)
