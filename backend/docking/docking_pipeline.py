"""
Layer 5 ??? Docking & Screening: AutoDock Vina wrapper.
Handles ligand preparation, protein setup, docking, and result parsing.
"""
import os
import subprocess
import tempfile
from pathlib import Path
from loguru import logger
from typing import Optional
from dataclasses import dataclass, field
import json
import math
import hashlib
import time

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    MEEKO_AVAILABLE = True
except ImportError:
    MEEKO_AVAILABLE = False
    logger.warning("Meeko not available; ligand preparation disabled.")

try:
    from vina import Vina
    VINA_AVAILABLE = True
except ImportError:
    VINA_AVAILABLE = False
    logger.warning("AutoDock Vina Python bindings not installed.")


def _recovery_geometry(mol, smiles):
    # Check gross coordinate integrity, force-field energy and specified stereo.
    import numpy as np
    conf = mol.GetConformer()
    xyz = np.asarray(conf.GetPositions())
    if xyz.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError('Invalid conformer coordinates')
    lengths = [float(np.linalg.norm(xyz[b.GetBeginAtomIdx()]-xyz[b.GetEndAtomIdx()])) for b in mol.GetBonds()]
    if not lengths or min(lengths) < 0.65 or max(lengths) > 2.8:
        raise ValueError('Grossly abnormal bond length')
    bonded = {tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in mol.GetBonds()}
    nonbonded = [float(np.linalg.norm(xyz[i]-xyz[j])) for i in range(len(xyz)) for j in range(i+1,len(xyz)) if (i,j) not in bonded]
    if nonbonded and min(nonbonded) < 0.65:
        raise ValueError('Gross nonbonded overlap')
    original = Chem.MolFromSmiles(smiles)
    actual = Chem.RemoveHs(Chem.Mol(mol))
    if Chem.MolToSmiles(original,isomericSmiles=False) != Chem.MolToSmiles(actual,isomericSmiles=False):
        raise ValueError('Connectivity changed')
    Chem.AssignStereochemistry(original, cleanIt=True, force=True)
    Chem.AssignStereochemistryFrom3D(actual, replaceExistingTags=True)
    Chem.AssignStereochemistry(actual, cleanIt=True, force=True)
    for a in original.GetAtoms():
        if a.HasProp('_CIPCode'):
            b=actual.GetAtomWithIdx(a.GetIdx())
            if not b.HasProp('_CIPCode') or a.GetProp('_CIPCode') != b.GetProp('_CIPCode'):
                raise ValueError('Specified tetrahedral stereo mismatch')
    for a in original.GetBonds():
        if a.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
            b=actual.GetBondWithIdx(a.GetIdx())
            if b.GetStereo()!=a.GetStereo():
                raise ValueError('Specified double bond stereo mismatch')
    mp=AllChem.MMFFGetMoleculeProperties(mol)
    if mp is None: raise ValueError('MMFF parameters unavailable')
    ff=AllChem.MMFFGetMoleculeForceField(mol,mp)
    energy=float(ff.CalcEnergy())
    if not math.isfinite(energy): raise ValueError('Nonfinite MMFF energy')
    return dict(mmff_energy_kcal_mol=energy, min_bond_A=min(lengths),max_bond_A=max(lengths),min_nonbonded_A=min(nonbonded) if nonbonded else None, specified_stereo_checked=True)


@dataclass
class DockingConfig:
    center_x:       Optional[float] = None
    center_y:       Optional[float] = None
    center_z:       Optional[float] = None
    size_x:         float = 20.0
    size_y:         float = 20.0
    size_z:         float = 20.0
    exhaustiveness: int   = 8
    n_poses:        int   = 9
    energy_range:   float = 10.0
    seed: int = 42
    cpu: int = 2


@dataclass
class DockingResult:
    smiles:         str
    binding_energy: Optional[float]            # kcal/mol (best pose)
    all_energies:   list[float]      # energies of all poses
    rmsd_lb:        Optional[float] = None
    rmsd_ub:        Optional[float] = None
    poses:          list[dict] = field(default_factory=list)
    method:         str = "AutoDock Vina"
    success:        bool = True
    error:          Optional[str] = None
    pose_file: Optional[str] = None
    metadata: dict = field(default_factory=dict)


class DockingPipeline:
    """
    Protein-ligand docking pipeline using AutoDock Vina.
    Step 1: Prepare ligand (SMILES ??? 3D ??? PDBQT via Meeko)
    Step 2: Dock against protein PDBQT
    Step 3: Parse scores and poses
    """

    def __init__(self, config: DockingConfig = None):
        self.config = config or DockingConfig()
        self.tmp = Path(os.environ.get("QDD_DOCKING_DIR", str(Path(__file__).resolve().parents[1] / "data" / "docking_runs")))
        self.tmp.mkdir(parents=True, exist_ok=True)

    def set_binding_site(self, center: tuple, size: tuple = (20, 20, 20)):
        """Set the docking search box center and size."""
        self.config.center_x, self.config.center_y, self.config.center_z = center
        self.config.size_x,   self.config.size_y,   self.config.size_z   = size

    def smiles_to_pdbqt(self, smiles: str, out_path: Path) -> Optional[Path]:
        """Deterministic, iteration-bounded preparation; preserve legacy success path."""
        if not MEEKO_AVAILABLE:
            raise RuntimeError("RDKit/Meeko unavailable")
        original = Chem.MolFromSmiles(smiles)
        if original is None or original.GetNumAtoms() == 0:
            raise ValueError("Invalid or empty SMILES")
        if len(Chem.GetMolFrags(original)) != 1:
            raise ValueError("Disconnected ligand; standardize before docking")
        out_path = Path(out_path)
        audit_path = out_path.with_suffix(out_path.suffix + ".preparation.json")
        audit = {"schema": "qdd_ligand_preparation_v2", "seed": self.config.seed,
                 "success": False, "attempts": [], "method": None}
        started = time.perf_counter()
        try:
            # Original successful embedding paths, with explicit attempt limits.
            mol = Chem.AddHs(original)
            params = AllChem.ETKDGv3()
            params.randomSeed = self.config.seed
            params.maxIterations = 100
            params.numThreads = 1
            params.enforceChirality = True
            selected = None
            for mode in ("legacy_standard", "legacy_random_coords",
                         "etkdg_no_basic", "distance_geometry"):
                recovery = mode in ("etkdg_no_basic", "distance_geometry")
                if recovery:
                    mol = Chem.AddHs(original)
                    params = (AllChem.EmbedParameters() if mode == "distance_geometry"
                              else AllChem.ETKDGv3())
                    params.randomSeed = self.config.seed
                    params.maxIterations = 100
                    params.numThreads = 1
                    params.enforceChirality = True
                    params.useRandomCoords = False
                    params.useBasicKnowledge = False
                    if mode == "distance_geometry":
                        params.useExpTorsionAnglePrefs = False
                elif mode == "legacy_random_coords":
                    params.useRandomCoords = True
                attempt = {"mode": mode, "max_iterations": 100,
                           "use_random_coords": bool(params.useRandomCoords),
                           "use_basic_knowledge": bool(params.useBasicKnowledge),
                           "use_exp_torsion": bool(params.useExpTorsionAnglePrefs),
                           "enforce_chirality": bool(params.enforceChirality)}
                if hasattr(params, "timeout"):
                    params.timeout = 8
                if hasattr(params, "trackFailures"):
                    params.trackFailures = True
                t = time.perf_counter()
                result = AllChem.EmbedMolecule(mol, params)
                attempt.update(embedding_result=int(result),
                               embedding_seconds=time.perf_counter()-t)
                if hasattr(params, "GetFailureCounts"):
                    attempt["embedding_failure_counts"] = list(params.GetFailureCounts())
                audit["attempts"].append(attempt)
                if result != 0:
                    continue
                if AllChem.MMFFHasAllMoleculeParams(mol):
                    status = AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
                    attempt["force_field"] = "MMFF"
                elif not recovery and AllChem.UFFHasAllMoleculeParams(mol):
                    status = AllChem.UFFOptimizeMolecule(mol, maxIters=1000)
                    attempt["force_field"] = "UFF"
                else:
                    attempt["error"] = "No supported ligand force-field parameters"
                    if recovery:
                        continue
                    raise ValueError(attempt["error"])
                attempt["optimization_status"] = int(status)
                if status != 0:
                    attempt["error"] = "Ligand geometry optimization did not converge"
                    if recovery:
                        continue
                    raise ValueError(attempt["error"])
                if recovery:
                    try:
                        attempt.update(_recovery_geometry(mol, smiles))
                    except ValueError as exc:
                        attempt["error"] = str(exc)
                        continue
                setups = MoleculePreparation().prepare(mol)
                if len(setups) != 1:
                    attempt["error"] = "Expected one Meeko ligand setup"
                    if recovery:
                        continue
                    raise ValueError(attempt["error"])
                pdbqt, success, error = PDBQTWriterLegacy.write_string(setups[0])
                if not success or not pdbqt:
                    attempt["error"] = f"Meeko preparation failed: {error}"
                    if recovery:
                        continue
                    raise ValueError(attempt["error"])
                if not any(line.startswith(("ATOM", "HETATM")) for line in pdbqt.splitlines()):
                    raise ValueError("Missing PDBQT atoms")
                selected = mode
                break
            if selected is None:
                raise ValueError("Ligand embedding failed or recovery validation rejected")
            out_path.write_text(pdbqt, encoding="utf-8")
            audit.update(success=True, method=selected,
                         pdbqt_sha256=hashlib.sha256(out_path.read_bytes()).hexdigest())
            return out_path
        except Exception as exc:
            audit["error"] = str(exc)
            raise
        finally:
            audit["seconds"] = time.perf_counter()-started
            audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")

    def dock(self, smiles: str, protein_pdbqt_path: str) -> DockingResult:
        import math
        metadata = {}
        try:
            if not VINA_AVAILABLE or not MEEKO_AVAILABLE:
                raise RuntimeError("Vina or molecular preparation dependencies unavailable")
            receptor = Path(protein_pdbqt_path)
            if not receptor.is_file() or receptor.stat().st_size == 0:
                raise FileNotFoundError(f"Missing receptor: {receptor}")
            center = [self.config.center_x, self.config.center_y, self.config.center_z]
            size = [self.config.size_x, self.config.size_y, self.config.size_z]
            if any(x is None or not math.isfinite(x) for x in center):
                raise ValueError("Explicit binding-site center required")
            if any(not math.isfinite(x) or x <= 0 for x in size):
                raise ValueError("Invalid binding-site box size")
            run_dir = Path(tempfile.mkdtemp(prefix="vina_", dir=str(self.tmp)))
            ligand_path = run_dir / "ligand.pdbqt"
            out_path = run_dir / "poses.pdbqt"
            metadata = {"receptor": str(receptor), "box_center": center,
                        "box_size": size, "seed": self.config.seed, "cpu": self.config.cpu,
                        "exhaustiveness": self.config.exhaustiveness, "n_poses": self.config.n_poses,
                        "energy_range": self.config.energy_range, "simulated": False}
            try:
                self.smiles_to_pdbqt(smiles, ligand_path)
            finally:
                preparation_path = ligand_path.with_suffix(ligand_path.suffix + ".preparation.json")
                if preparation_path.is_file():
                    metadata["ligand_preparation"] = json.loads(preparation_path.read_text(encoding="utf-8"))
            v = Vina(sf_name="vina", cpu=self.config.cpu, seed=self.config.seed)
            v.set_receptor(str(receptor))
            v.set_ligand_from_file(str(ligand_path))
            v.compute_vina_maps(center=center, box_size=size)
            v.dock(exhaustiveness=self.config.exhaustiveness, n_poses=self.config.n_poses)
            v.write_poses(str(out_path), n_poses=self.config.n_poses,
                          energy_range=self.config.energy_range, overwrite=False)
            poses = []
            for line in out_path.read_text().splitlines():
                if line.startswith("REMARK VINA RESULT:"):
                    energy, lb, ub = map(float, line.split()[3:6])
                    if not all(math.isfinite(x) for x in (energy, lb, ub)):
                        raise ValueError("Non-finite Vina result")
                    poses.append({"mode": len(poses)+1, "energy": energy,
                                  "rmsd_lb": lb, "rmsd_ub": ub})
            if not poses:
                raise RuntimeError("No docking poses saved")
            metadata["rmsd_reference"] = "best_predicted_pose"
            metadata["pose_file"] = str(out_path)
            metadata["smiles"] = smiles
            (run_dir / "metadata.json").write_text(json.dumps({**metadata, "poses": poses}, indent=2))
            return DockingResult(smiles=smiles, binding_energy=poses[0]["energy"],
                all_energies=[x["energy"] for x in poses], rmsd_lb=poses[0]["rmsd_lb"],
                rmsd_ub=poses[0]["rmsd_ub"], poses=poses, method="AutoDock Vina",
                success=True, pose_file=str(out_path), metadata=metadata)
        except Exception as exc:
            logger.error(f"Docking failed: {exc}")
            return DockingResult(smiles=smiles, binding_energy=None, all_energies=[],
                                 method="vina_failed", success=False, error=str(exc), metadata=metadata)

    def batch_dock(self, smiles_list: list[str], protein_pdbqt_path: str) -> list[DockingResult]:
        """Dock multiple ligands and return ranked results."""
        results = [self.dock(s, protein_pdbqt_path) for s in smiles_list]
        results.sort(
            key=lambda r: (
                r.binding_energy is None,
                r.binding_energy if r.binding_energy is not None else float("inf"),
            )
        )
        return results

    def _simulated_dock(self, smiles: str) -> DockingResult:
        """
        Deterministic simulation of docking when Vina is unavailable.
        Uses RDKit descriptors to estimate binding affinity.
        """
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        import hashlib

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return DockingResult(smiles=smiles, binding_energy=0.0,
                                 all_energies=[], success=False, error="Invalid SMILES")

        mw   = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd  = Descriptors.NumHDonors(mol)
        tpsa = Descriptors.TPSA(mol)

        # Empirical estimate: larger, more lipophilic molecules bind tighter
        h = int(hashlib.md5(smiles.encode()).hexdigest(), 16) % 100
        noise = (h / 100.0 - 0.5) * 1.5

        energy = -(logp * 0.8 + mw / 200.0 + hbd * 0.3 - tpsa / 100.0) + noise
        energy = round(max(-12.0, min(-3.0, energy)), 2)

        poses = [
            {"mode": i + 1, "energy": energy + i * 0.3,
             "rmsd_lb": 0.0 if i == 0 else round(i * 0.5, 2),
             "rmsd_ub": 0.0 if i == 0 else round(i * 1.2, 2)}
            for i in range(5)
        ]

        return DockingResult(
            smiles=smiles,
            binding_energy=energy,
            all_energies=[p["energy"] for p in poses],
            poses=poses,
            method="Simulated (benchmark only)",
        )

    def score_candidates(self, candidates: list[dict], protein_pdbqt_path: str) -> list[dict]:
        results = self.batch_dock([c["smiles"] for c in candidates], protein_pdbqt_path)
        dock_map = {r.smiles: r for r in results}
        for c in candidates:
            r = dock_map[c["smiles"]]
            c.update(binding_energy=r.binding_energy, docking_poses=r.poses,
                     docking_method=r.method, docking_success=r.success, docking_error=r.error,
                     docking_pose_file=r.pose_file, docking_metadata=r.metadata)
        return sorted(candidates, key=lambda c: (c.get("binding_energy") is None,
                      c["binding_energy"] if c.get("binding_energy") is not None else float("inf")))


def configure_reference_target(pipeline: DockingPipeline, target: str) -> str:
    """Explicit fixed-reference COX-2 mode, not general receptor preparation."""
    import re
    key = re.sub(r"[^A-Z0-9]", "", str(target).upper())
    if key not in {"5KIR", "COX2", "PTGS2", "CYCLOOXYGENASE2", "PROSTAGLANDINENDOPEROXIDESYNTHASE2"}:
        raise ValueError(f"Unsupported docking target: {target}. Only COX-2/5KIR is configured.")
    receptor = Path(__file__).resolve().parents[1] / "data" / "docking_test" / "5KIR_receptor.pdbqt"
    pipeline.set_binding_site(center=(23.206, 1.318136363636363, 34.25886363636364),
                              size=(20.0, 20.188, 20.0))
    return str(receptor)
