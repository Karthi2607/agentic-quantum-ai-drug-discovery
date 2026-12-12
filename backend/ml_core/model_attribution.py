"""Fixed-graph, zero-feature-baseline attributions for saved GNN predictions.

No model fitting, chemistry edits, or inference fallback. The baseline is a
mathematical input, not a real molecule. Atom Shapley is a Monte Carlo estimate
for groups of 29 input features, NOT conditional SHAP or atom deletion.
"""
from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch

TOX21 = ("NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER",
         "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE",
         "SR-MMP", "SR-p53")
TASKS = ("solubility", *TOX21)
METHODS = ("integrated_gradients", "atom_shapley")
MAX_ATOMS = 64
PERMUTATIONS = 32
BATCH_SIZE = 16
SEED = 42


class AttributionError(ValueError):
    """Safe diagnostic message for unavailable explanations."""


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest_stream(f)


def _digest_stream(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def close(a, b):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)


def saved_output(candidate, target):
    task = "esol" if target == "solubility" else "tox21"
    if not candidate.get("gnn_available") or task not in (candidate.get("trained_tasks") or []):
        raise AttributionError("Saved candidate has no trained prediction for this task.")
    sources = candidate.get("property_sources") or {}
    if task == "esol":
        if sources.get("esol_raw") not in ("gnn_esol_training_target_scale_unverified", "gnn_esol_normalized_reconstructed"):
            raise AttributionError("Saved ESOL provenance is unavailable or unsupported.")
        value = candidate.get("esol_raw")
    else:
        if sources.get("tox21_endpoints") != "gnn_tox21_sigmoid_assay_scores_uncalibrated":
            raise AttributionError("Saved Tox21 provenance is unavailable or unsupported.")
        value = (candidate.get("tox21_endpoints") or {}).get(target)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AttributionError("Saved trained output is unavailable.")
    return float(value)


def batch_forward(model, features, edges, target, sigmoid=False):
    """Independent copies of the SAME graph, with correctly offset edges."""
    b, n, d = features.shape
    device = features.device
    offset_edges = (edges[None, :, :] + torch.arange(b, device=device)[:, None, None] * n)
    offset_edges = offset_edges.permute(1, 0, 2).reshape(2, -1).contiguous()
    batch = torch.arange(b, device=device).repeat_interleave(n)
    out = model(features.reshape(b*n, d), offset_edges, batch)[target].reshape(b)
    return torch.sigmoid(out) if sigmoid else out


def _evaluate(forward, xs):
    with torch.no_grad():
        result = torch.cat([forward(chunk).detach().cpu() for chunk in xs.split(BATCH_SIZE)])
    if not torch.isfinite(result).all():
        raise AttributionError("Nonfinite model output during attribution.")
    return result.to(torch.float64)


def _endpoints(forward, x):
    values = _evaluate(forward, torch.stack([torch.zeros_like(x), x]))
    return float(values[0]), float(values[1])


def integrated_gradients(forward, x):
    """Trapezoidal quadrature along x(alpha)=alpha*x. Refine to bounded budget."""
    base, prediction = _endpoints(forward, x)
    difference = prediction - base
    tol = 0.001 + 0.01 * abs(difference)
    for steps in (64, 128, 256):
        integral = torch.zeros_like(x, dtype=torch.float64, device="cpu")
        alphas = torch.linspace(0, 1, steps+1, device=x.device, dtype=x.dtype)
        weights = torch.ones_like(alphas)
        weights[0] = weights[-1] = 0.5
        for a, w in zip(alphas.split(BATCH_SIZE), weights.split(BATCH_SIZE)):
            with torch.enable_grad():
                inputs = (a[:, None, None] * x[None]).detach().requires_grad_(True)
                outputs = forward(inputs)
                grad = torch.autograd.grad(outputs.sum(), inputs)[0]
            integral += (grad.detach().cpu().double() * w.cpu().double()[:,None,None]).sum(0)
        attr = x.detach().cpu().double() * integral / steps
        if not torch.isfinite(attr).all():
            raise AttributionError("Nonfinite gradient attribution.")
        residual = float(attr.sum()) - difference
        if abs(residual) <= tol:
            break
    return {"baseline": base, "prediction": prediction, "difference": difference,
            "attribution_sum": float(attr.sum()), "completeness_residual": residual,
            "completeness_tolerance": tol, "completeness_pass": abs(residual) <= tol,
            "integration_steps": steps, "atom_values": attr.sum(1).tolist(),
            "feature_values": attr.sum(0).tolist(), "atom_feature_values": attr.tolist()}


def atom_shapley(forward, x, permutations=PERMUTATIONS, seed=SEED):
    """Independent uniform permutations; group each atom's features together.

    v(S) evaluates the original topology with features outside S set to zero.
    Each permutation telescopes to v(all)-v(empty). Standard error measures
    permutation sampling uncertainty only, not model predictive uncertainty.
    """
    n = x.shape[0]
    if permutations < 2 or permutations > PERMUTATIONS:
        raise AttributionError("Unsupported permutation count.")
    base, prediction = _endpoints(forward, x)
    rng = np.random.default_rng(seed)
    samples = np.empty((permutations, n), dtype=np.float64)
    for i in range(permutations):
        order = rng.permutation(n)
        # masks for empty -> full along the permutation path
        masks = torch.zeros((n+1,n), dtype=x.dtype, device=x.device)
        masks[1:, torch.as_tensor(order, device=x.device)] = torch.tril(
            torch.ones((n,n), dtype=x.dtype, device=x.device))
        vals = _evaluate(forward, masks[:,:,None]*x[None])
        if not close(float(vals[0]), base) or not close(float(vals[-1]), prediction):
            raise AttributionError("Permutation path endpoints are inconsistent.")
        samples[i, order] = (vals[1:]-vals[:-1]).numpy()
    means = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1)/math.sqrt(permutations)
    difference = prediction-base
    residual = float(means.sum())-difference
    tol = 1e-5 + 1e-5*abs(difference)
    return {"baseline":base, "prediction":prediction, "difference":difference,
            "attribution_sum":float(means.sum()), "completeness_residual":residual,
            "completeness_tolerance":tol, "completeness_pass":abs(residual)<=tol,
            "permutations":permutations, "seed":seed, "atom_values":means.tolist(),
            "sampling_standard_error":se.tolist()}


def explain_saved(candidate, target, method):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from ml_core.gnn_model import (PropertyPredictor, smiles_to_pyg,
                                   atom_features, ATOM_TYPES, HYBRIDIZATION)
    if target not in TASKS or method not in METHODS:
        raise AttributionError("Unsupported target or attribution method.")
    expected = saved_output(candidate, target)
    smiles = candidate.get("smiles")
    if not isinstance(smiles, str) or not 0 < len(smiles) <= 1024:
        raise AttributionError("Saved molecular identity unavailable.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not 1 <= mol.GetNumAtoms() <= MAX_ATOMS:
        raise AttributionError("Molecule outside supported atom budget.")
    if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        raise AttributionError("Only single-fragment implicit-hydrogen graphs are supported.")
    task = "esol" if target == "solubility" else "tox21"
    from ml_core.gnn_registry import (resolve_saved, registered_path, REGISTRY, LEGACY_GRAPH)
    try:
        model_id, graph_version, historical_hash_saved = resolve_saved(candidate, task)
        path = registered_path(model_id)
        digest = file_digest(path)
        if digest != REGISTRY[model_id][2]:
            raise ValueError("Registered checkpoint digest mismatch")
        predictor = PropertyPredictor(str(path), "cpu")
        if predictor._checkpoint_digest != digest:
            raise ValueError("Checkpoint changed during loading")
    except (ValueError, OSError) as exc:
        raise AttributionError("Saved model unavailable or identity mismatch.") from exc
    model = predictor._task_models.get(task)
    if model is None:
        raise AttributionError("Checkpoint task not verified.")
    model.eval()
    # The same conversion function used by production inference.
    graph = smiles_to_pyg(smiles, legacy_embedding=(graph_version == LEGACY_GRAPH))
    if graph is None:
        raise AttributionError("Graph conversion failed.")
    x, edges = graph.x.detach(), graph.edge_index
    names = ([f"element:{v}" for v in ATOM_TYPES] + ["element:unknown"]
             + [f"hybridization:{v}" for v in HYBRIDIZATION] + ["hybridization:unknown"]
             + ["degree/6", "formal charge/4", "hydrogens/4", "aromatic", "ring", "mass/200"])
    original = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=x.dtype)
    if x.shape != original.shape or not torch.equal(x, original) or x.shape[1] != len(names):
        raise AttributionError("Atom-feature mapping differs from the display molecule.")
    pairs = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()}
    expected_edges = pairs | {(j,i) for i,j in pairs}
    if not pairs: expected_edges = {(0,0)}
    if set(map(tuple, edges.T.tolist())) != expected_edges:
        raise AttributionError("Graph connectivity differs from display molecule.")
    def forward(xs):
        return batch_forward(model, xs, edges, target, task=="tox21")
    with torch.no_grad():
        # Match ALL saved endpoint scores for the chosen checkpoint, not just
        # the requested endpoint. Historical hashes were not saved in v1.
        outputs = model(x, edges, torch.zeros(x.shape[0],dtype=torch.long))
        compare = ("solubility",) if task == "esol" else TOX21
        for name in compare:
            v = outputs[name] if task == "esol" else torch.sigmoid(outputs[name])
            if not close(float(v.item()), saved_output(candidate,name)):
                raise AttributionError("Current checkpoint prediction does not match the saved candidate.")
    result = integrated_gradients(forward,x) if method == "integrated_gradients" else atom_shapley(forward,x)
    if not close(result["prediction"], expected):
        raise AttributionError("Batched attribution prediction differs from saved prediction.")
    if file_digest(path) != digest:
        raise AttributionError("Checkpoint changed during attribution; retry.")
    # 2D depiction coordinates only, using the original atom ordering.
    rdDepictor.Compute2DCoords(mol)
    conf = mol.GetConformer()
    atoms = [{"index":a.GetIdx(), "element":a.GetSymbol(), "formal_charge":a.GetFormalCharge(),
              "x":conf.GetAtomPosition(a.GetIdx()).x, "y":conf.GetAtomPosition(a.GetIdx()).y}
             for a in mol.GetAtoms()]
    bonds = [{"a":b.GetBeginAtomIdx(), "b":b.GetEndAtomIdx(),
              "order":b.GetBondTypeAsDouble()} for b in mol.GetBonds()]
    return {**result,"schema":"qdd_model_attribution_v1","target":target,"method":method,
            "output_scale":("normalized_ESOL_reconstructed" if historical_hash_saved else "raw_ESOL_training_scale_unverified") if task=="esol" else "uncalibrated_Tox21_sigmoid_score",
            "saved_prediction":expected,"prediction_match":True,
            "checkpoint_file":path.name,"checkpoint_sha256":digest,
            "checkpoint_identity":("saved_checkpoint_hash_verified" if historical_hash_saved else "pinned_legacy_checkpoint_matches_saved_outputs_not_historical_hash"),
            "model_id":model_id,"graph_version":graph_version,
            "featurizer_sha256":file_digest(Path(__file__).with_name("gnn_model.py")),
            "implementation_sha256":file_digest(Path(__file__)),
            "torch_version":str(torch.__version__),
            "baseline_kind":"zero_all_atom_features_fixed_topology",
            "smiles":smiles,"atoms":atoms,"bonds":bonds,"feature_names":names}
