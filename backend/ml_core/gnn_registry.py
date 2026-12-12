"""Pinned, versioned research checkpoints; never trust a path from a saved candidate."""
from pathlib import Path
import hashlib
import os

LEGACY_GRAPH = "qdd_graph_v1_embedding"
FAST_GRAPH = "qdd_graph_v2_no_embedding"
LEGACY_TOX = "tox21_legacy_v1"
MASKED_TOX = "tox21_masked_v2_seed42"
ESOL = "esol_legacy_v1"
TOX21 = ("NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER",
         "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE",
         "SR-MMP", "SR-p53")
REGISTRY = {
    ESOL: ("esol", "gnn_esol_best.pt", "31e8379f147b81ef22f3d1da8feded310e771cfc79cce523a6f51ea467f23ac1", 27),
    LEGACY_TOX: ("tox21", "gnn_tox21_best.pt", "2daedef941f4de195c7123d16be55557773dfa1a07b8fd028147278178dc1cc9", 2),
    MASKED_TOX: ("tox21", "tox21_masked_v2/20261206T181023_332283Z/best.pt", "525aea184cae125d84c2f27278e4c2f141fa656ffdcbcfeeebe4aff89724fa0f", 32),
}
ESOL_MEAN = -2.8690588235294117
ESOL_STD = 2.0668310948319433

def checkpoint_directory():
    return Path(os.environ.get("QDD_GNN_CHECKPOINT_DIR", str(Path(__file__).resolve().parents[1] / "checkpoints")))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def registered_path(model_id):
    root = checkpoint_directory().resolve()
    path = (root / REGISTRY[model_id][1]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Checkpoint escapes registered directory")
    return path

def active_models():
    tox = os.environ.get("QDD_TOX21_MODEL", MASKED_TOX)
    if tox not in (LEGACY_TOX, MASKED_TOX):
        raise ValueError("Invalid QDD_TOX21_MODEL")
    return (ESOL, tox)

def model_id_for_digest(value):
    return next((k for k, row in REGISTRY.items() if row[2] == value), None)

def metadata(model_id, graph_version):
    task, _, sha, epoch = REGISTRY[model_id]
    return {"model_id": model_id, "checkpoint_sha256": sha, "epoch": epoch,
            "graph_version": graph_version, "task": task}

def resolve_saved(candidate, task):
    """Legacy candidates without identity use only pinned historical weights."""
    if "gnn_model_provenance" not in candidate:
        model_id = ESOL if task == "esol" else LEGACY_TOX
        return model_id, LEGACY_GRAPH, False
    records = candidate["gnn_model_provenance"]
    rec = records.get(task) if isinstance(records, dict) else None
    if not isinstance(rec, dict):
        raise ValueError("Missing saved model identity")
    model_id = rec.get("model_id")
    if not isinstance(model_id, str) or model_id not in REGISTRY:
        raise ValueError("Unregistered saved model")
    graph = rec.get("graph_version")
    if graph not in (LEGACY_GRAPH, FAST_GRAPH):
        raise ValueError("Unsupported saved graph version")
    if REGISTRY[model_id][0] != task or rec != metadata(model_id, graph):
        raise ValueError("Saved checkpoint identity mismatch")
    if model_id == MASKED_TOX and graph != FAST_GRAPH:
        raise ValueError("Masked checkpoint requires its training graph version")
    return model_id, graph, True
