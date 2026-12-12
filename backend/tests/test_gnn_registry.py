import pytest
from ml_core.gnn_registry import (ESOL, LEGACY_TOX, MASKED_TOX, LEGACY_GRAPH,
    FAST_GRAPH, active_models, metadata, resolve_saved, registered_path, REGISTRY)

def test_legacy_identity():
    assert resolve_saved({}, "tox21") == (LEGACY_TOX, LEGACY_GRAPH, False)
    assert resolve_saved({}, "esol") == (ESOL, LEGACY_GRAPH, False)

def test_active_default_and_override(monkeypatch):
    monkeypatch.delenv("QDD_TOX21_MODEL", raising=False)
    assert active_models() == (ESOL, MASKED_TOX)
    monkeypatch.setenv("QDD_TOX21_MODEL", LEGACY_TOX)
    assert active_models() == (ESOL, LEGACY_TOX)
    monkeypatch.setenv("QDD_TOX21_MODEL", "unknown")
    with pytest.raises(ValueError): active_models()

def test_new_saved_identity():
    candidate = {"gnn_model_provenance":{"tox21":metadata(MASKED_TOX, FAST_GRAPH)}}
    assert resolve_saved(candidate,"tox21") == (MASKED_TOX,FAST_GRAPH,True)
    candidate["gnn_model_provenance"]["tox21"]["checkpoint_sha256"] = "wrong"
    with pytest.raises(ValueError): resolve_saved(candidate,"tox21")

@pytest.mark.parametrize("record", [{}, {"model_id":"../../other.pt"}, metadata(ESOL,FAST_GRAPH), metadata(MASKED_TOX,LEGACY_GRAPH)])
def test_invalid_records(record):
    with pytest.raises(ValueError):
        resolve_saved({"gnn_model_provenance":{"tox21":record}}, "tox21")

def test_no_fallback_on_empty_identity():
    with pytest.raises(ValueError): resolve_saved({"gnn_model_provenance":{}}, "tox21")

def test_registered_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("QDD_GNN_CHECKPOINT_DIR",str(tmp_path))
    assert registered_path(MASKED_TOX) == tmp_path / REGISTRY[MASKED_TOX][1]
