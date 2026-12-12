"""Tests for the FAISS persistence layer."""
import numpy as np
import pytest
from vector_store.faiss_store import FAISSStore, VectorMetadata, SearchResult


@pytest.fixture
def tmp_store(tmp_path):
    store = FAISSStore(index_dir=str(tmp_path), dimension=64)
    store.load()
    return store


def _vecs(n: int) -> np.ndarray:
    return np.random.rand(n, 64).astype("float32")


def _meta(n: int) -> list:
    return [VectorMetadata(chunk_id=f"c{i}", text=f"text {i}", source="test") for i in range(n)]


class TestFAISSStore:

    def test_load_empty_creates_fresh_index(self, tmp_store):
        assert tmp_store.total_vectors == 0
        ok, _ = tmp_store.is_healthy()
        assert ok

    def test_add_incremental(self, tmp_store):
        total = tmp_store.add(_vecs(10), _meta(10), auto_save=False)
        assert total == 10

    def test_add_twice_accumulates(self, tmp_store):
        tmp_store.add(_vecs(5), _meta(5), auto_save=False)
        tmp_store.add(_vecs(3), [VectorMetadata(chunk_id=f"b{i}", text=f"b {i}") for i in range(3)], auto_save=False)
        assert tmp_store.total_vectors == 8

    def test_save_and_reload(self, tmp_path):
        s1 = FAISSStore(index_dir=str(tmp_path), dimension=64)
        s1.load()
        s1.add(_vecs(20), _meta(20), auto_save=True)
        s2 = FAISSStore(index_dir=str(tmp_path), dimension=64)
        s2.load()
        assert s2.total_vectors == 20

    def test_search_returns_ranked_results(self, tmp_store):
        vecs = _vecs(10)
        tmp_store.add(vecs, _meta(10), auto_save=False)
        results = tmp_store.search(vecs[0], top_k=3)
        assert len(results) == 3
        assert results[0].rank == 1
        assert results[0].similarity >= results[1].similarity

    def test_search_empty_returns_empty(self, tmp_store):
        assert tmp_store.search(np.zeros(64, dtype="float32"), top_k=5) == []

    def test_metadata_roundtrip(self, tmp_path):
        s = FAISSStore(index_dir=str(tmp_path), dimension=64)
        s.load()
        meta = VectorMetadata(chunk_id="pmid_1", text="EGFR paper", doi="10.1/x", source="pubmed")
        s.add(np.random.rand(1, 64).astype("float32"), [meta], auto_save=True)
        s2 = FAISSStore(index_dir=str(tmp_path), dimension=64)
        s2.load()
        assert s2._metadata[0].doi == "10.1/x"
        assert s2._metadata[0].source == "pubmed"

    def test_dimension_mismatch_raises(self, tmp_store):
        with pytest.raises(ValueError, match="dimension"):
            tmp_store.add(np.zeros((3, 128), dtype="float32"), _meta(3), auto_save=False)

    def test_stats_structure(self, tmp_store):
        tmp_store.add(_vecs(5), _meta(5), auto_save=False)
        stats = tmp_store.stats()
        assert stats["total_vectors"] == 5
        assert "dimension" in stats and "sources" in stats

    def test_update_metadata(self, tmp_store):
        tmp_store.add(_vecs(1), [VectorMetadata(chunk_id="u0", text="orig")], auto_save=False)
        assert tmp_store.update_metadata("u0", {"title": "Updated"}) is True
        assert tmp_store._metadata[0].title == "Updated"

    def test_update_nonexistent_returns_false(self, tmp_store):
        assert tmp_store.update_metadata("ghost", {"title": "x"}) is False

    def test_backup_rotation(self, tmp_path):
        s = FAISSStore(index_dir=str(tmp_path), dimension=64)
        s.load()
        s.add(_vecs(5), _meta(5), auto_save=True)
        s.add(_vecs(3), [VectorMetadata(chunk_id=f"r{i}", text=f"r{i}") for i in range(3)], auto_save=True)
        assert (tmp_path / "faiss.index.bak").exists()
