"""
Vector-store endpoint tests — audit finding C-7.

/api/v1/vector-store/add previously inserted np.zeros(...) regardless of
the input text, and /search queried with an all-zero vector regardless of
the query string. Both are fixed to use the real EmbeddingBackend
(SBERT/TF-IDF) shared with the RAG pipeline. These tests verify the fix by
asserting the embeddings actually reach FAISSStore.add()/search() are
non-zero and text-dependent, using dependency_overrides to authenticate as
a researcher rather than hitting the real JWT/DB stack.
"""
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


class _FakeEmbedder:
    """Deterministic stand-in for EmbeddingBackend — hashes each text into
    a distinct non-zero vector, so we can assert embeddings vary with input
    without needing sentence-transformers installed in the test env."""
    dim = 8
    sbert = True  # report as "sentence-transformers" in the response

    def embed(self, texts):
        return np.array([self._vec(t) for t in texts], dtype="float32")

    def embed_one(self, text):
        return self._vec(text)

    @staticmethod
    def _vec(text):
        h = abs(hash(text)) % 1000
        return np.full(8, (h + 1) / 1000.0, dtype="float32")  # never all-zero


@pytest.fixture
def client_as_researcher():
    with patch("ml_core.gnn_model.PropertyPredictor", MagicMock), \
         patch("xai.report_generator.SHAPExplainer",  MagicMock), \
         patch("xai.report_generator.ReportGenerator", MagicMock), \
         patch("data_storage.postgres_manager.PostgresManager", MagicMock):
        from api.main import app
        from auth.rbac import get_current_user

        fake_user = MagicMock(id=1, email="researcher@example.com", role="researcher", is_active=True)
        app.dependency_overrides[get_current_user] = lambda: fake_user
        yield TestClient(app, raise_server_exceptions=False)
        app.dependency_overrides.clear()


class TestVectorStoreAddUsesRealEmbeddings:
    def test_add_does_not_insert_zero_vectors(self, client_as_researcher):
        captured = {}

        def fake_add(embeddings, metas, auto_save=True):
            captured["embeddings"] = np.array(embeddings)
            return len(embeddings)

        fake_store = MagicMock()
        fake_store.add.side_effect = fake_add

        with patch("rag.rag_pipeline.get_embedding_backend", return_value=_FakeEmbedder()), \
             patch("vector_store.faiss_store.get_faiss_store", return_value=fake_store):
            r = client_as_researcher.post("/api/v1/vector-store/add", json={
                "texts": ["EGFR inhibitor binding study", "COX-2 selectivity review"],
                "metadatas": [{"source": "pubmed"}, {"source": "pubmed"}],
            })

        assert r.status_code == 200
        body = r.json()
        assert body["added"] == 2
        assert body["embedding_backend"] == "sentence-transformers"

        embeddings = captured["embeddings"]
        assert embeddings.shape == (2, 8)
        # The old bug: every row was np.zeros(...). Assert none of them are.
        assert not np.any(np.all(embeddings == 0, axis=1))
        # Different texts must produce different embeddings (not all identical,
        # which zero-vectors always were).
        assert not np.allclose(embeddings[0], embeddings[1])

    def test_add_rejects_mismatched_lengths(self, client_as_researcher):
        r = client_as_researcher.post("/api/v1/vector-store/add", json={
            "texts": ["one", "two"],
            "metadatas": [{"source": "manual"}],
        })
        assert r.status_code == 422


class TestVectorStoreSearchUsesRealQueryEmbedding:
    def test_search_query_vector_is_not_zero(self, client_as_researcher):
        captured = {}

        def fake_search(q_vec, top_k=5, score_threshold=None):
            captured["q_vec"] = np.array(q_vec)
            return []

        fake_store = MagicMock()
        fake_store.total_vectors = 5
        fake_store.search.side_effect = fake_search

        with patch("rag.rag_pipeline.get_embedding_backend", return_value=_FakeEmbedder()), \
             patch("vector_store.faiss_store.get_faiss_store", return_value=fake_store):
            r = client_as_researcher.post("/api/v1/vector-store/search", params={"query": "EGFR binding affinity"})

        assert r.status_code == 200
        assert not np.all(captured["q_vec"] == 0)
