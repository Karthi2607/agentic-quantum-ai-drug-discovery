"""
RAG Pipeline — Retrieval-Augmented Generation for drug discovery.
Architecture (from PDF Section 10):
  Research Agent → Vector DB (FAISS) → RAG → Planner → Agents

Embeds PubMed abstracts + molecule descriptions into FAISS,
then retrieves relevant context before LLM calls.

Dependencies: pip install faiss-cpu sentence-transformers
Fallback: TF-IDF when sentence-transformers unavailable.
"""
import os
import json
import pickle
import hashlib
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from loguru import logger

try:
    import numpy as np
    NUMPY_OK = True
except ImportError:
    NUMPY_OK = False

try:
    import faiss
    FAISS_OK = True
except ImportError:
    FAISS_OK = False
    logger.warning("faiss-cpu not installed. Run: pip install faiss-cpu")

try:
    from sentence_transformers import SentenceTransformer
    SBERT_OK = True
except ImportError:
    SBERT_OK = False
    logger.warning("sentence-transformers not installed — using TF-IDF fallback.")


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class RAGDocument:
    doc_id:   str
    text:     str
    metadata: dict = field(default_factory=dict)   # source, pmid, title, etc.


@dataclass
class RAGResult:
    document:   RAGDocument
    score:      float    # similarity score (higher = more relevant)
    rank:       int


# ── Embedding backend ─────────────────────────────────────────────────────────

class EmbeddingBackend:
    """Tries SentenceTransformer first, falls back to TF-IDF."""

    MODEL_NAME = "all-MiniLM-L6-v2"   # 22MB, runs on CPU, great for scientific text

    def __init__(self):
        self.sbert = None
        self.tfidf = None
        self.vocab = None
        self._dim  = None

        if SBERT_OK:
            try:
                self.sbert = SentenceTransformer(self.MODEL_NAME)
                self._dim  = self.sbert.get_sentence_embedding_dimension()
                logger.info(f"RAG: using SentenceTransformer ({self.MODEL_NAME}, dim={self._dim})")
            except Exception as e:
                logger.warning(f"SentenceTransformer load failed: {e}")

        if self.sbert is None:
            logger.info("RAG: using TF-IDF fallback (lower quality)")
            self._dim = 512

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> "np.ndarray":
        if not NUMPY_OK:
            raise ImportError("pip install numpy")
        if self.sbert:
            return self.sbert.encode(texts, normalize_embeddings=True,
                                      show_progress_bar=False)
        return self._tfidf_embed(texts)

    def embed_one(self, text: str) -> "np.ndarray":
        return self.embed([text])[0]

    def _tfidf_embed(self, texts: list[str]) -> "np.ndarray":
        """Simple TF-IDF bag-of-words embedding as fallback."""
        import re, math
        if self.vocab is None:
            self._build_vocab(texts)

        embeddings = []
        for text in texts:
            tokens = re.findall(r'\w+', text.lower())
            vec    = np.zeros(self._dim)
            tf     = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            for t, count in tf.items():
                if t in self.vocab:
                    idx      = self.vocab[t]
                    tfidf_v  = (count / len(tokens)) * math.log(1 + 1 / (1 + count))
                    vec[idx % self._dim] += tfidf_v
            norm = np.linalg.norm(vec)
            embeddings.append(vec / norm if norm > 0 else vec)
        return np.array(embeddings, dtype=np.float32)

    def _build_vocab(self, texts: list[str]):
        import re
        words = set()
        for t in texts:
            words.update(re.findall(r'\w+', t.lower()))
        self.vocab = {w: i for i, w in enumerate(sorted(words))}


# ── Shared singleton (audit finding C-7) ────────────────────────────────────────
#
# Used by api/main.py's /api/v1/vector-store/* endpoints so they embed real
# text (previously: all-zero placeholder vectors, see C-7) with the same
# SBERT/TF-IDF backend the orchestrator's research agent already uses for
# retrieval — rather than loading a fresh SentenceTransformer per request.

_embedding_backend: Optional["EmbeddingBackend"] = None


def get_embedding_backend() -> "EmbeddingBackend":
    """Return the process-wide EmbeddingBackend singleton."""
    global _embedding_backend
    if _embedding_backend is None:
        _embedding_backend = EmbeddingBackend()
    return _embedding_backend


# ── FAISS Vector Store ────────────────────────────────────────────────────────

class FAISSVectorStore:
    """
    FAISS-backed vector store for RAG retrieval.
    Persists to disk so embeddings survive restarts.
    """

    def __init__(self, store_path: str = "./rag_store"):
        self.store_path  = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        self.index_path  = self.store_path / "faiss.index"
        self.docs_path   = self.store_path / "documents.pkl"
        self.embedder    = EmbeddingBackend()
        self._index      = None
        self._documents: list[RAGDocument] = []
        self._load()

    def _load(self):
        """Load existing index from disk if present."""
        if self.index_path.exists() and self.docs_path.exists():
            try:
                if FAISS_OK:
                    self._index = faiss.read_index(str(self.index_path))
                with open(self.docs_path, "rb") as f:
                    self._documents = pickle.load(f)
                logger.info(f"RAG: loaded {len(self._documents)} documents from {self.store_path}")
            except Exception as e:
                logger.warning(f"RAG: failed to load existing index: {e}")

    def _save(self):
        """Persist index to disk."""
        try:
            if FAISS_OK and self._index:
                faiss.write_index(self._index, str(self.index_path))
            with open(self.docs_path, "wb") as f:
                pickle.dump(self._documents, f)
        except Exception as e:
            logger.warning(f"RAG: save failed: {e}")

    def add_documents(self, documents: list[RAGDocument]) -> int:
        """Embed and add documents to the FAISS index."""
        if not documents or not NUMPY_OK:
            return 0

        texts      = [d.text for d in documents]
        embeddings = self.embedder.embed(texts).astype(np.float32)

        if FAISS_OK:
            if self._index is None:
                self._index = faiss.IndexFlatIP(self.embedder.dim)  # inner product = cosine on normalised vecs
            self._index.add(embeddings)
        
        self._documents.extend(documents)
        self._save()
        logger.info(f"RAG: added {len(documents)} docs, total={len(self._documents)}")
        return len(documents)

    def search(self, query: str, top_k: int = 5) -> list[RAGResult]:
        """Retrieve top-k most relevant documents for a query."""
        if not self._documents or not NUMPY_OK:
            return []

        query_emb = self.embedder.embed_one(query).astype(np.float32).reshape(1, -1)

        if FAISS_OK and self._index and self._index.ntotal > 0:
            k       = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(query_emb, k)
            results = []
            for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if 0 <= idx < len(self._documents):
                    results.append(RAGResult(
                        document=self._documents[idx],
                        score=float(score),
                        rank=rank + 1,
                    ))
            return results

        # Fallback: linear cosine search
        return self._linear_search(query_emb[0], top_k)

    def _linear_search(self, query_vec: "np.ndarray", top_k: int) -> list[RAGResult]:
        texts = [d.text for d in self._documents]
        vecs  = self.embedder.embed(texts).astype(np.float32)
        sims  = vecs @ query_vec
        order = np.argsort(sims)[::-1][:top_k]
        return [
            RAGResult(document=self._documents[i], score=float(sims[i]), rank=rank + 1)
            for rank, i in enumerate(order)
        ]

    def clear(self):
        self._index     = None
        self._documents = []
        if self.index_path.exists(): self.index_path.unlink()
        if self.docs_path.exists():  self.docs_path.unlink()
        logger.info("RAG: store cleared")

    @property
    def doc_count(self) -> int:
        return len(self._documents)


# ── RAG Pipeline ──────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Full RAG pipeline:
    1. Ingest PubMed articles + molecule descriptions
    2. Embed and store in FAISS
    3. Retrieve relevant context for LLM prompts
    """

    def __init__(self, store_path: str = "./rag_store"):
        self.store = FAISSVectorStore(store_path)

    def ingest_pubmed_articles(self, articles: list) -> int:
        """Ingest PubMedArticle objects into the vector store."""
        docs = []
        for article in articles:
            doc_id = f"pubmed_{article.pmid}"
            text   = article.to_rag_text() if hasattr(article, "to_rag_text") else str(article)
            docs.append(RAGDocument(
                doc_id   = doc_id,
                text     = text,
                metadata = {
                    "source": "pubmed",
                    "pmid":   article.pmid,
                    "title":  article.title,
                    "year":   article.year,
                    "url":    article.url,
                },
            ))
        return self.store.add_documents(docs)

    def ingest_molecule_descriptions(self, molecules: list[dict]) -> int:
        """Ingest molecule data as text descriptions."""
        docs = []
        for mol in molecules:
            smiles = mol.get("smiles", "")
            text   = (
                f"Molecule SMILES: {smiles}\n"
                f"Name: {mol.get('name', 'Unknown')}\n"
                f"Drug-likeness: {mol.get('drug_likeness', 'N/A')}\n"
                f"Binding energy: {mol.get('binding_energy', 'N/A')} kcal/mol\n"
                f"ADMET risk: {mol.get('admet_risk', 'unknown')}"
            )
            docs.append(RAGDocument(
                doc_id   = f"mol_{hashlib.md5(smiles.encode()).hexdigest()[:8]}",
                text     = text,
                metadata = {"source": "molecule", "smiles": smiles},
            ))
        return self.store.add_documents(docs)

    def ingest_text(self, text: str, metadata: dict = None) -> int:
        """Add arbitrary text (e.g. clinical trial data, Wikipedia) to the store."""
        doc = RAGDocument(
            doc_id   = f"text_{hashlib.md5(text.encode()).hexdigest()[:8]}",
            text     = text,
            metadata = metadata or {"source": "manual"},
        )
        return self.store.add_documents([doc])

    def retrieve(self, query: str, top_k: int = 5) -> list[RAGResult]:
        """Retrieve relevant documents for a query."""
        results = self.store.search(query, top_k)
        logger.debug(f"RAG retrieve '{query[:40]}…': {len(results)} results")
        return results

    def build_context(self, query: str, top_k: int = 5, max_chars: int = 3000) -> str:
        """
        Build a context string for LLM prompts.
        Returns retrieved documents formatted for injection into a prompt.
        """
        results = self.retrieve(query, top_k)
        if not results:
            return "No relevant literature found in knowledge base."

        parts = ["## Relevant Literature Context\n"]
        total = 0
        for r in results:
            snippet = r.document.text[:600]
            src     = r.document.metadata.get("source", "unknown")
            title   = r.document.metadata.get("title", "")
            url     = r.document.metadata.get("url", "")

            entry = f"[{r.rank}] ({src}) {title}\n{snippet}\n"
            if url:
                entry += f"Source: {url}\n"
            entry += f"Relevance: {r.score:.3f}\n\n"

            total += len(entry)
            if total > max_chars:
                break
            parts.append(entry)

        return "".join(parts)

    @property
    def doc_count(self) -> int:
        return self.store.doc_count
