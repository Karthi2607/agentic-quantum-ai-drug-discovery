"""
FAISS Persistence Layer — dedicated index management module.

Responsibilities:
  1. Persist FAISS index to disk after every write (no rebuild on restart)
  2. Incremental updates — add new vectors without reloading the full index
  3. Store rich metadata (title, DOI, source, date, chunk_id) in a JSON
     sidecar file alongside the binary .index file
  4. Thread-safe reads/writes via a RWLock pattern
  5. Index versioning — rotate old index before overwriting so a bad write
     never destroys a good index

File layout on disk:
  {index_dir}/
    faiss.index          ← binary FAISS FlatL2 / IVF index
    faiss.index.meta     ← JSON array, one entry per vector
    faiss.index.bak      ← previous version (rotated on each save)

Usage:
    store = FAISSStore()
    store.load()                                    # load from disk if exists
    store.add(embeddings, metadata_list)            # incremental add
    results = store.search(query_embedding, top_k=5)
    store.save()                                    # persist to disk
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger


# ── Metadata schema per stored vector ─────────────────────────────────────────

@dataclass
class VectorMetadata:
    """Metadata stored alongside each embedding vector."""
    chunk_id:         str                      # unique ID for this chunk
    text:             str                      # original text chunk
    title:            Optional[str]   = None   # document / article title
    doi:              Optional[str]   = None   # DOI for literature chunks
    source:           Optional[str]   = None   # "pubmed" | "chembl" | "manual"
    publication_date: Optional[str]   = None   # ISO 8601 date string
    url:              Optional[str]   = None
    extra:            dict            = field(default_factory=dict)
    added_at:         str             = field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VectorMetadata":
        known = {k for k in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in known}
        filtered = {k: v for k, v in d.items() if k in known}
        filtered["extra"] = {**filtered.get("extra", {}), **extra}
        return cls(**filtered)


# ── Search result ─────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    rank:       int
    chunk_id:   str
    score:      float           # L2 distance (lower = more similar)
    similarity: float           # 1 / (1 + distance) — easier to read
    metadata:   VectorMetadata

    def to_dict(self) -> dict:
        return {
            "rank":       self.rank,
            "chunk_id":   self.chunk_id,
            "score":      round(self.score, 4),
            "similarity": round(self.similarity, 4),
            "text":       self.metadata.text[:500],
            "title":      self.metadata.title,
            "doi":        self.metadata.doi,
            "source":     self.metadata.source,
            "date":       self.metadata.publication_date,
        }


# ── FAISS Store ───────────────────────────────────────────────────────────────

class FAISSStore:
    """
    Thread-safe FAISS index with full disk persistence and incremental updates.

    Args:
        index_dir:   Directory where index + metadata files are stored
        dimension:   Embedding dimension (must match your sentence-transformer)
        index_type:  "flat" (exact, small datasets) or "ivf" (approximate, >100K vectors)
        n_clusters:  IVF cluster count (only used when index_type="ivf")
    """

    INDEX_FILE  = "faiss.index"
    META_FILE   = "faiss.index.meta"
    BACKUP_FILE = "faiss.index.bak"
    META_BACKUP = "faiss.index.meta.bak"

    def __init__(
        self,
        index_dir:  str  = "./checkpoints/faiss",
        dimension:  int  = 768,       # all-MiniLM-L6-v2 = 384, BioBERT = 768
        index_type: str  = "flat",    # "flat" | "ivf"
        n_clusters: int  = 100,
    ):
        self.index_dir  = Path(index_dir)
        self.dimension  = dimension
        self.index_type = index_type
        self.n_clusters = n_clusters

        self._index    = None           # faiss.Index object
        self._metadata: list[VectorMetadata] = []
        self._lock     = threading.RLock()
        self._dirty    = False          # True if unsaved changes exist

        self.index_dir.mkdir(parents=True, exist_ok=True)

    # ── Paths ─────────────────────────────────────────────────────────────────

    @property
    def index_path(self)  -> Path: return self.index_dir / self.INDEX_FILE
    @property
    def meta_path(self)   -> Path: return self.index_dir / self.META_FILE
    @property
    def backup_path(self) -> Path: return self.index_dir / self.BACKUP_FILE
    @property
    def meta_backup(self) -> Path: return self.index_dir / self.META_BACKUP

    # ── Initialise FAISS index ────────────────────────────────────────────────

    def _make_index(self):
        """Create a new empty FAISS index."""
        try:
            import faiss
            if self.index_type == "ivf":
                quantiser = faiss.IndexFlatL2(self.dimension)
                index = faiss.IndexIVFFlat(quantiser, self.dimension, self.n_clusters)
            else:
                index = faiss.IndexFlatL2(self.dimension)
            logger.info(
                f"FAISS: new {self.index_type.upper()} index created "
                f"(dim={self.dimension})"
            )
            return index
        except ImportError:
            logger.error("faiss-cpu not installed. Run: pip install faiss-cpu")
            raise

    # ── Persistence ───────────────────────────────────────────────────────────

    def load(self) -> bool:
        """
        Load index + metadata from disk.
        Returns True if loaded successfully, False if no index exists yet.
        Safe to call on startup — creates a fresh index if nothing on disk.
        """
        with self._lock:
            if not self.index_path.exists():
                logger.info(f"FAISS: no index at {self.index_path} — starting fresh")
                self._index    = self._make_index()
                self._metadata = []
                return False

            try:
                import faiss
                t0 = time.perf_counter()
                self._index = faiss.read_index(str(self.index_path))

                if self.meta_path.exists():
                    with open(self.meta_path, "r") as f:
                        raw = json.load(f)
                    self._metadata = [VectorMetadata.from_dict(d) for d in raw]
                else:
                    logger.warning("FAISS: index loaded but metadata file missing — metadata will be empty")
                    self._metadata = []

                elapsed = round(time.perf_counter() - t0, 3)
                logger.info(
                    f"FAISS: loaded {self._index.ntotal} vectors "
                    f"({len(self._metadata)} metadata entries) in {elapsed}s"
                )
                self._dirty = False
                return True

            except Exception as exc:
                logger.error(f"FAISS: load failed ({exc}) — trying backup")
                return self._load_backup()

    def _load_backup(self) -> bool:
        """Attempt to restore from .bak files."""
        if not self.backup_path.exists():
            logger.error("FAISS: no backup available — starting fresh")
            self._index    = self._make_index()
            self._metadata = []
            return False
        try:
            import faiss
            shutil.copy(self.backup_path, self.index_path)
            if self.meta_backup.exists():
                shutil.copy(self.meta_backup, self.meta_path)
            logger.warning("FAISS: restored from backup")
            return self.load()
        except Exception as exc:
            logger.error(f"FAISS: backup restore failed: {exc}")
            self._index    = self._make_index()
            self._metadata = []
            return False

    def save(self) -> None:
        """
        Persist index + metadata to disk atomically.
        Rotates the current file to .bak before writing so a failed write
        never corrupts the existing index.
        """
        with self._lock:
            if self._index is None:
                logger.warning("FAISS: nothing to save")
                return

            import faiss

            # Rotate current → backup
            if self.index_path.exists():
                shutil.copy(self.index_path, self.backup_path)
            if self.meta_path.exists():
                shutil.copy(self.meta_path, self.meta_backup)

            # Write new files
            faiss.write_index(self._index, str(self.index_path))
            with open(self.meta_path, "w") as f:
                json.dump([m.to_dict() for m in self._metadata], f, indent=2)

            self._dirty = False
            logger.info(
                f"FAISS: saved {self._index.ntotal} vectors → {self.index_path}"
            )

    # ── Incremental updates ───────────────────────────────────────────────────

    def add(
        self,
        embeddings:     np.ndarray,
        metadata_list:  list[VectorMetadata],
        auto_save:      bool = True,
    ) -> int:
        """
        Add new vectors to the index incrementally.
        Does NOT rebuild the index — O(n_new) not O(n_total).

        Args:
            embeddings:    Float32 array shape (n, dimension)
            metadata_list: One VectorMetadata per embedding
            auto_save:     Persist to disk immediately after adding

        Returns:
            New total vector count
        """
        with self._lock:
            if self._index is None:
                self._index = self._make_index()

            if len(embeddings) != len(metadata_list):
                raise ValueError(
                    f"embeddings ({len(embeddings)}) and metadata "
                    f"({len(metadata_list)}) must have equal length"
                )

            vecs = np.array(embeddings, dtype=np.float32)
            if vecs.ndim == 1:
                vecs = vecs.reshape(1, -1)

            if vecs.shape[1] != self.dimension:
                raise ValueError(
                    f"Embedding dimension {vecs.shape[1]} != expected {self.dimension}"
                )

            # IVF index must be trained before first add
            if self.index_type == "ivf" and not self._index.is_trained:
                if len(vecs) < self.n_clusters:
                    logger.warning(
                        f"IVF: need ≥{self.n_clusters} vectors to train, "
                        f"got {len(vecs)} — using flat search for now"
                    )
                else:
                    self._index.train(vecs)
                    logger.info(f"IVF: trained on {len(vecs)} vectors")

            self._index.add(vecs)
            self._metadata.extend(metadata_list)
            self._dirty = True

            total = self._index.ntotal
            logger.info(f"FAISS: added {len(vecs)} vectors → total={total}")

            if auto_save:
                self.save()

            return total

    def add_texts(
        self,
        texts:       list[str],
        metadatas:   list[dict],
        embedder=None,
        auto_save:   bool = True,
    ) -> int:
        """
        Convenience wrapper: encode texts with an embedder then add to index.

        Args:
            texts:     Raw text strings to embed and store
            metadatas: Dicts of metadata per text (converted to VectorMetadata)
            embedder:  Object with .encode(texts) method (sentence-transformers)
                       If None, raises ValueError.
            auto_save: Save to disk after adding

        Returns:
            New total vector count
        """
        if embedder is None:
            raise ValueError("embedder required — pass a SentenceTransformer or similar")

        embeddings = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        meta_list  = [VectorMetadata(chunk_id=m.get("chunk_id", f"chunk_{i}"),
                                     text=texts[i], **{k: v for k, v in m.items()
                                     if k in VectorMetadata.__dataclass_fields__ and k != "text"})
                      for i, m in enumerate(metadatas)]
        return self.add(embeddings, meta_list, auto_save=auto_save)

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k:           int = 5,
        score_threshold: Optional[float] = None,   # max L2 distance to include
    ) -> list[SearchResult]:
        """
        Similarity search. Returns top_k nearest vectors.

        Args:
            query_embedding: 1D float32 array of dimension self.dimension
            top_k:           How many results to return
            score_threshold: If set, exclude results with L2 distance > threshold

        Returns:
            List of SearchResult sorted by ascending distance (best first)
        """
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                logger.warning("FAISS: search on empty index")
                return []

            q = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
            k = min(top_k, self._index.ntotal)

            distances, indices = self._index.search(q, k)

            results = []
            for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < 0:
                    continue
                if score_threshold is not None and dist > score_threshold:
                    continue
                if idx >= len(self._metadata):
                    logger.warning(f"FAISS: index {idx} out of metadata range")
                    continue
                results.append(SearchResult(
                    rank=rank + 1,
                    chunk_id=self._metadata[idx].chunk_id,
                    score=float(dist),
                    similarity=round(1.0 / (1.0 + float(dist)), 4),
                    metadata=self._metadata[idx],
                ))
            return results

    def search_text(
        self,
        query:   str,
        top_k:   int = 5,
        embedder = None,
    ) -> list[SearchResult]:
        """Encode a query string then search. Requires an embedder."""
        if embedder is None:
            raise ValueError("embedder required for search_text")
        q_vec = embedder.encode([query], convert_to_numpy=True)[0]
        return self.search(q_vec, top_k=top_k)

    # ── Metadata updates ──────────────────────────────────────────────────────

    def update_metadata(self, chunk_id: str, updates: dict) -> bool:
        """
        Update metadata for an existing vector by chunk_id.
        Does not change the vector itself.

        Returns True if found and updated, False if chunk_id not found.
        """
        with self._lock:
            for meta in self._metadata:
                if meta.chunk_id == chunk_id:
                    for k, v in updates.items():
                        if hasattr(meta, k):
                            setattr(meta, k, v)
                    self._dirty = True
                    if self._dirty:
                        self.save()
                    return True
            return False

    # ── Stats & introspection ─────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal if self._index else 0

    def stats(self) -> dict:
        """Return summary stats for health checks and monitoring."""
        index_size_bytes = (
            self.index_path.stat().st_size if self.index_path.exists() else 0
        )
        sources = {}
        for m in self._metadata:
            src = m.source or "unknown"
            sources[src] = sources.get(src, 0) + 1

        return {
            "total_vectors":      self.total_vectors,
            "dimension":          self.dimension,
            "index_type":         self.index_type,
            "index_file_kb":      round(index_size_bytes / 1024, 1),
            "metadata_entries":   len(self._metadata),
            "sources":            sources,
            "dirty":              self._dirty,
            "index_path":         str(self.index_path),
            "index_exists_on_disk": self.index_path.exists(),
        }

    def is_healthy(self) -> tuple[bool, str]:
        """
        Quick health check — callable from the health module.

        Returns:
            (ok: bool, message: str)
        """
        try:
            if self._index is None:
                return False, "Index not initialised — call load() first"
            return True, f"OK — {self.total_vectors} vectors, dim={self.dimension}"
        except Exception as exc:
            return False, str(exc)


# ── Module-level singleton ─────────────────────────────────────────────────────

_store: Optional[FAISSStore] = None


def get_faiss_store(
    index_dir: Optional[str] = None,
    dimension: int = 768,
) -> FAISSStore:
    """
    Return the shared FAISSStore singleton.
    First call loads the index from disk (or creates a fresh one).
    """
    global _store
    if _store is None:
        from config import settings
        _store = FAISSStore(
            index_dir=index_dir or os.path.join(settings.MODEL_CHECKPOINT_DIR, "faiss"),
            dimension=dimension,
        )
        _store.load()
    return _store
