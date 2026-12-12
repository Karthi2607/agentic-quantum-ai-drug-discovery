"""FAISS vector store — persistent embeddings with incremental updates."""
from vector_store.faiss_store import FAISSStore, VectorMetadata, SearchResult, get_faiss_store

__all__ = ["FAISSStore", "VectorMetadata", "SearchResult", "get_faiss_store"]
