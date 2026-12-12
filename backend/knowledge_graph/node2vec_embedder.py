"""
Knowledge Graph — Node2Vec Embedder.
Trains Node2Vec on the Neo4j drug-protein-disease graph to learn
low-dimensional node embeddings. These embeddings can be used as
additional features in the GNN (Layer 3) for better drug-target prediction.

Architecture (from PDF):
  Knowledge Graph (Neo4j + Node2Vec) → Dataset Creation → GNN

Dependencies: pip install node2vec networkx

Reference:
  Grover & Leskovec "node2vec: Scalable Feature Learning for Networks" KDD 2016.
"""
import os
import json
import pickle
from pathlib import Path
from typing import Optional
from loguru import logger

import numpy as np

try:
    import networkx as nx
    NX_OK = True
except ImportError:
    NX_OK = False
    logger.warning("networkx not installed. Run: pip install networkx")

try:
    from node2vec import Node2Vec
    N2V_OK = True
except ImportError:
    N2V_OK = False
    logger.warning("node2vec not installed. Run: pip install node2vec")


class KnowledgeGraphEmbedder:
    """
    Extracts the Neo4j knowledge graph into a NetworkX graph,
    trains Node2Vec, and provides embedding lookup for any node.
    """

    def __init__(
        self,
        dimensions:    int   = 64,
        walk_length:   int   = 30,
        num_walks:     int   = 200,
        p:             float = 1.0,   # return parameter
        q:             float = 0.5,   # in-out parameter (< 1 = DFS = community)
        workers:       int   = 2,
        checkpoint_dir: str  = "./checkpoints",
    ):
        self.dimensions     = dimensions
        self.walk_length    = walk_length
        self.num_walks      = num_walks
        self.p              = p
        self.q              = q
        self.workers        = workers
        self.ckpt_dir       = Path(checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._model         = None
        self._embeddings: dict[str, np.ndarray] = {}
        self._graph: Optional["nx.DiGraph"] = None
        self._load_if_exists()

    # ── Graph extraction from Neo4j ───────────────────────────────────────────

    def build_graph_from_neo4j(self, neo4j_manager) -> "nx.DiGraph":
        """
        Pull all nodes and relationships from Neo4j and build a NetworkX graph.
        """
        if not NX_OK:
            raise ImportError("pip install networkx")

        G = nx.DiGraph()
        with neo4j_manager.driver.session() as session:
            # Add all nodes
            for label in ["Drug", "Protein", "Gene", "Disease", "Pathway"]:
                result = session.run(
                    f"MATCH (n:{label}) "
                    f"RETURN n.name AS name, labels(n)[0] AS label LIMIT 5000"
                )
                for record in result:
                    name  = record["name"]
                    lbl   = record["label"]
                    if name:
                        G.add_node(name, node_type=lbl, label=lbl)

            # Add all relationships
            rel_query = """
            MATCH (a)-[r]->(b)
            WHERE a.name IS NOT NULL AND b.name IS NOT NULL
            RETURN a.name AS src, b.name AS dst, type(r) AS rel_type
            LIMIT 50000
            """
            result = session.run(rel_query)
            for record in result:
                src = record["src"]
                dst = record["dst"]
                rel = record["rel_type"]
                if src and dst:
                    G.add_edge(src, dst, relation=rel)

        self._graph = G
        logger.info(
            f"KG Graph: {G.number_of_nodes()} nodes, "
            f"{G.number_of_edges()} edges"
        )
        return G

    def build_graph_from_dicts(
        self,
        nodes: list[dict],
        edges: list[dict],
    ) -> "nx.DiGraph":
        """
        Build graph from lists of node/edge dicts (for testing without Neo4j).
        nodes: [{"id": "Aspirin", "type": "Drug"}, ...]
        edges: [{"src": "Aspirin", "dst": "COX-2", "rel": "TARGETS"}, ...]
        """
        if not NX_OK:
            raise ImportError("pip install networkx")
        G = nx.DiGraph()
        for n in nodes:
            G.add_node(n["id"], node_type=n.get("type", "Unknown"))
        for e in edges:
            G.add_edge(e["src"], e["dst"], relation=e.get("rel", "RELATED"))
        self._graph = G
        logger.info(f"KG Graph (from dicts): {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G

    # ── Node2Vec training ─────────────────────────────────────────────────────

    def train(self, graph: "nx.DiGraph" = None) -> dict[str, np.ndarray]:
        """
        Train Node2Vec on the graph and return node embeddings.
        Returns: {node_name: embedding_vector (dim,)}
        """
        G = graph if graph is not None else self._graph
        self._embeddings = {}
        self._model = None
        if G is None:
            raise ValueError("No graph loaded. Call build_graph_from_neo4j() first.")
        if not N2V_OK:
            raise RuntimeError("Node2Vec unavailable; refusing random embeddings")
        if G.number_of_nodes() == 0:
            raise ValueError("Cannot train embeddings on an empty graph")

        logger.info(
            f"Node2Vec training: {G.number_of_nodes()} nodes, "
            f"dim={self.dimensions}, walks={self.num_walks}×{self.walk_length}"
        )

        try:
            # Node2Vec needs undirected for walks
            G_undirected = G.to_undirected()
            n2v = Node2Vec(
                G_undirected,
                dimensions  = self.dimensions,
                walk_length = self.walk_length,
                num_walks   = self.num_walks,
                p           = self.p,
                q           = self.q,
                workers     = self.workers,
                quiet       = True,
            )
            model = n2v.fit(window=5, min_count=1, batch_words=4)
            self._model = model

            embeddings = {}
            for node in G.nodes():
                try:
                    embeddings[str(node)] = np.array(model.wv[str(node)])
                except KeyError:
                    embeddings[str(node)] = np.zeros(self.dimensions)

            self._embeddings = embeddings
            self._save()
            logger.info(f"Node2Vec: trained {len(embeddings)} node embeddings")
            return embeddings

        except Exception as e:
            logger.error(f"Node2Vec training failed: {e}")
            self._embeddings = {}
            self._model = None
            raise RuntimeError("Node2Vec training failed; no synthetic embeddings") from e

    # ── Embedding lookup ──────────────────────────────────────────────────────

    def get_embedding(self, node_name: str) -> np.ndarray:
        """
        Get the Node2Vec embedding for a node.
        Returns zero vector if node not found.
        """
        if node_name in self._embeddings:
            return self._embeddings[node_name]
        # Try case-insensitive lookup
        lower_map = {k.lower(): v for k, v in self._embeddings.items()}
        if node_name.lower() in lower_map:
            return lower_map[node_name.lower()]
        return np.zeros(self.dimensions, dtype=np.float32)

    def get_drug_embedding(self, drug_name: str) -> np.ndarray:
        return self.get_embedding(drug_name)

    def get_protein_embedding(self, protein_name: str) -> np.ndarray:
        return self.get_embedding(protein_name)

    def most_similar(self, node_name: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Find the most similar nodes in embedding space."""
        query = self.get_embedding(node_name)
        if np.all(query == 0):
            return []

        scores = {}
        for name, vec in self._embeddings.items():
            if name == node_name:
                continue
            sim = float(np.dot(query, vec) / (np.linalg.norm(query) * np.linalg.norm(vec) + 1e-8))
            scores[name] = sim

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def drug_target_similarity(self, drug_name: str, protein_name: str) -> float:
        """Compute cosine similarity between drug and protein embeddings."""
        d = self.get_drug_embedding(drug_name)
        p = self.get_protein_embedding(protein_name)
        denom = (np.linalg.norm(d) * np.linalg.norm(p)) + 1e-8
        return float(np.dot(d, p) / denom)

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self):
        ckpt = self.ckpt_dir / "node2vec_embeddings.pkl"
        with open(ckpt, "wb") as f:
            pickle.dump(self._embeddings, f)
        meta = {
            "dimensions":  self.dimensions,
            "n_nodes":     len(self._embeddings),
            "walk_length": self.walk_length,
            "num_walks":   self.num_walks,
        }
        with open(self.ckpt_dir / "node2vec_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"Node2Vec: embeddings saved to {ckpt}")

    def _load_if_exists(self):
        ckpt = self.ckpt_dir / "node2vec_embeddings.pkl"
        if ckpt.exists():
            try:
                with open(ckpt, "rb") as f:
                    self._embeddings = pickle.load(f)
                logger.info(f"Node2Vec: loaded {len(self._embeddings)} embeddings")
            except Exception as e:
                logger.warning(f"Node2Vec: could not load checkpoint: {e}")

    def stats(self) -> dict:
        return {
            "n_embeddings": len(self._embeddings),
            "dimensions":   self.dimensions,
            "has_graph":    self._graph is not None,
            "graph_nodes":  self._graph.number_of_nodes() if self._graph else 0,
            "graph_edges":  self._graph.number_of_edges() if self._graph else 0,
        }
