"""
Knowledge Graph Module — Layer 2 extension.
Provides graph analytics, feature extraction, and drug repurposing
using the Neo4j graph + Node2Vec embeddings.
Separate from data_storage as specified in the PDF architecture.
"""
import numpy as np
from loguru import logger
from typing import Optional
from knowledge_graph.node2vec_embedder import KnowledgeGraphEmbedder


class KnowledgeGraphAnalytics:
    """
    Higher-level analytics on top of Neo4j + Node2Vec.
    Used by agents to reason about the graph structure.
    """

    def __init__(
        self,
        neo4j_manager=None,
        embedder: KnowledgeGraphEmbedder = None,
    ):
        self.neo4j    = neo4j_manager
        self.embedder = embedder or KnowledgeGraphEmbedder()

    def drug_repurposing_score(
        self,
        drug_name:    str,
        disease_name: str,
    ) -> float:
        """
        Score the repurposing potential of a drug for a disease
        using combined graph path length + embedding similarity.
        """
        # Graph-based score
        graph_score = 0.0
        if self.neo4j:
            try:
                paths = self.neo4j.shortest_path(drug_name, disease_name)
                if paths:
                    min_len = min(p.get("path_length", 10) for p in paths)
                    graph_score = max(0.0, 1.0 - min_len / 6.0)
            except Exception:
                pass

        # Embedding-based score
        d_emb = self.embedder.get_drug_embedding(drug_name)
        ds_emb = self.embedder.get_embedding(disease_name)
        emb_score = 0.0
        if np.any(d_emb != 0) and np.any(ds_emb != 0):
            emb_score = max(0.0, float(
                np.dot(d_emb, ds_emb)
                / (np.linalg.norm(d_emb) * np.linalg.norm(ds_emb) + 1e-8)
            ))

        # Weighted combination
        score = 0.6 * graph_score + 0.4 * emb_score
        logger.debug(f"Repurposing score {drug_name}→{disease_name}: "
                     f"graph={graph_score:.3f} emb={emb_score:.3f} combined={score:.3f}")
        return round(score, 4)

    def find_repurposing_candidates(
        self,
        disease_name: str,
        top_k:        int = 10,
        min_score:    float = 0.3,
    ) -> list[dict]:
        """
        Find candidate drugs for a disease using embedding similarity.
        Does not require graph paths — works purely from embeddings.
        """
        disease_emb = self.embedder.get_embedding(disease_name)
        if np.all(disease_emb == 0):
            logger.warning(f"No embedding for disease '{disease_name}'")
            return []

        candidates = []
        for node, emb in self.embedder._embeddings.items():
            # Assume drugs have no spaces and don't look like proteins
            node_type = self.embedder._graph.nodes.get(node, {}).get("node_type", "") \
                        if self.embedder._graph else ""
            if node_type != "Drug" and node_type != "":
                continue
            sim = float(np.dot(disease_emb, emb)
                        / (np.linalg.norm(disease_emb) * np.linalg.norm(emb) + 1e-8))
            if sim >= min_score:
                candidates.append({
                    "drug":       node,
                    "score":      round(sim, 4),
                    "node_type":  node_type,
                })

        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:top_k]

    def get_molecular_features_from_graph(
        self,
        molecule_name: str,
        target_name:   str = None,
    ) -> np.ndarray:
        """
        Get a feature vector combining:
        - Drug Node2Vec embedding (64-d)
        - Drug-target similarity score (1-d)
        - Degree in graph (1-d)
        Returns: np.ndarray of shape (66,)
        """
        drug_emb = self.embedder.get_drug_embedding(molecule_name)

        target_sim = 0.0
        if target_name:
            target_sim = self.embedder.drug_target_similarity(molecule_name, target_name)

        degree = 0.0
        if self.embedder._graph and molecule_name in self.embedder._graph:
            degree = self.embedder._graph.degree(molecule_name) / 100.0  # normalise

        return np.concatenate([drug_emb, [target_sim, degree]]).astype(np.float32)

    def similar_approved_drugs(
        self,
        drug_name: str,
        top_k:     int = 5,
    ) -> list[dict]:
        """Find approved drugs most similar to a candidate in embedding space."""
        similar = self.embedder.most_similar(drug_name, top_k=top_k * 3)
        results = []
        for name, score in similar:
            node_type = ""
            if self.embedder._graph and name in self.embedder._graph:
                node_type = self.embedder._graph.nodes[name].get("node_type", "")
            if node_type == "Drug" or node_type == "":
                results.append({"name": name, "similarity": round(score, 4),
                                 "type": node_type})
            if len(results) >= top_k:
                break
        return results

    def train_embeddings(self) -> bool:
        """Train Node2Vec on the current Neo4j graph."""
        if not self.neo4j:
            logger.error("No Neo4j manager provided")
            return False
        try:
            graph = self.embedder.build_graph_from_neo4j(self.neo4j)
            self.embedder.train(graph)
            return True
        except Exception as e:
            logger.error(f"Embedding training failed: {e}")
            return False

    def stats(self) -> dict:
        base = self.embedder.stats()
        if self.neo4j:
            try:
                base["neo4j"] = self.neo4j.get_graph_stats()
            except Exception:
                pass
        return base
