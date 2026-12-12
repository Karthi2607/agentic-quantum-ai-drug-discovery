"""
Layer 2 – Data Storage: Neo4j Knowledge Graph Manager.
Nodes: Drug, Protein, Disease, Pathway, Gene.
Edges: TARGETS, TREATS, CAUSES, INTERACTS_WITH, PART_OF.
"""
from neo4j import GraphDatabase, Driver
from loguru import logger
from typing import Optional
from config  import settings


class Neo4jManager:
    def __init__(self, uri: str = None, user: str = None, password: str = None):
        self.driver: Driver = GraphDatabase.driver(
            uri or settings.NEO4J_URI,
            auth=(user or settings.NEO4J_USER, password or settings.NEO4J_PASSWORD),
        )

    def close(self):
        self.driver.close()

    def verify_connectivity(self) -> bool:
        try:
            self.driver.verify_connectivity()
            logger.info("Neo4j: connection verified.")
            return True
        except Exception as e:
            logger.error(f"Neo4j connectivity error: {e}")
            return False

    def create_constraints(self):
        """Create uniqueness constraints for all node types."""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Drug)    REQUIRE d.name     IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Protein) REQUIRE p.uniprot  IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (g:Gene)    REQUIRE g.symbol   IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (ds:Disease) REQUIRE ds.name   IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (pw:Pathway) REQUIRE pw.id     IS UNIQUE",
        ]
        with self.driver.session() as session:
            for cypher in constraints:
                session.run(cypher)
        logger.info("Neo4j: constraints created.")

    # ── Node Creation ─────────────────────────────────────────────────────────

    def merge_drug(self, name: str, smiles: str = None, cid: int = None,
                   chembl_id: str = None, mw: float = None):
        cypher = """
        MERGE (d:Drug {name: $name})
        ON CREATE SET d.smiles=$smiles, d.cid=$cid, d.chembl_id=$chembl_id,
                      d.mw=$mw, d.created_at=datetime()
        ON MATCH  SET d.smiles=COALESCE($smiles, d.smiles),
                      d.chembl_id=COALESCE($chembl_id, d.chembl_id)
        RETURN d
        """
        with self.driver.session() as session:
            session.run(cypher, name=name, smiles=smiles, cid=cid,
                        chembl_id=chembl_id, mw=mw)

    def merge_protein(self, name: str, uniprot: str, organism: str = None,
                      gene_name: str = None, function: str = None):
        cypher = """
        MERGE (p:Protein {uniprot: $uniprot})
        ON CREATE SET p.name=$name, p.organism=$organism,
                      p.gene_name=$gene_name, p.function=$function,
                      p.created_at=datetime()
        RETURN p
        """
        with self.driver.session() as session:
            session.run(cypher, name=name, uniprot=uniprot, organism=organism,
                        gene_name=gene_name, function=function)

    def merge_disease(self, name: str, icd10: str = None, mesh_id: str = None):
        cypher = """
        MERGE (ds:Disease {name: $name})
        ON CREATE SET ds.icd10=$icd10, ds.mesh_id=$mesh_id, ds.created_at=datetime()
        RETURN ds
        """
        with self.driver.session() as session:
            session.run(cypher, name=name, icd10=icd10, mesh_id=mesh_id)

    def merge_gene(self, symbol: str, entrez_id: str = None, chromosome: str = None):
        cypher = """
        MERGE (g:Gene {symbol: $symbol})
        ON CREATE SET g.entrez_id=$entrez_id, g.chromosome=$chromosome,
                      g.created_at=datetime()
        RETURN g
        """
        with self.driver.session() as session:
            session.run(cypher, symbol=symbol, entrez_id=entrez_id, chromosome=chromosome)

    # ── Relationship Creation ─────────────────────────────────────────────────

    def drug_targets_protein(self, drug_name: str, uniprot: str,
                              activity_type: str = None, pchembl: float = None):
        cypher = """
        MATCH (d:Drug    {name: $drug_name})
        MATCH (p:Protein {uniprot: $uniprot})
        MERGE (d)-[r:TARGETS]->(p)
        ON CREATE SET r.activity_type=$activity_type, r.pchembl=$pchembl,
                      r.created_at=datetime()
        ON MATCH  SET r.pchembl=COALESCE($pchembl, r.pchembl)
        RETURN r
        """
        with self.driver.session() as session:
            session.run(cypher, drug_name=drug_name, uniprot=uniprot,
                        activity_type=activity_type, pchembl=pchembl)

    def drug_treats_disease(self, drug_name: str, disease_name: str,
                             evidence: str = None):
        cypher = """
        MATCH (d:Drug    {name: $drug_name})
        MATCH (ds:Disease {name: $disease_name})
        MERGE (d)-[r:TREATS]->(ds)
        ON CREATE SET r.evidence=$evidence, r.created_at=datetime()
        RETURN r
        """
        with self.driver.session() as session:
            session.run(cypher, drug_name=drug_name, disease_name=disease_name,
                        evidence=evidence)

    def protein_associated_with_disease(self, uniprot: str, disease_name: str,
                                         score: float = None):
        cypher = """
        MATCH (p:Protein {uniprot: $uniprot})
        MATCH (ds:Disease {name: $disease_name})
        MERGE (p)-[r:ASSOCIATED_WITH]->(ds)
        ON CREATE SET r.score=$score, r.created_at=datetime()
        RETURN r
        """
        with self.driver.session() as session:
            session.run(cypher, uniprot=uniprot, disease_name=disease_name, score=score)

    def gene_encodes_protein(self, gene_symbol: str, uniprot: str):
        cypher = """
        MATCH (g:Gene    {symbol: $gene_symbol})
        MATCH (p:Protein {uniprot: $uniprot})
        MERGE (g)-[r:ENCODES]->(p)
        RETURN r
        """
        with self.driver.session() as session:
            session.run(cypher, gene_symbol=gene_symbol, uniprot=uniprot)

    # ── Queries ───────────────────────────────────────────────────────────────

    def get_drug_targets(self, drug_name: str) -> list[dict]:
        """Return all protein targets for a given drug."""
        cypher = """
        MATCH (d:Drug {name: $drug_name})-[r:TARGETS]->(p:Protein)
        RETURN p.name AS name, p.uniprot AS uniprot,
               p.gene_name AS gene, r.pchembl AS pchembl
        ORDER BY r.pchembl DESC
        """
        with self.driver.session() as session:
            result = session.run(cypher, drug_name=drug_name)
            return [dict(r) for r in result]

    def get_diseases_for_target(self, uniprot: str) -> list[dict]:
        """Return diseases associated with a protein target."""
        cypher = """
        MATCH (p:Protein {uniprot: $uniprot})-[r:ASSOCIATED_WITH]->(ds:Disease)
        RETURN ds.name AS disease, ds.icd10 AS icd10, r.score AS score
        ORDER BY r.score DESC
        """
        with self.driver.session() as session:
            result = session.run(cypher, uniprot=uniprot)
            return [dict(r) for r in result]

    def find_drug_repurposing_candidates(self, disease_name: str) -> list[dict]:
        """
        Find drugs already targeting proteins associated with the given disease.
        Classic drug repurposing query.
        """
        cypher = """
        MATCH (d:Drug)-[:TARGETS]->(p:Protein)-[:ASSOCIATED_WITH]->(ds:Disease {name: $disease})
        WHERE NOT (d)-[:TREATS]->(ds)
        RETURN DISTINCT d.name AS drug, d.chembl_id AS chembl_id,
               p.name AS shared_target, p.uniprot AS uniprot
        LIMIT 20
        """
        with self.driver.session() as session:
            result = session.run(cypher, disease=disease_name)
            return [dict(r) for r in result]

    def shortest_path(self, drug_name: str, disease_name: str) -> list[dict]:
        """Find shortest path between a drug and a disease in the knowledge graph."""
        cypher = """
        MATCH (d:Drug {name: $drug}), (ds:Disease {name: $disease}),
              path = shortestPath((d)-[*..6]-(ds))
        RETURN [node in nodes(path) | labels(node)[0] + ': ' + 
                COALESCE(node.name, node.symbol, node.uniprot)] AS path_nodes,
               length(path) AS path_length
        LIMIT 5
        """
        with self.driver.session() as session:
            result = session.run(cypher, drug=drug_name, disease=disease_name)
            return [dict(r) for r in result]

    def get_graph_stats(self) -> dict:
        """Return node and relationship counts."""
        with self.driver.session() as session:
            counts = {}
            for label in ["Drug", "Protein", "Gene", "Disease", "Pathway"]:
                r = session.run(f"MATCH (n:{label}) RETURN count(n) AS c")
                counts[label] = r.single()["c"]
            rel = session.run("MATCH ()-[r]->() RETURN count(r) AS c")
            counts["relationships"] = rel.single()["c"]
            return counts
