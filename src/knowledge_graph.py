"""
knowledge_graph.py -- Phase 2: Knowledge Graph Construction & Subgraph Retrieval

Neo4j-backed Knowledge Graph.  Multiple graphs coexist in the same Neo4j
database, each isolated by a graph_id property on every node and relationship.

Schema
------
(:Entity {name, graph_id})
(:Entity)-[:REL {type, confidence, graph_id}]->(:Entity)
(:KGMeta  {graph_id, label, created_at})

Multi-graph helpers (class methods)
------------------------------------
  KnowledgeGraph.list_graphs()          -- all graphs in the DB
  KnowledgeGraph.load_graph(graph_id)   -- open existing graph
  KnowledgeGraph.delete_graph(graph_id) -- wipe a graph and its meta
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

_URI      = os.getenv("NEO4J_URI",      "neo4j://127.0.0.1:7687")
_USER     = os.getenv("NEO4J_USER",     "neo4j")
_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j")
_FT_INDEX = "entity_name_ft"


class KnowledgeGraph:
    """Neo4j-backed Knowledge Graph with full-text subgraph retrieval."""

    def __init__(
        self,
        uri: str = _URI,
        user: str = _USER,
        password: str = _PASSWORD,
        graph_id: Optional[str] = None,
        graph_label: Optional[str] = None,
    ) -> None:
        self.driver      = GraphDatabase.driver(uri, auth=(user, password))
        self.graph_id    = graph_id or str(uuid.uuid4())
        self.graph_label = graph_label or self.graph_id
        self._ensure_schema()
        self._ensure_graph_meta()

    # ------------------------------------------------------------------ #
    # Schema & lifecycle
    # ------------------------------------------------------------------ #

    def _ensure_schema(self) -> None:
        with self.driver.session() as s:
            try:
                s.run(
                    "CREATE CONSTRAINT entity_unique IF NOT EXISTS "
                    "FOR (e:Entity) REQUIRE (e.graph_id, e.name) IS UNIQUE"
                )
            except Exception:
                pass  # composite constraints require Neo4j 5.7+ Community
            s.run(
                f"CREATE FULLTEXT INDEX {_FT_INDEX} IF NOT EXISTS "
                f"FOR (n:Entity) ON EACH [n.name]"
            )

    def _ensure_graph_meta(self) -> None:
        with self.driver.session() as s:
            s.run(
                "MERGE (m:KGMeta {graph_id: $gid}) "
                "ON CREATE SET m.label = $label, m.created_at = $ts",
                gid=self.graph_id,
                label=self.graph_label,
                ts=datetime.now(timezone.utc).isoformat(),
            )

    def close(self) -> None:
        self.driver.close()

    # ------------------------------------------------------------------ #
    # Write operations
    # ------------------------------------------------------------------ #

    def add_triple(
        self,
        head: str,
        relation: str,
        tail: str,
        metadata: dict[str, Any] = None,
    ) -> None:
        """Add a single head-relation-tail triple."""
        head, tail, rel = head.strip(), tail.strip(), relation.strip()
        if not head or not tail or not rel:
            return
        conf = (metadata or {}).get("confidence", 1.0)
        with self.driver.session() as s:
            s.run(
                """
                MERGE (h:Entity {name: $head, graph_id: $gid})
                MERGE (t:Entity {name: $tail, graph_id: $gid})
                MERGE (h)-[r:REL {type: $rel, graph_id: $gid}]->(t)
                ON CREATE SET r.confidence = $conf
                """,
                head=head, tail=tail, rel=rel, gid=self.graph_id, conf=conf,
            )

    def build_from_relations(
        self, relations: list[tuple[str, str, str, float]]
    ) -> None:
        """Bulk-write relations inside a single transaction."""
        with self.driver.session() as s:
            s.execute_write(self._write_batch, relations, self.graph_id)

    @staticmethod
    def _write_batch(tx, relations: list, graph_id: str) -> None:
        for head, rel, tail, conf in relations:
            head, tail, rel = head.strip(), tail.strip(), rel.strip()
            if not head or not tail or not rel:
                continue
            tx.run(
                """
                MERGE (h:Entity {name: $head, graph_id: $gid})
                MERGE (t:Entity {name: $tail, graph_id: $gid})
                MERGE (h)-[r:REL {type: $rel, graph_id: $gid}]->(t)
                ON CREATE SET r.confidence = $conf
                """,
                head=head, tail=tail, rel=rel, conf=conf, gid=graph_id,
            )

    # ------------------------------------------------------------------ #
    # Read / retrieval
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_ft_query(query: str) -> str:
        """Convert a natural-language query to a Lucene fuzzy query string."""
        tokens = [
            t.lower()
            for t in re.sub(r"[^\w\s]", " ", query).split()
            if len(t) > 2
        ]
        if not tokens:
            tokens = [query.lower().strip()]
        # ~  = Levenshtein distance ≤ 2 (Lucene fuzzy)
        return " OR ".join(f"{t}~" for t in tokens)

    def get_subgraph_for_query(
        self, query: str, top_k: int = 15
    ) -> list[tuple[str, str, str]]:
        """
        Retrieve relevant triples for a query.

        Uses the Neo4j full-text index to find the top-5 matching entity nodes,
        then returns their 1-hop neighbourhood (up to top_k triples).
        Falls back to a sample from the graph if no full-text match is found.
        """
        ft_query = self._build_ft_query(query)

        with self.driver.session() as s:
            result = s.run(
                f"""
                CALL db.index.fulltext.queryNodes('{_FT_INDEX}', $ftq)
                YIELD node, score
                WHERE node.graph_id = $gid
                WITH node ORDER BY score DESC LIMIT 5
                MATCH (node)-[r:REL]-(neighbor)
                WHERE r.graph_id = $gid
                RETURN DISTINCT
                  CASE WHEN startNode(r) = node
                       THEN node.name     ELSE neighbor.name END AS head,
                  r.type AS relation,
                  CASE WHEN startNode(r) = node
                       THEN neighbor.name ELSE node.name     END AS tail
                LIMIT $k
                """,
                ftq=ft_query, gid=self.graph_id, k=top_k,
            )
            triples = [(row["head"], row["relation"], row["tail"]) for row in result]

        if not triples:
            with self.driver.session() as s:
                result = s.run(
                    """
                    MATCH (h:Entity {graph_id: $gid})-[r:REL {graph_id: $gid}]->(t:Entity)
                    RETURN h.name AS head, r.type AS relation, t.name AS tail
                    LIMIT $k
                    """,
                    gid=self.graph_id, k=top_k,
                )
                triples = [(row["head"], row["relation"], row["tail"]) for row in result]

        return triples

    def get_all_triples(self) -> list[tuple[str, str, str]]:
        """Return every triple in this graph (used for visualization)."""
        with self.driver.session() as s:
            result = s.run(
                """
                MATCH (h:Entity {graph_id: $gid})-[r:REL {graph_id: $gid}]->(t:Entity)
                RETURN h.name AS head, r.type AS relation, t.name AS tail
                """,
                gid=self.graph_id,
            )
            return [(row["head"], row["relation"], row["tail"]) for row in result]

    def serialize_to_context(self, triples: list[tuple[str, str, str]]) -> str:
        """Convert triples to a readable context string for the LLM."""
        sentences = []
        for h, r, t in triples:
            rel_str = r.replace("_", " ")
            if rel_str.startswith("has "):
                rel_str = rel_str[4:] + " is"
            if r == "describes":
                sentences.append(f"{h}: {t}.")
            elif r in ("contains", "has_item"):
                sentences.append(f"{h} includes {t}.")
            else:
                sentences.append(f"{h} {rel_str} {t}.")
        return " ".join(sentences)

    # ------------------------------------------------------------------ #
    # Stats / export / import
    # ------------------------------------------------------------------ #

    def stats(self) -> dict[str, int]:
        with self.driver.session() as s:
            row = s.run(
                """
                MATCH (e:Entity {graph_id: $gid})
                WITH count(e) AS ec
                OPTIONAL MATCH ()-[r:REL {graph_id: $gid}]->()
                RETURN ec AS entity_count, count(r) AS relation_count
                """,
                gid=self.graph_id,
            ).single()
        return {
            "entity_count":    row["entity_count"]    if row else 0,
            "relation_count":  row["relation_count"]  if row else 0,
        }

    def export_to_json(self, path: str) -> None:
        """Export this graph to a node-link JSON file."""
        triples = self.get_all_triples()
        nodes = list({n for t in triples for n in (t[0], t[2])})
        links = [
            {"source": h, "relation": r, "target": t}
            for h, r, t in triples
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "graph_id": self.graph_id,
                    "label":    self.graph_label,
                    "nodes":    [{"id": n} for n in nodes],
                    "links":    links,
                },
                f, indent=2,
            )

    def load_from_json(self, path: str) -> None:
        """Import triples from a node-link JSON file into this graph."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        relations = [
            (lnk["source"], lnk["relation"], lnk["target"], lnk.get("confidence", 1.0))
            for lnk in data.get("links", [])
        ]
        self.build_from_relations(relations)

    # ------------------------------------------------------------------ #
    # Multi-graph management (class methods)
    # ------------------------------------------------------------------ #

    @classmethod
    def list_graphs(
        cls,
        uri: str = _URI,
        user: str = _USER,
        password: str = _PASSWORD,
    ) -> list[dict]:
        """List all graphs stored in Neo4j, newest first."""
        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            with driver.session() as s:
                result = s.run(
                    "MATCH (m:KGMeta) "
                    "RETURN m.graph_id AS graph_id, m.label AS label, "
                    "       m.created_at AS created_at "
                    "ORDER BY m.created_at DESC"
                )
                return [dict(r) for r in result]
        finally:
            driver.close()

    @classmethod
    def load_graph(
        cls,
        graph_id: str,
        uri: str = _URI,
        user: str = _USER,
        password: str = _PASSWORD,
    ) -> "KnowledgeGraph":
        """Open an existing graph by graph_id.  Raises ValueError if not found."""
        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            with driver.session() as s:
                row = s.run(
                    "MATCH (m:KGMeta {graph_id: $gid}) RETURN m.label AS label",
                    gid=graph_id,
                ).single()
        finally:
            driver.close()
        if row is None:
            raise ValueError(f"Graph '{graph_id}' not found in Neo4j.")
        return cls(
            uri=uri, user=user, password=password,
            graph_id=graph_id, graph_label=row["label"],
        )

    @classmethod
    def delete_graph(
        cls,
        graph_id: str,
        uri: str = _URI,
        user: str = _USER,
        password: str = _PASSWORD,
    ) -> None:
        """Delete all nodes, relationships, and metadata for a graph."""
        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            with driver.session() as s:
                s.run(
                    "MATCH (e:Entity {graph_id: $gid}) DETACH DELETE e",
                    gid=graph_id,
                )
                s.run(
                    "MATCH (m:KGMeta {graph_id: $gid}) DELETE m",
                    gid=graph_id,
                )
        finally:
            driver.close()


# ------------------------------------------------------------------ #
# Smoke test
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import sys

    print("=" * 70)
    print("  KNOWLEDGE GRAPH (Neo4j) -- Smoke Test")
    print("=" * 70)

    test_id = "kg_smoke_test"
    # Start fresh
    KnowledgeGraph.delete_graph(test_id)

    kg = KnowledgeGraph(graph_id=test_id, graph_label="Smoke Test")
    test_relations = [
        ("Manchester City", "has_points", "91",   0.9),
        ("Manchester City", "has_gd",     "+62",  0.9),
        ("Arsenal",         "has_points", "89",   0.9),
        ("Arsenal",         "has_gd",     "+62",  0.9),
        ("Season Statistics","contains",  "Total goals: 1246 across 380 matches", 0.8),
        ("Total Goals",     "describes",  "1246 goals scored across 380 matches", 0.8),
    ]
    kg.build_from_relations(test_relations)

    st = kg.stats()
    print(f"Graph Stats: {st}")

    query = "What are Arsenal's points?"
    print(f"\n[1] Query: '{query}'")
    triples = kg.get_subgraph_for_query(query, top_k=5)
    for t in triples:
        print(f"  {t}")

    context = kg.serialize_to_context(triples)
    print(f"\n[2] Serialized Context:\n  {context}")

    graphs = KnowledgeGraph.list_graphs()
    print(f"\n[3] Graphs in DB: {graphs}")

    assert st["entity_count"] > 0,    "FAIL: no entities"
    assert st["relation_count"] == 6, "FAIL: wrong relation count"
    assert len(triples) > 0,          "FAIL: no triples retrieved"
    assert "Arsenal" in context,      "FAIL: Arsenal missing from context"

    kg.close()
    KnowledgeGraph.delete_graph(test_id)
    print("\n[OK] Smoke test passed -- KnowledgeGraph (Neo4j) working correctly.")
