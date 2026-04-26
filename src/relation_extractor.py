"""
relation_extractor.py -- Phase 2: Relation Extraction from DOM Structure

Extracts semantic relations using DOM structural rules:
  Rule 1 -- Table: <th> header + <td> value in same row -> (row_entity, has_{header}, cell_value)
  Rule 2 -- Label-value: Node text ending with ":" + sibling value -> (label, describes, value)
  Rule 3 -- Heading-content: <h1-h6> followed by <p>/<li> -> (heading, contains, text)
  Rule 4 -- Parent-child: parent text gives context to child -> (parent, has_item, child)
"""

from __future__ import annotations
from typing import Any


class RelationExtractor:
    """
    Extract semantic relations between entities using DOM structure rules.

    Attributes
    ----------
    relations : list[tuple[str, str, str, float]]
        Each tuple: (head, relation, tail, confidence_score).
    """

    def __init__(self) -> None:
        self.relations: list[tuple[str, str, str, float]] = []

    def extract(
        self,
        dom_nodes: list[dict[str, Any]],
        entities: list[dict[str, Any]],
    ) -> list[tuple[str, str, str, float]]:
        """
        Extract relations from DOM nodes and entities.

        Parameters
        ----------
        dom_nodes : list[dict]
            From DOMParser.nodes.
        entities : list[dict]
            From EntityExtractor.entities.

        Returns
        -------
        list[tuple]
            (head, relation, tail, confidence_score)
        """
        self.relations = []
        node_map = {n["node_id"]: n for n in dom_nodes}

        self._extract_table_relations(dom_nodes, node_map)
        self._extract_label_value_relations(dom_nodes, node_map)
        self._extract_heading_content_relations(dom_nodes, node_map)
        self._extract_parent_child_relations(dom_nodes, node_map)

        # Deduplicate
        seen = set()
        unique = []
        for r in self.relations:
            key = (r[0].lower().strip(), r[1].lower().strip(), r[2].lower().strip())
            if key not in seen:
                seen.add(key)
                unique.append(r)
        self.relations = unique
        return self.relations

    # ---- Rule 1: Table relations ------------------------------------
    def _extract_table_relations(
        self, nodes: list[dict], node_map: dict[str, dict]
    ) -> None:
        """Extract (row_entity, has_{header}, cell_value) from tables."""
        # Find all <tr> nodes
        tr_nodes = [n for n in nodes if n["tag"] == "tr"]

        # Group rows by their parent (thead/tbody/table)
        table_groups: dict[str, list[dict]] = {}
        for tr in tr_nodes:
            parent_id = tr.get("parent_id", "")
            table_groups.setdefault(parent_id, []).append(tr)

        # Find header rows (rows containing <th> cells)
        # Then match data rows that share the same table
        for tr in tr_nodes:
            cells = []
            for cid in tr.get("children_ids", []):
                child = node_map.get(cid)
                if child and child["tag"] in ("th", "td"):
                    cells.append(child)
            if not cells:
                continue

            # Skip if this is a header row
            if all(c["tag"] == "th" for c in cells):
                continue

            # Find header row for this data row
            headers = self._find_headers_for_row(tr, node_map, nodes)
            if not headers:
                continue

            # Determine the "row entity" -- typically the 2nd column (name/team)
            # or 1st meaningful non-number column
            row_entity = self._get_row_entity(cells)
            if not row_entity:
                continue

            for i, cell in enumerate(cells):
                cell_text = (cell.get("full_text") or cell.get("text", "")).strip()
                if not cell_text or cell_text == row_entity:
                    continue
                if i < len(headers):
                    header_text = (headers[i].get("full_text") or
                                   headers[i].get("text", "")).strip()
                    if header_text:
                        rel = f"has_{self._sanitize_rel(header_text)}"
                        self.relations.append((row_entity, rel, cell_text, 0.95))

    def _find_headers_for_row(
        self, tr_node: dict, node_map: dict, all_nodes: list[dict]
    ) -> list[dict]:
        """Find the header row (<th> cells) that corresponds to a data row."""
        # Walk up to find the table ancestor
        parent_id = tr_node.get("parent_id", "")
        grandparent_id = ""
        if parent_id and parent_id in node_map:
            grandparent_id = node_map[parent_id].get("parent_id", "")

        # Look for <thead> sibling or first <tr> with <th> cells
        table_id = ""
        for candidate in (grandparent_id, parent_id):
            if candidate and candidate in node_map:
                cnode = node_map[candidate]
                if cnode["tag"] in ("table", "thead", "tbody"):
                    table_id = candidate if cnode["tag"] == "table" else cnode.get("parent_id", candidate)
                    break

        if not table_id or table_id not in node_map:
            return []

        # Search all descendants of the table for a <tr> containing <th>
        def find_th_row(nid: str) -> list[dict]:
            node = node_map.get(nid)
            if not node:
                return []
            if node["tag"] == "tr":
                children = [node_map.get(c) for c in node.get("children_ids", [])]
                children = [c for c in children if c]
                if children and all(c["tag"] == "th" for c in children):
                    return children
            for cid in node.get("children_ids", []):
                result = find_th_row(cid)
                if result:
                    return result
            return []

        return find_th_row(table_id)

    def _get_row_entity(self, cells: list[dict]) -> str:
        """Pick the 'name' column from a data row (first non-pure-number cell)."""
        for cell in cells:
            text = (cell.get("full_text") or cell.get("text", "")).strip()
            if text and not text.lstrip("+-").replace(",", "").replace(".", "").isdigit():
                return text
        # Fallback: first cell
        if cells:
            return (cells[0].get("full_text") or cells[0].get("text", "")).strip()
        return ""

    def _sanitize_rel(self, header: str) -> str:
        """Convert header text to a clean relation name."""
        import re
        rel = header.lower().strip()
        rel = re.sub(r"[^a-z0-9]+", "_", rel)
        return rel.strip("_")

    # ---- Rule 2: Label-value relations ------------------------------
    def _extract_label_value_relations(
        self, nodes: list[dict], node_map: dict[str, dict]
    ) -> None:
        """Extract (label, describes, value) from label: value patterns."""
        for node in nodes:
            text = node.get("text", "").strip()
            if not text:
                continue

            # Pattern: text ends with ":"
            if text.endswith(":"):
                label = text.rstrip(":").strip()
                if not label:
                    continue
                # Look at siblings (next children of same parent)
                parent = node_map.get(node.get("parent_id", ""))
                if not parent:
                    continue
                children = parent.get("children_ids", [])
                try:
                    idx = children.index(node["node_id"])
                except ValueError:
                    continue
                if idx + 1 < len(children):
                    sibling = node_map.get(children[idx + 1])
                    if sibling:
                        val = (sibling.get("full_text") or sibling.get("text", "")).strip()
                        if val:
                            self.relations.append((label, "describes", val, 0.8))

            # Pattern: "Label: Value" inside same text
            if ":" in text and not text.endswith(":"):
                parts = text.split(":", 1)
                label = parts[0].strip()
                value = parts[1].strip()
                if label and value and len(label) < 50 and len(value) < 100:
                    self.relations.append((label, "describes", value, 0.75))

    # ---- Rule 3: Heading-content relations --------------------------
    def _extract_heading_content_relations(
        self, nodes: list[dict], node_map: dict[str, dict]
    ) -> None:
        """Extract (heading, contains, content) for heading + following content."""
        heading_tags = {"h1", "h2", "h3", "h4", "h5", "h6"}
        content_tags = {"p", "li", "div"}

        for node in nodes:
            if node["tag"] not in heading_tags:
                continue
            heading_text = (node.get("full_text") or node.get("text", "")).strip()
            if not heading_text:
                continue

            # Get siblings after this heading
            parent = node_map.get(node.get("parent_id", ""))
            if not parent:
                continue
            children = parent.get("children_ids", [])
            try:
                idx = children.index(node["node_id"])
            except ValueError:
                continue

            # Collect content from following siblings until next heading
            for sib_id in children[idx + 1:]:
                sib = node_map.get(sib_id)
                if not sib:
                    continue
                if sib["tag"] in heading_tags:
                    break  # stop at next heading
                if sib["tag"] in content_tags:
                    content = (sib.get("full_text") or sib.get("text", "")).strip()
                    if content and len(content) > 3:
                        self.relations.append((heading_text, "contains", content, 0.85))
                # Also check children of containers (ul, ol, div)
                if sib["tag"] in ("ul", "ol", "div"):
                    for child_id in sib.get("children_ids", []):
                        child = node_map.get(child_id)
                        if child and child["tag"] in content_tags:
                            ct = (child.get("full_text") or child.get("text", "")).strip()
                            if ct and len(ct) > 3:
                                self.relations.append((heading_text, "contains", ct, 0.85))

    # ---- Rule 4: Parent-child contextual relations ------------------
    def _extract_parent_child_relations(
        self, nodes: list[dict], node_map: dict[str, dict]
    ) -> None:
        """Extract (parent_text, has_item, child_text) for contextual nesting."""
        # Only for list-like structures
        for node in nodes:
            if node["tag"] not in ("ul", "ol", "dl"):
                continue
            # Parent must have a preceding heading or label
            parent = node_map.get(node.get("parent_id", ""))
            if not parent:
                continue

            # Find the contextual label (preceding heading or sibling)
            context = ""
            parent_children = parent.get("children_ids", [])
            try:
                idx = parent_children.index(node["node_id"])
            except ValueError:
                continue
            # Look backwards for a heading
            for prev_id in reversed(parent_children[:idx]):
                prev = node_map.get(prev_id)
                if prev and prev["tag"] in ("h1","h2","h3","h4","h5","h6"):
                    context = (prev.get("full_text") or prev.get("text", "")).strip()
                    break

            if not context:
                continue

            for child_id in node.get("children_ids", []):
                child = node_map.get(child_id)
                if child and child["tag"] in ("li", "dt", "dd"):
                    item = (child.get("full_text") or child.get("text", "")).strip()
                    if item and len(item) > 3:
                        self.relations.append((context, "has_item", item, 0.7))

    # ---- Utilities --------------------------------------------------
    def stats(self) -> dict[str, Any]:
        from collections import Counter
        rel_dist = Counter(r[1] for r in self.relations)
        return {"total_relations": len(self.relations),
                "relation_types": dict(rel_dist.most_common())}

    def __repr__(self) -> str:
        return f"RelationExtractor(relations={len(self.relations)})"


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dom_parser import DOMParser
    from entity_extractor import EntityExtractor

    sample = """<html><body>
    <h1>Premier League 2023-24 Standings</h1>
    <p>Updated on <strong>May 19, 2024</strong></p>
    <table><thead><tr><th>Position</th><th>Team</th><th>Points</th><th>GD</th></tr></thead>
    <tbody>
    <tr><td>1</td><td>Manchester City</td><td>91</td><td>+62</td></tr>
    <tr><td>2</td><td>Arsenal</td><td>89</td><td>+62</td></tr>
    <tr><td>3</td><td>Liverpool</td><td>82</td><td>+45</td></tr>
    </tbody></table>
    <h2>Key Highlights</h2>
    <ul><li>Manchester City wins fourth consecutive title</li>
    <li>Arsenal finishes as runners-up with 89 points</li></ul>
    <h3>Season Info</h3>
    <p>Total goals: 1246 across 380 matches</p>
    </body></html>"""

    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            sample = f.read()
        print(f"Loaded from: {sys.argv[1]}")

    print("=" * 70)
    print("  RELATION EXTRACTOR -- Phase 2 Test")
    print("=" * 70)

    parser = DOMParser(sample)
    extractor = EntityExtractor(use_spacy=True)
    entities = extractor.extract(parser.nodes)
    print(f"DOM: {parser}  |  Entities: {len(entities)}")

    rel_ext = RelationExtractor()
    relations = rel_ext.extract(parser.nodes, entities)
    print(f"Relations: {len(relations)}")

    print("\n[1] ALL RELATIONS:")
    print("-" * 70)
    for i, (h, r, t, c) in enumerate(relations):
        h_short = h[:30] + "..." if len(h) > 30 else h
        t_short = t[:40] + "..." if len(t) > 40 else t
        print(f"  {i+1:3d}. ({h_short}, {r}, {t_short})  conf={c:.2f}")

    print("\n[2] STATS:")
    print("-" * 70)
    st = rel_ext.stats()
    for k, v in st.items():
        print(f"  {k}: {v}")

    assert len(relations) > 0, "FAIL: No relations extracted"
    table_rels = [r for r in relations if r[1].startswith("has_")]
    assert len(table_rels) >= 3, f"FAIL: Expected >= 3 table relations, got {len(table_rels)}"
    print("\n[OK] All assertions passed -- relation extractor working correctly.")
