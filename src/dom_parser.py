"""
dom_parser.py — Phase 1: DOM Tree Parsing & Graph Construction

Parses cleaned HTML into a structured list of DOM node dictionaries and
builds a NetworkX DiGraph representing the DOM tree (parent → child edges).
Each node carries metadata: tag name, visible text, depth, attributes,
parent/child relationships, and a unique deterministic ID.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

import networkx as nx
from bs4 import BeautifulSoup, NavigableString, Tag

from src.html_cleaner import clean_html
from src.content_extractor import extract_main_content, is_content_node


class DOMParser:
    """
    Parse cleaned HTML into structured DOM nodes and a directed graph.

    Attributes
    ----------
    nodes : list[dict[str, Any]]
        List of DOM node dictionaries with full metadata.
    graph : nx.DiGraph
        NetworkX directed graph (parent → child edges).
    tag_counter : Counter
        Running counter used to generate unique node IDs per tag type.

    Examples
    --------
    >>> parser = DOMParser("<div><p>Hello</p></div>")
    >>> len(parser.nodes) > 0
    True
    >>> isinstance(parser.graph, nx.DiGraph)
    True
    """

    def __init__(self, html: str, pre_cleaned: bool = False) -> None:
        """
        Initialize DOMParser and parse the given HTML.

        Parameters
        ----------
        html : str
            HTML string to parse (raw or pre-cleaned).
        pre_cleaned : bool
            If True, skip the cleaning step. Default is False.
        """
        self.nodes: list[dict[str, Any]] = []
        self.graph: nx.DiGraph = nx.DiGraph()
        self.tag_counter: Counter = Counter()
        self._node_map: dict[str, dict[str, Any]] = {}

        # Extract main content with trafilatura on raw HTML before cleaning.
        # Returns None (+ emits RuntimeWarning) when extraction fails — skip doc.
        extracted_text = extract_main_content(html)
        if extracted_text is None:
            return

        cleaned = html if pre_cleaned else clean_html(html)
        soup = BeautifulSoup(cleaned, "html.parser")

        # Find the root element — prefer <body>, fall back to first tag
        root = soup.find("body") or soup.find("html") or soup
        self._walk(root, parent_id=None, depth=0)
        self._filter_boilerplate(extracted_text)

    # ───────────────────────────────────────────────────────────────────
    #  Private: Recursive DOM tree walker
    # ───────────────────────────────────────────────────────────────────

    def _generate_node_id(self, tag: Tag) -> str:
        """
        Generate a unique, deterministic ID for a DOM node.

        Format: {tag_name}_{global_sequence_number}
        Example: "div_0", "td_3", "h1_0"
        """
        tag_name = tag.name if isinstance(tag, Tag) else "text"
        idx = self.tag_counter[tag_name]
        self.tag_counter[tag_name] += 1
        return f"{tag_name}_{idx}"

    def _extract_direct_text(self, tag: Tag) -> str:
        """
        Extract only the direct (non-recursive) text of a tag.

        This gets the text that belongs directly to this tag,
        not text inside nested child tags.
        """
        parts: list[str] = []
        for child in tag.children:
            if isinstance(child, NavigableString) and not isinstance(child, Tag):
                text = child.strip()
                if text:
                    parts.append(text)
        return " ".join(parts)

    def _extract_full_text(self, tag: Tag) -> str:
        """
        Extract all visible text (recursive) under a tag.
        """
        text = tag.get_text(separator=" ", strip=True)
        return " ".join(text.split())

    def _extract_attributes(self, tag: Tag) -> dict[str, Any]:
        """
        Extract semantically useful attributes from a tag.

        Preserves: id, class, href, src, alt, title, role, type, name, value.
        Drops: style, event handlers, data-* attributes.
        """
        _KEEP_ATTRS = {
            "id", "class", "href", "src", "alt", "title",
            "role", "type", "name", "value", "colspan", "rowspan",
            "scope", "headers", "aria-label",
        }

        attrs: dict[str, Any] = {}
        for key, val in tag.attrs.items():
            if key in _KEEP_ATTRS:
                # Convert lists (e.g., class) to space-separated strings
                if isinstance(val, list):
                    val = " ".join(val)
                attrs[key] = val
        return attrs

    def _walk(
        self,
        element: Tag,
        parent_id: Optional[str],
        depth: int,
    ) -> None:
        """
        Recursively walk the DOM tree, creating node dicts and graph edges.

        Parameters
        ----------
        element : Tag
            Current BeautifulSoup Tag being processed.
        parent_id : str or None
            ID of the parent node (None for root).
        depth : int
            Current depth in the DOM tree (root = 0).
        """
        if not isinstance(element, Tag):
            return

        node_id = self._generate_node_id(element)

        # Collect child tag elements (skip pure whitespace NavigableStrings)
        child_tags = [
            child for child in element.children
            if isinstance(child, Tag)
        ]

        # Build the node dictionary
        node: dict[str, Any] = {
            "node_id": node_id,
            "tag": element.name,
            "text": self._extract_direct_text(element),
            "full_text": self._extract_full_text(element),
            "parent_id": parent_id,
            "children_ids": [],  # populated below after recursion
            "depth": depth,
            "attributes": self._extract_attributes(element),
        }

        # Add node to graph
        self.graph.add_node(node_id, **node)
        if parent_id is not None:
            self.graph.add_edge(parent_id, node_id)

        # Recurse into children
        child_ids: list[str] = []
        for child_tag in child_tags:
            child_id = self._peek_next_id(child_tag)
            child_ids.append(child_id)
            self._walk(child_tag, parent_id=node_id, depth=depth + 1)

        node["children_ids"] = child_ids

        self.nodes.append(node)
        self._node_map[node_id] = node

    def _peek_next_id(self, tag: Tag) -> str:
        """
        Peek at what the next ID would be for a tag WITHOUT consuming it.

        Used to populate children_ids before recursion.
        """
        tag_name = tag.name if isinstance(tag, Tag) else "text"
        idx = self.tag_counter[tag_name]
        return f"{tag_name}_{idx}"

    def _filter_boilerplate(self, extracted_text: str) -> None:
        """
        Remove nodes whose direct text is not found in trafilatura's output.

        Uses node["text"] (direct text only, not recursive) so that container
        nodes with no own text are never incorrectly dropped. Table nodes are
        always kept. See :func:`content_extractor.is_content_node` for rules.
        """
        content_ids: set[str] = {
            n["node_id"]
            for n in self.nodes
            if is_content_node(n["text"], extracted_text, n["tag"])
        }
        self.nodes = [n for n in self.nodes if n["node_id"] in content_ids]
        self._node_map = {
            nid: n for nid, n in self._node_map.items() if nid in content_ids
        }
        boilerplate_ids = [nid for nid in self.graph.nodes if nid not in content_ids]
        self.graph.remove_nodes_from(boilerplate_ids)

    # ───────────────────────────────────────────────────────────────────
    #  Public API
    # ───────────────────────────────────────────────────────────────────

    def get_node(self, node_id: str) -> Optional[dict[str, Any]]:
        """
        Retrieve a single node by its ID.

        Parameters
        ----------
        node_id : str
            The unique node identifier.

        Returns
        -------
        dict or None
            The node dictionary, or None if not found.
        """
        return self._node_map.get(node_id)

    def get_nodes_by_tag(self, tag_name: str) -> list[dict[str, Any]]:
        """
        Retrieve all nodes with a specific tag name.

        Parameters
        ----------
        tag_name : str
            HTML tag name (e.g., "td", "h1", "p").

        Returns
        -------
        list[dict]
            List of matching node dictionaries.
        """
        return [n for n in self.nodes if n["tag"] == tag_name]

    def get_table_rows(self) -> list[list[dict[str, Any]]]:
        """
        Extract structured table rows as lists of cell nodes.

        Returns
        -------
        list[list[dict]]
            Each inner list is one <tr>, containing <th>/<td> cell nodes.
        """
        rows: list[list[dict[str, Any]]] = []
        for tr_node in self.get_nodes_by_tag("tr"):
            cells: list[dict[str, Any]] = []
            for child_id in tr_node["children_ids"]:
                child = self.get_node(child_id)
                if child and child["tag"] in ("th", "td"):
                    cells.append(child)
            if cells:
                rows.append(cells)
        return rows

    def get_headings(self) -> list[dict[str, Any]]:
        """
        Retrieve all heading nodes (h1–h6), sorted by depth then order.

        Returns
        -------
        list[dict]
            List of heading node dictionaries.
        """
        heading_tags = {"h1", "h2", "h3", "h4", "h5", "h6"}
        return [n for n in self.nodes if n["tag"] in heading_tags]

    def stats(self) -> dict[str, Any]:
        """
        Return summary statistics about the parsed DOM.

        Returns
        -------
        dict
            Keys: total_nodes, max_depth, tag_distribution, edge_count.
        """
        depths = [n["depth"] for n in self.nodes]
        tag_dist = Counter(n["tag"] for n in self.nodes)

        return {
            "total_nodes": len(self.nodes),
            "max_depth": max(depths) if depths else 0,
            "edge_count": self.graph.number_of_edges(),
            "tag_distribution": dict(tag_dist.most_common()),
        }

    def to_dict_list(self) -> list[dict[str, Any]]:
        """
        Return all nodes as a list of dictionaries (serializable).
        """
        return self.nodes

    def __repr__(self) -> str:
        return (
            f"DOMParser(nodes={len(self.nodes)}, "
            f"edges={self.graph.number_of_edges()}, "
            f"max_depth={max((n['depth'] for n in self.nodes), default=0)})"
        )


# ═══════════════════════════════════════════════════════════════════════════
#  __main__ — Standalone test / demonstration
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import json
    import sys
    import os

    # ── Sample HTML (or load from file if argument provided) ────────────
    sample_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Premier League Standings</title>
        <style>body { font-family: Arial; }</style>
        <script>console.log("tracking...");</script>
    </head>
    <body>
        <nav>
            <a href="/home">Home</a>
            <a href="/standings">Standings</a>
        </nav>

        <h1>Premier League 2023-24 Standings</h1>
        <p>Updated on <strong>May 19, 2024</strong></p>

        <table>
            <thead>
                <tr>
                    <th>Position</th>
                    <th>Team</th>
                    <th>Points</th>
                    <th>GD</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>1</td>
                    <td>Manchester City</td>
                    <td>91</td>
                    <td>+62</td>
                </tr>
                <tr>
                    <td>2</td>
                    <td>Arsenal</td>
                    <td>89</td>
                    <td>+62</td>
                </tr>
                <tr>
                    <td>3</td>
                    <td>Liverpool</td>
                    <td>82</td>
                    <td>+45</td>
                </tr>
            </tbody>
        </table>

        <h2>Key Highlights</h2>
        <ul>
            <li>Manchester City wins fourth consecutive title</li>
            <li>Arsenal finishes as runners-up for second straight season</li>
            <li>Liverpool secures Champions League qualification</li>
        </ul>

        <footer>
            <p>Source: Premier League Official Website</p>
        </footer>
    </body>
    </html>
    """

    # Allow loading from file: python dom_parser.py path/to/file.html
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            sample_html = f.read()
        print(f"Loaded HTML from: {sys.argv[1]}")

    print("=" * 70)
    print("  DOM PARSER — Phase 1 Test")
    print("=" * 70)

    parser = DOMParser(sample_html)
    print(f"\n{parser}")

    # ── Print first 10 nodes ────────────────────────────────────────────
    print("\n[1] FIRST 10 DOM NODES:")
    print("-" * 70)
    for i, node in enumerate(parser.nodes[:10]):
        text_preview = node["text"][:60] + "..." if len(node["text"]) > 60 else node["text"]
        print(
            f"  {i+1:2d}. [{node['node_id']:15s}] "
            f"<{node['tag']:8s}> "
            f"depth={node['depth']}  "
            f"children={len(node['children_ids'])}  "
            f'text="{text_preview}"'
        )

    # ── Table extraction ────────────────────────────────────────────────
    print("\n[2] TABLE ROWS:")
    print("-" * 70)
    rows = parser.get_table_rows()
    for i, row in enumerate(rows):
        cells_text = [c["full_text"] for c in row]
        print(f"  Row {i}: {cells_text}")

    # ── Headings ────────────────────────────────────────────────────────
    print("\n[3] HEADINGS:")
    print("-" * 70)
    for h in parser.get_headings():
        print(f"  <{h['tag']}> {h['full_text']}")

    # ── Statistics ──────────────────────────────────────────────────────
    print("\n[4] DOM STATISTICS:")
    print("-" * 70)
    stats = parser.stats()
    for key, val in stats.items():
        if key == "tag_distribution":
            print(f"  {key}:")
            for tag, count in val.items():
                print(f"    {tag:12s}: {count}")
        else:
            print(f"  {key}: {val}")

    # ── Graph info ──────────────────────────────────────────────────────
    print("\n[5] NETWORKX GRAPH:")
    print("-" * 70)
    print(f"  Nodes: {parser.graph.number_of_nodes()}")
    print(f"  Edges: {parser.graph.number_of_edges()}")
    print(f"  Is DAG: {nx.is_directed_acyclic_graph(parser.graph)}")
    if parser.graph.number_of_nodes() > 0:
        root_nodes = [n for n in parser.graph.nodes if parser.graph.in_degree(n) == 0]
        print(f"  Root nodes: {root_nodes}")

    # ── Assertions ──────────────────────────────────────────────────────
    assert len(parser.nodes) > 0, "FAIL: No nodes parsed"
    assert parser.graph.number_of_nodes() > 0, "FAIL: Graph is empty"
    assert nx.is_directed_acyclic_graph(parser.graph), "FAIL: Graph has cycles"
    assert len(rows) >= 4, "FAIL: Expected at least 4 table rows (1 header + 3 data)"
    assert len(parser.get_headings()) >= 2, "FAIL: Expected at least 2 headings"

    print("\n[OK] All assertions passed -- DOM parser is working correctly.")
