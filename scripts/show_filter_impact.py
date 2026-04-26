"""
show_filter_impact.py — Before/After comparison of trafilatura boilerplate filtering

Usage:
    python scripts/show_filter_impact.py [path/to/file.html]

If no file is given, uses data/raw_html/sample.html.
"""

from __future__ import annotations

import sys
import os
import warnings
from collections import Counter

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bs4 import BeautifulSoup, Tag, NavigableString
from src.html_cleaner import clean_html
from src.content_extractor import extract_main_content, is_content_node


# ── Helpers ──────────────────────────────────────────────────────────────────

def _walk_all_nodes(html: str) -> list[dict]:
    """Reproduce DOMParser's walk without any boilerplate filter (old behaviour)."""
    cleaned = clean_html(html)
    soup = BeautifulSoup(cleaned, "html.parser")
    root = soup.find("body") or soup.find("html") or soup
    nodes = []

    def _walk(element, depth):
        if not isinstance(element, Tag):
            return
        direct_text = " ".join(
            child.strip()
            for child in element.children
            if isinstance(child, NavigableString) and not isinstance(child, Tag)
            and child.strip()
        )
        full_text = " ".join(element.get_text(separator=" ", strip=True).split())
        nodes.append({
            "tag": element.name,
            "text": direct_text,
            "full_text": full_text,
            "depth": depth,
        })
        for child in element.children:
            if isinstance(child, Tag):
                _walk(child, depth + 1)

    _walk(root, 0)
    return nodes


def _classify_nodes(nodes: list[dict], extracted_text: str) -> tuple[list[dict], list[dict]]:
    """Split nodes into kept and removed lists using is_content_node."""
    kept, removed = [], []
    for node in nodes:
        if is_content_node(node["text"], extracted_text, node["tag"]):
            kept.append(node)
        else:
            removed.append(node)
    return kept, removed


def _tag_dist(nodes: list[dict]) -> Counter:
    return Counter(n["tag"] for n in nodes)


def _preview(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return (text[:width] + "…") if len(text) > width else text


# ── Main ─────────────────────────────────────────────────────────────────────

def main(html_path: str) -> None:
    with open(html_path, "r", encoding="utf-8") as f:
        raw_html = f.read()

    print("=" * 70)
    print(f"  FILTER IMPACT REPORT")
    print(f"  File : {html_path}")
    print(f"  Size : {len(raw_html):,} chars")
    print("=" * 70)

    # ── Step 1: trafilatura extraction ────────────────────────────────────────
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        extracted = extract_main_content(raw_html)

    if extracted is None:
        print("\n[SKIP] trafilatura could not extract content from this document.")
        for w in caught:
            print(f"       Warning: {w.message}")
        return

    print(f"\n[trafilatura] Extracted {len(extracted):,} chars of main content")
    print(f"  Preview: {_preview(extracted, 120)}")

    # ── Step 2: Walk all nodes (old behaviour) ────────────────────────────────
    all_nodes = _walk_all_nodes(raw_html)

    # ── Step 3: Classify ─────────────────────────────────────────────────────
    kept, removed = _classify_nodes(all_nodes, extracted)

    # ── Step 4: Summary ───────────────────────────────────────────────────────
    reduction = (len(removed) / len(all_nodes) * 100) if all_nodes else 0

    print(f"\n{'─'*70}")
    print(f"  BEFORE filtering : {len(all_nodes):>4} nodes")
    print(f"  AFTER  filtering : {len(kept):>4} nodes")
    print(f"  Removed          : {len(removed):>4} nodes  ({reduction:.1f}% boilerplate)")
    print(f"{'─'*70}")

    # ── Step 5: Tag distribution delta ───────────────────────────────────────
    before_dist = _tag_dist(all_nodes)
    after_dist  = _tag_dist(kept)
    all_tags = sorted(before_dist.keys() | after_dist.keys())

    print("\n  TAG DISTRIBUTION (before → after):")
    print(f"  {'Tag':<12} {'Before':>6}  {'After':>5}  {'Removed':>7}")
    print(f"  {'─'*12}  {'─'*6}  {'─'*5}  {'─'*7}")
    for tag in all_tags:
        b = before_dist[tag]
        a = after_dist[tag]
        diff = b - a
        marker = " ←" if diff > 0 else ""
        print(f"  {tag:<12} {b:>6}  {a:>5}  {diff:>7}{marker}")

    # ── Step 6: Removed nodes detail ─────────────────────────────────────────
    removed_with_text = [n for n in removed if n["text"].strip()]
    print(f"\n  REMOVED NODES with direct text ({len(removed_with_text)}):")
    print(f"  {'Tag':<10}  {'Depth':>5}  Text")
    print(f"  {'─'*10}  {'─'*5}  {'─'*50}")
    for node in removed_with_text:
        print(f"  {node['tag']:<10}  {node['depth']:>5}  {_preview(node['text'], 55)}")

    # ── Step 7: Kept nodes sample ─────────────────────────────────────────────
    kept_with_text = [n for n in kept if n["text"].strip()]
    print(f"\n  KEPT NODES with direct text (first 20 of {len(kept_with_text)}):")
    print(f"  {'Tag':<10}  {'Depth':>5}  Text")
    print(f"  {'─'*10}  {'─'*5}  {'─'*50}")
    for node in kept_with_text[:20]:
        print(f"  {node['tag']:<10}  {node['depth']:>5}  {_preview(node['text'], 55)}")

    print(f"\n{'='*70}")
    print("  Done.")
    print("=" * 70)


if __name__ == "__main__":
    default_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "raw_html", "sample.html",
    )
    path = sys.argv[1] if len(sys.argv) > 1 else default_path

    if not os.path.isfile(path):
        print(f"Error: file not found — {path}")
        sys.exit(1)

    main(path)
