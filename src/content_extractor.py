"""
content_extractor.py — Trafilatura-based boilerplate filtering

Uses trafilatura to identify main content from raw HTML, then exposes a
helper to classify individual DOM nodes as content vs. boilerplate.

Tables are always treated as content regardless of classification, since
AML data (sanctions lists, ownership structures) lives predominantly in tables.
"""

from __future__ import annotations

import warnings

import trafilatura


# Tags that are always content — never filtered regardless of trafilatura output
_TABLE_TAGS: frozenset[str] = frozenset({
    "table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption",
})

# Minimum direct-text length before we bother classifying a node.
# Nodes shorter than this are kept unconditionally (too short to be meaningful
# boilerplate and too risky to filter incorrectly).
_MIN_CLASSIFY_LEN: int = 25


def extract_main_content(raw_html: str) -> str | None:
    """
    Extract main content text from raw HTML using trafilatura.

    Parameters
    ----------
    raw_html : str
        Raw HTML string (full page).

    Returns
    -------
    str or None
        Plain-text representation of the main content (tables included),
        or None if trafilatura could not extract anything — in which case
        a RuntimeWarning is emitted and the caller should skip the document.
    """
    result = trafilatura.extract(
        raw_html,
        include_tables=True,
        include_comments=False,
        include_images=False,
        no_fallback=False,
        favor_recall=True,   # prefer keeping content over strict precision
    )

    if result is None:
        warnings.warn(
            "trafilatura could not extract content from this document "
            "— document will be skipped.",
            RuntimeWarning,
            stacklevel=2,
        )

    return result


def is_content_node(node_text: str, extracted_text: str, tag: str) -> bool:
    """
    Decide whether a DOM node is part of the main content.

    Decision rules (in priority order):
    1. Table tags → always content.
    2. Direct text shorter than _MIN_CLASSIFY_LEN → keep (structural / ambiguous).
    3. Normalized direct text is a substring of trafilatura output → content.
    4. Otherwise → boilerplate.

    Parameters
    ----------
    node_text : str
        The node's *direct* text (not recursive full_text), i.e. only the
        text that belongs to this tag, not its children.
    extracted_text : str
        Plain-text output from :func:`extract_main_content`.
    tag : str
        HTML tag name of the node (e.g. "p", "div", "td").

    Returns
    -------
    bool
        True if the node should be kept.
    """
    if tag in _TABLE_TAGS:
        return True

    node_text = node_text.strip()
    if not node_text or len(node_text) < _MIN_CLASSIFY_LEN:
        return True

    # Normalize whitespace on both sides before substring check
    normalized_node = " ".join(node_text.split())
    normalized_extracted = " ".join(extracted_text.split())
    return normalized_node in normalized_extracted
