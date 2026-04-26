"""
html_cleaner.py — Phase 1: HTML Cleaning & Sanitization

Strips non-content-bearing elements (scripts, styles, meta, comments)
from raw HTML while preserving all semantically meaningful tags.
Normalizes whitespace for consistent downstream parsing.
"""

from __future__ import annotations

import re
from bs4 import BeautifulSoup, Comment


# Tags that carry zero content value and should be removed entirely
_REMOVE_TAGS: set[str] = {
    "script", "style", "noscript", "meta", "link",
    "iframe", "svg", "path", "head",
}

# Tags we explicitly want to keep (content-bearing)
_KEEP_TAGS: set[str] = {
    "p", "td", "th", "tr", "table", "thead", "tbody", "tfoot",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "li", "ul", "ol",
    "span", "div", "a",
    "strong", "em", "b", "i", "u",
    "label", "input", "select", "option", "textarea",
    "blockquote", "pre", "code",
    "dl", "dt", "dd",
    "section", "article", "aside", "nav", "header", "footer", "main",
    "figure", "figcaption", "caption",
    "img",  # keep for alt-text extraction
    "br",
    "body", "html",
}


def clean_html(raw_html: str) -> str:
    """
    Clean raw HTML by removing non-content elements and normalizing whitespace.

    Parameters
    ----------
    raw_html : str
        Raw HTML string (full page or fragment).

    Returns
    -------
    str
        Cleaned HTML string with only content-bearing tags preserved.

    Examples
    --------
    >>> html = '<html><head><meta charset="utf-8"></head><body><p>Hello</p></body></html>'
    >>> cleaned = clean_html(html)
    >>> '<meta' not in cleaned
    True
    >>> '<p>Hello</p>' in cleaned
    True
    """
    soup = BeautifulSoup(raw_html, "html.parser")

    # ── Step 1: Remove HTML comments ────────────────────────────────────
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    # ── Step 2: Remove non-content tags entirely (tag + children) ───────
    for tag_name in _REMOVE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # ── Step 3: Remove hidden elements (display:none, visibility:hidden) ─
    for tag in soup.find_all(style=True):
        if tag.attrs is None:  # already decomposed as child of a removed tag (e.g. svg > path)
            continue
        style: str = tag.get("style", "")
        if "display:none" in style.replace(" ", "") or \
           "visibility:hidden" in style.replace(" ", ""):
            tag.decompose()

    # ── Step 4: Remove data-* and event-handler attributes ──────────────
    for tag in soup.find_all(True):
        attrs_to_remove = []
        for attr_name in tag.attrs:
            if attr_name.startswith("on") or attr_name.startswith("data-"):
                attrs_to_remove.append(attr_name)
        for attr_name in attrs_to_remove:
            del tag[attr_name]

    # ── Step 5: Normalize whitespace inside text nodes ──────────────────
    cleaned = str(soup)

    # Collapse runs of whitespace (but preserve single newlines for structure)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Remove blank lines
    cleaned = re.sub(r"\n\s*\n", "\n", cleaned)
    # Strip leading/trailing whitespace from each line
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines() if line.strip())

    return cleaned


def extract_visible_text(raw_html: str) -> str:
    """
    Extract all visible text from HTML, discarding all markup.

    Parameters
    ----------
    raw_html : str
        Raw HTML string.

    Returns
    -------
    str
        Plain text with normalized whitespace.
    """
    soup = BeautifulSoup(raw_html, "html.parser")

    # Remove non-content tags
    for tag_name in _REMOVE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Remove hidden elements (display:none, visibility:hidden)
    for tag in soup.find_all(style=True):
        if tag.attrs is None:
            continue
        style: str = tag.get("style", "")
        if "display:none" in style.replace(" ", "") or \
           "visibility:hidden" in style.replace(" ", ""):
            tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ═══════════════════════════════════════════════════════════════════════════
#  __main__ — Standalone test / demonstration
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sample_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Premier League Standings</title>
        <style>
            body { font-family: Arial; }
            .hidden { display: none; }
        </style>
        <script>
            console.log("tracking...");
            var x = document.getElementById("table");
        </script>
        <link rel="stylesheet" href="styles.css">
    </head>
    <body>
        <noscript>Enable JavaScript to view this page.</noscript>
        <!-- Navigation menu -->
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

        <div class="hidden" style="display:none">
            <p>This should be removed</p>
        </div>

        <h2>Key Highlights</h2>
        <ul>
            <li>Manchester City wins fourth consecutive title</li>
            <li>Arsenal finishes as runners-up for second straight season</li>
            <li>Liverpool secures Champions League qualification</li>
        </ul>

        <footer>
            <p>Source: Premier League Official Website</p>
        </footer>

        <script>
            document.addEventListener('DOMContentLoaded', function() {
                // more tracking
            });
        </script>
    </body>
    </html>
    """

    print("=" * 70)
    print("  HTML CLEANER — Phase 1 Test")
    print("=" * 70)

    cleaned = clean_html(sample_html)
    print("\n[1] CLEANED HTML:")
    print("-" * 70)
    print(cleaned)

    print("\n" + "-" * 70)
    print(f"[2] Original size : {len(sample_html):,} chars")
    print(f"    Cleaned size  : {len(cleaned):,} chars")
    print(f"    Reduction     : {(1 - len(cleaned)/len(sample_html))*100:.1f}%")

    print("\n[3] VISIBLE TEXT:")
    print("-" * 70)
    visible = extract_visible_text(sample_html)
    print(visible)

    # Verify cleaning
    assert "<script>" not in cleaned, "FAIL: <script> tags still present"
    assert "<style>" not in cleaned, "FAIL: <style> tags still present"
    assert "<meta" not in cleaned, "FAIL: <meta> tags still present"
    assert "<noscript>" not in cleaned, "FAIL: <noscript> tags still present"
    assert "display:none" not in cleaned, "FAIL: hidden elements still present"
    assert "Premier League" in cleaned, "FAIL: content tags were removed"
    assert "Arsenal" in cleaned, "FAIL: table data was removed"
    assert "This should be removed" not in visible, "FAIL: hidden text still in visible output"

    print("\n[OK] All assertions passed -- cleaner is working correctly.")
