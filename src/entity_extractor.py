"""
entity_extractor.py -- Phase 2: Named Entity & Structural Entity Extraction

Extracts entities from DOM nodes using:
  1. spaCy NER (PERSON, ORG, GPE, DATE, MONEY, etc.)
  2. Structural rules: <th>/<td> text -> structural entities
  3. Heading rules: <h1>-<h6> text -> topic entities
  4. Pattern rules: numbers, dates, proper nouns -> value entities
"""

from __future__ import annotations
import re, hashlib
from typing import Any, Optional
import spacy

_NLP: Optional[spacy.language.Language] = None

def _get_nlp() -> spacy.language.Language:
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm")
        except OSError:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' not found. "
                "Install: python -m spacy download en_core_web_sm"
            )
    return _NLP

_NUMBER_RE = re.compile(r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?%?(?!\w)")
_DATE_RE = re.compile(
    r"\b(?:(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"[\s,]+\d{1,2}(?:[\s,]+\d{4})?|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{4}-\d{2,4})\b", re.IGNORECASE)

class EntityExtractor:
    """Extract named, structural, and value entities from parsed DOM nodes."""

    _SPACY_TYPES = {"PERSON","ORG","GPE","LOC","DATE","TIME","MONEY",
                    "PERCENT","QUANTITY","ORDINAL","CARDINAL","EVENT","PRODUCT"}
    _TYPE_MAP = {"PERSON":"PERSON","ORG":"ORG","GPE":"LOCATION","LOC":"LOCATION",
                 "DATE":"DATE","TIME":"DATE","MONEY":"NUMBER","PERCENT":"NUMBER",
                 "QUANTITY":"NUMBER","ORDINAL":"NUMBER","CARDINAL":"NUMBER",
                 "EVENT":"EVENT","PRODUCT":"PRODUCT"}

    def __init__(self, use_spacy: bool = True) -> None:
        self.use_spacy = use_spacy
        self.entities: list[dict[str, Any]] = []
        self._seen: set[str] = set()
        if self.use_spacy:
            self._nlp = _get_nlp()

    def extract(self, dom_nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Extract all entities from DOM node dicts (from DOMParser.nodes)."""
        self.entities = []
        self._seen = set()
        for node in dom_nodes:
            tag = node.get("tag", "")
            text = node.get("text", "").strip()
            full_text = node.get("full_text", "").strip()
            nid = node.get("node_id", "")
            if not text and not full_text:
                continue

            # Rule 1: Headings -> TOPIC
            if tag in ("h1","h2","h3","h4","h5","h6"):
                self._add(full_text or text, "TOPIC", nid, "heading_rule")

            # Rule 2: Table headers -> HEADER
            if tag == "th":
                self._add(full_text or text, "HEADER", nid, "table_header_rule")

            # Rule 3: Table cells -> structural entity
            if tag == "td":
                ct = full_text or text
                self._add(ct, self._classify_cell(ct), nid, "table_cell_rule")

            # Rule 4: spaCy NER
            if self.use_spacy and text and len(text) > 2:
                doc = self._nlp(text)
                for ent in doc.ents:
                    if ent.label_ in self._SPACY_TYPES:
                        mt = self._TYPE_MAP.get(ent.label_, ent.label_)
                        self._add(ent.text, mt, nid, "spacy_ner")

            # Rule 5: Regex numbers
            if text:
                for m in _NUMBER_RE.finditer(text):
                    if len(m.group().strip()) >= 2:
                        self._add(m.group().strip(), "NUMBER", nid, "regex_number")

            # Rule 6: Regex dates
            if text:
                for m in _DATE_RE.finditer(text):
                    self._add(m.group().strip(), "DATE", nid, "regex_date")

        return self.entities

    def _add(self, text: str, etype: str, source: str, method: str) -> None:
        text = text.strip()
        if not text or len(text) > 200:
            return
        key = f"{text.lower()}||{etype}||{source}"
        if key in self._seen:
            return
        self._seen.add(key)
        eid = f"ent_{hashlib.md5(f'{text.lower()}|{etype}|{source}'.encode()).hexdigest()[:10]}"
        self.entities.append({"entity_id": eid, "text": text, "type": etype,
                              "source_node_id": source, "extraction_method": method})

    def _classify_cell(self, text: str) -> str:
        s = text.strip().lstrip("+-")
        if re.fullmatch(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?%?", s):
            return "NUMBER"
        if re.fullmatch(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?", text.strip()):
            return "NUMBER"
        if _DATE_RE.search(text):
            return "DATE"
        return "VALUE"

    def get_entities_by_type(self, t: str) -> list[dict[str, Any]]:
        return [e for e in self.entities if e["type"] == t]

    def get_entities_for_node(self, nid: str) -> list[dict[str, Any]]:
        return [e for e in self.entities if e["source_node_id"] == nid]

    def stats(self) -> dict[str, Any]:
        from collections import Counter
        return {"total_entities": len(self.entities),
                "type_distribution": dict(Counter(e["type"] for e in self.entities).most_common()),
                "method_distribution": dict(Counter(e["extraction_method"] for e in self.entities).most_common())}

    def __repr__(self) -> str:
        return f"EntityExtractor(entities={len(self.entities)})"


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dom_parser import DOMParser

    sample = """<html><body>
    <h1>Premier League 2023-24 Standings</h1>
    <p>Updated on <strong>May 19, 2024</strong></p>
    <table><thead><tr><th>Position</th><th>Team</th><th>Points</th><th>GD</th></tr></thead>
    <tbody>
    <tr><td>1</td><td>Manchester City</td><td>91</td><td>+62</td></tr>
    <tr><td>2</td><td>Arsenal</td><td>89</td><td>+62</td></tr>
    <tr><td>3</td><td>Liverpool</td><td>82</td><td>+45</td></tr>
    </tbody></table>
    <h2>Top Scorers</h2>
    <table><thead><tr><th>Player</th><th>Team</th><th>Goals</th></tr></thead>
    <tbody>
    <tr><td>Erling Haaland</td><td>Manchester City</td><td>27</td></tr>
    <tr><td>Cole Palmer</td><td>Chelsea</td><td>22</td></tr>
    </tbody></table>
    <h2>Key Highlights</h2>
    <ul><li>Manchester City wins fourth consecutive title</li>
    <li>Arsenal finishes as runners-up with 89 points</li></ul>
    </body></html>"""

    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            sample = f.read()
        print(f"Loaded HTML from: {sys.argv[1]}")

    print("=" * 70)
    print("  ENTITY EXTRACTOR -- Phase 2 Test")
    print("=" * 70)
    parser = DOMParser(sample)
    print(f"\nDOM: {parser}")
    extractor = EntityExtractor(use_spacy=True)
    entities = extractor.extract(parser.nodes)
    print(f"Extracted: {len(entities)} entities")

    print("\n[1] ENTITIES BY TYPE:")
    print("-" * 70)
    st = extractor.stats()
    for etype, count in st["type_distribution"].items():
        print(f"\n  === {etype} ({count}) ===")
        for e in extractor.get_entities_by_type(etype)[:5]:
            print(f"    {e['entity_id'][:15]:15s}  \"{e['text']}\"  (from {e['source_node_id']}, {e['extraction_method']})")

    print("\n[2] STATS:")
    print("-" * 70)
    for k, v in st.items():
        print(f"  {k}: {v}")

    assert len(entities) > 0, "FAIL: No entities"
    assert len(extractor.get_entities_by_type("TOPIC")) >= 2
    assert len(extractor.get_entities_by_type("HEADER")) >= 4
    print("\n[OK] All assertions passed -- entity extractor working correctly.")
