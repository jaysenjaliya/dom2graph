"""
evaluator.py -- Phase 4: Evaluation Pipeline

Runs queries through both baseline (Raw HTML) and our pipeline (KG + LLM),
and calculates Exact Match and F1 scores.
"""

import hashlib
import re
import string
import pandas as pd
from collections import Counter
from tqdm import tqdm

from src.dom_parser import DOMParser
from src.entity_extractor import EntityExtractor
from src.relation_extractor import RelationExtractor
from src.knowledge_graph import KnowledgeGraph
from src.llm_client import VLLMClient


class Evaluator:
    """Evaluates KG-Augmented LLM vs Baseline LLM."""
    
    def __init__(self, use_spacy: bool = True):
        self.use_spacy = use_spacy
    
    @staticmethod
    def normalize_answer(s: str) -> str:
        """Lower text and remove punctuation, articles and extra whitespace."""
        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)

        def white_space_fix(text):
            return ' '.join(text.split())

        def remove_punc(text):
            exclude = set(string.punctuation)
            return ''.join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def exact_match(self, pred: str, gold: str) -> bool:
        """Calculate Exact Match (EM)."""
        if not pred or not gold:
            return False
        return self.normalize_answer(pred) == self.normalize_answer(gold)

    def f1_score(self, pred: str, gold: str) -> float:
        """Calculate token-level F1 score."""
        if not pred or not gold:
            return 0.0
            
        pred_toks = self.normalize_answer(pred).split()
        gold_toks = self.normalize_answer(gold).split()

        if not pred_toks or not gold_toks:
            return 0.0

        common = Counter(pred_toks) & Counter(gold_toks)
        num_same = sum(common.values())

        if num_same == 0:
            return 0.0

        precision = 1.0 * num_same / len(pred_toks)
        recall = 1.0 * num_same / len(gold_toks)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1

    def run_comparison(self, samples: list[dict], model: str) -> pd.DataFrame:
        """
        Run the evaluation pipeline on a list of samples.
        
        samples format: [{"html": "<html>...", "question": "...", "answer": "..."}, ...]
        """
        client = VLLMClient(model=model)
        
        if not client.health_check():
            raise RuntimeError(f"vLLM server not found at {client.base_url}!")

        results = []

        # Cache KG per unique HTML document; graph_id is a stable MD5 hash so
        # the same HTML always maps to the same Neo4j graph across runs.
        kg_cache: dict[str, "KnowledgeGraph"] = {}

        try:
            for idx, sample in enumerate(tqdm(samples, desc=f"Evaluating {model}")):
                html  = sample["html"]
                query = sample["question"]
                gold  = sample["answer"]

                html_hash = hashlib.md5(html.encode()).hexdigest()[:16]

                # 1. Build or fetch KG
                if html_hash not in kg_cache:
                    parser   = DOMParser(html)
                    e_ext    = EntityExtractor(use_spacy=self.use_spacy)
                    entities = e_ext.extract(parser.nodes)

                    r_ext     = RelationExtractor()
                    relations = r_ext.extract(parser.nodes, entities)

                    kg = KnowledgeGraph(graph_id=html_hash, graph_label=f"eval_{html_hash}")
                    kg.build_from_relations(relations)
                    kg_cache[html_hash] = kg

                kg = kg_cache[html_hash]

                # 2. Get Subgraph Context
                triples = kg.get_subgraph_for_query(query, top_k=15)
                context = kg.serialize_to_context(triples)

                # 3. Get LLM Predictions
                kg_pred   = client.answer_with_kg_context(query, context)
                base_pred = client.answer_with_raw_html(query, html)

                # 4. Score
                kg_em   = int(self.exact_match(kg_pred,   gold))
                base_em = int(self.exact_match(base_pred, gold))

                kg_f1   = self.f1_score(kg_pred,   gold)
                base_f1 = self.f1_score(base_pred, gold)

                kg_win   = 1 if kg_f1   > base_f1 else 0
                base_win = 1 if base_f1 > kg_f1   else 0

                results.append({
                    "question":          query,
                    "gold":              gold,
                    "kg_answer":         kg_pred,
                    "baseline_answer":   base_pred,
                    "kg_em":             kg_em,
                    "baseline_em":       base_em,
                    "kg_f1":             kg_f1,
                    "baseline_f1":       base_f1,
                    "kg_win":            kg_win,
                    "baseline_win":      base_win,
                    "triples_retrieved": len(triples),
                })

        finally:
            for kg in kg_cache.values():
                kg.close()

        return pd.DataFrame(results)
        
    def summary(self, df: pd.DataFrame) -> dict:
        """Summarize evaluation results."""
        return {
            "Total Samples": len(df),
            "KG Exact Match Rate": df["kg_em"].mean(),
            "Baseline Exact Match Rate": df["baseline_em"].mean(),
            "KG Avg F1": df["kg_f1"].mean(),
            "Baseline Avg F1": df["baseline_f1"].mean(),
            "KG Win Rate": df["kg_win"].mean(),
            "Baseline Win Rate": df["baseline_win"].mean(),
            "Tie Rate": 1.0 - df["kg_win"].mean() - df["baseline_win"].mean()
        }
