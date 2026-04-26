"""
demo.py -- End-to-End Demo

Takes an HTML file and a question.
1. Parses DOM
2. Extracts Entities & Relations
3. Builds Knowledge Graph
4. Optionally plots and saves KG to an image
5. Calls vLLM to answer the question using the KG context
"""

import sys
import os
import argparse
import matplotlib.pyplot as plt
import networkx as nx

from src.dom_parser import DOMParser
from src.entity_extractor import EntityExtractor
from src.relation_extractor import RelationExtractor
from src.knowledge_graph import KnowledgeGraph
from src.llm_client import VLLMClient

def plot_knowledge_graph(kg: KnowledgeGraph, output_path: str):
    """Fetch triples from Neo4j, build a temp NetworkX graph, and save a plot."""
    triples = kg.get_all_triples()
    # Temporary in-memory graph used only for matplotlib layout/rendering
    G = nx.MultiDiGraph()
    for head, relation, tail in triples:
        G.add_edge(head, tail, relation=relation)

    print(f"\n[Graph] Plotting Knowledge Graph with {G.number_of_nodes()} nodes...")
    plt.figure(figsize=(16, 12))

    pos = nx.spring_layout(G, k=0.8, iterations=50)
    nx.draw_networkx_nodes(G, pos, node_size=800, node_color='lightblue', alpha=0.9)
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold", font_color='black')
    nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True, arrowsize=15,
                           connectionstyle='arc3,rad=0.1')
    edge_labels = {(u, v): d["relation"] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, font_color='red')

    plt.title("Extracted Knowledge Graph", fontsize=16)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[Graph] Saved KG plot to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="End-to-end Demo of KG-Augmented LLM QA")
    parser.add_argument("--html", type=str, default="data/raw_html/sample.html", help="Path to HTML file")
    parser.add_argument("--query", type=str, default="Who won the Premier League and how many points did they have?", help="Question to ask")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-32B-Instruct-AWQ", help="LLM model name")
    parser.add_argument("--plot", action="store_true", default=True, help="Plot and save the graph as an image")
    args = parser.parse_args()

    print("===================================================================")
    print(" KG-Augmented LLM -- End-to-End Demo ")
    print("===================================================================")
    
    if not os.path.exists(args.html):
        print(f"Error: HTML file {args.html} not found.")
        return

    with open(args.html, "r", encoding="utf-8") as f:
        html_content = f.read()

    print(f"\n[1] Parsing HTML: {args.html} ...")
    dom_parser = DOMParser(html_content)
    
    print("[2] Extracting Entities ...")
    entity_ext = EntityExtractor(use_spacy=True)
    entities = entity_ext.extract(dom_parser.nodes)
    print(f"    Found {len(entities)} entities.")

    print("[3] Extracting Relations ...")
    rel_ext = RelationExtractor()
    relations = rel_ext.extract(dom_parser.nodes, entities)
    print(f"    Found {len(relations)} relations.")

    print("[4] Building Knowledge Graph ...")
    kg = KnowledgeGraph()
    kg.build_from_relations(relations)

    if args.plot:
        os.makedirs("results", exist_ok=True)
        plot_knowledge_graph(kg, "results/kg_plot.png")

    print(f"\n[5] Retrieving Subgraph for Query: '{args.query}'")
    triples = kg.get_subgraph_for_query(args.query, top_k=15)
    context = kg.serialize_to_context(triples)
    print("\n--- Retrieved Context ---")
    print(context)
    print("-------------------------")

    print("\n[6] Calling vLLM ...")
    client = VLLMClient(model=args.model)
    if client.health_check():
        ans_kg = client.answer_with_kg_context(args.query, context)
        print(f"\n[Answer (KG)]: {ans_kg}")
        
        ans_raw = client.answer_with_raw_html(args.query, html_content)
        print(f"\n[Answer (Raw HTML)]: {ans_raw}")
    else:
        print("\n[SKIP] vLLM server is not running locally. Cannot generate LLM answer.")
        print(f"To run the LLM, start vLLM on port 8000 with model {args.model}.")

    kg.close()

if __name__ == "__main__":
    main()
