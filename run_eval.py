"""
run_eval.py -- Main Evaluation Script

Runs evaluation across sample data, saves CSV reports, and prints summary table.
"""

import os
import json
import pandas as pd
from datetime import datetime

from src.evaluator import Evaluator
from src.llm_client import VLLMClient


def load_dummy_samples() -> list[dict]:
    """
    Since we don't have the full WebSRC dataset downloaded locally,
    we'll generate some dummy sample tasks based on our sample.html.
    """
    with open("data/raw_html/sample.html", "r", encoding="utf-8") as f:
        html = f.read()
        
    return [
        {"html": html, "question": "What are Arsenal's points?", "answer": "89"},
        {"html": html, "question": "Who won the Premier League?", "answer": "Manchester City"},
        {"html": html, "question": "What is the goal difference of Liverpool?", "answer": "+45"},
        {"html": html, "question": "How many consecutive titles did Manchester City win?", "answer": "fourth"},
        {"html": html, "question": "Who was the top scorer?", "answer": "Erling Haaland"},
        {"html": html, "question": "How many points did Sheffield United get?", "answer": "16"},
        {"html": html, "question": "How many goals did Cole Palmer score?", "answer": "22"},
        {"html": html, "question": "What was the total attendance?", "answer": "14,726,085"}
    ]


def print_table(model: str, sum_dict: dict):
    print(f"\n========================================================")
    print(f" RESULTS: {model}")
    print(f"========================================================")
    print(f" Method                 | Exact Match | F1    | Win Rate ")
    print(f"------------------------|-------------|-------|----------")
    
    kg_em = f"{sum_dict['KG Exact Match Rate']:.2f}"
    kg_f1 = f"{sum_dict['KG Avg F1']:.2f}"
    kg_wr = f"{sum_dict['KG Win Rate']*100:.1f}%"
    
    bl_em = f"{sum_dict['Baseline Exact Match Rate']:.2f}"
    bl_f1 = f"{sum_dict['Baseline Avg F1']:.2f}"
    bl_wr = f"{sum_dict['Baseline Win Rate']*100:.1f}%"
    
    print(f" KG + LLM               | {kg_em:<11} | {kg_f1:<5} | {kg_wr:<8}")
    print(f" Raw HTML + LLM         | {bl_em:<11} | {bl_f1:<5} | {bl_wr:<8}")
    print(f"--------------------------------------------------------")


def main():
    print("Loading samples...")
    samples = load_dummy_samples()
    print(f"Loaded {len(samples)} samples.")
    
    model = "Qwen/Qwen2.5-32B-Instruct-AWQ"
    
    # Check vLLM Server
    client = VLLMClient(model=model)
    if not client.health_check():
        print("===================================================================")
        print(" ERROR: vLLM Server is NOT running.")
        print(" Please start the server in Terminal 1 using:")
        print(f" python -m vllm.entrypoints.openai.api_server --model {model} --port 8000")
        print("===================================================================")
        return

    evaluator = Evaluator(use_spacy=True)
    
    try:
        print(f"\nStarting Evaluation for {model}...")
        df = evaluator.run_comparison(samples, model)
        
        # Save to CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = f"results/eval_{timestamp}.csv"
        os.makedirs("results", exist_ok=True)
        df.to_csv(out_file, index=False)
        print(f"\nDetailed results saved to {out_file}")
        
        # Summary
        summary = evaluator.summary(df)
        print_table(model, summary)
        
    except Exception as e:
        print(f"Evaluation Failed: {e}")


if __name__ == "__main__":
    main()
