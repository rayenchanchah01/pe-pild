"""
BERTScore evaluation module.

Computes BERTScore F1 between model responses and ground-truth explanations.
Uses roberta-large, layer 17 — as specified in the paper. Do not change these.
"""

import argparse
import csv
import json
import os
import pandas as pd

try:
    from bert_score import score as bert_score_fn
except ImportError:
    bert_score_fn = None


def compute_bertscore(results_csv: str, dataset_path: str, output_csv: str,
                      batch_size: int = 32):
    """
    Computes BERTScore F1 between model response and ground-truth explanation.
    Uses roberta-large, layer 17 — as specified in the paper.
    Batches inputs for speed.
    """
    if bert_score_fn is None:
        raise ImportError("bert-score not installed. Run: pip install bert-score")

    df = pd.read_csv(results_csv)
    with open(dataset_path) as f:
        dataset = {item["id"]: item for item in json.load(f)}

    hyps = [row["best_response"] for _, row in df.iterrows()]
    refs = [dataset[row["item_id"]]["ground_truth_explanation"]
            for _, row in df.iterrows()]

    all_f1 = []
    for i in range(0, len(hyps), batch_size):
        _, _, F1 = bert_score_fn(
            hyps[i:i + batch_size],
            refs[i:i + batch_size],
            model_type="roberta-large",
            num_layers=17,           # paper-specified layer — do not change
            lang="en",
            verbose=False)
        all_f1.extend(F1.tolist())

    df["bertscore_f1"] = all_f1
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df[["item_id", "model", "prompt_level", "bertscore_f1"]].to_csv(
        output_csv, index=False)
    print(f"BERTScore written to {output_csv} ({len(all_f1)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Compute BERTScore F1")
    parser.add_argument("--results", required=True, help="Path to raw_scores.csv")
    parser.add_argument("--dataset", required=True, help="Path to physreason800.json")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    compute_bertscore(args.results, args.dataset, args.output, args.batch_size)


if __name__ == "__main__":
    main()
