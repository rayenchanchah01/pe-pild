"""
Statistical Analysis Module for PE-PILD.

Implements:
  - Wilcoxon pairwise tests with Holm-Bonferroni correction
  - Two-way repeated-measures ANOVA (Prompt × Model)
  - Matched-pairs effect sizes (r = Z/sqrt(N))
  - Wilson confidence intervals
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

try:
    import pingouin as pg
except ImportError:
    pg = None


# ─── Wilcoxon pairwise tests ────────────────────────────────────────

def build_scores_matrix(df: pd.DataFrame, model_key: str) -> np.ndarray:
    """
    Returns array of shape (9, n_items): rows=P1..P9, cols=items (consistent order).
    """
    model_df = df[df["model"] == model_key].copy()
    pivot = model_df.pivot(index="item_id", columns="prompt_level",
                           values="pra_mean")
    prompt_cols = [f"P{i}" for i in range(1, 10)]
    pivot = pivot[prompt_cols]
    return pivot.values.T   # shape (9, n_items)


def run_wilcoxon_matrix(scores_matrix: np.ndarray) -> np.ndarray:
    """
    Returns 9x9 p-value matrix after Holm-Bonferroni correction.
    Upper triangle [i,j] = corrected p-value that Pi outperforms Pj (i < j).
    """
    n = scores_matrix.shape[0]
    p_matrix = np.full((n, n), np.nan)
    pairs, raw_ps = [], []

    for i in range(n):
        p_matrix[i, i] = np.nan
        for j in range(i + 1, n):
            try:
                _, p = wilcoxon(scores_matrix[i], scores_matrix[j],
                                alternative='greater')
            except Exception:
                p = 1.0
            pairs.append((i, j))
            raw_ps.append(p)

    if raw_ps:
        _, corrected, _, _ = multipletests(raw_ps, method='holm')
        for (i, j), cp in zip(pairs, corrected):
            p_matrix[i, j] = cp

    return p_matrix


# ─── Effect sizes ───────────────────────────────────────────────────

def compute_effect_sizes(scores_matrix: np.ndarray) -> dict:
    """
    Returns matched-pairs r = Z/sqrt(N) for the 5 contrasts reported in Table 6.
    """
    N = scores_matrix.shape[1]
    contrasts = [
        ((0, 8), "P1_vs_P9"),
        ((0, 6), "P1_vs_P7"),
        ((2, 6), "P3_vs_P7"),
        ((5, 6), "P6_vs_P7"),
        ((6, 8), "P7_vs_P9"),
    ]
    results = {}
    for (i, j), name in contrasts:
        try:
            W, _ = wilcoxon(scores_matrix[i], scores_matrix[j],
                            alternative='greater')
            n = N
            mu = n * (n + 1) / 4
            sigma = (n * (n + 1) * (2 * n + 1) / 24) ** 0.5
            Z = (W - mu) / sigma
            r = abs(Z) / np.sqrt(n)
            results[name] = round(r, 2)
        except Exception:
            results[name] = 0.0
    return results


# ─── Two-way RM-ANOVA ──────────────────────────────────────────────

def run_twoway_rm_anova(df: pd.DataFrame):
    """
    Two-way RM-ANOVA: Prompt Level (9) × Model (5) as within-item factors.
    800 items are treated as subjects.
    """
    if pg is None:
        raise ImportError("pingouin not installed. Run: pip install pingouin")

    long = df[["item_id", "model", "prompt_level", "pra_mean"]].copy()
    long.columns = ["subject", "model", "prompt", "pra"]

    aov = pg.rm_anova(data=long, dv="pra",
                      within=["prompt", "model"],
                      subject="subject",
                      correction=True)
    return aov


# ─── Wilson CI ──────────────────────────────────────────────────────

def wilson_ci_pct(pra_mean_pct: float, n: int = 800) -> tuple:
    """
    Returns (lower%, upper%) Wilson CI for a PRA percentage.
    """
    p = pra_mean_pct / 100.0
    count = round(p * n)
    lo, hi = proportion_confint(count, n, alpha=0.05, method='wilson')
    return round(lo * 100, 1), round(hi * 100, 1)


# ─── Main entry point ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Statistical tests for PE-PILD")
    parser.add_argument("--results", required=True, help="Path to raw_scores.csv")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    model_keys = ["gpt4o", "claude", "gemini", "llama3", "mixtral"]

    results = {
        "wilcoxon_matrices": {},
        "effect_sizes": {},
        "wilson_cis": {},
    }

    for mk in model_keys:
        try:
            sm = build_scores_matrix(df, mk)
            pmat = run_wilcoxon_matrix(sm)
            results["wilcoxon_matrices"][mk] = pmat.tolist()
            results["effect_sizes"][mk] = compute_effect_sizes(sm)
        except Exception as e:
            print(f"Warning: Wilcoxon for {mk} failed: {e}")

    # Wilson CIs for each model at P1 and P9
    for mk in model_keys:
        mdf = df[df["model"] == mk]
        for pl in ["P1", "P9"]:
            pldf = mdf[mdf["prompt_level"] == pl]
            if len(pldf) > 0:
                mean_pra = pldf["pra_mean"].mean() * 100
                ci = wilson_ci_pct(mean_pra)
                results["wilson_cis"][f"{mk}_{pl}"] = {
                    "mean": round(mean_pra, 1),
                    "ci_lower": ci[0],
                    "ci_upper": ci[1],
                }

    # ANOVA
    try:
        aov = run_twoway_rm_anova(df)
        results["anova"] = aov.to_dict()
    except Exception as e:
        print(f"Warning: ANOVA failed: {e}")
        results["anova"] = {"error": str(e)}

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Statistics written to {args.output}")


if __name__ == "__main__":
    main()
