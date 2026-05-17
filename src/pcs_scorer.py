"""
Physical Consistency Score (PCS) Scorer.

Awards 0, 1/3, 2/3, or 1 based on three binary markers:
  M1: Energy balance equation or energy conservation term present
  M2: Momentum conservation stated or used
  M3: Final answer includes explicit SI units

For T1 (recall) items, only M3 is applicable (normalize over 1 marker).
For T2-T4, all three markers apply (normalize over 3 markers).

DO NOT modify patterns to match aggregate numbers. The PCS implementation
is fixed. If aggregate scores differ from the paper, investigate responses,
not the metric.
"""

import re
import argparse
import csv
import json
import os

# ─── Regex pattern sets ───────────────────────────────────────────────

ENERGY_PATTERNS = [
    r'E_?total', r'KE\s*\+\s*PE', r'kinetic.*energy', r'potential.*energy',
    r'conservation.*energy', r'½\s*mv', r'0\.5\s*mv', r'mgh',
    r'energy\s+balance', r'\bE\s*=\s*', r'½mv',
]

MOMENTUM_PATTERNS = [
    r'momentum', r'p\s*=\s*mv', r'm_?1\s*v_?1', r'conservation.*momentum',
    r'impulse', r'sum.*F.*ext', r'dp/dt',
    r'angular.*momentum', r'L\s*=\s*I',
]

SI_UNIT_PATTERNS = [
    r'\bm/s\b', r'\bm/s\^?2\b', r'\bkg\b', r'\bN\b', r'\bJ\b',
    r'\bW\b', r'\bPa\b', r'\brad/s\b', r'\bkg[\s·]m\b',
    r'\bNewton', r'\bjoule', r'\bwatt', r'\bpascal', r'\bm²\b',
]


def pcs_score(response: str, tier: int) -> float:
    """
    Returns PCS in {0, 1/3, 2/3, 1}.
    For T1 (recall) items, only M3 is applicable (normalize over 1 marker).
    For T2-T4, all three markers apply (normalize over 3 markers).
    DO NOT modify patterns to match aggregate numbers.
    """
    r = response   # preserve case for unit patterns
    rl = response.lower()

    m1 = any(re.search(p, rl, re.IGNORECASE) for p in ENERGY_PATTERNS)
    m2 = any(re.search(p, rl, re.IGNORECASE) for p in MOMENTUM_PATTERNS)
    m3 = any(re.search(p, r) for p in SI_UNIT_PATTERNS)

    if tier == 1:
        return float(int(m3))   # only M3 applicable for recall items
    return round((int(m1) + int(m2) + int(m3)) / 3, 4)


def main():
    parser = argparse.ArgumentParser(description="Compute PCS scores")
    parser.add_argument("--results", required=True, help="Path to raw_scores.csv")
    parser.add_argument("--output", required=True, help="Path to output pcs_scores.csv")
    args = parser.parse_args()

    rows = []
    with open(args.results, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tier = int(row["tier"])
            response = row.get("best_response", "")
            score = pcs_score(response, tier)
            rows.append({
                "item_id": row["item_id"],
                "model": row["model"],
                "prompt_level": row["prompt_level"],
                "tier": tier,
                "pcs": score,
            })

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "model", "prompt_level", "tier", "pcs"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"PCS scores written to {args.output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
