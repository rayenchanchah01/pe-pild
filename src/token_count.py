"""
Token counting utility for PE-PILD prompt templates.

Uses tiktoken cl100k_base encoding to count tokens for each prompt template
with a fixed sample question. Verifies the extra-token counts match:
  P3 ≈ +6, P5 ≈ +48, P7 ≈ +139, P9 ≈ +312
"""

import json
import tiktoken


SAMPLE_QUESTION = (
    "A 5 kg ball is dropped from a height of 10 m above the ground. "
    "Assuming no air resistance, what is its speed just before hitting the ground?"
)


def count_prompt_tokens(prompts: dict, question: str = SAMPLE_QUESTION) -> dict:
    """
    Count tokens for each prompt level using cl100k_base encoding.
    Returns dict mapping prompt level to total token count.
    """
    enc = tiktoken.get_encoding("cl100k_base")
    results = {}

    for level in [f"P{i}" for i in range(1, 10)]:
        template = prompts[level]
        system = template["system"] or ""
        user = template["user"].replace("[QUESTION]", question)
        total_text = system + " " + user if system else user
        tokens = enc.encode(total_text)
        results[level] = len(tokens)

    return results


def verify_extra_tokens(token_counts: dict) -> dict:
    """
    Compute extra tokens relative to P1 and check expected values.
    """
    baseline = token_counts["P1"]
    extras = {}
    expected = {"P3": 6, "P5": 48, "P7": 139, "P9": 312}

    for level, count in token_counts.items():
        extra = count - baseline
        extras[level] = extra

    print(f"\n{'Level':<8} {'Tokens':<10} {'Extra':<10} {'Expected':<10} {'Match'}")
    print("-" * 50)
    for level in [f"P{i}" for i in range(1, 10)]:
        extra = extras[level]
        exp = expected.get(level, "—")
        match_str = ""
        if level in expected:
            diff = abs(extra - expected[level])
            match_str = "✓" if diff <= 5 else f"Δ={diff}"
        print(f"{level:<8} {token_counts[level]:<10} {extra:<10} "
              f"{str(exp):<10} {match_str}")

    return extras


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Count prompt template tokens")
    parser.add_argument("--prompts", default="prompts/prompts.json")
    args = parser.parse_args()

    with open(args.prompts) as f:
        prompts = json.load(f)

    counts = count_prompt_tokens(prompts)
    extras = verify_extra_tokens(counts)

    # Token efficiency table (Table 7)
    mean_pra = {"P1": 57.5, "P3": 63.1, "P5": 70.6, "P7": 78.7, "P9": 84.2}
    print("\n\nToken Efficiency (Table 7):")
    print(f"{'Level':<8} {'Extra tokens':<15} {'Mean PRA':<12} {'PRA/token'}")
    print("-" * 50)
    for level in ["P1", "P3", "P5", "P7", "P9"]:
        extra = extras[level]
        pra = mean_pra[level]
        if extra > 0:
            pra_per_token = round((pra - mean_pra["P1"]) / extra, 2)
            print(f"{level:<8} {extra:<15} {pra:<12} +{pra_per_token}")
        else:
            print(f"{level:<8} {extra:<15} {pra:<12} —")


if __name__ == "__main__":
    main()
