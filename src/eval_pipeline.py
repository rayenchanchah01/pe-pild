"""
Evaluation Pipeline for PE-PILD.

Queries 5 LLMs across 9 prompt levels on the PhysReason-800 benchmark.
Implements checkpointing, PRA scoring, and approximate CLVR.

Models: GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Pro, Llama-3-70B, Mixtral-8x22B
All at temperature=0.0, max_tokens=1024.
"""

import openai
import anthropic
import os
import time
import json
import csv
import re
import argparse
from tqdm import tqdm

try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    from together import Together
except ImportError:
    Together = None

# ─── Model registry ──────────────────────────────────────────────────

MODELS = {
    "gpt4o":   "gpt-4o-2024-11-20",
    "claude":  "claude-3-5-sonnet-20241022",
    "gemini":  "gemini-1.5-pro-002",
    "llama3":  "Meta-Llama-3-70B-Instruct",
    "mixtral": "Mixtral-8x22B-Instruct-v0.1",
}

# ─── API query functions ─────────────────────────────────────────────

def query_model(model_key, system_prompt, user_prompt,
                temperature=0.0, max_tokens=1024):
    """Dispatch to the correct API provider."""
    sp = system_prompt or ""

    if model_key == "gpt4o":
        client = openai.OpenAI()
        msgs = ([{"role": "system", "content": sp}] if sp else [])
        msgs.append({"role": "user", "content": user_prompt})
        resp = client.chat.completions.create(
            model=MODELS[model_key], temperature=temperature,
            max_tokens=max_tokens, messages=msgs)
        return resp.choices[0].message.content

    elif model_key == "claude":
        client = anthropic.Anthropic()
        kwargs = dict(model=MODELS[model_key], max_tokens=max_tokens,
                      temperature=temperature,
                      messages=[{"role": "user", "content": user_prompt}])
        if sp:
            kwargs["system"] = sp
        msg = client.messages.create(**kwargs)
        return msg.content[0].text

    elif model_key == "gemini":
        if genai is None:
            raise ImportError("google-generativeai not installed")
        genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
        model = genai.GenerativeModel(
            MODELS[model_key],
            system_instruction=sp if sp else None)
        resp = model.generate_content(
            user_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature, max_output_tokens=max_tokens))
        return resp.text

    elif model_key in ("llama3", "mixtral"):
        if Together is None:
            raise ImportError("together not installed")
        client = Together()
        msgs = ([{"role": "system", "content": sp}] if sp else [])
        msgs.append({"role": "user", "content": user_prompt})
        resp = client.chat.completions.create(
            model=MODELS[model_key], temperature=temperature,
            max_tokens=max_tokens, messages=msgs)
        return resp.choices[0].message.content

    else:
        raise ValueError(f"Unknown model key: {model_key}")


# ─── Prompt builder ──────────────────────────────────────────────────

def build_prompt(item, prompt_level, prompts):
    """Build system/user prompt pair for a given item and prompt level."""
    template = prompts[prompt_level]
    question = item["question"]
    if item.get("answer_choices"):
        question += "\n" + "\n".join(item["answer_choices"])
    user = template["user"].replace("[QUESTION]", question)
    system = template["system"]
    return system, user


# ─── PRA scoring ─────────────────────────────────────────────────────

def score_pra(response: str, item: dict) -> float:
    """
    Returns 1.0 if correct, 0.0 if wrong.
    MC: match the answer letter in the first 80 chars of response.
    Numeric: last extracted number within 5% relative (or 0.05 absolute) of GT.
    """
    if item["answer_type"] == "multiple_choice":
        match = re.search(r'\b([A-D])\b', response.strip()[:80])
        return 1.0 if (match and match.group(1) == item["correct_answer"]) else 0.0

    elif item["answer_type"] == "numeric":
        gt = item["ground_truth_numeric"]
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", response)
        if not nums:
            return 0.0
        predicted = float(nums[-1])   # use LAST number = most likely final answer
        if gt == 0:
            return 1.0 if abs(predicted) <= 0.05 else 0.0
        return 1.0 if abs(predicted - gt) / abs(gt) <= 0.05 else 0.0

    return 0.0


# ─── Approximate CLVR (illustration only) ────────────────────────────

def check_conservation_violation_approximate(response: str, item: dict) -> int:
    """Returns 1 if response explicitly states a violation, else 0. Under-counts."""
    required = item.get("conservation_laws_required", [])
    if not required:
        return 0
    resp_lower = response.lower()
    violation_phrases = [
        "violates conservation", "energy not conserved", "momentum is not conserved",
        "angular momentum is not conserved", "does not conserve", "contradicts the law of"
    ]
    return 1 if any(phrase in resp_lower for phrase in violation_phrases) else 0


# ─── Checkpointing ──────────────────────────────────────────────────

CHECKPOINT_FILE = "results/checkpoint.json"

def load_checkpoint() -> dict:
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {}

def save_checkpoint(done: dict):
    os.makedirs("results", exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(done, f)


# ─── Main evaluation loop ───────────────────────────────────────────

def run_full_evaluation(dataset_path, prompts_path, output_csv, n_repeats=5,
                        smoke_test=False):
    with open(dataset_path) as f:
        dataset = json.load(f)
    with open(prompts_path) as f:
        prompts = json.load(f)

    model_keys = ["gpt4o", "claude", "gemini", "llama3", "mixtral"]
    prompt_levels = [f"P{i}" for i in range(1, 10)]

    if smoke_test:
        dataset = dataset[:10]
        model_keys = model_keys[:3]
        prompt_levels = prompt_levels[:3]
        n_repeats = 1
        print(f"SMOKE TEST: {len(dataset)} items × {len(model_keys)} models × "
              f"{len(prompt_levels)} prompts × {n_repeats} repeats")

    done = load_checkpoint()
    rows = []

    for item in tqdm(dataset, desc="Items"):
        for model_key in model_keys:
            for pl in prompt_levels:
                ck = f"{item['id']}__{model_key}__{pl}"
                if ck in done:
                    rows.append(done[ck])
                    continue

                system, user = build_prompt(item, pl, prompts)
                repeat_pra, repeat_clvr, best_resp = [], [], ""

                for attempt in range(n_repeats):
                    try:
                        response = query_model(model_key, system, user)
                        repeat_pra.append(score_pra(response, item))
                        repeat_clvr.append(
                            check_conservation_violation_approximate(response, item))
                        if attempt == 0:
                            best_resp = response
                        time.sleep(0.3)
                    except Exception as e:
                        print(f"  Error ({model_key}, {pl}, {item['id']}): {e}")
                        time.sleep(5)

                if not repeat_pra:
                    continue

                row = {
                    "item_id": item["id"],
                    "tier": item["tier"],
                    "model": model_key,
                    "prompt_level": pl,
                    "pra_mean": round(sum(repeat_pra) / len(repeat_pra), 4),
                    "pra_std": round(
                        (sum((x - sum(repeat_pra) / len(repeat_pra)) ** 2
                             for x in repeat_pra) / len(repeat_pra)) ** 0.5, 4),
                    "clvr_flag_approx": 1 if sum(repeat_clvr) > len(repeat_clvr) / 2 else 0,
                    "best_response": best_resp,
                }
                rows.append(row)
                done[ck] = row
                save_checkpoint(done)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="PE-PILD Evaluation Pipeline")
    parser.add_argument("--dataset", default="data/physreason800.json")
    parser.add_argument("--prompts", default="prompts/prompts.json")
    parser.add_argument("--output", default="results/raw_scores.csv")
    parser.add_argument("--n_repeats", type=int, default=5)
    parser.add_argument("--smoke_test", action="store_true",
                        help="Run 10 items × 3 models × 3 prompts × 1 repeat")
    args = parser.parse_args()
    run_full_evaluation(args.dataset, args.prompts, args.output,
                        args.n_repeats, args.smoke_test)


if __name__ == "__main__":
    main()
