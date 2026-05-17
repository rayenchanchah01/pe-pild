"""Smoke tests for the evaluation pipeline (no API keys required)."""

import sys
import os
import json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.eval_pipeline import build_prompt, score_pra


def _load_prompts():
    prompts_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "prompts.json")
    with open(prompts_path) as f:
        return json.load(f)


def test_prompts_file_has_all_levels():
    prompts = _load_prompts()
    for i in range(1, 10):
        assert f"P{i}" in prompts, f"Missing P{i}"


def test_prompts_have_question_placeholder():
    prompts = _load_prompts()
    for level, template in prompts.items():
        assert "[QUESTION]" in template["user"], f"{level} missing [QUESTION]"


def test_p9_has_pendulum_example():
    prompts = _load_prompts()
    assert "pendulum" in prompts["P9"]["user"].lower()
    assert "1.62 m/s" in prompts["P9"]["user"]


def test_build_prompt_mc():
    prompts = _load_prompts()
    item = {
        "question": "What is the SI unit of force?",
        "answer_choices": ["A) Newton", "B) Joule", "C) Watt", "D) Pascal"],
    }
    system, user = build_prompt(item, "P1", prompts)
    assert system is None
    assert "What is the SI unit of force?" in user
    assert "A) Newton" in user


def test_score_pra_mc_correct():
    item = {"answer_type": "multiple_choice", "correct_answer": "A"}
    assert score_pra("A) Newton is the unit of force.", item) == 1.0


def test_score_pra_mc_wrong():
    item = {"answer_type": "multiple_choice", "correct_answer": "A"}
    assert score_pra("B) Joule is the unit of force.", item) == 0.0


def test_score_pra_numeric_correct():
    item = {"answer_type": "numeric", "ground_truth_numeric": 3600.0}
    assert score_pra("The net force is F = ma = 1200 * 3 = 3600 N.", item) == 1.0


def test_score_pra_numeric_within_tolerance():
    item = {"answer_type": "numeric", "ground_truth_numeric": 100.0}
    # 5% tolerance -> 95 to 105
    assert score_pra("The answer is approximately 103.", item) == 1.0


def test_score_pra_numeric_out_of_tolerance():
    item = {"answer_type": "numeric", "ground_truth_numeric": 100.0}
    assert score_pra("The answer is about 120.", item) == 0.0


def test_score_pra_numeric_no_numbers():
    item = {"answer_type": "numeric", "ground_truth_numeric": 100.0}
    assert score_pra("I'm not sure of the answer.", item) == 0.0
