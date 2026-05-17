"""Unit tests for PCS scorer. Must pass before running evaluation."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pcs_scorer import pcs_score


def test_all_markers_present():
    resp = "Conservation of energy: KE + PE = constant. p = mv. Final answer: 3.83 rad/s."
    assert pcs_score(resp, tier=3) == 1.0


def test_no_markers():
    resp = "The answer is probably around 4."
    assert pcs_score(resp, tier=3) == 0.0


def test_units_only():
    resp = "The velocity is 3.83."
    assert pcs_score(resp, tier=3) == 0.0   # no units -> M3 fails


def test_units_present():
    resp = "The velocity is 3.83 m/s."
    assert pcs_score(resp, tier=3) == round(1 / 3, 4)


def test_t1_ignores_conservation():
    # T1 item: only M3 counts, even if no conservation law is mentioned
    resp = "Newton's first law states that an object at rest stays at rest. Force is 3600 N."
    score = pcs_score(resp, tier=1)
    assert score == 1.0   # M3 present (N), tier 1 -> normalize over 1 marker


def test_t1_no_units():
    resp = "An object at rest stays at rest."
    assert pcs_score(resp, tier=1) == 0.0


def test_energy_no_momentum():
    resp = "Using conservation of energy: mgh = 0.5*mv^2. Answer: 14 m/s."
    score = pcs_score(resp, tier=3)
    assert score == round(2 / 3, 4)  # M1 + M3, no M2
