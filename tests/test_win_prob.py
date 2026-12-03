"""Cricket-logic tests for the trained win-probability models.

A coach will stop trusting the tool the first time it says something silly, e.g. that
needing MORE runs raises your chances. These tests sweep situations and check direction.
Requires trained models (python -m src.models.win_prob).
"""
import numpy as np
import pytest

from src.config import MODELS_DIR

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "win_prob_inn2.json").exists(), reason="models not trained")


def _wp(**kw):
    from src.coach.win_tools import make_state, win_pct
    return win_pct([make_state(**kw)])[0]


def test_chase_more_runs_needed_is_worse():
    p = [_wp(innings=2, runs=120, wickets=4, overs=14.0, target=t) for t in (150, 170, 190, 210, 230)]
    assert all(np.diff(p) <= 1e-6), p


def test_chase_more_wickets_is_worse():
    p = [_wp(innings=2, runs=120, wickets=w, overs=14.0, target=180) for w in range(0, 9)]
    assert all(np.diff(p) <= 1e-6), p


def test_first_innings_more_runs_is_better():
    p = [_wp(innings=1, runs=r, wickets=3, overs=12.0) for r in range(60, 161, 10)]
    assert all(np.diff(p) >= -1e-6), p


def test_first_innings_more_wickets_is_worse():
    p = [_wp(innings=1, runs=100, wickets=w, overs=12.0) for w in range(0, 9)]
    assert all(np.diff(p) <= 1e-6), p


def test_outputs_are_probabilities_and_extremes_make_sense():
    easy = _wp(innings=2, runs=170, wickets=2, overs=18.0, target=175)
    hopeless = _wp(innings=2, runs=100, wickets=8, overs=18.0, target=200)
    assert 85 < easy <= 100 and 0 <= hopeless < 5
