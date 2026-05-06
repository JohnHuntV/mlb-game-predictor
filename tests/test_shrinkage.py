"""Tests for Bayesian shrinkage and Log5 matchup math.

These two primitives sit underneath every per-PA prediction in the pipeline,
so the math properties are worth pinning down explicitly.

Shrinkage form:  estimate = w * observed + (1 - w) * league,
                 where w = n / (n + reg_pa).
Log5 form:       p = (b*p/lg) / (b*p/lg + (1-b)*(1-p)/(1-lg))
"""
import math

import pytest

from train_matchup_model_v2 import _shrink
from pa_outcome_pipeline import _regress, _log5


# ───────────────────────── _shrink (training-time) ─────────────────────────

class TestShrink:
    def test_zero_sample_returns_league_avg(self):
        assert _shrink(0.500, 0.250, n=0, reg_pa=50) == 0.250

    def test_negative_sample_returns_league_avg(self):
        # Defensive: negative n shouldn't blow up.
        assert _shrink(0.500, 0.250, n=-10, reg_pa=50) == 0.250

    def test_at_reg_pa_is_50_50_blend(self):
        # n == reg_pa  =>  w = 0.5  =>  midpoint.
        observed, league = 0.400, 0.200
        out = _shrink(observed, league, n=50, reg_pa=50)
        assert math.isclose(out, 0.300, abs_tol=1e-9)

    def test_at_4x_reg_pa_is_80_20_blend(self):
        # n == 4 * reg_pa  =>  w = 0.8.
        observed, league = 0.400, 0.200
        out = _shrink(observed, league, n=200, reg_pa=50)
        assert math.isclose(out, 0.8 * 0.400 + 0.2 * 0.200, abs_tol=1e-9)

    def test_large_n_approaches_observed(self):
        out = _shrink(0.400, 0.200, n=10_000, reg_pa=50)
        assert abs(out - 0.400) < 0.005

    def test_observed_equals_league_is_invariant(self):
        # If you have no signal vs the prior, the answer is the prior.
        for n in (1, 10, 100, 10_000):
            assert math.isclose(_shrink(0.300, 0.300, n=n), 0.300, abs_tol=1e-12)

    @pytest.mark.parametrize("n", [1, 10, 50, 200, 1000])
    def test_output_between_observed_and_league(self, n):
        # Posterior must lie within the convex hull of the two inputs.
        observed, league = 0.450, 0.250
        out = _shrink(observed, league, n=n, reg_pa=50)
        assert min(observed, league) <= out <= max(observed, league)

    def test_monotone_in_sample_size(self):
        # As n grows, the estimate moves monotonically from league toward observed.
        observed, league = 0.500, 0.200
        prev_dist = abs(_shrink(observed, league, n=1, reg_pa=50) - observed)
        for n in (10, 50, 200, 1000, 10_000):
            dist = abs(_shrink(observed, league, n=n, reg_pa=50) - observed)
            assert dist <= prev_dist + 1e-12
            prev_dist = dist


# ───────────────────────── _regress (inference-time) ─────────────────────────
# Same math, different module. Verify they agree exactly.

class TestRegressMatchesShrink:
    @pytest.mark.parametrize(
        "observed,league,pa,reg_pa",
        [
            (0.400, 0.200, 50, 50),
            (0.330, 0.310, 200, 100),
            (0.150, 0.243, 1, 50),
            (0.000, 0.083, 500, 80),
        ],
    )
    def test_inference_and_training_shrinkage_agree(
        self, observed, league, pa, reg_pa
    ):
        # The pipeline uses _regress; the trainer uses _shrink. They MUST be
        # the same formula, otherwise inference-time features drift from the
        # ones the model was trained on.
        a = _shrink(observed, league, n=pa, reg_pa=reg_pa)
        b = _regress(observed, league, pa=pa, reg_pa=reg_pa)
        assert math.isclose(a, b, abs_tol=1e-12)


# ───────────────────────── _log5 ─────────────────────────

class TestLog5:
    def test_league_average_inputs_yield_league_average(self):
        # If both batter and pitcher are league average, matchup is league avg.
        out = _log5(0.224, 0.224, league_rate=0.224)
        assert math.isclose(out, 0.224, abs_tol=1e-12)

    def test_better_batter_increases_rate(self):
        # Batter K% well below league, pitcher league average => below league K%.
        out = _log5(0.150, 0.224, league_rate=0.224)
        assert out < 0.224

    def test_tougher_pitcher_increases_rate(self):
        # Batter league average, pitcher elevated K% => above league K%.
        out = _log5(0.224, 0.300, league_rate=0.224)
        assert out > 0.224

    def test_output_in_unit_interval(self):
        for b, p, lg in [
            (0.50, 0.10, 0.30),
            (0.99, 0.99, 0.50),
            (0.001, 0.001, 0.50),
            (0.224, 0.224, 0.224),
        ]:
            out = _log5(b, p, lg)
            assert 0.0 <= out <= 1.0

    def test_symmetry_in_batter_pitcher(self):
        # Log5 is symmetric in (b, p): swapping the two inputs leaves the
        # matchup probability unchanged.
        a = _log5(0.300, 0.180, league_rate=0.224)
        b = _log5(0.180, 0.300, league_rate=0.224)
        assert math.isclose(a, b, abs_tol=1e-12)
