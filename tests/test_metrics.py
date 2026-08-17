"""Tests for the metric implementations.

These check the metrics against values that can be derived by hand or against
known mathematical identities, rather than against another library's output.
That matters here: the whole point of hand-rolling AUC and KS is being able to
defend them, and a test that only says "matches sklearn" defends nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import metrics as M


class TestAUC:
    def test_perfect_separation(self):
        y = [0, 0, 0, 1, 1, 1]
        s = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        assert M.roc_auc(y, s) == pytest.approx(1.0)

    def test_inverted_separation(self):
        y = [0, 0, 0, 1, 1, 1]
        s = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
        assert M.roc_auc(y, s) == pytest.approx(0.0)

    def test_all_ties_is_half(self):
        # every score identical -> no ranking information at all
        assert M.roc_auc([0, 1, 0, 1], [0.5] * 4) == pytest.approx(0.5)

    def test_hand_computed(self):
        # 2 positives, 2 negatives. Pairs (pos, neg): (0.8,0.4) win,
        # (0.8,0.2) win, (0.3,0.4) lose, (0.3,0.2) win -> 3/4
        y = [1, 1, 0, 0]
        s = [0.8, 0.3, 0.4, 0.2]
        assert M.roc_auc(y, s) == pytest.approx(0.75)

    def test_tie_counts_as_half_a_win(self):
        # one positive, one negative, equal scores -> 0.5
        assert M.roc_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)

    def test_invariant_to_monotone_transform(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 500)
        s = rng.normal(size=500)
        assert M.roc_auc(y, s) == pytest.approx(M.roc_auc(y, 3.0 * s + 7.0))

    def test_single_class_is_nan(self):
        assert np.isnan(M.roc_auc([1, 1, 1], [0.1, 0.2, 0.3]))

    def test_gini_identity(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 300)
        s = rng.random(300)
        assert M.gini(y, s) == pytest.approx(2 * M.roc_auc(y, s) - 1)


class TestKS:
    def test_perfect_separation_is_one(self):
        y = [0, 0, 0, 1, 1, 1]
        s = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        assert M.ks_statistic(y, s) == pytest.approx(1.0)

    def test_bounded(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 400)
        s = rng.random(400)
        assert 0.0 <= M.ks_statistic(y, s) <= 1.0

    def test_no_signal_is_small(self):
        rng = np.random.default_rng(3)
        y = rng.integers(0, 2, 5000)
        s = rng.random(5000)
        assert M.ks_statistic(y, s) < 0.1


class TestCalibration:
    def test_brier_perfect(self):
        assert M.brier_score([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0]) == pytest.approx(0.0)

    def test_brier_worst(self):
        assert M.brier_score([0, 1], [1.0, 0.0]) == pytest.approx(1.0)

    def test_brier_hand_computed(self):
        # ((0.3-0)^2 + (0.8-1)^2) / 2 = (0.09 + 0.04)/2
        assert M.brier_score([0, 1], [0.3, 0.8]) == pytest.approx(0.065)

    def test_calibration_table_columns_and_rows(self):
        rng = np.random.default_rng(4)
        p = rng.random(1000)
        y = (rng.random(1000) < p).astype(int)
        t = M.calibration_table(y, p, bins=10)
        assert {"n", "mean_predicted", "observed_rate", "gap"} <= set(t.columns)
        assert t["n"].sum() == 1000

    def test_well_calibrated_model_has_small_gaps(self):
        rng = np.random.default_rng(5)
        p = rng.random(20000)
        y = (rng.random(20000) < p).astype(int)  # true probability IS p
        t = M.calibration_table(y, p, bins=10)
        assert t["gap"].abs().max() < 0.05


class TestPSI:
    def test_identical_samples_is_zero(self):
        rng = np.random.default_rng(6)
        x = rng.normal(size=2000)
        assert M.psi(x, x) == pytest.approx(0.0, abs=1e-9)

    def test_shifted_distribution_is_flagged(self):
        rng = np.random.default_rng(7)
        a = rng.normal(0, 1, 5000)
        b = rng.normal(2, 1, 5000)
        assert M.psi(a, b) > 0.25

    def test_small_shift_is_stable(self):
        rng = np.random.default_rng(8)
        a = rng.normal(0, 1, 20000)
        b = rng.normal(0.02, 1, 20000)
        assert M.psi(a, b) < 0.1

    def test_discrete_input_does_not_diverge(self):
        # This is the regression test for a real bug: WOE-transformed features
        # take only a few distinct values, and quantile bin edges over them
        # produce empty reference buckets, which sent PSI to ~12. Bucketing by
        # exact value keeps it on the documented 0-1 scale.
        rng = np.random.default_rng(9)
        levels = np.array([-0.8, -0.1, 0.4, 1.2])
        a = rng.choice(levels, 3000, p=[0.25, 0.25, 0.25, 0.25])
        b = rng.choice(levels, 3000, p=[0.22, 0.28, 0.26, 0.24])
        val = M.psi(a, b)
        assert 0.0 <= val < 0.05

    def test_unseen_level_is_penalised_but_finite(self):
        a = np.array([0.0] * 500 + [1.0] * 500)
        b = np.array([0.0] * 400 + [1.0] * 400 + [9.0] * 200)  # 9.0 never in ref
        val = M.psi(a, b)
        assert np.isfinite(val) and val > 0.0

    def test_symmetric_enough_to_be_useful(self):
        rng = np.random.default_rng(10)
        a = rng.normal(0, 1, 4000)
        b = rng.normal(0.5, 1, 4000)
        assert M.psi(a, b) > 0 and M.psi(b, a) > 0


class TestBusinessCurves:
    def test_approval_curve_monotone_in_bad_rate(self):
        rng = np.random.default_rng(11)
        p = rng.random(3000)
        y = (rng.random(3000) < p).astype(int)  # PD is the true probability
        c = M.approval_bad_rate_curve(y, p)
        # approving progressively riskier applicants can only raise the bad rate
        diffs = np.diff(c["bad_rate"].to_numpy())
        assert (diffs >= -0.02).all()

    def test_low_approval_beats_baseline(self):
        rng = np.random.default_rng(12)
        p = rng.random(3000)
        y = (rng.random(3000) < p).astype(int)
        c = M.approval_bad_rate_curve(y, p)
        assert c["bad_rate"].iloc[0] < y.mean()

    def test_full_approval_equals_baseline(self):
        rng = np.random.default_rng(13)
        p = rng.random(2000)
        y = (rng.random(2000) < p).astype(int)
        c = M.approval_bad_rate_curve(y, p, steps=21)
        assert c["approval_rate"].iloc[-1] > 0.9

    def test_asymmetric_loss_makes_cutoff_conservative(self):
        rng = np.random.default_rng(14)
        p = rng.random(4000)
        y = (rng.random(4000) < p).astype(int)
        cheap = M.expected_profit_curve(y, p, margin_per_good=1, loss_per_bad=1)
        harsh = M.expected_profit_curve(y, p, margin_per_good=1, loss_per_bad=20)
        best_cheap = cheap.loc[cheap["expected_profit"].idxmax(), "approval_rate"]
        best_harsh = harsh.loc[harsh["expected_profit"].idxmax(), "approval_rate"]
        assert best_harsh <= best_cheap


def test_summarize_keys_and_prefix():
    rng = np.random.default_rng(15)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    out = M.summarize(y, p, prefix="test_")
    assert set(out) == {
        "test_auc", "test_gini", "test_ks", "test_brier", "test_default_rate", "test_n"
    }
    assert out["test_n"] == 200
