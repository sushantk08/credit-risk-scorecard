"""Tests for WOE binning, IV, and the scorecard.

The most important test in this file is
`TestMergedBins::test_rare_level_keeps_its_merged_woe`. An earlier version of
WOEEncoder merged thin bins for the IV calculation but never recorded where
they went, so at transform time those levels fell through to a neutral WOE of
0.0 - silently, with no error, and only on rare categories. That is exactly the
class of bug that passes review and then degrades a live model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.scorecard import LogisticIRLS, Scorecard, _sigmoid
from src.woe import MISSING, WOEEncoder


@pytest.fixture
def simple():
    """Categorical feature where risk order is known by construction."""
    n = 1200
    rng = np.random.default_rng(0)
    grade = rng.choice(["good", "mid", "bad"], n, p=[0.4, 0.4, 0.2])
    rate = pd.Series(grade).map({"good": 0.05, "mid": 0.20, "bad": 0.60}).to_numpy()
    y = (rng.random(n) < rate).astype(int)
    return pd.DataFrame({"grade": grade}), pd.Series(y)


class TestWOEBasics:
    def test_woe_sign_follows_risk(self, simple):
        X, y = simple
        enc = WOEEncoder(min_frac=0.05).fit(X, y)
        t = enc.tables_["grade"].set_index("label")
        # WOE is ln(good%/bad%): safer levels are positive, riskier negative
        assert t.loc["good", "woe"] > 0
        assert t.loc["bad", "woe"] < 0
        assert t.loc["good", "woe"] > t.loc["mid", "woe"] > t.loc["bad", "woe"]

    def test_iv_is_positive_for_informative_feature(self, simple):
        X, y = simple
        enc = WOEEncoder().fit(X, y)
        assert enc.iv_["grade"] > 0.3

    def test_iv_near_zero_for_noise(self):
        rng = np.random.default_rng(1)
        n = 4000
        X = pd.DataFrame({"noise": rng.choice(list("abcd"), n)})
        y = pd.Series(rng.integers(0, 2, n))
        enc = WOEEncoder().fit(X, y)
        assert enc.iv_["noise"] < 0.02

    def test_transform_maps_to_table_woe(self, simple):
        X, y = simple
        enc = WOEEncoder().fit(X, y)
        out = enc.transform(X)
        expected = X["grade"].map(enc.woe_maps_["grade"]).astype(float)
        assert np.allclose(out["grade"].to_numpy(), expected.to_numpy())

    def test_single_class_target_raises(self):
        X = pd.DataFrame({"a": [1, 2, 3, 4]})
        with pytest.raises(ValueError):
            WOEEncoder().fit(X, pd.Series([0, 0, 0, 0]))

    def test_unseen_level_is_neutral(self, simple):
        X, y = simple
        enc = WOEEncoder().fit(X, y)
        out = enc.transform(pd.DataFrame({"grade": ["never_seen_before"]}))
        assert out["grade"].iloc[0] == 0.0


class TestMergedBins:
    """Regression tests for the thin-bin merge path."""

    def test_rare_level_keeps_its_merged_woe(self):
        n = 2000
        rng = np.random.default_rng(2)
        # 'rare' is 1% of rows, well under min_frac=0.10, so it must be merged
        level = rng.choice(["a", "b", "rare"], n, p=[0.495, 0.495, 0.01])
        rate = pd.Series(level).map({"a": 0.10, "b": 0.40, "rare": 0.45}).to_numpy()
        y = (rng.random(n) < rate).astype(int)
        X = pd.DataFrame({"level": level})

        enc = WOEEncoder(min_frac=0.10).fit(X, pd.Series(y))

        # the rare level must still resolve to a real WOE, not fall through to 0
        assert "rare" in enc.woe_maps_["level"]
        woe_rare = enc.woe_maps_["level"]["rare"]
        assert woe_rare != 0.0

        # and it must equal the WOE of the group it was folded into
        merged_labels = [l for l in enc.tables_["level"]["label"] if "rare" in l]
        assert merged_labels, "rare level should appear inside a merged bin label"
        row = enc.tables_["level"].set_index("label").loc[merged_labels[0]]
        assert woe_rare == pytest.approx(float(row["woe"]))

        # transform must produce that same value for a rare-level row
        out = enc.transform(pd.DataFrame({"level": ["rare"]}))
        assert out["level"].iloc[0] == pytest.approx(woe_rare)

    def test_every_bin_meets_min_frac_after_merge(self):
        rng = np.random.default_rng(3)
        n = 3000
        x = np.concatenate([rng.normal(0, 1, n - 30), rng.normal(50, 0.1, 30)])
        y = pd.Series(rng.integers(0, 2, n))
        enc = WOEEncoder(n_bins=10, min_frac=0.05).fit(pd.DataFrame({"x": x}), y)
        t = enc.tables_["x"]
        assert (t["n"] >= 0.05 * n).all() or len(t) <= 2

    def test_all_original_keys_are_mapped(self):
        rng = np.random.default_rng(4)
        n = 2500
        level = rng.choice(list("abcdefghij"), n)  # 10 levels, some thin
        y = pd.Series(rng.integers(0, 2, n))
        X = pd.DataFrame({"level": level})
        enc = WOEEncoder(min_frac=0.15).fit(X, y)
        # no matter how bins were merged, every level seen in fit must map
        assert set(np.unique(level)) <= set(enc.woe_maps_["level"])
        assert not enc.transform(X)["level"].isna().any()

    def test_numeric_merge_keeps_intervals_contiguous(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=2000)
        y = pd.Series(rng.integers(0, 2, 2000))
        enc = WOEEncoder(n_bins=10, min_frac=0.20).fit(pd.DataFrame({"x": x}), y)
        keys = [sorted(int(k) for k in ks) for ks in enc.tables_["x"]["keys"]]
        for group in keys:
            assert group == list(range(group[0], group[-1] + 1)), "merged bins must be adjacent"


class TestMissingValues:
    def test_missing_gets_its_own_bin_when_common(self):
        n = 2000
        rng = np.random.default_rng(6)
        x = rng.normal(size=n)
        x[: n // 4] = np.nan  # 25% missing, above min_frac
        y = pd.Series(rng.integers(0, 2, n))
        enc = WOEEncoder(min_frac=0.05).fit(pd.DataFrame({"x": x}), y)
        assert MISSING in enc.woe_maps_["x"]

    def test_missing_is_predictive_when_it_should_be(self):
        n = 4000
        rng = np.random.default_rng(7)
        x = rng.normal(size=n).astype(float)
        missing = np.zeros(n, dtype=bool)
        missing[: n // 3] = True
        x[missing] = np.nan
        # applicants who did not disclose default far more often
        y = (rng.random(n) < np.where(missing, 0.6, 0.1)).astype(int)
        enc = WOEEncoder().fit(pd.DataFrame({"x": x}), pd.Series(y))
        assert enc.woe_maps_["x"][MISSING] < -0.5  # missing = high risk
        assert enc.iv_["x"] > 0.3

    def test_transform_handles_missing_unseen_in_fit(self):
        X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})
        y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
        enc = WOEEncoder(n_bins=3).fit(X, y)
        out = enc.transform(pd.DataFrame({"x": [np.nan]}))
        assert np.isfinite(out["x"].iloc[0])


class TestSelection:
    def test_select_excludes_weak_and_leaky(self):
        rng = np.random.default_rng(8)
        n = 3000
        y = rng.integers(0, 2, n)
        X = pd.DataFrame(
            {
                "noise": rng.random(n),
                "signal": y * 0.4 + rng.normal(0, 1.0, n),
                "leak": y.astype(str),  # literally the target
            }
        )
        enc = WOEEncoder().fit(X, pd.Series(y))
        kept = enc.select(min_iv=0.02, max_iv=0.6)
        assert "leak" not in kept
        assert "leak" in enc.leakage_suspects(max_iv=0.6)
        assert "noise" not in kept

    def test_bin_report_covers_all_features(self, simple):
        X, y = simple
        enc = WOEEncoder().fit(X, y)
        rep = enc.bin_report()
        assert set(rep["feature"]) == set(X.columns)


class TestLogisticIRLS:
    def test_recovers_known_coefficients(self):
        rng = np.random.default_rng(9)
        n = 20000
        X = rng.normal(size=(n, 2))
        true_beta = np.array([1.5, -0.8])
        p = _sigmoid(-0.5 + X @ true_beta)
        y = (rng.random(n) < p).astype(int)

        m = LogisticIRLS(l2=1e-6).fit(X, y)
        assert m.coef_ == pytest.approx(true_beta, abs=0.08)
        assert m.intercept_ == pytest.approx(-0.5, abs=0.08)

    def test_converges_quickly(self):
        rng = np.random.default_rng(10)
        X = rng.normal(size=(2000, 3))
        y = (rng.random(2000) < _sigmoid(X[:, 0])).astype(int)
        m = LogisticIRLS().fit(X, y)
        assert m.n_iter_ < 25

    def test_l2_shrinks_coefficients(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(1500, 3))
        y = (rng.random(1500) < _sigmoid(2.0 * X[:, 0])).astype(int)
        weak = LogisticIRLS(l2=1e-6).fit(X, y)
        strong = LogisticIRLS(l2=500.0).fit(X, y)
        assert np.abs(strong.coef_).sum() < np.abs(weak.coef_).sum()

    def test_probabilities_in_range(self):
        rng = np.random.default_rng(12)
        X = rng.normal(size=(500, 2)) * 20  # extreme inputs
        y = rng.integers(0, 2, 500)
        p = LogisticIRLS().fit(X, y).predict_proba(X)
        assert ((p >= 0) & (p <= 1)).all()
        assert np.isfinite(p).all()

    def test_sigmoid_is_numerically_stable(self):
        z = np.array([-2000.0, -50.0, 0.0, 50.0, 2000.0])
        out = _sigmoid(z)
        assert np.isfinite(out).all()
        assert out[0] == pytest.approx(0.0)
        assert out[2] == pytest.approx(0.5)
        assert out[-1] == pytest.approx(1.0)


class TestScorecard:
    @pytest.fixture
    def fitted(self):
        rng = np.random.default_rng(13)
        n = 5000
        grade = rng.choice(["good", "mid", "bad"], n, p=[0.4, 0.4, 0.2])
        amt = rng.lognormal(8, 0.6, n)
        base = pd.Series(grade).map({"good": 0.05, "mid": 0.2, "bad": 0.55}).to_numpy()
        y = (rng.random(n) < base).astype(int)
        X = pd.DataFrame({"grade": grade, "amount": amt})
        enc = WOEEncoder().fit(X, pd.Series(y))
        Xw = enc.transform(X)
        return Xw, pd.Series(y), Scorecard(use_sklearn=False).fit(Xw, y)

    def test_ranks_risk_correctly(self, fitted):
        Xw, y, card = fitted
        from src.metrics import roc_auc

        assert roc_auc(y, card.predict_pd(Xw)) > 0.7

    def test_points_move_opposite_to_pd(self, fitted):
        Xw, y, card = fitted
        pd_hat = card.predict_pd(Xw)
        points = card.predict_points(Xw)
        # sorting by ascending PD must give non-increasing points. Stated this
        # way rather than as a rank correlation because many applications share
        # an identical WOE vector, and tied ranks make a correlation of exactly
        # -1 depend on the sort's tie-breaking rather than on the model.
        order = np.argsort(pd_hat, kind="mergesort")
        assert np.all(np.diff(points[order]) <= 1e-9)

    def test_pdo_scaling_is_exact(self, fitted):
        _, _, card = fitted
        # doubling the good:bad odds must add exactly `pdo` points
        f, off, pdo = card.factor, card.offset, card.pdo
        pts_at_odds = lambda o: off + f * np.log(o)
        assert pts_at_odds(100) - pts_at_odds(50) == pytest.approx(pdo)

    def test_base_score_anchor(self, fitted):
        _, _, card = fitted
        anchor = card.offset + card.factor * np.log(card.base_odds)
        assert anchor == pytest.approx(card.base_score)

    def test_contributions_sum_to_score_offset(self, fitted):
        Xw, _, card = fitted
        contrib = card.contributions(Xw)
        total = card.predict_points(Xw)
        residual = total - contrib.sum(axis=1).to_numpy()
        # the leftover is the constant intercept term, identical for every row
        assert residual.std() < 1e-8

    def test_reason_codes_are_negative_and_ranked(self, fitted):
        Xw, _, card = fitted
        reasons = card.reason_codes(Xw.head(50), top_n=2)
        assert len(reasons) == 50
        for row in reasons:
            impacts = [r["points_impact"] for r in row]
            assert all(v < 0 for v in impacts)
            assert impacts == sorted(impacts)  # worst first

    def test_reason_codes_reference_real_features(self, fitted):
        Xw, _, card = fitted
        for row in card.reason_codes(Xw.head(20)):
            for r in row:
                assert r["feature"] in card.features_

    def test_predict_is_column_order_invariant(self, fitted):
        Xw, _, card = fitted
        shuffled = Xw[list(reversed(Xw.columns))]
        assert np.allclose(card.predict_pd(Xw), card.predict_pd(shuffled))
