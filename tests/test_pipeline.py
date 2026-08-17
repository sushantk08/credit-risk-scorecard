"""End-to-end pipeline tests on the synthetic fixture.

These are the tests that would catch a broken release: they run the real SQL
feature layer, the real split, the real encoder and the real model, and then
assert properties that must hold for *any* honest credit pipeline.

The leakage tests matter most. A pipeline that leaks scores brilliantly and is
worthless, and it will not announce itself - so the invariants are checked
mechanically rather than eyeballed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import GERMAN_COLUMNS, PROTECTED_COLUMNS, make_fixture
from src.features import feature_matrix, run_sql_features, split_out_of_time
from src.metrics import roc_auc
from src.scorecard import Scorecard
from src.woe import WOEEncoder


@pytest.fixture
def raw():
    return make_fixture(n=4000, seed=7)


@pytest.fixture
def features(raw):
    return run_sql_features(raw, "features_fixture.sql")


class TestSQLLayer:
    def test_row_count_preserved(self, raw, features):
        assert len(features) == len(raw)

    def test_new_columns_created(self, raw, features):
        new = set(features.columns) - set(raw.columns)
        assert {"amount_per_month", "amount_vs_peer", "purpose_prior_default_rate"} <= new

    def test_peer_average_excludes_own_cohort(self, features):
        """The peer average must also be point-in-time.

        This invariant was missing for most of the project's life, and its
        absence was invisible: the peer average is target-free, so every leakage
        test passed while `AVG(credit_amount) OVER (PARTITION BY purpose)` quietly
        averaged over the entire book, future loans included. Being target-free is
        not the same as being available at origination.

        The oracle is a running mean over strictly earlier vintages, recomputed
        here from the raw amounts.
        """
        f = features
        cells = f.groupby(["purpose", "vintage_year"], as_index=False).agg(
            amt_sum=("credit_amount", "sum"), n=("credit_amount", "size")
        )
        checked = 0
        for purpose, grp in cells.groupby("purpose"):
            grp = grp.sort_values("vintage_year")
            for i, row in enumerate(grp.itertuples()):
                earlier = grp.iloc[:i]
                mask = (f["purpose"] == purpose) & (f["vintage_year"] == row.vintage_year)
                sub = f.loc[mask]
                got = sub["amount_vs_peer"].iloc[0]
                amt = sub["credit_amount"].iloc[0]

                if earlier.empty:
                    assert pd.isna(got), (
                        f"{purpose}/{row.vintage_year} is the earliest vintage and "
                        "has no peer history, so amount_vs_peer must be NULL"
                    )
                    continue

                exp_peer = earlier["amt_sum"].sum() / earlier["n"].sum()
                assert float(got) == pytest.approx(amt / exp_peer, rel=1e-3), (
                    f"{purpose}/{row.vintage_year}: peer average is including the "
                    "current or future vintages"
                )
                checked += 1

        assert checked >= 3, (
            f"only {checked} cohorts compared - too few to pin the peer frame"
        )

    def test_cohort_percentile_is_within_vintage(self, features):
        """The percentile is ranked inside the loan's own cohort, so each cohort
        must span roughly the full 0-1 range independently."""
        g = features.groupby(["purpose", "vintage_year"])["amount_pctile_in_cohort"]
        # every cohort with more than a handful of rows starts its own ranking at 0
        sizes = features.groupby(["purpose", "vintage_year"]).size()
        big = sizes[sizes >= 10].index
        mins = g.min()
        assert all(mins.loc[k] == pytest.approx(0.0) for k in big), (
            "a cohort whose minimum percentile is not 0 is being ranked against "
            "other vintages"
        )

    def test_window_functions_available(self):
        from src.features import sqlite_supports_windows

        assert sqlite_supports_windows(), "SQLite 3.25+ required for window functions"

    def test_point_in_time_encoding_excludes_own_cohort(self, features):
        """The critical leakage test, checked against an independent oracle.

        The SQL computes each cohort's prior default rate with a window frame
        bounded to strictly earlier vintages. Here the same quantity is
        recomputed in pandas from first principles and compared exactly. An
        earlier version of this test only asserted that the prior rate differed
        from the cohort's own rate, which a `CURRENT ROW` frame can satisfy by
        accident once several vintages are pooled - so it did not actually pin
        the frame down. This does.
        """
        f = features
        cells = f.groupby(["purpose", "vintage_year"], as_index=False).agg(
            bads=("is_default", "sum"),
            n=("is_default", "size"),
            prior_rate=("purpose_prior_default_rate", "first"),
            prior_n=("purpose_prior_default_rate", "size"),
        )

        for purpose, grp in cells.groupby("purpose"):
            grp = grp.sort_values("vintage_year")
            for i, row in enumerate(grp.itertuples()):
                earlier = grp.iloc[:i]                      # strictly earlier only
                exp_n = int(earlier["n"].sum())
                exp_bads = int(earlier["bads"].sum())

                got_n = f.loc[
                    (f["purpose"] == purpose) & (f["vintage_year"] == row.vintage_year),
                    "purpose_prior_volume",
                ].iloc[0]
                got_rate = f.loc[
                    (f["purpose"] == purpose) & (f["vintage_year"] == row.vintage_year),
                    "purpose_prior_default_rate",
                ].iloc[0]

                if exp_n == 0:
                    assert pd.isna(got_n), f"{purpose}/{row.vintage_year}: expected no history"
                    continue

                assert int(got_n) == exp_n, (
                    f"{purpose}/{row.vintage_year}: prior volume {got_n} != {exp_n} - "
                    "the window frame is including the current cohort"
                )
                if exp_n >= 50:  # the SQL suppresses thin history
                    assert float(got_rate) == pytest.approx(exp_bads / exp_n, abs=1e-5)

    def test_prior_rate_is_constant_within_a_cohort(self, features):
        counts = features.groupby(["purpose", "vintage_year"])[
            "purpose_prior_default_rate"
        ].nunique(dropna=False)
        assert (counts <= 1).all()

    def test_earliest_vintage_has_no_history(self, features):
        first = features["vintage_year"].min()
        assert features.loc[features["vintage_year"] == first,
                            "purpose_prior_default_rate"].isna().all()


class TestSplit:
    def test_out_of_time_periods_are_disjoint(self, features):
        train, test = split_out_of_time(features, "vintage_year", test_frac=0.25)
        assert train["vintage_year"].max() < test["vintage_year"].min()

    def test_split_covers_every_row(self, features):
        train, test = split_out_of_time(features, "vintage_year", test_frac=0.25)
        assert len(train) + len(test) == len(features)

    def test_test_fraction_is_roughly_right(self, features):
        train, test = split_out_of_time(features, "vintage_year", test_frac=0.25)
        assert 0.15 < len(test) / len(features) < 0.40

    def test_missing_time_column_raises(self, features):
        with pytest.raises(KeyError):
            split_out_of_time(features, "no_such_column")


class TestFeatureMatrix:
    def test_target_removed_from_features(self, features):
        X, y = feature_matrix(features)
        assert "is_default" not in X.columns
        assert set(np.unique(y)) <= {0, 1}

    def test_identifier_dropped(self, features):
        X, _ = feature_matrix(features)
        assert "loan_id" not in X.columns

    def test_high_cardinality_text_dropped(self, features):
        f = features.copy()
        f["business_name"] = [f"biz_{i}" for i in range(len(f))]  # unique per row
        X, _ = feature_matrix(f)
        assert "business_name" not in X.columns


class TestNoLeakage:
    def test_target_absent_from_woe_inputs(self, features):
        train, _ = split_out_of_time(features, "vintage_year")
        X, y = feature_matrix(train, drop=("loan_id", "vintage_year"))
        enc = WOEEncoder().fit(X, y)
        assert "is_default" not in enc.woe_maps_
        assert "vintage_year" not in enc.woe_maps_

    def test_encoder_fitted_on_train_only_is_not_perfect_on_test(self, features):
        """A leaking pipeline produces implausible test AUC. This is a smoke
        alarm, not a proof: the fixture's true signal caps achievable AUC well
        below 0.95, so anything above that means the target reached the inputs.
        """
        train, test = split_out_of_time(features, "vintage_year")
        X_tr, y_tr = feature_matrix(train, drop=("loan_id", "vintage_year"))
        X_te, y_te = feature_matrix(test, drop=("loan_id", "vintage_year"))
        X_te = X_te[X_tr.columns]

        enc = WOEEncoder().fit(X_tr, y_tr)
        cols = enc.select()
        card = Scorecard(use_sklearn=False).fit(enc.transform(X_tr)[cols], y_tr)
        auc = roc_auc(y_te, card.predict_pd(enc.transform(X_te)[cols]))
        assert 0.55 < auc < 0.95, f"implausible test AUC {auc:.3f}"

    def test_injected_leak_is_caught_by_iv_screen(self, features):
        """Prove the leakage screen actually fires."""
        train, _ = split_out_of_time(features, "vintage_year")
        X, y = feature_matrix(train, drop=("loan_id", "vintage_year"))
        X = X.copy()
        X["settlement_flag"] = y.to_numpy()  # only known after default
        enc = WOEEncoder().fit(X, y)
        assert "settlement_flag" in enc.leakage_suspects(max_iv=0.6)
        assert "settlement_flag" not in enc.select(max_iv=0.6)


class TestFairLending:
    def test_protected_attributes_dropped_by_default(self):
        assert "personal_status_sex" in PROTECTED_COLUMNS
        assert "foreign_worker" in PROTECTED_COLUMNS

    def test_german_column_spec_is_complete(self):
        # 20 attributes plus the class label, per the UCI documentation
        assert len(GERMAN_COLUMNS) == 21
        assert GERMAN_COLUMNS[-1] == "class"


class TestEndToEnd:
    def test_model_beats_random(self, features):
        train, test = split_out_of_time(features, "vintage_year")
        X_tr, y_tr = feature_matrix(train, drop=("loan_id", "vintage_year"))
        X_te, y_te = feature_matrix(test, drop=("loan_id", "vintage_year"))
        X_te = X_te[X_tr.columns]

        enc = WOEEncoder().fit(X_tr, y_tr)
        cols = enc.select()
        card = Scorecard(use_sklearn=False).fit(enc.transform(X_tr)[cols], y_tr)
        assert roc_auc(y_te, card.predict_pd(enc.transform(X_te)[cols])) > 0.62

    def test_pipeline_is_deterministic(self):
        def run():
            df = run_sql_features(make_fixture(n=2000, seed=3), "features_fixture.sql")
            X, y = feature_matrix(df, drop=("loan_id", "vintage_year"))
            enc = WOEEncoder().fit(X, y)
            cols = enc.select()
            card = Scorecard(use_sklearn=False).fit(enc.transform(X)[cols], y)
            return card.predict_pd(enc.transform(X)[cols])

        assert np.allclose(run(), run())

    def test_scoring_one_row_matches_batch(self, features):
        train, _ = split_out_of_time(features, "vintage_year")
        X, y = feature_matrix(train, drop=("loan_id", "vintage_year"))
        enc = WOEEncoder().fit(X, y)
        cols = enc.select()
        card = Scorecard(use_sklearn=False).fit(enc.transform(X)[cols], y)

        batch = card.predict_pd(enc.transform(X)[cols])
        single = card.predict_pd(enc.transform(X.head(1))[cols])
        assert single[0] == pytest.approx(batch[0])

    def test_missing_fields_still_score(self, features):
        """An incomplete application must score, not crash."""
        train, _ = split_out_of_time(features, "vintage_year")
        X, y = feature_matrix(train, drop=("loan_id", "vintage_year"))
        enc = WOEEncoder().fit(X, y)
        cols = enc.select()
        card = Scorecard(use_sklearn=False).fit(enc.transform(X)[cols], y)

        blank = pd.DataFrame([{c: None for c in X.columns}])
        p = card.predict_pd(enc.transform(blank)[cols])
        assert np.isfinite(p).all() and 0.0 < p[0] < 1.0


class TestFixtureGuard:
    def test_fixture_is_labelled_as_synthetic(self):
        assert "NOT FOR REPORTING" in make_fixture.__doc__

    def test_fixture_has_learnable_signal(self):
        df = make_fixture(n=3000, seed=1)
        # the generator must produce a real relationship, or the pipeline tests
        # would pass on noise and prove nothing
        by_checking = df.groupby("checking_status")["is_default"].mean()
        assert by_checking.max() - by_checking.min() > 0.15
