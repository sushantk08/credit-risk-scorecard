"""Tests for the code paths that only run on real datasets.

The fixture pipeline was well covered and these were not, which is the wrong way
round: `features_sba.sql` is the file behind the run actually worth reporting, and it
had no test at all. Neither did `load_german`, `load_sba`, or the
serving layer.

Everything here builds a tiny in-memory dataset in the real wire format rather
than downloading anything, so the suite still runs with no network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import (
    GERMAN_COLUMNS,
    PROTECTED_COLUMNS,
    SBA_LEAKAGE_COLUMNS,
    load_german,
    load_sba,
)
from src.features import run_sql_features


# --------------------------------------------------------------------------
# German Credit: the loader, and the fair-lending drop that actually matters
# --------------------------------------------------------------------------

GERMAN_QUAL = {
    1: "A11", 3: "A32", 4: "A43", 6: "A61", 7: "A73", 9: "A93",
    10: "A101", 12: "A121", 14: "A143", 15: "A152", 17: "A173",
    19: "A192", 20: "A201",
}
GERMAN_NUM = {2: "12", 5: "1500", 8: "2", 11: "2", 13: "35", 16: "1", 18: "1"}


def _german_line(label: str) -> str:
    fields = [GERMAN_QUAL.get(i) or GERMAN_NUM[i] for i in range(1, 21)]
    return " ".join(fields + [label])


@pytest.fixture
def german_file(tmp_path):
    """Ten rows in the exact space-separated UCI wire format."""
    p = tmp_path / "german.data"
    lines = [_german_line("1" if i % 2 else "2") for i in range(10)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


class TestGermanLoader:
    def test_parses_wire_format(self, german_file):
        df = load_german(str(german_file))
        assert len(df) == 10
        assert "is_default" in df.columns

    def test_class_2_becomes_default(self, german_file):
        df = load_german(str(german_file))
        # labels alternate 1,2,1,2... starting with "2" at i=0
        assert set(np.unique(df["is_default"])) == {0, 1}
        assert df["is_default"].sum() == 5

    def test_protected_attributes_actually_dropped(self, german_file):
        """The real fair-lending assertion.

        The previous version of this test asserted that a name was present in
        the PROTECTED_COLUMNS list - a membership check on a literal, which
        keeps passing even if the loader stops dropping anything. This calls the
        loader and inspects what comes back.
        """
        df = load_german(str(german_file))
        for col in PROTECTED_COLUMNS:
            assert col not in df.columns, f"{col} must not reach the model"

    def test_protected_attributes_retrievable_for_disparate_impact(self, german_file):
        # they must remain *obtainable* on request, or fairness testing is
        # impossible - they just must never be model inputs
        df = load_german(str(german_file), drop_protected=False)
        for col in PROTECTED_COLUMNS:
            assert col in df.columns

    def test_column_spec_matches_uci_documentation(self):
        assert len(GERMAN_COLUMNS) == 21
        assert GERMAN_COLUMNS[-1] == "class"


# --------------------------------------------------------------------------
# SBA: the loader's leakage drop, and the SQL nobody was testing
# --------------------------------------------------------------------------


def _sba_frame(n_per_cell=250, years=(2001, 2002, 2003), sectors=("44", "72")):
    """A frame carrying every column features_sba.sql references.

    Writing this is what revealed the SQL had never actually executed: it
    selects BankState, FranchiseCode, CreateJob and RetainedJob, none of which
    were exercised anywhere. An untested SQL file with a syntax-valid body still
    fails at runtime on the first missing column.

    n_per_cell is 250 and that number is load-bearing. features_sba.sql
    suppresses a prior default rate when fewer than 200 earlier loans back it,
    which is correct behaviour - a rate computed from thirty loans is noise. But
    with the original 60 rows per cell, every cohort fell under the threshold,
    every prior rate came back NULL, and the point-in-time test below skipped all
    of its own comparisons and passed without asserting anything. At 250 the
    second and third vintages clear the threshold and the assertions actually
    run. scripts/mutate.py is what caught this: the leakage mutant survived.
    """
    rows = []
    rng = np.random.default_rng(11)
    for year in years:
        for sector in sectors:
            for _ in range(n_per_cell):
                gross = float(rng.integers(20_000, 500_000))
                rows.append(
                    {
                        "ApprovalDate": f"{year}-06-15",
                        "NAICS": int(sector + "1110"),
                        "State": "CA",
                        "BankState": "NY",
                        "GrAppv": gross,
                        # the SBA guarantees a fraction of the gross approval,
                        # so this must be derived from it, not drawn separately
                        "SBA_Appv": round(gross * float(rng.uniform(0.5, 0.9)), 2),
                        "NoEmp": int(rng.integers(1, 50)),
                        "Term": int(rng.integers(12, 240)),
                        "NewExist": int(rng.integers(1, 3)),
                        "UrbanRural": int(rng.integers(0, 3)),
                        "FranchiseCode": int(rng.choice([0, 1, 77777])),
                        "CreateJob": int(rng.integers(0, 10)),
                        "RetainedJob": int(rng.integers(0, 10)),
                        "RevLineCr": "N",
                        "LowDoc": "N",
                        # sector 72 defaults far more often, and 2003 is worse
                        "MIS_Status": (
                            "CHGOFF"
                            if rng.random() < (0.45 if sector == "72" else 0.10)
                            + (0.2 if year == 2003 else 0.0)
                            else "P I F"
                        ),
                        "ChgOffDate": "2005-01-01",
                        "ChgOffPrinGr": 1000.0,
                        "BalanceGross": 0.0,
                        "DisbursementGross": 100_000.0,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture
def sba_file(tmp_path):
    p = tmp_path / "SBAnational.csv"
    _sba_frame().to_csv(p, index=False)
    return p


@pytest.fixture
def sba_features(sba_file):
    df = load_sba(str(sba_file))
    df = df.rename(columns={"State": "state"})
    return run_sql_features(df, "features_sba.sql")


class TestSBALoader:
    def test_post_origination_columns_dropped(self, sba_file):
        """ChgOffDate and friends are known only after default. If they survive
        the loader the model is perfect in backtest and worthless live."""
        df = load_sba(str(sba_file))
        for col in SBA_LEAKAGE_COLUMNS:
            assert col not in df.columns, f"{col} is post-origination and must be dropped"

    def test_target_derived_from_status(self, sba_file):
        df = load_sba(str(sba_file))
        assert set(np.unique(df["is_default"])) <= {0, 1}
        assert 0.0 < df["is_default"].mean() < 1.0

    def test_naics_sector_is_first_two_digits(self, sba_file):
        df = load_sba(str(sba_file))
        assert set(df["naics_sector"].unique()) == {"44", "72"}

    def test_approval_year_extracted(self, sba_file):
        df = load_sba(str(sba_file))
        assert set(df["approval_year"].unique()) == {2001, 2002, 2003}

    def test_guaranteed_share_is_a_ratio(self, sba_file):
        df = load_sba(str(sba_file))
        share = df["guaranteed_share"].dropna()
        assert (share > 0).all()
        assert (share <= 1.0).all(), "the guarantee cannot exceed the gross approval"


class TestSBASQLPointInTime:
    """The same leakage invariant as the fixture test, on the SQL that a real
    run would use. Previously `features_sba.sql` had no coverage whatsoever."""

    def test_sector_prior_excludes_own_cohort(self, sba_features):
        f = sba_features
        cells = f.groupby(["naics_sector", "approval_year"], as_index=False).agg(
            bads=("is_default", "sum"), n=("is_default", "size")
        )
        checked = 0
        for sector, grp in cells.groupby("naics_sector"):
            grp = grp.sort_values("approval_year")
            for i, row in enumerate(grp.itertuples()):
                earlier = grp.iloc[:i]
                exp_n = int(earlier["n"].sum())
                exp_bads = int(earlier["bads"].sum())
                mask = (f["naics_sector"] == sector) & (
                    f["approval_year"] == row.approval_year
                )
                got = f.loc[mask, "sector_prior_default_rate"].iloc[0]
                if exp_n < 200:  # the SQL suppresses thin history
                    assert pd.isna(got), (
                        f"{sector}/{row.approval_year}: only {exp_n} prior loans, "
                        "so the rate should be suppressed, not reported"
                    )
                    continue
                assert float(got) == pytest.approx(exp_bads / exp_n, abs=1e-5), (
                    f"{sector}/{row.approval_year}: sector prior rate is including "
                    "the current cohort"
                )
                checked += 1

        # The guard that makes this test mean something.
        #
        # Every comparison above sits behind `if exp_n < 200: continue`, and with
        # a smaller fixture every cohort fell under that threshold - the loop ran,
        # skipped all four comparisons, and the test passed green while asserting
        # nothing. A mutation run caught it. A test whose assertions are all
        # conditional needs to state how many it expects to reach.
        assert checked >= 4, (
            f"only {checked} cohorts were actually compared; the fixture is too "
            "small to exercise the point-in-time frame, so this test proves nothing"
        )

    def test_earliest_year_has_no_sector_history(self, sba_features):
        first = sba_features["approval_year"].min()
        got = sba_features.loc[
            sba_features["approval_year"] == first, "sector_prior_default_rate"
        ]
        assert got.isna().all()

    def test_prior_rate_is_populated_at_all(self, sba_features):
        """A blunt companion to the test above.

        If the suppression threshold or the fixture size drifts so that every
        prior rate is NULL again, the leakage test degrades to a no-op. This one
        fails immediately and unconditionally in that case.
        """
        rates = sba_features["sector_prior_default_rate"]
        assert rates.notna().any(), (
            "no sector prior rate was computed at all - the feature is dead"
        )
        assert rates.isna().any(), (
            "every cohort has a prior rate, so the earliest vintage is being "
            "given history it cannot have"
        )

    def test_row_count_preserved(self, sba_file, sba_features):
        assert len(sba_features) == len(load_sba(str(sba_file)))

    def test_prior_rate_constant_within_cohort(self, sba_features):
        counts = sba_features.groupby(["naics_sector", "approval_year"])[
            "sector_prior_default_rate"
        ].nunique(dropna=False)
        assert (counts <= 1).all()
