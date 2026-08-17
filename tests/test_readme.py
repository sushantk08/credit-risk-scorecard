"""The README's numbers, checked against a real run.

The Results table in README.md drifted from the code twice. The first time it was
stale digits after a change to the drift screen. The second time the README stated
that `amount_vs_peer` survived the screen while the screen was in fact dropping it
— a claim written from reasoning about what the change ought to have done rather
than from reading what it did. Both times an outside reader found it, which means
the project had no mechanism for noticing that a published number had gone false.

This is that mechanism. It trains on the fixture, regenerates every quoted figure
from the resulting metrics.json, and fails if README.md disagrees. The last test in
the file is a positive control: it corrupts a copy of the README and requires the
checker to complain, because a verifier that silently matches nothing is worse than
no verifier at all - it converts an unchecked claim into an apparently checked one.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

from src.data import make_fixture
from src.features import run_sql_features

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"

_spec = importlib.util.spec_from_file_location(
    "readme_claims", ROOT / "scripts" / "readme_claims.py"
)
claims = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(claims)

_CACHE: dict = {}


def measured() -> tuple[dict, dict]:
    """Train once per process and reuse it.

    Deliberately a module-level cache rather than a session-scoped fixture: the
    bundled runner in scripts/selftest.py ignores fixture scope, so a scoped
    fixture would silently retrain for every test in this file.
    """
    if "metrics" not in _CACHE:
        out = Path(tempfile.mkdtemp(prefix="readme-claims-")) / "artifacts"
        r = subprocess.run(
            [sys.executable, "-m", "src.train", "--dataset", "fixture",
             "--no-mlflow", "--out", str(out)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr[-2000:]
        m, s = claims.load(out)
        _CACHE["metrics"], _CACHE["stability"] = m, s
    return _CACHE["metrics"], _CACHE["stability"]


class TestReadmeMatchesTheCode:
    def test_every_quoted_number_matches_a_fresh_run(self):
        m, s = measured()
        failures = claims.check(README.read_text(encoding="utf-8"), m, s)
        assert not failures, (
            "README.md quotes numbers this run did not produce:\n\n"
            + "\n".join(failures)
            + "\n\nRegenerate with: python scripts/readme_claims.py --print-table"
        )

    def test_the_table_is_one_contiguous_block_in_the_right_order(self):
        """Row-by-row presence is not enough. A table whose rows are all present
        but reordered, or split by an edit, still misleads the reader about which
        value belongs to which metric."""
        m, _ = measured()
        assert claims.render_table(m) in README.read_text(encoding="utf-8")

    def test_fixture_shape_is_read_from_the_generator(self):
        """The README says how big the fixture is and which seed it uses. Both
        come from make_fixture's own defaults, so changing the generator changes
        the expectation instead of quietly invalidating the sentence."""
        n_rows, seed = claims.fixture_shape()
        m, _ = measured()
        assert m["n_rows_total"] == n_rows
        assert f"({n_rows:,} rows, seed {seed})" in README.read_text(encoding="utf-8")


class TestTheClaimBehindTheProse:
    def test_earliest_vintage_has_no_peer_ratio(self):
        """The README explains `amount_vs_peer` being dropped by the structural
        fact that the earliest vintage has no earlier peers to average, so the
        ratio is NULL for all of it. That explanation is only honest if the SQL
        behaves that way, so it is asserted rather than described."""
        feats = run_sql_features(make_fixture(), "features_fixture.sql")
        by_vintage = feats.groupby("vintage_year")["amount_vs_peer"]
        missing = by_vintage.apply(lambda s: s.isna().mean())
        first, rest = missing.index.min(), missing.index[1:]

        assert missing.loc[first] == 1.0, (
            "the earliest vintage must have no peer ratio at all - if it does, "
            "the peer average is reaching backwards into nothing or forwards "
            "into the future"
        )
        assert (missing.loc[rest] < 0.5).all(), (
            "later vintages must mostly have a peer ratio, or the feature is "
            "missing for reasons beyond the unpeered first cohort"
        )

    def test_the_dropped_features_are_the_ones_the_readme_names(self):
        m, s = measured()
        assert set(m["drift_dropped"]) == set(s["dropped"])
        text = README.read_text(encoding="utf-8")
        for name in m["drift_dropped"]:
            assert f"`{name}`" in text, f"{name} is dropped but never named"


class TestTheCheckerItself:
    """A guard that cannot fail is not a guard."""

    def test_a_stale_table_number_is_caught(self):
        m, s = measured()
        text = README.read_text(encoding="utf-8")
        row = f"| test KS | {m['test_ks']:.3f} |"
        assert row in text
        corrupted = text.replace(row, "| test KS | 0.999 |")
        failures = claims.check(corrupted, m, s)
        assert any("test KS" in f for f in failures)

    def test_a_stale_prose_number_is_caught(self):
        m, s = measured()
        text = README.read_text(encoding="utf-8")
        gap = f"{m['train_gini']:.3f} → {m['test_gini']:.3f}"
        corrupted = text.replace(gap, "0.900 → 0.899")
        assert claims.check(corrupted, m, s)

    def test_a_dropped_feature_going_unmentioned_is_caught(self):
        m, s = measured()
        text = README.read_text(encoding="utf-8")
        corrupted = text.replace("`amount_vs_peer`", "`some_other_feature`")
        failures = claims.check(corrupted, m, s)
        assert any("amount_vs_peer" in f for f in failures)

    def test_all_failures_are_reported_not_just_the_first(self):
        """A checker that stops at the first mismatch invites a partial fix and a
        second surprise."""
        m, s = measured()
        text = README.read_text(encoding="utf-8")
        corrupted = (text
                     .replace(f"| test KS | {m['test_ks']:.3f} |", "| test KS | 0.9 |")
                     .replace(f"| test AUC | {m['test_auc']:.3f} |", "| test AUC | 0.9 |"))
        assert len(claims.check(corrupted, m, s)) >= 2

    def test_the_article_helper_reads_numbers_aloud_correctly(self):
        """"an 11.5% bad rate", not "a 11.5%". The sentence is generated, so the
        article has to be derived from the figure."""
        assert claims.article("11.5%") == "an"
        assert claims.article("8.2%") == "an"
        assert claims.article("18%") == "an"
        assert claims.article("80.0%") == "an"
        assert claims.article("12.0%") == "a"
        assert claims.article("55.0%") == "a"
        assert claims.article("100.0%") == "a"


class TestReadmeFramesFixtureNumbersHonestly:
    def test_readme_does_not_quote_fixture_numbers_as_results(self):
        """Every number in the table is a fixture number, and the section has to
        keep saying so - the guard elsewhere in the project refuses to print
        these from the CLI, which would be pointless if the README published them
        as results anyway."""
        text = README.read_text(encoding="utf-8")
        head = text.split("## Results", 1)[1][:1200]
        assert "fixture numbers are not results" in head
        assert "| metric | fixture value |" in text


def test_the_generated_table_is_stable_across_two_runs():
    """The fixture is seeded, so two runs must produce identical rows. If they do
    not, every number in the README is unreproducible and the table should not
    exist at all."""
    m, _ = measured()
    out = Path(tempfile.mkdtemp(prefix="readme-claims-2-")) / "artifacts"
    subprocess.run(
        [sys.executable, "-m", "src.train", "--dataset", "fixture",
         "--no-mlflow", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    again, _ = claims.load(out)
    assert claims.render_table(m) == claims.render_table(again)
