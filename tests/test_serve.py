"""Tests for the serving layer and the training pipeline's guard rails.

Neither was covered before. `src/serve.py` held the `refer` routing - the one
piece of genuine credit judgement in the service - and no test touched it. The
suite covered binning and metrics and did not go near serving, so the headline
test count was describing coverage the service did not have.

These tests do not need FastAPI. ModelBundle.score is deliberately separate from
the HTTP layer, so the decision logic is testable without a server.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.data import make_fixture
from src.features import feature_matrix, run_sql_features, split_out_of_time
from src.scorecard import Scorecard
from src.serve import ModelBundle
from src.woe import WOEEncoder

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def bundle_path(tmp_path):
    """A real trained bundle, written in the same shape src/train.py writes."""
    feats = run_sql_features(make_fixture(n=2500, seed=5), "features_fixture.sql")
    train, _ = split_out_of_time(feats, "vintage_year")
    X, y = feature_matrix(train, drop=("loan_id", "vintage_year"))
    enc = WOEEncoder().fit(X, y)
    cols = enc.select()
    card = Scorecard(use_sklearn=False).fit(enc.transform(X)[cols], y)

    p = tmp_path / "model.pkl"
    with open(p, "wb") as fh:
        pickle.dump(
            {
                "encoder": enc,
                "scorecard": card,
                "features": cols,
                "cutoff_pd": 0.17,
                "dataset": "fixture",
                "is_fixture": True,
            },
            fh,
        )
    return p


@pytest.fixture
def bundle(bundle_path):
    return ModelBundle(bundle_path).load()


class TestBundleLoad:
    def test_missing_model_raises_clearly(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ModelBundle(tmp_path / "nope.pkl").load()

    def test_cutoff_comes_from_the_bundle(self, bundle):
        """The cutoff must be the one training chose, not a constant in the
        serving code. The expected-profit curve is pointless otherwise."""
        assert bundle.cutoff_pd == 0.17

    def test_fixture_provenance_is_carried(self, bundle):
        assert bundle.is_fixture is True
        assert bundle.dataset == "fixture"


class TestScoring:
    def test_returns_a_probability_and_a_score(self, bundle):
        out = bundle.score({})
        assert 0.0 < out["probability_of_default"] < 1.0
        assert np.isfinite(out["score_points"])

    def test_reason_codes_are_returned(self, bundle):
        row = {c: None for c in bundle.raw_columns}
        out = bundle.score(row)
        assert len(out["reason_codes"]) > 0

    def test_blank_application_is_referred_not_approved(self, bundle):
        """Absence of information is not evidence of creditworthiness.

        An application with every field blank maps to near-neutral WOE bins and
        so scores near the portfolio base rate. That can land under the cutoff,
        and approving on it would treat absence of information as evidence of
        creditworthiness. It must be referred instead.
        """
        blank = {c: None for c in bundle.raw_columns}
        out = bundle.score(blank)
        assert out["missing_fraction"] == 1.0
        assert out["decision"] == "refer"

    def test_complete_application_is_not_referred(self, bundle):
        feats = run_sql_features(make_fixture(n=400, seed=9), "features_fixture.sql")
        payload = {
            c: feats.iloc[0][c] for c in bundle.raw_columns if c in feats.columns
        }
        out = bundle.score(payload)
        assert out["decision"] in {"approve", "decline"}
        assert out["missing_fraction"] < 0.5

    def test_explicit_cutoff_overrides_the_default(self, bundle):
        feats = run_sql_features(make_fixture(n=400, seed=9), "features_fixture.sql")
        payload = {
            c: feats.iloc[0][c] for c in bundle.raw_columns if c in feats.columns
        }
        assert bundle.score(payload, cutoff_pd=0.0)["decision"] == "decline"
        assert bundle.score(payload, cutoff_pd=1.0)["decision"] == "approve"

    def test_unknown_fields_are_reported_not_silently_dropped(self, bundle):
        out = bundle.score({"not_a_real_feature": 1})
        assert "not_a_real_feature" in out["fields_ignored"]

    def test_decision_is_one_of_three_values(self, bundle):
        assert bundle.score({})["decision"] in {"approve", "decline", "refer"}


class TestTrainingGuardRails:
    """The fixture guard is the thing standing between a synthetic run and a
    fabricated published claim, so it gets tested rather than trusted."""

    def test_fixture_run_is_stamped_and_reporter_refuses(self, tmp_path):
        out = tmp_path / "arts"
        r = subprocess.run(
            [sys.executable, "-m", "src.train", "--dataset", "fixture",
             "--no-mlflow", "--out", str(out)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr[-2000:]

        m = json.loads((out / "metrics.json").read_text())
        assert "FIXTURE_DO_NOT_REPORT" in m
        assert m["out_of_time_split"] is True
        assert "profit_max_cutoff_pd" in m

        # the metrics reporter must refuse these numbers
        r2 = subprocess.run(
            [sys.executable, "scripts/report_metrics.py", "--artifacts", str(out)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert r2.returncode == 2, "report_metrics must refuse synthetic metrics"
        assert "REFUSING" in r2.stderr

    def test_time_column_never_becomes_a_feature(self, tmp_path):
        out = tmp_path / "arts2"
        subprocess.run(
            [sys.executable, "-m", "src.train", "--dataset", "fixture",
             "--no-mlflow", "--out", str(out)],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        m = json.loads((out / "metrics.json").read_text())
        assert "vintage_year" not in m["features_selected"], (
            "the calendar column leaks the split itself into the model"
        )
