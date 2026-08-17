"""FastAPI scoring service.

    uvicorn src.serve:app --reload --port 8000

Endpoints
  GET  /health   liveness + which model is loaded
  GET  /model    features, coefficients, points scaling
  POST /score    score one application, return PD, points, decision, reasons

The response deliberately includes reason codes. A scoring service that returns
only a probability is not deployable in lending: when an application is
declined the lender generally has to be able to say why, so the explanation has
to come out of the same call that produced the decision.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# The pickle references src.woe / src.scorecard by module path, so the project
# root has to be importable regardless of the cwd uvicorn was launched from.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "artifacts" / "model.pkl"

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    HAVE_FASTAPI = True
except ImportError:  # pragma: no cover
    HAVE_FASTAPI = False


class ModelBundle:
    """Loads the pickle produced by src/train.py and scores applications."""

    def __init__(self, path: Path = MODEL_PATH):
        self.path = path
        self.loaded = False
        self.encoder = None
        self.scorecard = None
        self.features: list[str] = []
        self.raw_columns: list[str] = []
        # Overwritten at load() with the profit-maximising cutoff the training
        # run computed. The fallback only applies to a bundle written before
        # that was carried through.
        self.cutoff_pd: float = 0.20
        self.dataset: str | None = None
        self.is_fixture: bool = False

    def load(self) -> "ModelBundle":
        if not self.path.exists():
            raise FileNotFoundError(
                f"{self.path} not found - run `python -m src.train --dataset fixture` first"
            )
        with open(self.path, "rb") as fh:
            bundle = pickle.load(fh)
        self.encoder = bundle["encoder"]
        self.scorecard = bundle["scorecard"]
        self.features = bundle["features"]
        self.cutoff_pd = float(bundle.get("cutoff_pd", 0.20))
        self.dataset = bundle.get("dataset")
        self.is_fixture = bool(bundle.get("is_fixture", False))
        self.raw_columns = list(self.encoder.woe_maps_.keys())
        self.loaded = True
        return self

    def score(
        self,
        payload: dict[str, Any],
        cutoff_pd: float | None = None,
        max_missing_frac: float = 0.5,
    ) -> dict:
        # Default to the cutoff the expected-profit curve selected during
        # training. Passing an explicit value overrides it, which is what a
        # champion/challenger or policy test would do.
        if cutoff_pd is None:
            cutoff_pd = self.cutoff_pd
        # missing fields become NaN rather than an error: an incomplete
        # application is normal, and the WOE encoder has a bin for missing.
        row = {c: payload.get(c, None) for c in self.raw_columns}
        X_raw = pd.DataFrame([row])

        X_woe = self.encoder.transform(X_raw)[self.features]
        pd_hat = float(self.scorecard.predict_pd(X_woe)[0])
        points = float(self.scorecard.predict_points(X_woe)[0])
        reasons = self.scorecard.reason_codes(X_woe, top_n=4)[0]

        unknown = sorted(set(payload) - set(self.raw_columns))
        missing = sorted(c for c in self.raw_columns if payload.get(c) is None)
        missing_frac = len(missing) / max(len(self.raw_columns), 1)

        # An application with most fields blank scores at roughly the portfolio
        # base rate, because every missing value maps to a near-neutral WOE bin.
        # Returning "approve" on that basis would be wrong: the model has no
        # information, it is not expressing confidence. Route it to a human.
        if missing_frac > max_missing_frac:
            decision = "refer"
        elif pd_hat > cutoff_pd:
            decision = "decline"
        else:
            decision = "approve"

        return {
            "probability_of_default": round(pd_hat, 5),
            "score_points": round(points, 1),
            "decision": decision,
            "cutoff_pd": cutoff_pd,
            "reason_codes": reasons,
            "fields_ignored": unknown,
            "fields_missing": missing,
            "missing_fraction": round(missing_frac, 3),
        }


BUNDLE = ModelBundle()


if HAVE_FASTAPI:

    class ScoreRequest(BaseModel):
        application: dict[str, Any] = Field(
            ..., description="raw feature name -> value, as produced by the SQL feature layer"
        )
        cutoff_pd: float | None = Field(
            None, ge=0.0, le=1.0,
            description="Omit to use the profit-maximising cutoff chosen at training time.",
        )

    app = FastAPI(
        title="Credit Risk Scorecard",
        version="1.0.0",
        description="WOE + logistic scorecard with adverse-action reason codes.",
    )

    @app.on_event("startup")
    def _startup() -> None:
        try:
            BUNDLE.load()
        except FileNotFoundError as exc:  # serve /health so the container stays debuggable
            print(f"WARNING: {exc}")

    @app.get("/health")
    def health() -> dict:
        out = {
            "status": "ok" if BUNDLE.loaded else "model_not_loaded",
            "model_path": str(BUNDLE.path),
            "n_features": len(BUNDLE.features),
            "trained_on": BUNDLE.dataset,
            "cutoff_pd": round(BUNDLE.cutoff_pd, 5),
        }
        # A fixture-trained model must announce itself. Otherwise a demo of the
        # service looks identical whether it is backed by real data or by a
        # random generator.
        if BUNDLE.is_fixture:
            out["warning"] = (
                "Model was trained on the SYNTHETIC FIXTURE. Scores are not "
                "meaningful and must not be quoted as results."
            )
        return out

    @app.get("/model")
    def model_info() -> dict:
        if not BUNDLE.loaded:
            raise HTTPException(503, "model not loaded")
        return {
            "features": BUNDLE.features,
            "expected_input_columns": BUNDLE.raw_columns,
            "coefficients": BUNDLE.scorecard.coefficient_frame().to_dict("records"),
            "points_scaling": {
                "base_score": BUNDLE.scorecard.base_score,
                "base_odds": BUNDLE.scorecard.base_odds,
                "points_to_double_odds": BUNDLE.scorecard.pdo,
            },
            "backend": getattr(BUNDLE.scorecard, "backend_", "unknown"),
        }

    @app.post("/score")
    def score(req: ScoreRequest) -> dict:
        if not BUNDLE.loaded:
            raise HTTPException(503, "model not loaded - run training first")
        return BUNDLE.score(req.application, cutoff_pd=req.cutoff_pd)

else:  # pragma: no cover
    app = None

    def _missing() -> None:
        raise ImportError("fastapi and pydantic are required: pip install fastapi uvicorn")


if __name__ == "__main__":  # smoke test without a server
    import json

    b = ModelBundle().load()
    print(f"model loaded: {len(b.features)} features, backend={b.scorecard.backend_}")

    blank = {c: None for c in b.raw_columns}
    print("\nfully blank application (every field missing):")
    print(json.dumps(b.score(blank), indent=2, default=str))
