"""Summarise a training run in prose, using only what the run actually measured.

    python scripts/report_metrics.py --artifacts artifacts

Reads artifacts/metrics.json and describes the run in sentences, so that a
write-up, a slide or a commit message quotes the run rather than someone's memory
of it.

Every statement printed here is conditional on what the run actually did, which is
the entire point of the script. An earlier version got this wrong: it hardcoded "on
an out-of-time holdout" and "with runs tracked in MLflow" regardless of the truth.
On the German dataset - the one most people will run, because it needs no Kaggle
account - the split is random rather than out-of-time, and MLflow logging is skipped
unless the package is installed. The tool built to keep descriptions honest was
itself producing two false ones. It now asserts nothing it cannot see evidence of in
metrics.json, and closes with a ledger of what the run leaves unestablished.

It also refuses outright for the synthetic fixture. Those numbers are properties of
the random generator in src/data.py, not of a loan book, and describing them as
model performance would be meaningless.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

WIDTH = 78

HEADER = """
MEASURED RESULTS - {dataset} dataset, {split}
{rule}

  {dataset_label}
  {n_rows_label} loans, {train_n} train / {test_n} test
  Environment: {environment}

Findings (every number below came from this run):
"""

ARTIFACT_NOTE = """
Full diagnostics sit next to metrics.json: bins.csv (every WOE bin), iv.csv,
coefficients.csv, calibration.csv (decile calibration), approval_curve.csv
(bad rate and expected profit by approval rate), stability.json (PSI).
"""


def fmt_pct(x: float) -> str:
    return f"{100 * float(x):.1f}%"


def wrap(text: str, marker: str = "-") -> str:
    """One long sentence in, one wrapped bullet out.

    The alternative - placing line breaks by hand inside the f-strings - leaves
    the paragraph ragged as soon as a number changes width, and every number here
    is interpolated. Composing the sentence first and wrapping it afterwards keeps
    the two concerns apart.
    """
    return textwrap.fill(
        " ".join(text.split()),
        width=WIDTH,
        initial_indent=f"  {marker} ",
        subsequent_indent="    ",
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Summarise a real training run from its measured metrics."
    )
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument(
        "--force",
        action="store_true",
        help="Emit a summary even for the synthetic fixture. The numbers are "
             "properties of a random generator, not results; do not quote them.",
    )
    args = ap.parse_args()

    path = Path(args.artifacts) / "metrics.json"
    if not path.exists():
        print(f"{path} not found - run `python -m src.train` first", file=sys.stderr)
        return 1

    m = json.loads(path.read_text(encoding="utf-8"))

    if m.get("dataset") == "fixture" and not args.force:
        print(
            "REFUSING to summarise the synthetic fixture as a result.\n\n"
            "The metrics in this artifacts directory were produced by the random\n"
            "generator in src/data.py:make_fixture, not by a real loan book. They\n"
            "describe code that works, not a measurement of anything.\n\n"
            "Run the pipeline on real data first:\n"
            "  python -m src.train --dataset german --data data/german.data\n"
            "  python -m src.train --dataset sba    --data data/SBAnational.csv\n",
            file=sys.stderr,
        )
        return 2

    labels = {
        "german": "UCI German Credit",
        "sba": "U.S. Small Business Administration national loan data, 1987-2014",
        "fixture": "SYNTHETIC FIXTURE - NOT A RESULT",
    }

    # ---- what this run can actually support -------------------------------
    oot = bool(m.get("out_of_time_split"))
    pit = list(m.get("point_in_time_features") or [])
    challenger = bool(m.get("challenger_trained"))
    tracked = bool(m.get("mlflow_logged"))
    sk = bool(m.get("sklearn_available"))
    dropped = list(m.get("drift_dropped") or [])

    n = m.get("test_n", 0) + 0
    n_rows = m.get("n_rows_total", None)
    n_rows_label = f"{n_rows:,}" if n_rows else f"{n:,}+"
    holdout = "an out-of-time holdout" if oot else "a random 25% holdout"
    nan = float("nan")

    environment = " · ".join([
        "logistic fit: scikit-learn" if sk else "logistic fit: numpy IRLS fallback",
        "challenger: gradient boosting" if challenger else "challenger: skipped",
        "MLflow: logged" if tracked else "MLflow: not logged",
    ])

    findings = [
        f"Discrimination on {holdout}: {m.get('test_gini', nan):.3f} Gini, "
        f"{m.get('test_ks', nan):.3f} KS, {m.get('test_auc', nan):.3f} AUC. "
        f"Calibration: Brier {m.get('test_brier', nan):.4f}. The same model scored "
        f"{m.get('train_gini', nan):.3f} Gini in training, so the holdout costs "
        f"{m.get('train_gini', 0) - m.get('test_gini', 0):.3f}."
    ]

    if pit:
        findings.append(
            "Features are computed in SQL with CTEs and window functions. The cohort "
            "default rates are point-in-time: each loan sees only strictly earlier "
            f"origination periods ({', '.join(pit)}), so no loan can contribute to "
            "its own feature."
        )
    else:
        findings.append(
            "Features are computed in SQL with CTEs and window functions, including "
            "peer-group comparisons that measure how unusual a loan is for its "
            "cohort. No point-in-time target-encoded feature survived into this "
            "model, so this run does not exercise that part of the pipeline - the "
            "code implements it, this dataset did not use it. Try --dataset sba."
        )

    findings.append(
        f"Selection reduced {m.get('n_features_considered', '?')} candidates to "
        f"{m.get('n_features_selected', '?')}: Information Value screening, then a "
        "stability screen computed inside the training window, early half against "
        f"late half. {len(dropped)} were dropped as already drifting"
        + (f": {', '.join(dropped)}." if dropped else ".")
    )

    findings.append(
        "Translated into an underwriting decision: at a 70% approval rate the "
        f"portfolio bad rate falls from {fmt_pct(m.get('baseline_bad_rate', nan))} to "
        f"{fmt_pct(m.get('bad_rate_at_70pct_approval', nan))}, a "
        f"{100 * m.get('bad_rate_reduction_at_70pct', 0):.1f} percentage-point "
        "reduction. Expected profit peaks earlier than that, at "
        f"{fmt_pct(m.get('profit_max_approval_rate', nan))} approval and "
        f"{fmt_pct(m.get('profit_max_bad_rate', nan))} bad rate, a cutoff PD of "
        f"{m.get('profit_max_cutoff_pd', nan):.3f}."
    )

    findings.append(
        "Declines carry reason codes taken from per-feature score contributions "
        "(coefficient × WOE), which are exact in a linear scorecard rather than "
        "approximated."
    )

    findings.append(
        f"Stability: max feature PSI train vs test {m.get('max_feature_psi', nan):.3f}, "
        f"score PSI {m.get('score_psi_train_vs_test', nan):.3f}. Both are honest "
        "out-of-sample diagnostics, because the screen that chose the features never "
        "saw the test period."
    )

    if challenger and "challenger_gini_uplift" in m:
        findings.append(
            "A gradient-boosting challenger trained on identical inputs added "
            f"{m['challenger_gini_uplift']:+.3f} Gini, so the interpretable model was "
            "kept as champion."
        )

    # ---- the ledger: what this run leaves open -----------------------------
    open_questions = []
    if not oot:
        open_questions.append(
            "Out-of-time validation. This run split randomly because the dataset "
            "carries no origination date, so the holdout says nothing about how the "
            "model behaves on later vintages. --dataset sba has dates."
        )
    if not pit:
        open_questions.append(
            "Point-in-time correctness of the target encoding. No such feature is in "
            "this model, so the guard was never exercised on this data."
        )
    if not challenger:
        open_questions.append(
            "The cost of the linear constraint. scikit-learn was absent, so the "
            "gradient-boosting challenger never trained and there is nothing to "
            "compare the scorecard against."
        )
    if not tracked:
        open_questions.append(
            "A tracked experiment record. MLflow was not importable, or --no-mlflow "
            "was passed, so this run exists only as files on disk."
        )
    open_questions.append(
        "Unit economics. The expected-profit curve uses an assumed loss-to-margin "
        "ratio rather than real recoveries, and there is no LGD or EAD model behind "
        "it. Replace the assumption before quoting a currency figure."
    )
    open_questions.append(
        "Reject inference. The model is fitted on approved loans only and inherits "
        "whatever selection the original underwriting applied."
    )

    caveats = []
    if m.get("max_feature_psi", 0) > 0.25:
        caveats.append(
            f"CAUTION: max feature PSI is {m['max_feature_psi']:.2f}. Something is "
            "still drifting - investigate before quoting stability."
        )
    if m.get("leakage_flagged"):
        caveats.append(
            f"CAUTION: features flagged for possible leakage: {m['leakage_flagged']}. "
            "Confirm these are legitimately available at decision time."
        )
    if m.get("FIXTURE_DO_NOT_REPORT"):
        caveats.append(
            "*** THESE ARE SYNTHETIC-FIXTURE NUMBERS. --force was used. NOTHING "
            "HERE IS REPORTABLE. ***"
        )

    print(
        HEADER.format(
            dataset=m.get("dataset", "?"),
            dataset_label=labels.get(m.get("dataset"), m.get("dataset")),
            split=m.get("split", "?"),
            rule="=" * (WIDTH - 10),
            n_rows_label=n_rows_label,
            train_n=f"{m.get('train_n', 0):,}",
            test_n=f"{m.get('test_n', 0):,}",
            environment=environment,
        )
    )
    print("\n\n".join(wrap(f) for f in findings))
    print("\nNot established by this run:")
    print("\n".join(wrap(q, marker="x") for q in open_questions))
    for c in caveats:
        print("\n" + textwrap.fill(" ".join(c.split()), width=WIDTH))
    print(ARTIFACT_NOTE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
