"""End-to-end training pipeline.

    python -m src.train --dataset fixture
    python -m src.train --dataset german --data data/german.data
    python -m src.train --dataset sba    --data data/SBAnational.csv

Stages: load -> SQL features -> out-of-time split -> WOE fit on TRAIN ONLY ->
IV selection -> scorecard fit -> challenger -> evaluate -> PSI -> artifacts.

The WOE encoder is fitted on the training period only and then applied to the
test period. Fitting it on everything first is a subtle leak that inflates test
metrics, and it is easy to do by accident because the encoder does not touch
the target at transform time - only at fit time.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as data_mod
from src import metrics as M
from src.features import feature_matrix, run_sql_features, split_out_of_time
from src.scorecard import HAVE_SKLEARN, Scorecard
from src.woe import WOEEncoder

DATASETS = {
    "fixture": {"sql": "features_fixture.sql", "time_col": "vintage_year"},
    "german": {"sql": "features_german.sql", "time_col": None},
    "sba": {"sql": "features_sba.sql", "time_col": "approval_year"},
}


def load_dataset(name: str, path: str | None, nrows: int | None) -> pd.DataFrame:
    if name == "fixture":
        return data_mod.make_fixture()
    if path is None:
        raise SystemExit(f"--data is required for --dataset {name}")
    if name == "german":
        return data_mod.load_german(path)
    if name == "sba":
        return data_mod.load_sba(path, nrows=nrows)
    raise SystemExit(f"unknown dataset {name!r}")


def split(df: pd.DataFrame, time_col: str | None, seed: int):
    """Out-of-time split where a date exists; stratified random otherwise."""
    if time_col and time_col in df.columns:
        return split_out_of_time(df, time_col, test_frac=0.25), f"out-of-time on {time_col}"

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    cut = int(0.75 * len(df))
    train = df.iloc[idx[:cut]].reset_index(drop=True)
    test = df.iloc[idx[cut:]].reset_index(drop=True)
    return (train, test), "random 75/25 (dataset has no time column)"


def fit_challenger(X_tr, y_tr, X_te):
    """Gradient boosting on the same WOE inputs as the scorecard.

    Same inputs, different functional form, so the comparison isolates the cost
    of the linear constraint. If the tree model wins by a wide margin the
    binning is losing information; if it wins by very little, the interpretable
    model is the right one to ship.
    """
    if not HAVE_SKLEARN:
        return None, None
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.06, max_iter=300, l2_regularization=1.0, random_state=0
    )
    clf.fit(X_tr, y_tr)
    return clf, clf.predict_proba(X_te)[:, 1]


def stability_screen(X_woe: pd.DataFrame, time_values, max_psi: float):
    """Drop features whose distribution is already drifting inside training.

    Selecting on IV alone keeps features that are predictive in-sample and
    unusable going forward. The obvious check - PSI between train and test -
    would use the test period to choose features, so the screen is run
    *within* the training window instead: early half vs late half. Test-period
    PSI is then still an honest out-of-sample diagnostic.

    This catches two things that always appear in a time-split loan book:
    calendar features, which take values in the future that never occurred in
    the past, and cumulative history counts, which grow monotonically and so
    drift by construction.
    """
    if time_values is None:
        return [], {}
    t = np.asarray(time_values, dtype=float)
    mid = float(np.median(t))
    early, late = t < mid, t >= mid
    if early.sum() < 50 or late.sum() < 50:
        return [], {}

    drops, table = [], {}
    for c in X_woe.columns:
        v = X_woe[c].to_numpy()
        val = M.psi(v[early], v[late])
        table[c] = round(val, 4)
        if np.isfinite(val) and val > max_psi:
            drops.append(c)
    return drops, table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), default="fixture")
    ap.add_argument("--data", default=None, help="path to the raw file")
    ap.add_argument("--nrows", type=int, default=None, help="row cap (SBA is large)")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--min-iv", type=float, default=0.02)
    ap.add_argument("--max-iv", type=float, default=0.6)
    ap.add_argument("--max-psi", type=float, default=0.25,
                    help="in-train drift ceiling for a feature to be kept")
    ap.add_argument("--n-bins", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- load
    raw = load_dataset(args.dataset, args.data, args.nrows)
    print(f"loaded {len(raw):,} rows x {raw.shape[1]} cols")

    feats = run_sql_features(raw, cfg["sql"])
    print(f"SQL feature layer -> {feats.shape[1]} cols ({cfg['sql']})")

    (train_df, test_df), split_desc = split(feats, cfg["time_col"], args.seed)
    print(f"split: {split_desc}  train={len(train_df):,} test={len(test_df):,}")

    # The calendar column is never a model input. It takes values in the test
    # period that never occurred in training, so any weight fitted to it is
    # meaningless at score time - and it is retained only to drive the split.
    drop_cols = tuple(c for c in ("loan_id", cfg["time_col"]) if c)

    X_tr_raw, y_tr = feature_matrix(train_df, drop=drop_cols)
    X_te_raw, y_te = feature_matrix(test_df, drop=drop_cols)
    X_te_raw = X_te_raw[X_tr_raw.columns]

    print(f"default rate  train={y_tr.mean():.4f}  test={y_te.mean():.4f}")

    # ------------------------------------------------- WOE (train only!)
    enc = WOEEncoder(n_bins=args.n_bins).fit(X_tr_raw, y_tr)

    suspects = enc.leakage_suspects(max_iv=args.max_iv)
    if suspects:
        warnings.warn(
            "IV above %.2f - inspect for target leakage before trusting these: %s"
            % (args.max_iv, suspects)
        )

    selected = enc.select(min_iv=args.min_iv, max_iv=args.max_iv)
    if not selected:
        raise SystemExit("no features survived IV selection; lower --min-iv")

    X_tr_all = enc.transform(X_tr_raw)
    X_te_all = enc.transform(X_te_raw)

    # stability screen, computed inside the training window only
    time_vals = train_df[cfg["time_col"]] if cfg["time_col"] in train_df.columns else None
    unstable, psi_in_train = stability_screen(X_tr_all[selected], time_vals, args.max_psi)
    if unstable:
        print(f"dropped for in-train drift (PSI > {args.max_psi}): {unstable}")
    selected = [c for c in selected if c not in unstable]
    if not selected:
        raise SystemExit("every feature failed the stability screen; raise --max-psi")

    print(f"features: {len(X_tr_raw.columns)} considered -> {len(selected)} kept "
          f"({len(suspects)} leakage-flagged, {len(unstable)} drift-dropped)")

    X_tr = X_tr_all[selected]
    X_te = X_te_all[selected]

    # ---------------------------------------------------------- champion
    card = Scorecard(l2=1.0).fit(X_tr, y_tr)
    p_tr = card.predict_pd(X_tr)
    p_te = card.predict_pd(X_te)
    print(f"scorecard fitted via {card.backend_}")

    results = {}
    results.update(M.summarize(y_tr, p_tr, prefix="train_"))
    results.update(M.summarize(y_te, p_te, prefix="test_"))

    # -------------------------------------------------------- challenger
    _, p_te_ch = fit_challenger(X_tr, y_tr, X_te)
    if p_te_ch is not None:
        results.update(M.summarize(y_te, p_te_ch, prefix="challenger_test_"))
        results["challenger_gini_uplift"] = round(
            results["challenger_test_gini"] - results["test_gini"], 4
        )
    else:
        print("sklearn not installed - challenger model skipped")

    # ---------------------------------------------------------- stability
    results["score_psi_train_vs_test"] = round(M.psi(p_tr, p_te), 4)
    psi_by_feature = {
        c: round(M.psi(X_tr[c].to_numpy(), X_te[c].to_numpy()), 4) for c in selected
    }
    results["max_feature_psi"] = round(max(psi_by_feature.values()), 4)

    # ----------------------------------------------------------- business
    curve = M.expected_profit_curve(y_te, p_te)
    best = curve.loc[curve["expected_profit"].idxmax()]
    results["profit_max_approval_rate"] = float(best["approval_rate"])
    results["profit_max_bad_rate"] = round(float(best["bad_rate"]), 4)
    results["baseline_bad_rate"] = round(float(y_te.mean()), 4)

    # The PD at the profit-maximising approval rate. This is the number the
    # curve exists to produce, so it is carried into the model bundle and
    # becomes the serving default - otherwise the curve is decoration and the
    # deployed cutoff is an arbitrary constant.
    cutoff_pd = float(np.quantile(p_te, best["approval_rate"])) if len(p_te) else 0.20
    results["profit_max_cutoff_pd"] = round(cutoff_pd, 5)

    at70 = curve.iloc[(curve["approval_rate"] - 0.70).abs().idxmin()]
    results["bad_rate_at_70pct_approval"] = round(float(at70["bad_rate"]), 4)
    results["bad_rate_reduction_at_70pct"] = round(
        float(y_te.mean() - at70["bad_rate"]), 4
    )

    results["dataset"] = args.dataset
    results["split"] = split_desc
    results["out_of_time_split"] = bool(cfg["time_col"])
    results["n_rows_total"] = int(len(feats))
    results["n_features_considered"] = int(len(X_tr_raw.columns))
    results["n_features_selected"] = int(len(selected))
    results["features_selected"] = list(selected)
    # Whether any point-in-time target-encoded feature survived selection. The
    # metrics reporter must not claim point-in-time features if none are
    # actually in the model - which is the case for German (no date column) and
    # can also happen when the drift screen drops them.
    results["point_in_time_features"] = [c for c in selected if "prior" in c]
    results["leakage_flagged"] = suspects
    results["drift_dropped"] = unstable
    results["sklearn_available"] = HAVE_SKLEARN
    results["challenger_trained"] = p_te_ch is not None
    results["mlflow_logged"] = False  # set below only if a run is really logged

    if args.dataset == "fixture":
        results["FIXTURE_DO_NOT_REPORT"] = (
            "Synthetic data. These numbers describe the random generator in "
            "src/data.py:make_fixture, not a real loan book. Do not quote them."
        )

    # ---------------------------------------------------------- artifacts
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "stability.json").write_text(
        json.dumps(
            {
                "psi_in_train_early_vs_late": psi_in_train,
                "psi_train_vs_test": psi_by_feature,
                "threshold": args.max_psi,
                "dropped": unstable,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    enc.iv_frame().to_csv(out_dir / "iv.csv", index=False)
    enc.bin_report().to_csv(out_dir / "bins.csv", index=False)
    card.coefficient_frame().to_csv(out_dir / "coefficients.csv", index=False)
    curve.to_csv(out_dir / "approval_curve.csv", index=False)
    M.calibration_table(y_te, p_te).to_csv(out_dir / "calibration.csv", index=False)

    with open(out_dir / "model.pkl", "wb") as fh:
        pickle.dump(
            {
                "encoder": enc,
                "scorecard": card,
                "features": selected,
                # Carried so the serving default is the cutoff the profit curve
                # chose, not a hardcoded guess.
                "cutoff_pd": cutoff_pd,
                "dataset": args.dataset,
                "is_fixture": args.dataset == "fixture",
            },
            fh,
        )

    # ------------------------------------------------------------ mlflow
    if not args.no_mlflow:
        try:
            import mlflow

            mlflow.set_experiment("credit-risk-scorecard")
            with mlflow.start_run(run_name=f"{args.dataset}-woe-logreg"):
                mlflow.log_params(
                    {
                        "dataset": args.dataset,
                        "n_bins": args.n_bins,
                        "min_iv": args.min_iv,
                        "max_iv": args.max_iv,
                        "split": split_desc,
                        "backend": card.backend_,
                    }
                )
                mlflow.log_metrics({k: v for k, v in results.items() if isinstance(v, (int, float))})
                for f in ("metrics.json", "iv.csv", "bins.csv", "coefficients.csv",
                          "approval_curve.csv", "calibration.csv"):
                    mlflow.log_artifact(str(out_dir / f))
            print("logged run to MLflow")
            # Recorded so report_metrics.py can tell whether experiment
            # tracking actually happened, rather than assuming it because the
            # code to do it exists.
            results["mlflow_logged"] = True
            (out_dir / "metrics.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
        except ImportError:
            print("mlflow not installed - skipping tracking (pip install mlflow)")

    # ----------------------------------------------------------- summary
    print("\n" + "-" * 62)
    for k in ("test_auc", "test_gini", "test_ks", "test_brier",
              "challenger_test_gini", "challenger_gini_uplift",
              "score_psi_train_vs_test", "max_feature_psi",
              "baseline_bad_rate", "bad_rate_at_70pct_approval",
              "bad_rate_reduction_at_70pct"):
        if k in results:
            print(f"{k:<32} {results[k]}")
    print("-" * 62)
    if args.dataset == "fixture":
        print("SYNTHETIC FIXTURE - these numbers are not results. Do not report them.")
    print(f"artifacts -> {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
