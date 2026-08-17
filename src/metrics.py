"""Credit-risk evaluation metrics, implemented with numpy/pandas only.

Everything here is dependency-light on purpose: these are the numbers a credit
risk team actually quotes, and writing them from their definitions rather than
importing sklearn.metrics keeps each definition visible at the point of use. KS
and PSI in particular are easy to get subtly wrong.

Definitions used:
  AUC   - area under the ROC curve, computed via the Mann-Whitney U identity.
  Gini  - 2*AUC - 1. Lenders usually quote Gini rather than AUC.
  KS    - Kolmogorov-Smirnov: max separation between the cumulative good and
          bad distributions. The standard discrimination measure in scoring.
  PSI   - Population Stability Index: distributional drift between a reference
          (training) sample and a new sample. >0.25 conventionally = unstable.
  Brier - mean squared error of predicted probabilities; a calibration measure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# discrimination
# --------------------------------------------------------------------------
def roc_auc(y_true, y_score) -> float:
    """AUC via the rank-sum (Mann-Whitney U) identity, with tie correction."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]

    # average ranks within tied groups
    ranks_sorted = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks_sorted[i : j + 1] = 0.5 * ((i + 1) + (j + 1))
        i = j + 1

    ranks = np.empty(len(s), dtype=float)
    ranks[order] = ranks_sorted
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def gini(y_true, y_score) -> float:
    return 2.0 * roc_auc(y_true, y_score) - 1.0


def ks_statistic(y_true, y_score) -> float:
    """Max vertical distance between cumulative bad and good distributions."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    y = y[order]
    cum_bad = np.cumsum(y) / n_pos
    cum_good = np.cumsum(1.0 - y) / n_neg
    return float(np.max(np.abs(cum_bad - cum_good)))


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------
def brier_score(y_true, y_prob) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    return float(np.mean((p - y) ** 2))


def calibration_table(y_true, y_prob, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed default rate by predicted-probability decile.

    A well-calibrated model has mean_predicted close to observed_rate in every
    row. Ranking can be excellent while calibration is poor, and pricing
    depends on the level, not just the ranking.
    """
    df = pd.DataFrame({"y": np.asarray(y_true, float), "p": np.asarray(y_prob, float)})
    df["bucket"] = _quantile_bucket(df["p"].to_numpy(), bins)
    out = (
        df.groupby("bucket", observed=True)
        .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
        .reset_index()
    )
    out["gap"] = out["mean_predicted"] - out["observed_rate"]
    return out


# --------------------------------------------------------------------------
# stability
# --------------------------------------------------------------------------
def _interior_cuts(reference: np.ndarray, bins: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    return np.unique(np.quantile(reference, qs))


def _quantile_bucket(x: np.ndarray, bins: int) -> np.ndarray:
    cuts = _interior_cuts(x, bins)
    return np.searchsorted(cuts, x, side="right")


def psi(reference, comparison, bins: int = 10) -> float:
    """Population Stability Index between a reference and a comparison sample.

    Bin edges come from the reference sample's quantiles, which is what you
    want in production: you freeze the training distribution and measure how
    far new traffic has moved from it.

    Discrete inputs are bucketed by exact value instead of by quantile. This
    matters: WOE-transformed features take only a handful of distinct values,
    and forcing quantile edges onto them produces reference buckets holding
    zero rows, which makes PSI diverge. A PSI of 12 is not an unstable
    feature, it is a binning bug - the interpretation scale
    (<0.1 stable, 0.1-0.25 watch, >0.25 unstable) only holds for buckets that
    are non-empty in the reference.
    """
    ref = np.asarray(reference, dtype=float)
    cmp_ = np.asarray(comparison, dtype=float)
    if len(ref) == 0 or len(cmp_) == 0:
        return float("nan")

    uniq = np.unique(ref[~np.isnan(ref)])
    if len(uniq) <= bins:
        ref_counts = np.array([float((ref == k).sum()) for k in uniq])
        cmp_counts = np.array([float((cmp_ == k).sum()) for k in uniq])
        unseen = float(len(cmp_)) - cmp_counts.sum()
        if unseen > 0:  # levels absent from the reference sample
            ref_counts = np.append(ref_counts, 0.0)
            cmp_counts = np.append(cmp_counts, unseen)
    else:
        cuts = _interior_cuts(ref, bins)
        n_buckets = len(cuts) + 1
        ref_counts = np.bincount(
            np.searchsorted(cuts, ref, side="right"), minlength=n_buckets
        ).astype(float)
        cmp_counts = np.bincount(
            np.searchsorted(cuts, cmp_, side="right"), minlength=n_buckets
        ).astype(float)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / len(ref), eps, None)
    cmp_pct = np.clip(cmp_counts / len(cmp_), eps, None)
    return float(np.sum((cmp_pct - ref_pct) * np.log(cmp_pct / ref_pct)))


# --------------------------------------------------------------------------
# the business layer
# --------------------------------------------------------------------------
def approval_bad_rate_curve(y_true, y_prob, steps: int = 19) -> pd.DataFrame:
    """Trade-off curve: if we approve the best X% of applicants, what is the
    bad rate in the approved book?

    This is the table an underwriting team actually argues over, and it is the
    bridge between a model metric and a business decision.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    order = np.argsort(p, kind="mergesort")  # lowest PD = most creditworthy
    y_sorted = y[order]
    p_sorted = p[order]

    rows = []
    for rate in np.linspace(0.05, 0.95, steps):
        k = max(1, int(round(rate * len(y))))
        approved = y_sorted[:k]
        rows.append(
            {
                "approval_rate": round(float(k) / len(y), 4),
                "n_approved": k,
                "bad_rate": float(approved.mean()),
                "cutoff_pd": float(p_sorted[k - 1]),
                "bads_avoided": int(y.sum() - approved.sum()),
            }
        )
    return pd.DataFrame(rows)


def expected_profit_curve(
    y_true,
    y_prob,
    margin_per_good: float = 1.0,
    loss_per_bad: float = 5.0,
    steps: int = 19,
) -> pd.DataFrame:
    """Pick a cutoff by expected profit rather than by accuracy.

    margin_per_good / loss_per_bad is the asymmetry that matters: in lending a
    default typically costs several times what a performing loan earns, so the
    profit-maximising cutoff is far more conservative than the accuracy-
    maximising one. Defaults express a 5:1 loss-to-margin ratio; replace them
    with your own unit economics before quoting any number.
    """
    curve = approval_bad_rate_curve(y_true, y_prob, steps=steps)
    goods = curve["n_approved"] * (1.0 - curve["bad_rate"])
    bads = curve["n_approved"] * curve["bad_rate"]
    curve["expected_profit"] = goods * margin_per_good - bads * loss_per_bad
    return curve


def summarize(y_true, y_prob, prefix: str = "") -> dict:
    """The metric block that gets logged to MLflow and written to metrics.json."""
    auc = roc_auc(y_true, y_prob)
    return {
        f"{prefix}auc": round(auc, 4),
        f"{prefix}gini": round(2.0 * auc - 1.0, 4),
        f"{prefix}ks": round(ks_statistic(y_true, y_prob), 4),
        f"{prefix}brier": round(brier_score(y_true, y_prob), 5),
        f"{prefix}default_rate": round(float(np.mean(y_true)), 4),
        f"{prefix}n": int(len(y_true)),
    }
