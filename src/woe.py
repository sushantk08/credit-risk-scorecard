"""Weight-of-Evidence binning and Information Value feature selection.

Why this module exists at all, when you could one-hot encode and throw a
gradient booster at the problem: WOE-binned logistic regression is the standard
approach in regulated credit scoring. It is monotonic, every coefficient is
interpretable, and the resulting scorecard can be explained to an underwriter or
a regulator - which in this domain is a requirement rather than a preference.

Definitions:
  WOE(bin) = ln( (goods_in_bin / total_goods) / (bads_in_bin / total_bads) )
  IV       = sum over bins of (good_pct - bad_pct) * WOE

Conventional IV interpretation:
  < 0.02  useless      0.02-0.1  weak      0.1-0.3  medium
  0.3-0.5 strong       > 0.5     suspiciously strong - check for leakage
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6
MISSING = "__MISSING__"


# --------------------------------------------------------------------------
# binning helpers
# --------------------------------------------------------------------------
def _numeric_bins(x: pd.Series, n_bins: int) -> np.ndarray:
    """Quantile cut points, de-duplicated for skewed / spiky distributions."""
    vals = x.dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return np.array([], dtype=float)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.unique(np.quantile(vals, qs))


def _assign_numeric(x: pd.Series, cuts: np.ndarray) -> pd.Series:
    """Map values to integer bin indices; NaN maps to the MISSING sentinel."""
    vals = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    isna = np.isnan(vals)
    filled = np.where(isna, 0.0, vals)
    idx = np.searchsorted(cuts, filled, side="right")
    out = np.asarray(idx, dtype=object)
    out[isna] = MISSING
    return pd.Series(out, index=x.index, dtype=object)


def _span_label(cuts: np.ndarray, keys: list) -> str:
    """Human-readable interval for a (possibly merged) group of numeric bins."""
    if list(keys) == [MISSING]:
        return MISSING
    ks = sorted(int(k) for k in keys if k != MISSING)
    lo = "-inf" if ks[0] == 0 else f"{cuts[ks[0] - 1]:.4g}"
    hi = "inf" if ks[-1] >= len(cuts) else f"{cuts[ks[-1]]:.4g}"
    label = f"[{lo}, {hi})"
    if MISSING in keys:
        label += f" + {MISSING}"
    return label


class WOEEncoder:
    """Fit WOE per feature, transform features to their WOE values.

    Parameters
    ----------
    n_bins : target number of quantile bins for numeric features.
    min_frac : bins holding less than this share of rows are merged into a
        neighbour. Prevents WOE values fitted on a handful of rows, which is
        how a scorecard breaks silently on new data.
    """

    def __init__(self, n_bins: int = 10, min_frac: float = 0.05):
        self.n_bins = n_bins
        self.min_frac = min_frac
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.cuts_: dict[str, np.ndarray] = {}
        self.woe_maps_: dict[str, dict] = {}
        self.iv_: dict[str, float] = {}
        self.tables_: dict[str, pd.DataFrame] = {}

    # ---------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y) -> "WOEEncoder":
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        total_bad = float(y.sum())
        total_good = float(len(y) - total_bad)
        if total_bad == 0 or total_good == 0:
            raise ValueError("target must contain both classes")

        self.numeric_cols_ = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        self.categorical_cols_ = [c for c in X.columns if c not in self.numeric_cols_]

        for col in X.columns:
            is_num = col in self.numeric_cols_
            if is_num:
                cuts = _numeric_bins(X[col], self.n_bins)
                self.cuts_[col] = cuts
                binned = _assign_numeric(X[col], cuts)
            else:
                binned = X[col].astype(object).where(X[col].notna(), MISSING)

            groups = self._group_bins(binned, y, ordered=is_num)
            table = self._finalize(groups, total_good, total_bad)
            table["label"] = [
                _span_label(self.cuts_[col], ks) if is_num else " | ".join(map(str, ks))
                for ks in table["keys"]
            ]

            self.tables_[col] = table
            # keyed by ORIGINAL bin key, so keys folded into a merged group
            # still resolve to that group's WOE at transform time.
            self.woe_maps_[col] = {
                k: float(w)
                for ks, w in zip(table["keys"], table["woe"])
                for k in ks
            }
            self.iv_[col] = float(table["iv_contrib"].sum())

        return self

    # ------------------------------------------------------------ binning
    def _group_bins(self, binned: pd.Series, y: pd.Series, ordered: bool) -> list[dict]:
        """Aggregate rows into bins, then merge bins below `min_frac`.

        Numeric features merge into an *adjacent* bin, which preserves the
        ordering of the intervals. Categorical features merge into the bin with
        the closest WOE, since their levels have no natural order.
        """
        df = pd.DataFrame({"bin": binned.to_numpy(), "y": y.to_numpy()})
        # sort=False: bin keys mix ints with the MISSING string, and pandas
        # cannot sort a mixed-type index.
        agg = df.groupby("bin", dropna=False, sort=False)["y"].agg(n="size", bad="sum")

        groups = [
            {"keys": [k], "n": int(r.n), "bad": float(r.bad), "good": float(r.n - r.bad)}
            for k, r in agg.iterrows()
        ]
        for g in groups:
            g["woe"] = _raw_woe(g["good"], g["bad"])

        # the MISSING bin has no neighbour, so it is merged by WOE proximity
        missing = [g for g in groups if g["keys"][0] == MISSING]
        groups = [g for g in groups if g["keys"][0] != MISSING]
        if ordered:
            groups.sort(key=lambda g: int(g["keys"][0]))

        min_n = self.min_frac * len(y)
        groups = self._merge(groups, min_n, ordered)
        if missing:
            groups = self._merge_missing(groups, missing[0], min_n)
        return groups

    @staticmethod
    def _absorb(groups: list[dict], into: int, victim: int) -> None:
        groups[into]["keys"] = groups[into]["keys"] + groups[victim]["keys"]
        groups[into]["n"] += groups[victim]["n"]
        groups[into]["bad"] += groups[victim]["bad"]
        groups[into]["good"] += groups[victim]["good"]
        groups[into]["woe"] = _raw_woe(groups[into]["good"], groups[into]["bad"])
        groups.pop(victim)

    def _merge(self, groups: list[dict], min_n: float, ordered: bool) -> list[dict]:
        while len(groups) > 1:
            i = min(range(len(groups)), key=lambda k: groups[k]["n"])
            if groups[i]["n"] >= min_n:
                break
            if ordered:
                if i == 0:
                    j = 1
                elif i == len(groups) - 1:
                    j = i - 1
                else:
                    j = i - 1 if groups[i - 1]["n"] <= groups[i + 1]["n"] else i + 1
            else:
                others = [k for k in range(len(groups)) if k != i]
                j = min(others, key=lambda k: abs(groups[k]["woe"] - groups[i]["woe"]))
            self._absorb(groups, j, i)
        return groups

    def _merge_missing(self, groups: list[dict], missing: dict, min_n: float) -> list[dict]:
        if not groups:
            return [missing]
        if missing["n"] >= min_n:
            # a large missing rate is itself predictive - keep it separate
            return groups + [missing]
        groups.append(missing)
        j = min(range(len(groups) - 1), key=lambda k: abs(groups[k]["woe"] - missing["woe"]))
        self._absorb(groups, j, len(groups) - 1)
        return groups

    @staticmethod
    def _finalize(groups: list[dict], total_good: float, total_bad: float) -> pd.DataFrame:
        t = pd.DataFrame(groups)
        t["bad_pct"] = np.clip(t["bad"] / max(total_bad, EPS), EPS, None)
        t["good_pct"] = np.clip(t["good"] / max(total_good, EPS), EPS, None)
        t["woe"] = np.log(t["good_pct"] / t["bad_pct"])
        t["iv_contrib"] = (t["good_pct"] - t["bad_pct"]) * t["woe"]
        t["bad_rate"] = t["bad"] / t["n"]
        t["bin"] = [ks[0] for ks in t["keys"]]
        return t.reset_index(drop=True)

    # ---------------------------------------------------------- transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col, woe_map in self.woe_maps_.items():
            if col in self.numeric_cols_:
                binned = _assign_numeric(X[col], self.cuts_[col])
            else:
                binned = X[col].astype(object).where(X[col].notna(), MISSING)
            # a level never seen in training -> WOE 0, i.e. neutral evidence
            out[col] = [float(woe_map.get(b, 0.0)) for b in binned]
        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    # ------------------------------------------------------------- select
    def iv_frame(self) -> pd.DataFrame:
        return (
            pd.DataFrame({"feature": list(self.iv_), "iv": list(self.iv_.values())})
            .sort_values("iv", ascending=False)
            .reset_index(drop=True)
        )

    def select(self, min_iv: float = 0.02, max_iv: float = 0.6) -> list[str]:
        """Drop features that carry no information, and exclude ones that carry
        implausibly much - an IV above ~0.6 in credit data usually means the
        feature encodes the outcome (leakage) rather than predicting it.
        """
        f = self.iv_frame()
        return f[(f["iv"] >= min_iv) & (f["iv"] <= max_iv)]["feature"].tolist()

    def leakage_suspects(self, max_iv: float = 0.6) -> list[str]:
        f = self.iv_frame()
        return f[f["iv"] > max_iv]["feature"].tolist()

    def bin_report(self) -> pd.DataFrame:
        """All bin tables stacked - the artifact you actually show a reviewer."""
        frames = []
        for col, t in self.tables_.items():
            f = t[["label", "n", "bad", "bad_rate", "woe", "iv_contrib"]].copy()
            f.insert(0, "feature", col)
            frames.append(f)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _raw_woe(good: float, bad: float) -> float:
    return float(np.log(max(good, EPS) / max(bad, EPS)))
