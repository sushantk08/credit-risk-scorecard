"""Scorecard model: WOE + logistic regression, with points scaling and reason codes.

Two implementations of the logistic fit are provided:

  * sklearn's LogisticRegression, used when sklearn is installed.
  * a self-contained IRLS (iteratively reweighted least squares) fitter in
    numpy, used otherwise.

The IRLS path exists so the pipeline runs in a bare environment, and because it
is short enough to read: a few dozen lines of numpy make it plain what the fit is
doing, where a call into sklearn hides it.

Reason codes here do NOT need SHAP. In a linear WOE scorecard each feature's
contribution to the score is exactly `coefficient * woe_value`, so the reasons
a given applicant scored badly fall straight out of the model. That is how real
scorecards generate adverse-action reason codes, and it is fully deterministic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:  # pragma: no cover - environment dependent
    from sklearn.linear_model import LogisticRegression as _SkLogit

    HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    HAVE_SKLEARN = False


# --------------------------------------------------------------------------
# logistic regression
# --------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LogisticIRLS:
    """Ridge-penalised logistic regression via IRLS. No external solver."""

    def __init__(self, l2: float = 1.0, max_iter: int = 50, tol: float = 1e-8):
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.n_iter_: int = 0

    def fit(self, X, y) -> "LogisticIRLS":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        Xd = np.hstack([np.ones((n, 1)), X])          # design matrix w/ intercept
        beta = np.zeros(p + 1)

        # do not penalise the intercept
        pen = np.full(p + 1, self.l2)
        pen[0] = 0.0
        P = np.diag(pen)

        for it in range(self.max_iter):
            eta = Xd @ beta
            mu = _sigmoid(eta)
            w = np.clip(mu * (1.0 - mu), 1e-8, None)
            z = eta + (y - mu) / w
            WX = Xd * w[:, None]
            A = Xd.T @ WX + P
            b = WX.T @ z
            try:
                beta_new = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                beta_new = np.linalg.lstsq(A, b, rcond=None)[0]
            shift = float(np.max(np.abs(beta_new - beta)))
            beta = beta_new
            self.n_iter_ = it + 1
            if shift < self.tol:
                break

        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return _sigmoid(self.intercept_ + X @ self.coef_)


class Scorecard:
    """WOE-input logistic scorecard with points scaling and reason codes.

    Points scaling follows the standard industry parameterisation:
        factor = pdo / ln(2)
        offset = base_score - factor * ln(base_odds)
        points = offset + factor * ln(odds_good_to_bad)

    Defaults: 600 points at 50:1 good:bad odds, 20 points to double the odds.
    Higher points = lower risk, which is the convention underwriters expect.
    """

    def __init__(
        self,
        l2: float = 1.0,
        base_score: float = 600.0,
        base_odds: float = 50.0,
        pdo: float = 20.0,
        use_sklearn: bool = True,
    ):
        self.l2 = l2
        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo
        self.use_sklearn = use_sklearn and HAVE_SKLEARN
        self.features_: list[str] = []
        self.model_ = None

    # ------------------------------------------------------------------ fit
    def fit(self, X_woe: pd.DataFrame, y) -> "Scorecard":
        self.features_ = list(X_woe.columns)
        Xv = X_woe.to_numpy(dtype=float)
        y = np.asarray(y, dtype=float)

        if self.use_sklearn:
            C = 1.0 / self.l2 if self.l2 > 0 else 1e6
            self.model_ = _SkLogit(C=C, max_iter=1000, solver="lbfgs")
            self.model_.fit(Xv, y)
            self.coef_ = self.model_.coef_.ravel().astype(float)
            self.intercept_ = float(self.model_.intercept_[0])
            self.backend_ = "sklearn"
        else:
            self.model_ = LogisticIRLS(l2=self.l2).fit(Xv, y)
            self.coef_ = self.model_.coef_
            self.intercept_ = self.model_.intercept_
            self.backend_ = "irls-numpy"
        return self

    # -------------------------------------------------------------- predict
    def predict_pd(self, X_woe: pd.DataFrame) -> np.ndarray:
        Xv = X_woe[self.features_].to_numpy(dtype=float)
        return _sigmoid(self.intercept_ + Xv @ self.coef_)

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2.0)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def predict_points(self, X_woe: pd.DataFrame) -> np.ndarray:
        pd_hat = np.clip(self.predict_pd(X_woe), 1e-9, 1 - 1e-9)
        odds_good_bad = (1.0 - pd_hat) / pd_hat
        return self.offset + self.factor * np.log(odds_good_bad)

    # ---------------------------------------------------------- explanation
    def contributions(self, X_woe: pd.DataFrame) -> pd.DataFrame:
        """Per-feature score contribution, in points, for each application."""
        Xv = X_woe[self.features_].to_numpy(dtype=float)
        # d(points)/d(logit_good) = factor; logit_good = -(intercept + Xb)
        contrib = -self.factor * (Xv * self.coef_)
        return pd.DataFrame(contrib, columns=self.features_, index=X_woe.index)

    def reason_codes(self, X_woe: pd.DataFrame, top_n: int = 4) -> list[list[dict]]:
        """The top negative point contributions per application.

        These are adverse-action reason codes: 'why was this application
        scored down'. Lenders are generally required to be able to state
        them when they decline an applicant.
        """
        contrib = self.contributions(X_woe)
        reasons = []
        for _, row in contrib.iterrows():
            worst = row.sort_values().head(top_n)
            reasons.append(
                [
                    {"feature": f, "points_impact": round(float(v), 1)}
                    for f, v in worst.items()
                    if v < 0
                ]
            )
        return reasons

    def coefficient_frame(self) -> pd.DataFrame:
        return (
            pd.DataFrame({"feature": self.features_, "coefficient": self.coef_})
            .assign(abs_coef=lambda d: d["coefficient"].abs())
            .sort_values("abs_coef", ascending=False)
            .drop(columns="abs_coef")
            .reset_index(drop=True)
        )
