"""Dataset loaders.

Two real, public datasets are supported, plus a synthetic fixture used only
for tests.

1. UCI German Credit (`german.data`) - the classic credit-scoring benchmark.
   1,000 rows, 20 attributes, no authentication required. Good starting point.
   Download: UCI Machine Learning Repository, "Statlog (German Credit Data)".

2. SBA national loan data (`SBAnational.csv`) - ~899k U.S. Small Business
   Administration loans, 1987-2014, from the Kaggle dataset "Should This Loan
   be Approved or Denied?". This is the better of the two here: it is
   *business* lending rather than consumer, and it carries real approval
   dates, which is what makes a proper out-of-time split possible.

FAIR LENDING NOTE
-----------------
The German Credit data contains `personal_status_sex` (which encodes sex) and
`foreign_worker` (a proxy for national origin). Both are protected attributes
under fair-lending rules such as ECOA / Regulation B in the U.S. and comparable
EU non-discrimination law. They are dropped by default. If you want to measure
disparate impact you can load them with `drop_protected=False`, but they must
not be model inputs. The default is the safe one, so the careless path and the
correct path are the same path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# UCI German Credit
# --------------------------------------------------------------------------
GERMAN_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_since",
    "installment_rate_pct",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property_type",
    "age_years",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "class",
]

PROTECTED_COLUMNS = ["personal_status_sex", "foreign_worker"]


def load_german(path: str, drop_protected: bool = True) -> pd.DataFrame:
    """Load `german.data` (space-delimited, no header).

    Target convention: the raw file uses 1 = good, 2 = bad. We map to
    `is_default` with 1 = bad, because in credit risk the event you are
    modelling is the default.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, names=GERMAN_COLUMNS, engine="python")
    df["is_default"] = (df["class"] == 2).astype(int)
    df = df.drop(columns=["class"])

    if drop_protected:
        df = df.drop(columns=[c for c in PROTECTED_COLUMNS if c in df.columns])

    df.insert(0, "loan_id", np.arange(1, len(df) + 1))
    return df


# --------------------------------------------------------------------------
# SBA national
# --------------------------------------------------------------------------
# These exist only because the loan defaulted. Leaving them in produces an
# excellent-looking and completely worthless model. This is the single most
# common mistake made on this dataset.
SBA_LEAKAGE_COLUMNS = ["ChgOffDate", "ChgOffPrinGr", "MIS_Status", "BalanceGross"]

SBA_CURRENCY_COLUMNS = [
    "DisbursementGross",
    "BalanceGross",
    "ChgOffPrinGr",
    "GrAppv",
    "SBA_Appv",
]


def _parse_currency(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(r"[$,]", "", regex=True).str.strip(),
        errors="coerce",
    )


def load_sba(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Load and clean `SBAnational.csv`."""
    df = pd.read_csv(path, nrows=nrows, low_memory=False)

    for col in SBA_CURRENCY_COLUMNS:
        if col in df.columns:
            df[col] = _parse_currency(df[col])

    # target: CHGOFF = charged off = default, PIF = paid in full
    status = df["MIS_Status"].astype(str).str.strip().str.upper()
    df = df[status.isin(["CHGOFF", "P I F", "PIF"])].copy()
    df["is_default"] = (status[status.isin(["CHGOFF", "P I F", "PIF"])] == "CHGOFF").astype(int)

    df["ApprovalDate"] = pd.to_datetime(df["ApprovalDate"], errors="coerce")
    df["approval_year"] = df["ApprovalDate"].dt.year

    # first two NAICS digits = industry sector; far more useful than the raw code
    if "NAICS" in df.columns:
        df["naics_sector"] = df["NAICS"].astype(str).str.zfill(6).str[:2]

    # engineered ratios
    if {"SBA_Appv", "GrAppv"}.issubset(df.columns):
        df["guaranteed_share"] = df["SBA_Appv"] / df["GrAppv"].replace(0, np.nan)
    if {"GrAppv", "NoEmp"}.issubset(df.columns):
        df["amount_per_employee"] = df["GrAppv"] / df["NoEmp"].replace(0, np.nan)

    df = df.drop(columns=[c for c in SBA_LEAKAGE_COLUMNS if c in df.columns])
    df = df.reset_index(drop=True)
    df.insert(0, "loan_id", np.arange(1, len(df) + 1))
    return df


# --------------------------------------------------------------------------
# synthetic fixture - TESTS ONLY
# --------------------------------------------------------------------------
def make_fixture(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    """Synthetic loan book with a known signal, for unit tests and smoke runs.

    NOT FOR REPORTING. Any metric computed on this fixture is a property of
    the generator, not of a real portfolio, and must never be quoted as a
    result. It exists so the pipeline can be tested without network access.
    """
    rng = np.random.default_rng(seed)

    duration = rng.integers(6, 72, n)
    amount = np.round(rng.lognormal(8.0, 0.7, n), 2)
    age = rng.integers(19, 75, n)
    employed = rng.integers(0, 30, n)
    purpose = rng.choice(["equipment", "working_capital", "vehicle", "expansion"], n)
    checking = rng.choice(["none", "low", "mid", "high"], n, p=[0.3, 0.3, 0.25, 0.15])

    checking_effect = pd.Series(checking).map(
        {"none": 0.9, "low": 0.4, "mid": -0.1, "high": -0.8}
    ).to_numpy()
    purpose_effect = pd.Series(purpose).map(
        {"equipment": -0.2, "working_capital": 0.5, "vehicle": 0.0, "expansion": 0.3}
    ).to_numpy()

    logit = (
        -1.7
        + 0.020 * (duration - 30)
        + 0.35 * (np.log(amount) - 8.0)
        - 0.020 * (age - 40)
        - 0.030 * employed
        + checking_effect
        + purpose_effect
        + rng.normal(0, 0.45, n)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    is_default = (rng.random(n) < p).astype(int)

    return pd.DataFrame(
        {
            "loan_id": np.arange(1, n + 1),
            "duration_months": duration,
            "credit_amount": amount,
            "age_years": age,
            "employment_years": employed,
            "purpose": purpose,
            "checking_status": checking,
            "vintage_year": rng.integers(2005, 2015, n),
            "is_default": is_default,
        }
    )
