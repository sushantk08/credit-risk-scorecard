"""SQL feature layer.

The feature transformations live in `sql/*.sql` and are executed by SQLite,
not by pandas. Two reasons, both worth being able to state out loud:

  * That is where the work happens in practice. Feature logic that runs in the
    warehouse can be reviewed, version-controlled and reused by analysts who
    do not run Python.
  * Window functions express point-in-time aggregation cleanly, and getting
    point-in-time aggregation wrong is the standard way credit models leak.

SQLite is used because it ships with Python, supports CTEs and window
functions (3.25+), and the same SQL runs on Postgres or a warehouse with
minimal change.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd

# Where the .sql files are read from. CREDIT_SQL_DIR overrides it, which exists
# for exactly one caller: scripts/mutate.py, which needs to point the real test
# suite at a deliberately corrupted copy of the SQL to prove the leakage tests
# actually fail when leakage is introduced. Nothing in normal operation sets it.
SQL_DIR = Path(
    os.environ.get("CREDIT_SQL_DIR")
    or Path(__file__).resolve().parent.parent / "sql"
)


def sqlite_supports_windows() -> bool:
    major, minor, *_ = (int(p) for p in sqlite3.sqlite_version.split("."))
    return (major, minor) >= (3, 25)


def run_sql_features(
    df: pd.DataFrame,
    sql_file: str | Path,
    table: str = "loans",
    db_path: str | Path = ":memory:",
) -> pd.DataFrame:
    """Load `df` into SQLite as `table`, run `sql_file`, return the result.

    `db_path` can point at a file if you want to inspect the intermediate
    database with the `sqlite3` CLI afterwards - useful when debugging a CTE.
    """
    sql_file = Path(sql_file)
    if not sql_file.is_absolute():
        sql_file = SQL_DIR / sql_file
    query = sql_file.read_text(encoding="utf-8")

    if not sqlite_supports_windows():
        raise RuntimeError(
            f"SQLite {sqlite3.sqlite_version} has no window functions; 3.25+ required."
        )

    con = sqlite3.connect(str(db_path))
    try:
        df.to_sql(table, con, index=False, if_exists="replace")
        con.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_id ON {table}(loan_id)")
        out = pd.read_sql_query(query, con)
    finally:
        con.close()
    return out


def split_out_of_time(
    df: pd.DataFrame, time_col: str, test_frac: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time, not at random.

    A random split lets the model learn from loans originated after the ones it
    is tested on, which flatters it. The question a lender actually asks is
    'will a model fitted on what we knew then work on what came next', so the
    test set has to be the later period. This is also the only split that lets
    you measure PSI meaningfully.
    """
    if time_col not in df.columns:
        raise KeyError(f"{time_col!r} not in dataframe; cannot split out of time")

    ordered = df.sort_values(time_col, kind="mergesort")
    values = ordered[time_col].to_numpy()
    cut_idx = int(round((1.0 - test_frac) * len(ordered)))
    cutoff = values[min(cut_idx, len(values) - 1)]

    train = ordered[ordered[time_col] < cutoff]
    test = ordered[ordered[time_col] >= cutoff]

    # a single dominant period can leave one side empty; fall back to a
    # positional split rather than silently returning an unusable set
    if len(train) == 0 or len(test) == 0:
        train, test = ordered.iloc[:cut_idx], ordered.iloc[cut_idx:]

    return train.reset_index(drop=True), test.reset_index(drop=True)


def feature_matrix(
    df: pd.DataFrame,
    target: str = "is_default",
    drop: tuple[str, ...] = ("loan_id",),
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features from target and drop identifiers.

    Identifiers are dropped because a loan id or a business name is unique per
    row: it will bin perfectly on the training set and carry no information at
    all on new applications.
    """
    y = df[target].astype(int)
    X = df.drop(columns=[target] + [c for c in drop if c in df.columns])

    # free-text / high-cardinality identifier columns
    for col in list(X.columns):
        if X[col].dtype == object and X[col].nunique(dropna=True) > 0.5 * len(X):
            X = X.drop(columns=[col])

    return X, y
