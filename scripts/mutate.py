"""Mutation check for the point-in-time leakage tests.

    python scripts/mutate.py

The README claims the leakage tests are themselves checked by corrupting the SQL
and requiring them to fail. This script is that check, made runnable. A claim
about testing discipline that cannot be re-executed is just a nicer way of saying
"trust me".

Each mutant rewrites the window frame in one SQL file, runs only the tests that
pin the invariant, and requires them to FAIL. A mutant that survives - tests
still green with leakage deliberately introduced - means the test is agreeing
with the code rather than constraining it, and this script exits 1.

Two things this got wrong on the first attempt, both worth knowing about because
they are the ways a mutation harness quietly reports success while testing
nothing:

  * The frame string also appears in explanatory SQL *comments*. Replacing the
    first occurrence mutated a comment, leaving the query untouched. Mutation is
    applied to non-comment lines only, and the script asserts the query text
    actually changed.
  * The first version named test files that did not exist. A filter matching zero
    tests makes every mutant look killed, so both this script and selftest.py
    now treat an empty selection as an error.

Nothing is written back: the mutated SQL goes to a temporary directory and the
tests are pointed at it through CREDIT_SQL_DIR.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SQL = ROOT / "sql"

FRAME = "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"

# Each entry: (sql file, description, replacement frame, test filter).
#
# The filter names the tests that are supposed to object. It matters that this is
# narrow: if a mutant is "killed" by an unrelated test blowing up, the leakage
# invariant has not been shown to be defended at all.
MUTANTS = [
    (
        "features_fixture.sql",
        "widen the frame to include the loan's own cohort",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
        "excludes_own_cohort",
    ),
    (
        "features_fixture.sql",
        "shift the frame forward so later cohorts leak in",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING",
        "excludes_own_cohort",
    ),
    (
        "features_fixture.sql",
        "narrow the frame so history is dropped",
        "ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING",
        "excludes_own_cohort",
    ),
    (
        "features_sba.sql",
        "widen the SBA sector prior to include the current vintage",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
        "sector_prior_excludes_own_cohort",
    ),
]

# Mutants that swap a whole expression rather than just the frame. Used for the
# peer-group aggregates, where the bug was not a wrong frame but the absence of
# one - the original code had no window frame to corrupt.
EXPR_MUTANTS = [
    (
        "features_fixture.sql",
        "revert the peer average to an unbounded cross-sectional mean",
        "pp.prior_amt_sum * 1.0 / NULLIF(pp.prior_amt_n, 0) AS peer_avg_amount",
        "AVG(b.credit_amount) OVER (PARTITION BY b.purpose) AS peer_avg_amount",
        "peer_average_excludes_own_cohort",
    ),
    (
        "features_fixture.sql",
        "rank the percentile across all vintages instead of within the cohort",
        "PARTITION BY b.purpose, b.vintage_year ORDER BY b.credit_amount",
        "PARTITION BY b.purpose ORDER BY b.credit_amount",
        "cohort_percentile_is_within_vintage",
    ),
]


def mutate_text(text: str, old: str, new: str) -> tuple[str, int]:
    """Replace `old` with `new` on executable lines, leaving comments alone.

    Returns the new text and the number of substitutions made.
    """
    out, n = [], 0
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("--"):
            out.append(line)
            continue
        if old in line:
            line = line.replace(old, new)
            n += 1
        out.append(line)
    return "".join(out), n


def run_tests(sqldir: Path, only: str) -> tuple[int, str]:
    """Run the filtered suite against `sqldir`. Returns (returncode, output)."""
    env = dict(os.environ)
    env["CREDIT_SQL_DIR"] = str(sqldir)
    r = subprocess.run(
        [sys.executable, "scripts/selftest.py", "--only", only],
        cwd=ROOT, capture_output=True, text=True, env=env,
    )
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    print("mutation check: the leakage tests must fail when leakage is introduced")
    print(f"frame under test: {FRAME}\n")

    all_mutants = [
        (fname, desc, FRAME, new, filt)
        for fname, desc, new, filt in MUTANTS
    ] + list(EXPR_MUTANTS)

    filters = sorted({m[4] for m in all_mutants})

    # Baseline. If the filtered suite is not green and non-empty, nothing below
    # carries any information.
    for filt in filters:
        rc, out = run_tests(SQL, filt)
        if rc == 2:
            print(f"BASELINE ERROR: filter {filt!r} matched no tests")
            print(out[-600:])
            return 1
        if rc != 0:
            print(f"BASELINE IS RED for filter {filt!r} - fix the suite first")
            print(out[-600:])
            return 1
        n = re.search(r"(\d+) passed", out)
        print(f"baseline {filt!r}: green ({n.group(1) if n else '?'} tests)")
    print()

    survived = []
    for i, (fname, desc, old, new, filt) in enumerate(all_mutants, 1):
        src = SQL / fname
        if not src.exists():
            print(f"{i}. ERROR    {fname} not found")
            survived.append(f"{fname}: missing file")
            continue

        text = src.read_text(encoding="utf-8")
        mutated, n = mutate_text(text, old, new)
        if n == 0 or mutated == text:
            # The target was renamed or restructured, so this mutant no longer
            # perturbs anything. Silence here would be indistinguishable from a
            # passing check, so it counts as a failure.
            print(f"{i}. ERROR    {desc}")
            print(f"     no executable occurrence of the target in {fname}")
            print(f"     looked for: {old[:70]}")
            survived.append(f"{fname}: target not found outside comments")
            continue

        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "sql"
            shutil.copytree(SQL, mdir)
            (mdir / fname).write_text(mutated, encoding="utf-8")
            rc, out = run_tests(mdir, filt)

        if rc == 2:
            print(f"{i}. ERROR    filter {filt!r} matched no tests")
            survived.append(f"{fname}: empty filter")
            continue

        killed = rc != 0
        print(f"{i}. {'killed  ' if killed else 'SURVIVED'} {desc}")
        print(f"     {fname} ({n} site{'s' if n > 1 else ''})")
        print(f"     checked by: {filt}")
        if not killed:
            survived.append(f"{fname}: {desc}")

    print()
    if survived:
        print(f"{len(survived)} mutant(s) SURVIVED - the invariant is undefended:")
        for s in survived:
            print("  -", s)
        return 1

    print(f"all {len(all_mutants)} mutants killed.")
    print("The point-in-time frames are pinned in both directions: widening one")
    print("leaks the future, narrowing it drops history, and a test objects to each.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
