"""Generate, and then verify, every measured number quoted in README.md.

    python scripts/readme_claims.py --print-table          # emit the Results table
    python scripts/readme_claims.py --check                # verify README.md matches

Why this exists: the Results table in README.md drifted away from the code twice,
and both times it was an outside reader who noticed rather than the build. Once
the drift was only stale digits. The second time was worse - the README claimed a
feature survived the drift screen when the screen was in fact dropping it, and
that claim had been written from reasoning about what *should* happen instead of
from reading what did. A number in a README is a test that nothing runs.

So the numbers now have exactly one source. This module turns a metrics.json into
the exact strings the README is required to contain, `--print-table` regenerates
the table, and `tests/test_readme.py` fails the build when the file and a fresh
fixture run disagree. Editing a quoted number by hand is now a test failure, and
the fix is to re-run the pipeline and paste what it printed.

The strings are matched literally, including the arrows and the Unicode minus, so
prose in the README has to be phrased the way this file phrases it. That is the
constraint doing the work: if a sentence cannot be generated from metrics.json,
it does not belong in a sentence that quotes a measurement.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
}


def word(n: int) -> str:
    return WORDS.get(int(n), f"{int(n):,}")


def pct(x: float, dp: int = 1) -> str:
    return f"{100 * float(x):.{dp}f}%"


def article(s: str) -> str:
    """"a" or "an" for a generated figure. Eight, eleven and eighteen are read
    starting on a vowel, so a sentence built around a measured number has to pick
    its article from the number rather than hardcode one."""
    body = "".join(c for c in s.lstrip("−-") if c.isdigit() or c == ".")
    digits = body.split(".")[0]          # "11.5%" -> "11", "18%" -> "18"
    if digits[:1] == "8":                # eight, eighty, eight hundred - all /eɪ/
        return "an"
    return "an" if digits in {"11", "18"} else "a"


def code_list(names) -> str:
    return ", ".join(f"`{n}`" for n in names) if names else "none"


def fixture_shape() -> tuple[int, int]:
    """Read the fixture's size and seed off the function that generates it,
    rather than trusting the README's memory of them."""
    from src.data import make_fixture

    p = inspect.signature(make_fixture).parameters
    return int(p["n"].default), int(p["seed"].default)


def table_rows(m: dict) -> list[str]:
    """The body of the Results table, one Markdown row per line."""
    n_rows, seed = fixture_shape()
    return [
        f"| dataset | synthetic fixture ({n_rows:,} rows, seed {seed}) |",
        f"| split | {m['split'].replace('vintage_year', '`vintage_year`')} |",
        f"| train / test rows | {m['train_n']:,} / {m['test_n']:,} |",
        f"| test Gini | {m['test_gini']:.3f} |",
        f"| test KS | {m['test_ks']:.3f} |",
        f"| test AUC | {m['test_auc']:.3f} |",
        f"| test Brier | {m['test_brier']:.3f} |",
        f"| train → test Gini | {m['train_gini']:.3f} → {m['test_gini']:.3f} |",
        f"| features considered → selected | {m['n_features_considered']} → "
        f"{m['n_features_selected']} |",
        f"| dropped by drift screen | {code_list(m['drift_dropped'])} |",
        f"| flagged as leakage suspects | {code_list(m['leakage_flagged'])} |",
        f"| max feature PSI (train vs test) | {m['max_feature_psi']:.3f} |",
        f"| score PSI (train vs test) | {m['score_psi_train_vs_test']:.3f} |",
        f"| baseline bad rate | {pct(m['baseline_bad_rate'])} |",
        f"| bad rate at 70% approval | {pct(m['bad_rate_at_70pct_approval'])} "
        f"(−{100 * m['bad_rate_reduction_at_70pct']:.1f} pts) |",
        f"| profit-maximising approval rate | {pct(m['profit_max_approval_rate'])}, "
        f"bad rate {pct(m['profit_max_bad_rate'])} |",
    ]


def render_table(m: dict) -> str:
    return "\n".join(["| metric | fixture value |", "| --- | --- |", *table_rows(m)])


def prose_claims(m: dict, stability: dict | None = None) -> list[tuple[str, str]]:
    """Substrings the README must contain verbatim, each derived from the run.

    Every one of these is a place where a sentence commits to a number. The
    sentence may be rewritten freely as long as the measured fragment survives
    intact - which is the only part a reader could be misled by.
    """
    dropped = list(m["drift_dropped"])
    claims = [
        ("drift screen count",
         f"drops {word(len(dropped))} of {word(m['n_features_considered'])} candidates"),
        ("gini gap", f"{m['train_gini']:.3f} → {m['test_gini']:.3f}"),
        ("profit optimum",
         f"{pct(m['profit_max_approval_rate'])} of applicants, at "
         f"{article(pct(m['profit_max_bad_rate']))} "
         f"{pct(m['profit_max_bad_rate'])} bad rate"),
        ("bad rate at 70%",
         f"{pct(m['baseline_bad_rate'])} to {pct(m['bad_rate_at_70pct_approval'])}"),
    ]
    for name in dropped:
        claims.append((f"dropped feature named: {name}", f"`{name}`"))
    if stability:
        psi = stability.get("psi_in_train_early_vs_late", {})
        thr = stability.get("threshold")
        for name in dropped:
            if name in psi:
                claims.append((f"in-train PSI of {name}", f"{psi[name]:.2f}"))
        if thr is not None:
            claims.append(("drift threshold", f"{thr}"))
    return claims


def check(readme: str, m: dict, stability: dict | None = None) -> list[str]:
    """Every failure, not just the first - a partial report invites a partial fix."""
    failures = []
    for row in table_rows(m):
        if row not in readme:
            failures.append(f"table row missing or stale:\n    want: {row}")
    for name, frag in prose_claims(m, stability):
        if frag not in readme:
            failures.append(f"prose claim ({name}) missing or stale:\n    want: {frag}")
    return failures


def load(artifacts: Path) -> tuple[dict, dict | None]:
    m = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    sp = artifacts / "stability.json"
    s = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
    return m, s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--print-table", action="store_true",
                    help="emit the Results table for pasting into README.md")
    ap.add_argument("--check", action="store_true",
                    help="verify README.md against the metrics (default)")
    args = ap.parse_args()

    art = Path(args.artifacts)
    if not (art / "metrics.json").exists():
        print(f"{art / 'metrics.json'} not found - run `make smoke` first",
              file=sys.stderr)
        return 1
    m, stability = load(art)

    if args.print_table:
        print(render_table(m))
        if not args.check:
            return 0

    readme = Path(args.readme)
    if not readme.exists():
        print(f"{readme} not found", file=sys.stderr)
        return 1

    failures = check(readme.read_text(encoding="utf-8"), m, stability)
    if failures:
        print(f"{readme} disagrees with {art / 'metrics.json'} in "
              f"{len(failures)} place(s):\n", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        print("\nRe-run the pipeline and paste what it printed; do not edit the "
              "numbers by hand.", file=sys.stderr)
        return 1

    print(f"{readme}: every quoted number matches {art / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
