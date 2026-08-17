"""Fetch the public datasets into ./data.

    python scripts/get_data.py german     # no account needed
    python scripts/get_data.py sba        # prints Kaggle instructions

German Credit comes straight from the UCI repository over HTTPS. SBA national
lives on Kaggle, which requires an account, so this script tells you exactly
what to download and where to put it rather than pretending it can fetch it.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

GERMAN_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
    "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
]

SBA_INSTRUCTIONS = """
SBA national loan data (recommended primary dataset)
----------------------------------------------------
Kaggle requires a login, so download it by hand:

  1. Go to kaggle.com and search: "Should This Loan be Approved or Denied?"
     (dataset by Min Li / Amy Mickel / Stanley Taylor, ~899k SBA loans 1987-2014)
  2. Download SBAnational.csv
  3. Move it to: {path}

Then run:
  python -m src.train --dataset sba --data data/SBAnational.csv --nrows 200000

Start with --nrows while you iterate; drop it for the final run. Prefer this
dataset over German Credit: it is business lending rather than consumer, it has
approval dates for a genuine out-of-time split, and at ~899k rows the SQL
feature layer is doing real work rather than a demonstration of one.
"""


def fetch_german() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / "german.data"

    if target.exists():
        print(f"already present: {target} ({target.stat().st_size:,} bytes)")
        return 0

    last_err = None
    for url in GERMAN_URLS:
        try:
            print(f"downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                blob = resp.read()
            if url.endswith(".zip"):
                import io
                import zipfile

                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    name = next(n for n in z.namelist() if n.endswith("german.data"))
                    blob = z.read(name)
            target.write_bytes(blob)
            print(f"wrote {target} ({len(blob):,} bytes)")
            print(f"sha256 {hashlib.sha256(blob).hexdigest()[:16]}...")
            print("\nsanity check:")
            lines = blob.decode("utf-8", "replace").strip().splitlines()
            print(f"  {len(lines)} rows, {len(lines[0].split())} fields per row")
            print("  expected: 1000 rows, 21 fields")
            print("\nnow run:  python -m src.train --dataset german --data data/german.data")
            return 0
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"  failed: {exc}")

    print(
        f"\nCould not download automatically ({last_err}).\n"
        "Fetch it manually from the UCI Machine Learning Repository\n"
        '(search "Statlog German Credit Data"), then place german.data in ./data/',
        file=sys.stderr,
    )
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["german", "sba"])
    args = ap.parse_args()

    if args.dataset == "german":
        return fetch_german()
    print(SBA_INSTRUCTIONS.format(path=DATA_DIR / "SBAnational.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
