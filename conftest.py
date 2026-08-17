"""Makes the repository root importable under pytest.

Without this file, `pytest tests -q` fails with `ModuleNotFoundError: No module
named 'src'`. Under pytest's default (prepend) import mode only the test
directory is added to sys.path, not the rootdir, so `from src.data import ...`
cannot resolve. pytest inserts the directory containing the topmost conftest.py
into sys.path, so the mere existence of this file at the root fixes the import
for every test module.

This bit me in a way worth recording: the bundled fallback runner in
scripts/selftest.py adds the root to sys.path itself, so the suite passed there
while `pytest tests -q` - the command in the Makefile and in CI - was broken the
whole time. A green local run said nothing about the command CI actually runs.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
