"""Run the test suite with or without pytest installed.

    python scripts/selftest.py
    python scripts/selftest.py --only excludes_own_cohort

If pytest is importable, this just delegates to it. If not, it falls back to a
minimal built-in runner plus the shim in scripts/_pytest_shim/, so `make test`
works in an environment with no package index. The fallback is a convenience,
not a replacement: use real pytest when you have it.

`--only SUBSTRING` keeps tests whose label contains SUBSTRING (pytest's -k in
the pytest branch). scripts/mutate.py uses it to run just the tests that pin the
point-in-time invariant, so a mutant that breaks something unrelated is not
mistaken for a mutant that the leakage tests caught.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHIM = ROOT / "scripts" / "_pytest_shim"


def have_pytest() -> bool:
    return importlib.util.find_spec("pytest") is not None


def run_with_pytest(only: str | None = None) -> int:
    import pytest

    # The root is also put on sys.path by conftest.py; doing it here too means
    # this branch does not depend on pytest's rootdir detection.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    print(f"running with pytest {pytest.__version__}\n")
    args = ["-q", str(ROOT / "tests")]
    if only:
        args += ["-k", only]
    return pytest.main(args)


def _builtin_fixture(name, cache):
    """pytest's built-in fixtures that the tests actually use.

    Only `tmp_path` so far. Real pytest cleans these up per test; here they land
    under a single temporary directory that the OS reclaims, which is adequate
    for a fallback runner.
    """
    if name == "tmp_path":
        import tempfile

        d = Path(tempfile.mkdtemp(prefix="selftest-"))
        _TMPDIRS.append(d)
        return d
    return None


_TMPDIRS: list = []


def _fixture_value(name, cls, inst, module, cache):
    """Resolve one fixture by name. Class fixtures shadow module fixtures."""
    if name in cache:
        return cache[name]

    fx, owner = None, None
    if cls is not None and name in vars(cls):
        fx, owner = vars(cls)[name], "class"
    elif hasattr(module, name):
        fx, owner = getattr(module, name), "module"

    if fx is None or not callable(fx):
        builtin = _builtin_fixture(name, cache)
        if builtin is not None:
            cache[name] = builtin
            return builtin
        raise AssertionError(f"no fixture named {name!r}")

    sub = {
        p: _fixture_value(p, cls, inst, module, cache)
        for p in inspect.signature(fx).parameters
        if p != "self"
    }
    cache[name] = fx(inst, **sub) if owner == "class" else fx(**sub)
    return cache[name]


def _call(func, cls, module) -> None:
    inst = cls() if cls is not None else None
    cache: dict = {}
    kwargs = {
        p: _fixture_value(p, cls, inst, module, cache)
        for p in inspect.signature(func).parameters
        if p != "self"
    }
    func(inst, **kwargs) if cls is not None else func(**kwargs)


def run_fallback(only: str | None = None) -> int:
    sys.path.insert(0, str(SHIM))
    sys.path.insert(0, str(ROOT))
    from pytest import _Skipped  # the shim

    print("pytest not installed - using the bundled minimal runner")
    print("(install pytest for real reporting: pip install pytest)\n")
    if only:
        print(f"filter: only tests matching {only!r}\n")

    passed = failed = skipped = 0
    failures: list[tuple[str, str]] = []
    selected = 0

    for path in sorted((ROOT / "tests").glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)

        items: list[tuple[str, object, object]] = []
        for name, obj in vars(module).items():
            if name.startswith("test_") and inspect.isfunction(obj):
                items.append((f"{path.stem}::{name}", obj, None))
            elif name.startswith("Test") and inspect.isclass(obj):
                for mname, meth in vars(obj).items():
                    if mname.startswith("test_") and inspect.isfunction(meth):
                        items.append((f"{path.stem}::{name}::{mname}", meth, obj))

        for label, func, cls in items:
            if only and only not in label:
                continue
            selected += 1
            try:
                _call(func, cls, module)
                passed += 1
                sys.stdout.write(".")
            except _Skipped:
                skipped += 1
                sys.stdout.write("s")
            except Exception:
                failed += 1
                sys.stdout.write("F")
                failures.append((label, traceback.format_exc()))
            sys.stdout.flush()

    print("\n")
    for label, tb in failures:
        print("=" * 70)
        print("FAILED", label)
        print(tb)

    print(f"{passed} passed, {failed} failed, {skipped} skipped")

    # A filter that matches nothing must not look like success. This is the
    # failure mode that makes mutation testing lie: point it at a test name that
    # no longer exists and every mutant is "killed" by an empty run.
    if only and selected == 0:
        print(f"ERROR: filter {only!r} matched no tests")
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    only = None
    if "--only" in args:
        i = args.index("--only")
        if i + 1 >= len(args):
            raise SystemExit("--only needs a value")
        only = args[i + 1]
    raise SystemExit(
        run_with_pytest(only) if have_pytest() else run_fallback(only)
    )
