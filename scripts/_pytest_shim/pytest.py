"""Minimal `pytest` stand-in.

This exists ONLY so the test suite can run in an environment where pytest
cannot be installed (no package index, locked-down CI image). It implements the
handful of pytest features this project's tests actually use: `approx`,
`raises`, and `fixture`.

Do not develop against this. Install the real thing:

    pip install pytest && pytest tests -q

It is placed under scripts/_pytest_shim/ so it is only importable when
scripts/selftest.py explicitly puts that directory on sys.path. It will never
shadow a real pytest installation during normal use.
"""

from __future__ import annotations

import math


class ApproxBase:
    # numpy would otherwise win the `array == approx` dispatch and return an
    # elementwise boolean array. Both hooks make ndarray defer to our __eq__.
    __array_priority__ = 100
    __array_ufunc__ = None

    def __init__(self, expected, rel=None, abs=None):
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _tol(self, exp) -> float:
        if self.abs is not None and self.rel is not None:
            return max(self.abs, self.rel * abs(exp))
        if self.abs is not None:
            return self.abs
        rel = self.rel if self.rel is not None else 1e-6
        return max(rel * abs(exp), 1e-12)

    def _scalar_eq(self, got, exp) -> bool:
        if isinstance(exp, float) and math.isnan(exp):
            return isinstance(got, float) and math.isnan(got)
        try:
            return abs(float(got) - float(exp)) <= self._tol(float(exp))
        except (TypeError, ValueError):
            return got == exp

    def __eq__(self, other) -> bool:
        exp = self.expected
        if _is_seq(exp) or _is_seq(other):
            a, b = _as_list(other), _as_list(exp)
            if len(a) != len(b):
                return False
            return all(self._scalar_eq(x, y) for x, y in zip(a, b))
        return self._scalar_eq(other, exp)

    def __ne__(self, other) -> bool:
        return not self.__eq__(other)

    def __repr__(self) -> str:
        return f"approx({self.expected!r}, rel={self.rel}, abs={self.abs})"


def _is_seq(x) -> bool:
    if isinstance(x, (str, bytes)):
        return False
    return hasattr(x, "__len__") and hasattr(x, "__iter__")


def _as_list(x) -> list:
    if _is_seq(x):
        try:
            return list(x.ravel()) if hasattr(x, "ravel") else list(x)
        except Exception:
            return list(x)
    return [x]


def approx(expected, rel=None, abs=None):
    return ApproxBase(expected, rel=rel, abs=abs)


class _Raises:
    def __init__(self, expected, match=None):
        self.expected = expected
        self.match = match
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError(f"DID NOT RAISE {self.expected}")
        if not issubclass(exc_type, self.expected):
            return False
        self.value = exc
        return True


def raises(expected, match=None):
    return _Raises(expected, match=match)


def fixture(func=None, **_kwargs):
    """Mark a function as a fixture. Scope/params are ignored by the runner."""

    def wrap(f):
        f.__is_fixture__ = True
        return f

    return wrap(func) if func is not None else wrap


class _Skipped(Exception):
    pass


def skip(reason: str = ""):
    raise _Skipped(reason)


class _MarkStub:
    def __getattr__(self, _name):
        def deco(*args, **kwargs):
            if args and callable(args[0]):
                return args[0]
            return lambda f: f

        return deco


mark = _MarkStub()
