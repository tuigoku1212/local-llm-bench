"""Small, dependency-free robust statistics: median, quartiles, IQR.

Quartiles use linear interpolation between order statistics (Hyndman & Fan type 7), which is
the default of ``numpy.percentile`` and of R's ``quantile``. With five repetitions this makes
Q1 and Q3 the 2nd and 4th order statistics exactly.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


def _clean(values: Iterable[float | int | None]) -> list[float]:
    out = []
    for v in values:
        if v is None:
            continue
        f = float(v)
        if math.isnan(f):
            continue
        out.append(f)
    return sorted(out)


def quantile(values: Iterable[float | int | None], q: float) -> float:
    """Type-7 quantile of the non-missing values. Raises ``ValueError`` if there are none."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    xs = _clean(values)
    if not xs:
        raise ValueError("quantile of an empty sequence")
    h = (len(xs) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


def median(values: Iterable[float | int | None]) -> float:
    return quantile(values, 0.5)


def iqr(values: Iterable[float | int | None]) -> float:
    xs = _clean(values)
    return quantile(xs, 0.75) - quantile(xs, 0.25)


@dataclass(frozen=True)
class Summary:
    n: int
    median: float
    q1: float
    q3: float
    min: float
    max: float

    @property
    def iqr(self) -> float:
        return self.q3 - self.q1

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "median": self.median,
            "q1": self.q1,
            "q3": self.q3,
            "iqr": self.iqr,
            "min": self.min,
            "max": self.max,
        }


def summarize(values: Iterable[float | int | None]) -> Summary | None:
    """Summary of the non-missing values, or ``None`` when there are none."""
    xs = _clean(values)
    if not xs:
        return None
    return Summary(
        n=len(xs),
        median=quantile(xs, 0.5),
        q1=quantile(xs, 0.25),
        q3=quantile(xs, 0.75),
        min=xs[0],
        max=xs[-1],
    )
