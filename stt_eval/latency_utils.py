from __future__ import annotations

import math
from typing import Iterable, Optional


def percentile(values: Iterable[float], p: float) -> Optional[float]:
    vals = [float(x) for x in values if x is not None]
    if not vals:
        return None
    vals.sort()
    if p <= 0:
        return vals[0]
    if p >= 100:
        return vals[-1]
    k = (len(vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return vals[int(k)]
    d0 = vals[f] * (c - k)
    d1 = vals[c] * (k - f)
    return d0 + d1


def mean(values: Iterable[float]) -> Optional[float]:
    vals = [float(x) for x in values if x is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)
