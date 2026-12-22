"""Shared empirical reference front and normalized quality metrics."""
from __future__ import annotations

from math import dist, isfinite


def nondominated(points):
    unique = list(dict.fromkeys(tuple(p) for p in points))
    return [p for p in unique if not any(all(x <= y for x, y in zip(q, p)) and
                                        any(x < y for x, y in zip(q, p)) for q in unique if q != p)]


def bounds(points):
    if not points:
        raise ValueError("reference front is empty")
    if any(len(p) != 3 or not all(isfinite(x) for x in p) for p in points):
        raise ValueError("invalid reference front")
    return tuple((min(p[i] for p in points), max(p[i] for p in points)) for i in range(3))


def normalize(points, limits):
    if len(limits) != 3 or any(not isfinite(lo) or not isfinite(hi) or hi < lo for lo, hi in limits):
        raise ValueError("invalid normalization bounds")
    return [tuple((p[i] - lo) / (hi - lo) if hi > lo else p[i] - lo
                  for i, (lo, hi) in enumerate(limits)) for p in points]


def igd(points, reference):
    if not reference:
        raise ValueError("reference front is empty")
    if not points:
        return float("inf")
    return sum(min(dist(q, p) for p in points) for q in reference) / len(reference)


def igd_plus(points, reference):
    if not reference:
        raise ValueError("reference front is empty")
    if not points:
        return float("inf")
    return sum(min(sum(max(a - r, 0.0) ** 2 for a, r in zip(point, ref)) ** .5
                   for point in points) for ref in reference) / len(reference)


def hv3(points, reference=(1.1, 1.1, 1.1)):
    """Exact 3D union of minimization boxes via axis-aligned cell sweep."""
    points = [p for p in nondominated(points) if all(p[i] < reference[i] for i in range(3))]
    if not points:
        return 0.0
    axes = [sorted(set([p[i] for p in points] + [reference[i]])) for i in range(3)]
    volume = 0.0
    for xi, x in enumerate(axes[0][:-1]):
        for yi, y in enumerate(axes[1][:-1]):
            eligible = [p[2] for p in points if p[0] <= x and p[1] <= y]
            if eligible:
                volume += (axes[0][xi + 1] - x) * (axes[1][yi + 1] - y) * (reference[2] - min(eligible))
    return volume
