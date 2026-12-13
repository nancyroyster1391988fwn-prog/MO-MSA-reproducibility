from __future__ import annotations

import numpy as np


def nondominated(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    keep = np.ones(len(points), dtype=bool)
    for i, p in enumerate(points):
        if not keep[i]:
            continue
        dominated = np.all(points >= p, axis=1) & np.any(points > p, axis=1)
        if dominated.any():
            keep[i] = False
    return points[keep]


def pareto_indices(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    return np.asarray([not np.any(np.all(p >= p[i], axis=1) & np.any(p > p[i], axis=1)) for i in range(len(p))])


def hypervolume_min(points_min: np.ndarray, reference: np.ndarray) -> float:
    """Exact recursive HV for minimization vectors, up to three objectives."""
    p = np.asarray(points_min, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(ref) or p.shape[1] > 3:
        raise ValueError("HV supports 1-3 objectives matching the reference point")
    p = p[np.all(p < ref, axis=1)]
    if len(p) == 0:
        return 0.0
    p = np.unique(p, axis=0)
    if p.shape[1] == 1:
        return float(max(0.0, ref[0] - np.min(p[:, 0])))
    p = p[np.argsort(p[:, 0])]
    volume, prev = 0.0, ref[0]
    for i in range(len(p) - 1, -1, -1):
        width = prev - p[i, 0]
        if width > 0:
            volume += width * hypervolume_min(p[: i + 1, 1:], ref[1:])
            prev = p[i, 0]
    return float(volume)


def normalize_objectives(fitness: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    span = np.maximum(np.asarray(upper) - np.asarray(lower), 1e-12)
    return (np.asarray(fitness, dtype=float) - lower) / span


def spacing(points: np.ndarray) -> float:
    p = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(p) < 2:
        return 0.0
    d = np.asarray([np.min(np.sum(np.abs(p[i] - np.delete(p, i, axis=0)), axis=1)) for i in range(len(p))])
    return float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def igd_plus(approx: np.ndarray, reference: np.ndarray) -> float:
    a, r = np.asarray(approx), np.asarray(reference)
    if len(a) == 0 or len(r) == 0:
        return float("inf")
    distances = []
    for y in r:
        delta = np.maximum(a - y, 0.0)
        distances.append(np.sqrt(np.min(np.sum(delta * delta, axis=1))))
    return float(np.mean(distances))

