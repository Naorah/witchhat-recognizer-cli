from __future__ import annotations

import numpy as np

from wha.data.loader import _as_strokes


def flatten_strokes(data: list[list[dict]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x, y, t arrays from stroke list."""
    xs, ys, ts = [], [], []
    for stroke in data:
        for pt in stroke:
            xs.append(float(pt["x"]))
            ys.append(float(pt["y"]))
            ts.append(float(pt["t"]))
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(ts, dtype=np.float32)


def strokes_to_points(data) -> tuple[np.ndarray, np.ndarray]:
    """Flatten strokes into (N, 3) array [x, y, t] and pen_up flags."""
    data = _as_strokes(data)
    points = []
    pen_up = []
    for si, stroke in enumerate(data):
        for pi, pt in enumerate(stroke):
            points.append([float(pt["x"]), float(pt["y"]), float(pt["t"])])
            pen_up.append(1.0 if si > 0 and pi == 0 else 0.0)
    if not points:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.array(points, dtype=np.float32), np.array(pen_up, dtype=np.float32)
