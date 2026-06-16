from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path


_PATH_CMD = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])([^MmLlHhVvCcSsQqTtAaZz]*)")


def _parse_numbers(chunk: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", chunk)]


def _path_to_strokes(d: str) -> list[list[dict[str, float]]]:
    strokes: list[list[dict[str, float]]] = []
    current: list[dict[str, float]] = []
    cx, cy = 0.0, 0.0
    start_x, start_y = 0.0, 0.0
    t = 0.0

    for cmd, chunk in _PATH_CMD.findall(d):
        nums = _parse_numbers(chunk)
        is_rel = cmd.islower()
        cmd = cmd.upper()

        if cmd == "M":
            i = 0
            while i + 1 < len(nums):
                if current:
                    strokes.append(current)
                    current = []
                x, y = nums[i], nums[i + 1]
                if is_rel:
                    x += cx
                    y += cy
                cx, cy = x, y
                start_x, start_y = x, y
                current.append({"x": x, "y": y, "t": t})
                t += 1.0
                i += 2
                while i + 1 < len(nums):
                    x, y = nums[i], nums[i + 1]
                    if is_rel:
                        x += cx
                        y += cy
                    cx, cy = x, y
                    current.append({"x": x, "y": y, "t": t})
                    t += 1.0
                    i += 2
        elif cmd == "L":
            i = 0
            while i + 1 < len(nums):
                x, y = nums[i], nums[i + 1]
                if is_rel:
                    x += cx
                    y += cy
                cx, cy = x, y
                current.append({"x": x, "y": y, "t": t})
                t += 1.0
                i += 2
        elif cmd == "H":
            for x in nums:
                if is_rel:
                    x += cx
                cx = x
                current.append({"x": cx, "y": cy, "t": t})
                t += 1.0
        elif cmd == "V":
            for y in nums:
                if is_rel:
                    y += cy
                cy = y
                current.append({"x": cx, "y": cy, "t": t})
                t += 1.0
        elif cmd == "Z":
            if current:
                current.append({"x": start_x, "y": start_y, "t": t})
                t += 1.0
                strokes.append(current)
                current = []

    if current:
        strokes.append(current)
    return strokes


def _normalize_strokes(strokes: list[list[dict[str, float]]]) -> list[list[dict[str, float]]]:
    if not strokes:
        return strokes
    xs, ys = [], []
    for stroke in strokes:
        for pt in stroke:
            xs.append(pt["x"])
            ys.append(pt["y"])
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1e-6)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    out: list[list[dict[str, float]]] = []
    for stroke in strokes:
        normed = []
        for pt in stroke:
            normed.append(
                {
                    "x": (pt["x"] - cx) / span + 0.5,
                    "y": (pt["y"] - cy) / span + 0.5,
                    "t": pt["t"],
                }
            )
        out.append(normed)
    return out


def svg_to_sample(path: str | Path, sign: str = "") -> dict:
    """Parse an SVG file into the WHA sample format (strokes in 0-1 coords)."""
    path = Path(path)
    tree = ET.parse(path)
    root = tree.getroot()
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    strokes: list[list[dict[str, float]]] = []
    for elem in root.iter(f"{ns}path"):
        d = elem.get("d")
        if d:
            strokes.extend(_path_to_strokes(d))

    if not strokes:
        for tag in ("line", "polyline", "polygon"):
            for elem in root.iter(f"{ns}{tag}"):
                if tag == "line":
                    x1 = float(elem.get("x1", 0))
                    y1 = float(elem.get("y1", 0))
                    x2 = float(elem.get("x2", 0))
                    y2 = float(elem.get("y2", 0))
                    strokes.append(
                        [
                            {"x": x1, "y": y1, "t": 0.0},
                            {"x": x2, "y": y2, "t": 1.0},
                        ]
                    )
                else:
                    points_attr = elem.get("points", "")
                    nums = _parse_numbers(points_attr)
                    stroke = []
                    for i in range(0, len(nums) - 1, 2):
                        stroke.append({"x": nums[i], "y": nums[i + 1], "t": float(i // 2)})
                    if stroke:
                        strokes.append(stroke)

    strokes = _normalize_strokes(strokes)
    return {
        "id": path.stem,
        "sign": sign,
        "data": strokes,
        "pose": {},
    }
