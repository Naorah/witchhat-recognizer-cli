from __future__ import annotations

import json
from pathlib import Path

from wha.data.svg_loader import svg_to_sample


def load_sample(path: str | Path) -> dict:
    """Load a drawing sample from JSON or SVG."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sample not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    if suffix == ".svg":
        return svg_to_sample(path)
    raise ValueError(f"Unsupported sample format: {suffix} (use .json or .svg)")
