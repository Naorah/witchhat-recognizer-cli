from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt

from wha.data.loader import _as_strokes


def _draw_sample_figure(sample: dict, title: str | None = None):
    strokes = _as_strokes(sample.get("data", []))
    sign = title if title is not None else str(sample.get("sign", ""))
    fig, ax = plt.subplots(figsize=(5, 5), facecolor="white")
    for stroke in strokes:
        if not stroke:
            continue
        xs = [float(p["x"]) for p in stroke]
        ys = [float(p["y"]) for p in stroke]
        ax.plot(xs, ys, color="black", linewidth=1.8, solid_capstyle="round")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1.0, 0.0)
    ax.set_aspect("equal")
    ax.set_title(sign)
    ax.axis("off")
    return fig


def render_sample_png(sample: dict, output_path: str | Path, title: str | None = None) -> Path:
    """Render stroke data to a PNG image."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = _draw_sample_figure(sample, title=title)
    fig.savefig(output_path, bbox_inches="tight", dpi=120, facecolor="white")
    plt.close(fig)
    return output_path


def render_sample_pil(sample: dict, size: int = 480, title: str | None = None):
    """Render stroke data to a PIL Image (for GUI preview)."""
    from PIL import Image

    fig = _draw_sample_figure(sample, title=title)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=120, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    image = Image.open(buffer)
    if size > 0:
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    return image


def open_image(path: str | Path) -> None:
    """Open an image file with the system default viewer."""
    path = str(Path(path).resolve())
    if sys.platform == "win32":
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.run(["open", path], check=False)
    else:
        subprocess.run(["xdg-open", path], check=False)


def preview_sample(sample: dict, prefix: str = "wha_preview") -> Path:
    """Write a temporary PNG and open it in the default image viewer."""
    tmp = Path(tempfile.gettempdir())
    sample_id = str(sample.get("id", "sample"))
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in sample_id)
    output_path = tmp / f"{prefix}_{safe_id}.png"
    render_sample_png(sample, output_path)
    open_image(output_path)
    return output_path
