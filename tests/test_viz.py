import json
from pathlib import Path

from wha.viz.strokes import render_sample_png, render_sample_pil

FIXTURES = Path(__file__).parent / "fixtures"


def test_render_sample_png(tmp_path):
    sample = json.loads((FIXTURES / "sample.json").read_text(encoding="utf-8"))
    out = tmp_path / "preview.png"
    render_sample_png(sample, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_render_sample_pil():
    sample = json.loads((FIXTURES / "sample.json").read_text(encoding="utf-8"))
    image = render_sample_pil(sample, size=256)
    assert image.size == (256, 256)
