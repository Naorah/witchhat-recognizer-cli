import json
from pathlib import Path

import pytest

from wha.data.svg_loader import svg_to_sample
from wha.inference.nearest import NO_MATCH
from wha.inference.sample_loader import load_sample
from wha.inference.threshold import load_threshold, resolve_threshold, save_threshold
from wha.synthetic.generator import generate_variant


FIXTURES = Path(__file__).parent / "fixtures"


def test_load_json_sample():
    sample = load_sample(FIXTURES / "sample.json")
    assert sample["sign"] == "water"
    assert len(sample["data"]) == 2


def test_load_svg_sample():
    sample = load_sample(FIXTURES / "sample.svg")
    assert len(sample["data"]) >= 1
    for stroke in sample["data"]:
        for pt in stroke:
            assert 0.0 <= pt["x"] <= 1.0
            assert 0.0 <= pt["y"] <= 1.0


def test_svg_to_sample_normalized():
    sample = svg_to_sample(FIXTURES / "sample.svg")
    xs = [pt["x"] for stroke in sample["data"] for pt in stroke]
    ys = [pt["y"] for stroke in sample["data"] for pt in stroke]
    assert max(xs) - min(xs) <= 1.0
    assert max(ys) - min(ys) <= 1.0


def test_resolve_threshold_default(tmp_path):
    assert resolve_threshold(tmp_path) == 0.5


def test_save_and_load_threshold(tmp_path):
    info = {"similarity_threshold": 0.72, "percentile": 5.0}
    save_threshold(tmp_path, info)
    loaded = load_threshold(tmp_path)
    assert loaded["similarity_threshold"] == 0.72
    assert resolve_threshold(tmp_path) == 0.72


def test_resolve_threshold_override(tmp_path):
    assert resolve_threshold(tmp_path, override=0.9) == 0.9


def test_generate_variant():
    strokes = [
        [{"x": 0.1, "y": 0.1, "t": 0}, {"x": 0.5, "y": 0.5, "t": 10}],
        [{"x": 0.6, "y": 0.6, "t": 20}, {"x": 0.8, "y": 0.7, "t": 30}],
    ]
    sample = generate_variant(strokes, "fire", "src_1", rng=__import__("numpy").random.default_rng(0))
    assert sample["sign"] == "fire"
    assert sample["synthetic"] is True
    assert len(sample["data"]) >= 1


def test_no_match_constant():
    assert NO_MATCH == "NO_MATCH"


def test_unsupported_format(tmp_path):
    bad = tmp_path / "sample.txt"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_sample(bad)
