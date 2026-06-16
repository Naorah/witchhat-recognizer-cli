import json
from pathlib import Path

import pandas as pd

from wha.synthetic.generator import generate_synthetic_batch


def _make_parquet(path: Path, n: int) -> None:
    rows = [
        {
            "id": f"id_{i}",
            "sample_id": f"id_{i}",
            "sign": "water",
            "data": [[{"x": 0.1, "y": 0.1, "t": 0}, {"x": 0.2 + i * 0.001, "y": 0.2, "t": 1}]],
            "pose": {"center_x": 0.5, "center_y": 0.5},
        }
        for i in range(n)
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_max_samples_random_unique(tmp_path):
    parquet = tmp_path / "data.parquet"
    _make_parquet(parquet, 200)

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    generate_synthetic_batch(parquet, out_a, variants_per_sample=1, seed=7, max_samples=50)
    generate_synthetic_batch(parquet, out_b, variants_per_sample=1, seed=7, max_samples=50)

    sources_a = {json.loads(p.read_text(encoding="utf-8"))["source_id"] for p in out_a.glob("*.json")}
    sources_b = {json.loads(p.read_text(encoding="utf-8"))["source_id"] for p in out_b.glob("*.json")}

    assert len(sources_a) == 50
    assert len(sources_b) == 50
    assert sources_a == sources_b

    first_fifty = {f"id_{i}" for i in range(50)}
    assert sources_a != first_fifty

    out_other_seed = tmp_path / "out_other"
    generate_synthetic_batch(parquet, out_other_seed, variants_per_sample=1, seed=99, max_samples=50)
    sources_other = {json.loads(p.read_text(encoding="utf-8"))["source_id"] for p in out_other_seed.glob("*.json")}
    assert len(sources_other) == 50
    assert sources_other != sources_a
