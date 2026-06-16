import pandas as pd

from wha.data.splits import build_label_map, stratified_split


def test_stratified_split_ratios():
    full = pd.concat(
        [
            pd.read_parquet("datasets/splits/train.parquet"),
            pd.read_parquet("datasets/splits/val.parquet"),
            pd.read_parquet("datasets/splits/test.parquet"),
        ]
    )
    train, val, test = stratified_split(full, random_state=42)
    total = len(full)
    assert abs(len(train) / total - 0.70) < 0.02
    assert abs(len(val) / total - 0.15) < 0.02
    assert abs(len(test) / total - 0.15) < 0.02
    assert set(build_label_map(train).keys()) == set(build_label_map(full).keys())
