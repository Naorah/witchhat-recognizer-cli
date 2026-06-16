import pandas as pd

from wha.curate.parquet_ops import (
    load_rejected_review_queue,
    load_valid_review_queue,
    merge_curated_dataset,
    move_valid_to_invalid,
    remove_ids_from_parquet,
    restore_invalid_to_valid,
)


def _row(sign: str, sample_id: str, synthetic: bool = False) -> dict:
    return {
        "id": sample_id,
        "sample_id": sample_id,
        "sign": sign,
        "data": [[{"x": 0.1, "y": 0.1, "t": 0}, {"x": 0.9, "y": 0.9, "t": 1}]],
        "pose": {"center_x": 0.5, "center_y": 0.5},
        "synthetic": synthetic,
    }


def test_move_valid_to_invalid_and_restore(tmp_path):
    source = tmp_path / "valid.parquet"
    rejected = tmp_path / "rejected.parquet"
    excluded = tmp_path / "excluded.parquet"
    restored = tmp_path / "restored.parquet"

    pd.DataFrame([_row("water", "a1"), _row("fire", "a2")]).to_parquet(source, index=False)
    df = load_valid_review_queue(source, excluded)
    assert len(df) == 2

    move_valid_to_invalid(df.iloc[0], rejected, excluded)
    df = load_valid_review_queue(source, excluded)
    assert len(df) == 1
    assert set(df["id"].astype(str)) == {"a2"}
    assert len(pd.read_parquet(rejected)) == 1
    assert len(pd.read_parquet(excluded)) == 1

    rejected_df = load_rejected_review_queue(rejected)
    restore_invalid_to_valid(rejected_df.iloc[0], rejected, restored, excluded)
    assert len(load_rejected_review_queue(rejected)) == 0
    assert len(pd.read_parquet(restored)) == 1
    df = load_valid_review_queue(source, excluded)
    assert len(df) == 2


def test_merge_curated_applies_excluded_and_restored(tmp_path):
    base = tmp_path / "base.parquet"
    excluded = tmp_path / "excluded.parquet"
    restored = tmp_path / "restored.parquet"
    output = tmp_path / "merged.parquet"

    pd.DataFrame([_row("water", "b1"), _row("fire", "b2")]).to_parquet(base, index=False)
    move_valid_to_invalid(pd.Series(_row("water", "b1")), tmp_path / "rej.parquet", excluded)
    pd.DataFrame([_row("earth", "r1")]).to_parquet(restored, index=False)

    stats = merge_curated_dataset(base, output, excluded_parquet_path=excluded, restored_parquet_path=restored)
    merged = pd.read_parquet(output)
    ids = set(merged["id"].astype(str))
    assert "b1" not in ids
    assert "b2" in ids
    assert "r1" in ids
    assert stats["output_rows"] == 2


def test_remove_ids_from_parquet(tmp_path):
    path = tmp_path / "data.parquet"
    pd.DataFrame([_row("water", "x1"), _row("fire", "x2")]).to_parquet(path, index=False)
    removed = remove_ids_from_parquet(path, {"x1"})
    assert removed == 1
    assert len(pd.read_parquet(path)) == 1
