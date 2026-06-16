from __future__ import annotations

from pathlib import Path

import pandas as pd

from wha.data.loader import _as_strokes


def row_to_sample(row: pd.Series) -> dict:
    pose = row.get("pose")
    if pose is None or (isinstance(pose, float) and pd.isna(pose)):
        pose = {}
    if not isinstance(pose, dict):
        pose = {}
    return {
        "id": str(row["id"]),
        "sample_id": str(row.get("sample_id", row["id"])),
        "sign": str(row["sign"]),
        "data": _as_strokes(row["data"]),
        "pose": pose,
    }


def _append_row_parquet(row: dict, parquet_path: Path, extra_cols: dict | None = None) -> None:
    parquet_path = Path(parquet_path)
    payload = {
        "id": row["id"],
        "sample_id": row.get("sample_id", row["id"]),
        "sign": row["sign"],
        "data": row["data"],
        "pose": row.get("pose"),
    }
    if extra_cols:
        payload.update(extra_cols)
    new_df = pd.DataFrame([payload])
    if parquet_path.exists() and parquet_path.stat().st_size > 0:
        try:
            df = pd.read_parquet(parquet_path)
            if "id" in df.columns and str(row["id"]) in set(df["id"].astype(str).tolist()):
                return
            df = pd.concat([df, new_df], ignore_index=True)
        except Exception:
            df = new_df
    else:
        df = new_df
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)


def remove_ids_from_parquet(parquet_path: str | Path, ids: set[str]) -> int:
    parquet_path = Path(parquet_path)
    if not parquet_path.exists() or parquet_path.stat().st_size == 0:
        return 0
    df = pd.read_parquet(parquet_path)
    before = len(df)
    df = df[~df["id"].astype(str).isin(ids)].reset_index(drop=True)
    removed = before - len(df)
    if removed:
        df.to_parquet(parquet_path, index=False)
    return removed


def load_valid_review_queue(
    source_parquet: str | Path,
    excluded_parquet: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    source_parquet = Path(source_parquet)
    df = pd.read_parquet(source_parquet)
    excluded_ids: set[str] = set()
    excluded_path = Path(excluded_parquet)
    if excluded_path.exists() and excluded_path.stat().st_size > 0:
        excluded_ids = set(pd.read_parquet(excluded_path)["id"].astype(str).tolist())
    if excluded_ids:
        df = df[~df["id"].astype(str).isin(excluded_ids)].reset_index(drop=True)
    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=int(max_samples), random_state=seed).reset_index(drop=True)
    return df


def load_rejected_review_queue(
    rejected_parquet: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    rejected_parquet = Path(rejected_parquet)
    if not rejected_parquet.exists() or rejected_parquet.stat().st_size == 0:
        return pd.DataFrame(columns=["id", "sample_id", "sign", "data", "pose"])
    df = pd.read_parquet(rejected_parquet)
    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=int(max_samples), random_state=seed).reset_index(drop=True)
    return df


def move_valid_to_invalid(
    row: pd.Series,
    rejected_parquet: str | Path,
    excluded_parquet: str | Path,
    reason: str = "curated_invalid",
) -> None:
    sample = row_to_sample(row)
    sample_id = str(sample["id"])
    rejected_row = {
        "id": sample_id,
        "sample_id": sample.get("sample_id", sample_id),
        "sign": sample["sign"],
        "data": sample["data"],
        "pose": sample.get("pose"),
        "synthetic": bool(row.get("synthetic", False)) if "synthetic" in row.index else False,
        "source_id": str(row.get("source_id", "")) if "source_id" in row.index else "",
        "review_status": "rejected",
        "reject_reason": reason,
    }
    _append_row_parquet(rejected_row, rejected_parquet)
    _append_row_parquet(
        sample,
        excluded_parquet,
        extra_cols={"review_status": "excluded_from_valid", "reject_reason": reason},
    )


def restore_invalid_to_valid(
    row: pd.Series,
    rejected_parquet: str | Path,
    restored_parquet: str | Path,
    excluded_parquet: str | Path,
) -> None:
    sample = row_to_sample(row)
    sample_id = str(sample["id"])
    remove_ids_from_parquet(rejected_parquet, {sample_id})
    remove_ids_from_parquet(excluded_parquet, {sample_id})
    restored_row = {
        "id": sample_id,
        "sample_id": sample.get("sample_id", sample_id),
        "sign": sample["sign"],
        "data": sample["data"],
        "pose": sample.get("pose"),
        "synthetic": bool(row.get("synthetic", False)) if "synthetic" in row.index else False,
        "source_id": str(row.get("source_id", "")) if "source_id" in row.index else "",
        "review_status": "restored_valid",
    }
    _append_row_parquet(restored_row, restored_parquet)


def merge_curated_dataset(
    base_parquet_path: str | Path,
    output_parquet_path: str | Path,
    accepted_parquet_path: str | Path | None = None,
    restored_parquet_path: str | Path | None = None,
    excluded_parquet_path: str | Path | None = None,
) -> dict[str, int]:
    """Build a curated valid dataset: base + overlays, minus excluded IDs."""
    base_df = pd.read_parquet(base_parquet_path)
    before = len(base_df)

    excluded_ids: set[str] = set()
    excluded_path = Path(excluded_parquet_path) if excluded_parquet_path else None
    if excluded_path and excluded_path.exists() and excluded_path.stat().st_size > 0:
        excluded_ids = set(pd.read_parquet(excluded_path)["id"].astype(str).tolist())

    overlays: list[pd.DataFrame] = []
    for path in (accepted_parquet_path, restored_parquet_path):
        if not path:
            continue
        p = Path(path)
        if p.exists() and p.stat().st_size > 0:
            df = pd.read_parquet(p)
            keep_cols = [c for c in ["id", "sample_id", "sign", "data", "pose"] if c in df.columns]
            overlays.append(df[keep_cols])

    merged = base_df
    for overlay in overlays:
        merged = pd.concat([merged, overlay], ignore_index=True)

    if excluded_ids:
        merged = merged[~merged["id"].astype(str).isin(excluded_ids)].reset_index(drop=True)

    merged = merged.drop_duplicates(subset=["id"], keep="last")
    output_parquet_path = Path(output_parquet_path)
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_parquet_path, index=False)
    return {
        "base_rows": before,
        "output_rows": len(merged),
        "excluded_ids": len(excluded_ids),
        "overlay_frames": len(overlays),
    }
