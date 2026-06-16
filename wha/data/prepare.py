from __future__ import annotations

from pathlib import Path

from rich.console import Console

from wha.data.loader import load_parquet
from wha.data.quality import run_quality_checks
from wha.data.splits import build_label_map, save_splits, stratified_split
from wha.data.stats import compute_dataset_stats, save_stats_report

console = Console()


def run_prepare(
    input_path: str | Path = "dataset.parquet",
    splits_dir: str | Path = "datasets/splits",
    reports_dir: str | Path = "reports",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> None:
    console.print(f"[bold]Loading[/bold] {input_path}")
    df = load_parquet(input_path)
    console.print(f"Samples: {len(df)}, classes: {df['sign'].nunique()}")

    quality = run_quality_checks(df)
    console.print(
        f"Quality - dup ids: {quality.duplicate_ids}, empty: {quality.empty_samples}, invalid: {quality.invalid_samples}"
    )

    label_map = build_label_map(df)
    train_df, val_df, test_df = stratified_split(df, train_ratio, val_ratio, test_ratio, random_state)
    save_splits(train_df, val_df, test_df, splits_dir, label_map)
    console.print(
        f"Splits saved - train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)} -> {splits_dir}"
    )

    stats = compute_dataset_stats(df)
    save_stats_report(stats, quality.to_dict(), reports_dir)
    console.print(f"Reports saved -> {reports_dir}")
