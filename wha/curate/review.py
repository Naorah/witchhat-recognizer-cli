from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from wha.curate.parquet_ops import (
    load_rejected_review_queue,
    load_valid_review_queue,
    move_valid_to_invalid,
    restore_invalid_to_valid,
    row_to_sample,
)
from wha.viz.strokes import preview_sample

console = Console()


def review_valid_cli(
    source_parquet: str | Path,
    rejected_parquet: str | Path,
    excluded_parquet: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict[str, int]:
    df = load_valid_review_queue(source_parquet, excluded_parquet, max_samples=max_samples, seed=seed)
    counts = {"kept": 0, "moved_invalid": 0, "skipped": 0, "previewed": 0}
    if df.empty:
        console.print("[yellow]No valid samples to review.[/yellow]")
        return counts

    for i in range(len(df)):
        row = df.iloc[i]
        sample = row_to_sample(row)
        while True:
            console.print(
                Panel(
                    f"Sign: [bold]{sample.get('sign', '?')}[/bold]\n"
                    f"ID: {sample.get('id', '?')}\n"
                    f"Strokes: {len(sample.get('data', []))}\n"
                    f"Progress: {i + 1}/{len(df)}",
                    title="Valid sample review",
                )
            )
            answer = console.input("Action? [a=keep / r=invalid / v=preview / q=quit] ").strip().lower()
            if answer == "v":
                png_path = preview_sample(sample)
                counts["previewed"] += 1
                console.print(f"[dim]Preview opened: {png_path}[/dim]")
                continue
            if answer == "q":
                counts["skipped"] = len(df) - i
                console.print(f"Review complete: {counts}")
                return counts
            if answer in ("a", "y", ""):
                counts["kept"] += 1
                break
            if answer == "r":
                move_valid_to_invalid(row, rejected_parquet, excluded_parquet)
                counts["moved_invalid"] += 1
                break
            console.print("[yellow]Invalid answer. Use a/r/v/q.[/yellow]")

    console.print(f"Review complete: {counts}")
    return counts


def review_rejected_cli(
    rejected_parquet: str | Path,
    restored_parquet: str | Path,
    excluded_parquet: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict[str, int]:
    df = load_rejected_review_queue(rejected_parquet, max_samples=max_samples, seed=seed)
    counts = {"kept_rejected": 0, "restored_valid": 0, "skipped": 0, "previewed": 0}
    if df.empty:
        console.print("[yellow]No rejected samples to review.[/yellow]")
        return counts

    for i in range(len(df)):
        row = df.iloc[i]
        sample = row_to_sample(row)
        while True:
            console.print(
                Panel(
                    f"Sign: [bold]{sample.get('sign', '?')}[/bold]\n"
                    f"ID: {sample.get('id', '?')}\n"
                    f"Strokes: {len(sample.get('data', []))}\n"
                    f"Progress: {i + 1}/{len(df)}",
                    title="Rejected sample review",
                )
            )
            answer = console.input("Action? [a=keep rejected / r=restore valid / v=preview / q=quit] ").strip().lower()
            if answer == "v":
                png_path = preview_sample(sample)
                counts["previewed"] += 1
                console.print(f"[dim]Preview opened: {png_path}[/dim]")
                continue
            if answer == "q":
                counts["skipped"] = len(df) - i
                console.print(f"Review complete: {counts}")
                return counts
            if answer in ("a", "y", ""):
                counts["kept_rejected"] += 1
                break
            if answer == "r":
                restore_invalid_to_valid(row, rejected_parquet, restored_parquet, excluded_parquet)
                counts["restored_valid"] += 1
                break
            console.print("[yellow]Invalid answer. Use a/r/v/q.[/yellow]")

    console.print(f"Review complete: {counts}")
    return counts


def review_valid(
    source_parquet: str | Path,
    rejected_parquet: str | Path,
    excluded_parquet: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
    use_gui: bool = True,
) -> dict[str, int]:
    if use_gui:
        from wha.curate.review_gui import review_valid_gui

        return review_valid_gui(source_parquet, rejected_parquet, excluded_parquet, max_samples, seed)
    return review_valid_cli(source_parquet, rejected_parquet, excluded_parquet, max_samples, seed)


def review_rejected(
    rejected_parquet: str | Path,
    restored_parquet: str | Path,
    excluded_parquet: str | Path,
    max_samples: int | None = None,
    seed: int = 42,
    use_gui: bool = True,
) -> dict[str, int]:
    if use_gui:
        from wha.curate.review_gui import review_rejected_gui

        return review_rejected_gui(rejected_parquet, restored_parquet, excluded_parquet, max_samples, seed)
    return review_rejected_cli(rejected_parquet, restored_parquet, excluded_parquet, max_samples, seed)
