from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from wha.synthetic.review_actions import accept_sample, load_pending_files, load_sample, reject_and_store_sample
from wha.viz.strokes import preview_sample

console = Console()


def _show_proposal(path: Path, sample: dict) -> None:
    sign = sample.get("sign", "?")
    source = sample.get("source_id", "?")
    n_strokes = len(sample.get("data", []))
    console.print(
        Panel(
            f"Proposed sign: [bold]{sign}[/bold]\n"
            f"Source: {source}\n"
            f"Strokes: {n_strokes}\n"
            f"File: {path.name}",
            title="Synthetic proposal",
        )
    )


def review_pending_cli(
    pending_dir: str | Path,
    accepted_parquet_path: str | Path,
    rejected_parquet_path: str | Path,
    move_reviewed: bool = True,
) -> dict[str, int]:
    """Terminal review loop: accept (y/a), reject (n/r), preview (v), or quit (q)."""
    pending_dir = Path(pending_dir)
    accepted_parquet_path = Path(accepted_parquet_path)
    rejected_parquet_path = Path(rejected_parquet_path)
    reviewed_dir = pending_dir.parent / "reviewed"
    reviewed_dir.mkdir(parents=True, exist_ok=True)

    counts = {"accepted": 0, "rejected": 0, "skipped": 0, "previewed": 0}
    files = load_pending_files(pending_dir)
    if not files:
        console.print("[yellow]No pending synthetic samples to review.[/yellow]")
        return counts

    for path in files:
        sample = load_sample(path)
        while True:
            _show_proposal(path, sample)
            answer = console.input("Action? [a=accept / r=reject / v=preview / q=quit] ").strip().lower()
            if answer == "v":
                png_path = preview_sample(sample)
                counts["previewed"] += 1
                console.print(f"[dim]Preview opened: {png_path}[/dim]")
                continue
            if answer == "q":
                counts["skipped"] += 1
                console.print(f"Review complete: {counts}")
                return counts
            if answer in ("y", "a"):
                accept_sample(path, sample, accepted_parquet_path, reviewed_dir, move_reviewed=move_reviewed)
                counts["accepted"] += 1
                break
            if answer in ("n", "r"):
                reject_and_store_sample(
                    path, sample, rejected_parquet_path, reviewed_dir, move_reviewed=move_reviewed
                )
                counts["rejected"] += 1
                break
            console.print("[yellow]Invalid answer. Use a/r/v/q (or y/n).[/yellow]")

    console.print(f"Review complete: {counts}")
    return counts


def review_pending(
    pending_dir: str | Path,
    accepted_parquet_path: str | Path,
    rejected_parquet_path: str | Path,
    move_reviewed: bool = True,
    use_gui: bool = True,
) -> dict[str, int]:
    if use_gui:
        from wha.synthetic.review_gui import review_pending_gui

        return review_pending_gui(
            pending_dir,
            accepted_parquet_path,
            rejected_parquet_path,
            move_reviewed=move_reviewed,
        )
    return review_pending_cli(
        pending_dir,
        accepted_parquet_path,
        rejected_parquet_path,
        move_reviewed=move_reviewed,
    )
