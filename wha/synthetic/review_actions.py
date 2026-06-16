from __future__ import annotations

import json
from pathlib import Path

from wha.synthetic.generator import append_accepted_to_parquet, append_rejected_to_parquet


def accept_sample(
    path: Path,
    sample: dict,
    accepted_parquet_path: Path,
    reviewed_dir: Path,
    move_reviewed: bool = True,
) -> None:
    append_accepted_to_parquet(sample, accepted_parquet_path)
    dest = reviewed_dir / "accepted" / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if move_reviewed:
        path.rename(dest)


def reject_sample(path: Path, reviewed_dir: Path, move_reviewed: bool = True) -> None:
    # File move (keeps a JSON audit trail)
    dest = reviewed_dir / "rejected" / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if move_reviewed:
        path.rename(dest)


def reject_and_store_sample(
    path: Path,
    sample: dict,
    rejected_parquet_path: Path,
    reviewed_dir: Path,
    move_reviewed: bool = True,
    reason: str | None = None,
) -> None:
    append_rejected_to_parquet(sample, rejected_parquet_path, reason=reason)
    reject_sample(path, reviewed_dir, move_reviewed=move_reviewed)


def load_pending_files(pending_dir: Path) -> list[Path]:
    return sorted(Path(pending_dir).glob("*.json"))


def load_sample(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
