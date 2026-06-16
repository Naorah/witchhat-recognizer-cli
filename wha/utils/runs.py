from __future__ import annotations

import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from wha.utils.config import save_config


def create_run_dir(base: str | Path, model_type: str) -> Path:
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base / f"run_{stamp}_{model_type}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def init_run(run_dir: Path, config: dict[str, Any]) -> None:
    save_config(config, run_dir / "config.yaml")


def save_metrics(run_dir: Path, metrics: dict[str, Any]) -> None:
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_metrics(run_dir: Path) -> dict[str, Any]:
    with open(run_dir / "metrics.json", encoding="utf-8") as f:
        return json.load(f)


def save_torch_weights(run_dir: Path, state: dict[str, Any], filename: str = "weights.pt") -> None:
    torch.save(state, run_dir / filename)


def load_torch_weights(run_dir: Path, filename: str = "weights.pt", map_location: str | torch.device = "cpu"):
    return torch.load(run_dir / filename, map_location=map_location, weights_only=False)


def save_sklearn_model(run_dir: Path, model: Any, filename: str = "model.pkl") -> None:
    with open(run_dir / filename, "wb") as f:
        pickle.dump(model, f)


def load_sklearn_model(run_dir: Path, filename: str = "model.pkl") -> Any:
    with open(run_dir / filename, "rb") as f:
        return pickle.load(f)


def save_label_map(run_dir: Path, label_map: dict[str, int]) -> None:
    with open(run_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)


def load_label_map(run_dir: Path) -> dict[str, int]:
    with open(run_dir / "label_map.json", encoding="utf-8") as f:
        return json.load(f)


def save_embeddings_index(run_dir: Path, embeddings, ids: list[str], signs: list[str]) -> None:
    import numpy as np

    np.savez(
        run_dir / "embeddings_index.npz",
        embeddings=embeddings,
        ids=np.array(ids),
        signs=np.array(signs),
    )


def load_embeddings_index(run_dir: Path):
    import numpy as np

    data = np.load(run_dir / "embeddings_index.npz", allow_pickle=True)
    return data["embeddings"], data["ids"].tolist(), data["signs"].tolist()


def write_report(run_dir: Path, content: str) -> None:
    with open(run_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(content)


def list_runs(runs_dir: str | Path) -> list[Path]:
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return []
    return sorted(
        [p for p in runs_dir.iterdir() if p.is_dir() and (p / "metrics.json").exists()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
