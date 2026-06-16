from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from wha.preprocessing.pipeline import strokes_to_tensors
from wha.preprocessing.resample import flatten_features


class WhaDataset(Dataset):
    def __init__(
        self,
        split: str,
        splits_dir: str | Path = "datasets/splits",
        max_points: int = 128,
        use_pose: bool = False,
        flat: bool = False,
        augment: bool = False,
        seed: int | None = None,
    ):
        splits_dir = Path(splits_dir)
        path = splits_dir / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Split not found: {path}")
        self.df = pd.read_parquet(path)
        with open(splits_dir / "label_map.json", encoding="utf-8") as f:
            self.label_map = json.load(f)
        self.idx_to_sign = {v: k for k, v in self.label_map.items()}
        self.max_points = max_points
        self.use_pose = use_pose
        self.flat = flat
        self.augment = augment and split == "train"
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def process_row(self, row, augment: bool | None = None) -> tuple[np.ndarray, np.ndarray, int]:
        do_augment = self.augment if augment is None else augment
        rng = self._rng if do_augment else None
        pose = row.get("pose") if isinstance(row.get("pose"), dict) else {}
        features, mask = strokes_to_tensors(
            row["data"],
            pose=pose,
            max_points=self.max_points,
            use_pose=self.use_pose,
            augment=do_augment,
            rng=rng,
        )
        label = self.label_map[str(row["sign"])]
        return features, mask, label

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        features, mask, label = self.process_row(row)
        if self.flat:
            return torch.from_numpy(flatten_features(features, mask)), torch.tensor(label, dtype=torch.long)
        return (
            torch.from_numpy(features),
            torch.from_numpy(mask),
            torch.tensor(label, dtype=torch.long),
        )

    def get_sign(self, idx: int) -> str:
        return str(self.df.iloc[idx]["sign"])

    def get_id(self, idx: int) -> str:
        return str(self.df.iloc[idx]["id"])


def collate_sequences(batch):
    features, masks, labels = zip(*batch)
    return torch.stack(features), torch.stack(masks), torch.stack(labels)


def build_numpy_arrays(dataset: WhaDataset, flat: bool = True):
    xs, ys = [], []
    for i in range(len(dataset)):
        item = dataset[i]
        if flat:
            xs.append(item[0].numpy())
            ys.append(int(item[1]))
        else:
            xs.append(dataset.process_row(dataset.df.iloc[i])[0].reshape(-1))
            ys.append(int(item[2]))
    return np.stack(xs), np.array(ys)
