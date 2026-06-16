from pathlib import Path

import yaml

from wha.utils.config import load_config


def test_prepare_yaml_loadable():
    cfg = load_config(Path("configs/prepare.yaml"))
    assert cfg["train_ratio"] == 0.70
    assert cfg["val_ratio"] == 0.15
    assert cfg["test_ratio"] == 0.15
    assert cfg["input"] == "dataset.parquet"


def test_prepare_config_keys_match_cli():
    cfg = load_config("configs/prepare.yaml")
    expected = {"input", "splits_dir", "reports_dir", "train_ratio", "val_ratio", "test_ratio", "random_state"}
    assert expected.issubset(set(cfg.keys()))
