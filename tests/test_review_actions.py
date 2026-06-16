import json

import pandas as pd

from wha.synthetic.review_actions import accept_sample, load_pending_files, reject_sample


def _parquet_with_rows(path, n=1):
    rows = [
        {
            "id": f"existing_{i}",
            "sample_id": f"existing_{i}",
            "sign": "water",
            "data": [[{"x": 0.1, "y": 0.1, "t": 0}]],
            "pose": {"center_x": 0.5, "center_y": 0.5},
        }
        for i in range(n)
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_accept_and_reject_move_files(tmp_path):
    pending = tmp_path / "pending"
    pending.mkdir()
    reviewed = tmp_path / "reviewed"
    dataset = tmp_path / "dataset.parquet"
    _parquet_with_rows(dataset)

    sample = {
        "id": "syn_test",
        "sample_id": "syn_test",
        "sign": "fire",
        "data": [[{"x": 0.2, "y": 0.2, "t": 0}, {"x": 0.8, "y": 0.8, "t": 1}]],
        "pose": {},
        "source_id": "existing_0",
    }
    path = pending / "syn_test.json"
    path.write_text(json.dumps(sample), encoding="utf-8")

    accept_sample(path, sample, dataset, reviewed)
    assert not path.exists()
    assert (reviewed / "accepted" / "syn_test.json").exists()
    df = pd.read_parquet(dataset)
    assert len(df) == 2
    assert df.iloc[-1]["sign"] == "fire"

    sample2 = dict(sample)
    sample2["id"] = "syn_reject"
    path2 = pending / "syn_reject.json"
    path2.write_text(json.dumps(sample2), encoding="utf-8")
    reject_sample(path2, reviewed)
    assert (reviewed / "rejected" / "syn_reject.json").exists()
    assert load_pending_files(pending) == []
