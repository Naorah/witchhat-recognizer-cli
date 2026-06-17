# WHA Sigil Recognizer

CLI toolkit to **recognize hand-drawn sigils** from *Witch Hat Atelier*.  
Train models, prepare datasets, generate synthetic data, calibrate rejection, and run inference on JSON or SVG samples.

```bash
pip install -e .
wha --help
```

**More detail:** [CLI.md](CLI.md) (full command reference) · [mini-cli.md](mini-cli.md) (one-line cheat sheet)

---

## What this repo does

| Layer | Role |
|-------|------|
| **Data** | Load `dataset.parquet`, quality checks, stratified splits, synthetic generation, human review, curation overlays |
| **Models** | `rf`, `xgb`, `lstm`, `transformer` (classifiers) + `embedding` (triplet loss, nearest-neighbor retrieval) |
| **Training** | YAML configs in `configs/`, timestamped runs in `runs/` |
| **Inference** | `recognize` (classifier), `classify` / `nearest` (embedding), `recognize-gated` (recommended prod path) |

Input format: strokes as JSON (`id`, `sign`, `data`, optional `pose`) or SVG paths. See [CLI.md — Input formats](CLI.md#input-formats).

---

## Quick start

```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -e .
# or: pip install -r requirements.txt && pip install -e .

wha prepare --config configs/prepare.yaml
wha train configs/transformer.yaml
wha train configs/embedding.yaml
wha compare
wha recognize tests/fixtures/sample.json
```

You need a `dataset.parquet` at the repo root (not committed — see `.gitignore`). After `prepare`, splits land in `datasets/splits/`. See [Dataset format](#dataset-format-datasetparquet) below.

---

## Dataset format (`dataset.parquet`)

The base dataset is a **Parquet file** at the repo root. It is **not versioned** (`.gitignore` excludes `dataset.parquet` and `datasets/`). You must obtain or build it before running `wha prepare`.

### How to get it

| Source | When |
|--------|------|
| **Team / external export** | Production WHA drawing collection exported to the schema below (typical: thousands of labeled samples across ~26 sign classes). |
| **Build from JSON samples** | You already have per-sample `.json` files (same schema as inference). Concatenate into one parquet (see snippet below). |
| **Pipeline output** | After `wha synthetic merge` or `wha curate merge`, point `wha prepare -i` at the merged parquet instead of the original base file. |

There is no built-in `wha import` command yet. New samples collected as JSON/SVG can be converted with pandas, or added through the synthetic review workflow.

### Required columns

Enforced by `wha/data/loader.py` — `load_parquet` fails if any column is missing.

| Column | Type | Description |
|--------|------|-------------|
| `id` | string | Unique row identifier (used for dedup and curation overlays). |
| `sample_id` | string | Sample identifier (often same as `id`; checked for duplicates in quality reports). |
| `sign` | string | Class label (e.g. `water`, `fire`, `column`). Must be non-empty. |
| `data` | nested list | Strokes: list of strokes, each stroke a list of points `{x, y, t}`. |
| `pose` | dict or null | Optional pose normalization metadata (see below). Use `{}` or `null` if unused. |

**Optional columns** (overlays / provenance — ignored by training unless present):

| Column | Used by |
|--------|---------|
| `synthetic` | Synthetic review (`true` for generated samples) |
| `source_id` | Links a synthetic sample to its source row |
| `review_status`, `reject_reason` | Rejected pool metadata |

### Stroke schema (`data`)

Coordinates are **normalized to [0, 1]** (relative to the drawing canvas). Time `t` is monotonic within each stroke (milliseconds or arbitrary units).

```json
{
  "id": "sample_001",
  "sample_id": "sample_001",
  "sign": "water",
  "data": [
    [
      {"x": 0.1, "y": 0.2, "t": 0},
      {"x": 0.5, "y": 0.5, "t": 10}
    ],
    [
      {"x": 0.6, "y": 0.4, "t": 20},
      {"x": 0.8, "y": 0.7, "t": 30}
    ]
  ],
  "pose": {}
}
```

A minimal valid fixture lives in `tests/fixtures/sample.json` (inference uses the same JSON shape, without `sample_id` in the file — add it when building parquet).

**Validation rules** (checked by `wha prepare` quality report):

- At least one stroke with at least one point
- Each point has `x`, `y`, `t`
- `x` and `y` in `[0.0, 1.0]`
- `t` non-decreasing within a stroke
- No duplicate `id` or `sample_id` (warned, not blocking)
- Class balance reported per `sign`

### Pose field (`pose`)

Used when training with `use_pose: true` (e.g. `configs/transformer_pose.yaml`). Expected keys:

| Key | Default | Role |
|-----|---------|------|
| `center_x`, `center_y` | `0.5` | Canvas center for inverse transform |
| `scale_x`, `scale_y` | `1.0` | Scale factors |
| `angle` | `0.0` | Rotation (radians) |
| `angle_cos`, `angle_sin` | derived from `angle` | Precomputed trig (optional) |

Empty pose `{}` is fine for most configs (`use_pose: false`).

### Build parquet from JSON files

```python
import json
from pathlib import Path
import pandas as pd

rows = []
for path in Path("my_samples").glob("*.json"):
    sample = json.loads(path.read_text(encoding="utf-8"))
    rows.append({
        "id": sample["id"],
        "sample_id": sample.get("sample_id", sample["id"]),
        "sign": sample["sign"],
        "data": sample["data"],
        "pose": sample.get("pose") or {},
    })

pd.DataFrame(rows).to_parquet("dataset.parquet", index=False)
```

Then validate and split:

```bash
wha prepare --config configs/prepare.yaml
# → reports/dataset_stats.json, reports/dataset_report.md
```

### JSON / SVG vs parquet

| Format | Use case |
|--------|----------|
| **Parquet** | Bulk training data (`prepare`, `train`, synthetic `generate`) |
| **JSON / SVG** | Single-sample inference (`recognize`, `classify`, `nearest`, `recognize-gated`) |

SVG inputs are converted on the fly (`wha/data/svg_loader.py`); strokes are normalized to 0–1 automatically.

---

## Repository layout

```
configs/          # YAML configs (prepare, train, ablations)
wha/
  cli/            # Typer CLI entry point (`wha`)
  data/           # parquet load, splits, quality, prepare
  preprocessing/  # strokes, resample, normalize, augment
  models/         # rf, xgb, lstm, transformer, embedding
  training/       # trainer, metrics, losses
  inference/      # recognize, gated, rejector, nearest
  synthetic/      # generate + review GUI/CLI
  curate/         # valid/invalid review + merge overlays
  eval/           # product reports
datasets/         # splits, synthetic, curated (generated)
runs/             # training outputs (generated)
reports/          # dataset stats + product reports (generated)
tests/            # pytest suite
```

To add a feature: find the matching package (`wha/data`, `wha/models`, …), wire a command in `wha/cli/main.py`, add a YAML config if needed, and a test under `tests/`.

---

## Workflows

### 1. Baseline — train and compare

Use when you only need splits + models, no data enrichment.

```
dataset.parquet
  → wha prepare
  → datasets/splits/ + reports/
  → wha train configs/<model>.yaml
  → runs/run_YYYYMMDD_HHMMSS_<type>/
  → wha evaluate runs/<run> --split test
  → wha compare
```

### 2. Enrich data — synthetic variants

Generate deformed copies, review them, merge into a larger training set. **Source files are never modified** — everything goes through overlays.

```
dataset.parquet
  → wha synthetic generate     → datasets/synthetic/pending/*.json
  → wha synthetic review       → accepted.parquet + rejected.parquet
  → wha synthetic merge        → datasets/synthetic/merged.parquet
  → wha prepare -i datasets/synthetic/merged.parquet
  → wha train ...
```

`rejected.parquet` is **not** merged into training data. It becomes the OOD (out-of-distribution) pool for rejector calibration.

### 3. Curate — clean valid data and fix mistakes

Browse a valid parquet, mark bad samples invalid, or restore false rejects. Bidirectional review via overlays.

```
datasets/synthetic/merged.parquet   (or any valid source)
  → wha curate review-valid      → excluded.parquet + rejected.parquet
  → wha curate review-rejected   → restored.parquet
  → wha curate merge             → datasets/curated/merged.parquet
  → wha prepare -i datasets/curated/merged.parquet
  → wha train ...
```

### 4. Production inference — gated recognition

Recommended path for high precision with `NO_MATCH` on unknown drawings.

```
wha train configs/embedding.yaml
wha train configs/transformer.yaml
wha calibrate-rejector runs/<embedding_run> \
    --rejected datasets/synthetic/rejected.parquet --split val
  → embedding_rejector.json saved in the embedding run

wha product-report runs/<run> --robustness --ood-rejected datasets/synthetic/rejected.parquet
wha recognize-gated sample.json
```

**Two stages:** embedding rejector (gatekeeper) → classifier (top-k predictions). Do not rely on classifier softmax alone for OOD — it separates poorly in practice.

### End-to-end diagram

```mermaid
flowchart LR
  subgraph data [Data]
    DP[dataset.parquet]
    SYN[synthetic generate/review/merge]
    CUR[curate review/merge]
    PREP[prepare]
    SPL[datasets/splits]
  end
  subgraph train [Train & eval]
    TR[train]
    RUN[runs/]
    CMP[compare / evaluate]
  end
  subgraph prod [Prod inference]
    CAL[calibrate-rejector]
    REP[product-report]
    GATE[recognize-gated]
  end
  DP --> SYN --> CUR --> PREP --> SPL --> TR --> RUN --> CMP
  RUN --> CAL --> GATE
  RUN --> REP
```

---

## Important subtleties

### Overlay model (non-destructive edits)

`synthetic merge`, `curate merge`, and review commands **never overwrite** `dataset.parquet`. They append to overlay files (`accepted`, `excluded`, `restored`) and build new merged parquets. Safe to re-run and version separately.

### `rejected.parquet` has two jobs

1. **OOD negatives** for `calibrate-rejector` and `product-report --ood-rejected`
2. **Invalid samples** removed from the valid pool via `curate review-valid`

Keep it populated before calibrating the rejector.

### Which inference command?

| Command | When to use |
|---------|-------------|
| `recognize` | Quick classifier top-k; optional `--allow-reject` on confidence (weaker OOD) |
| `classify` | Embedding nearest-neighbor only (no classifier) |
| `nearest` | Explore similar training samples (debug / search) |
| **`recognize-gated`** | **Prod** — embedding gate + classifier |

### Model configs

| Config | Model |
|--------|-------|
| `configs/rf.yaml`, `xgb.yaml` | Sklearn baselines (fast baseline) |
| `configs/lstm.yaml`, `transformer.yaml` | PyTorch classifiers |
| `configs/embedding.yaml` | 256D embedding + triplet loss |
| `transformer_pose*.yaml`, `transformer_nopose_noaug.yaml` | Ablations |

Copy an existing YAML, tweak `data` / `model` / `training`, then `wha train configs/yours.yaml`.

### Runs are self-contained

Each run folder holds `config.yaml`, `metrics.json`, weights (`weights.pt` or `model.pkl`), and optional `embedding_rejector.json`, `confidence_threshold.json`, `similarity_threshold.json`. Inference auto-picks the best run unless you pass `--run`.

---

## Evolving the repo (for developers)

1. **New model type** — add module in `wha/models/`, branch in `wha/training/trainer.py` (`train_from_config`), sample YAML in `configs/`, test in `tests/`.
2. **New preprocessing** — extend `wha/preprocessing/`; wire flags in dataset YAML (`use_pose`, `augment`, `max_points`).
3. **New CLI command** — add to `wha/cli/main.py`, document in [CLI.md](CLI.md) and [mini-cli.md](mini-cli.md).
4. **New data source** — implement loader in `wha/data/`, keep the JSON stroke schema stable so inference stays compatible.
5. **Review UIs** — `wha synthetic review` and `wha curate review-*` support GUI (default) and `--cli` (headless). Reuse `wha/viz/strokes.py` for previews.

Run tests after changes:

```bash
pytest
```

Roadmap and milestone status: [plan.md](plan.md) (French, longer-term vision).

---

## Reference runs (examples)

From [mini-cli.md](mini-cli.md):

- Embedding: `runs/run_20260615_194348_embedding`
- Transformer: `runs/run_20260615_192747_transformer`

```bash
wha recognize-gated tests/fixtures/sample.json \
  --embedding-run runs/run_20260615_194348_embedding \
  --classifier-run runs/run_20260615_192747_transformer
```

---

## Docs index

| Doc | Purpose |
|-----|---------|
| **[CLI.md](CLI.md)** | Full `man(1)`-style command reference, options, examples |
| **[mini-cli.md](mini-cli.md)** | One-line cheat sheet + typical pipeline chains |
| [workflow.md](workflow.md) | Short curation workflow reminder |
| [plan.md](plan.md) | Product roadmap and implementation status |
