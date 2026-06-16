# WHA Recognizer — CLI Command Reference

Reference for `wha` commands, in a `man(1)`-style format.
Generated from the Typer implementation in `wha/cli/main.py`.

---

## wha(1)

**NAME**

`wha` — Witch Hat Atelier sigil recognizer CLI

**SYNOPSIS**

```bash
wha [OPTIONS] COMMAND [ARGS]...
```

**DESCRIPTION**

Command-line interface to prepare data, train and compare sigil recognition models, run inference on JSON/SVG samples, calibrate rejection thresholds, and generate or curate datasets.

**GLOBAL OPTIONS**

| Option | Description |
|--------|-------------|
| `--install-completion` | Install shell completion for the current shell. |
| `--show-completion` | Print the completion script to copy or customize. |
| `--help` | Show help and exit. |

**COMMANDS**

| Command | Description |
|---------|-------------|
| `prepare` | Prepare dataset splits and quality reports. |
| `train` | Train a model from a YAML config file. |
| `evaluate` | Evaluate a trained run. |
| `compare` | Compare metrics across all runs. |
| `calibrate-rejector` | Calibrate embedding rejector (OOD gatekeeper) on val + rejected.parquet. |
| `calibrate-classifier-rejector` | Calibrate classifier rejector from softmax stats (experimental). |
| `product-report` | Product-oriented report (calibration, rejection, robustness, latency). |
| `recognize` | Recognition via classifier (rf, xgb, lstm, transformer). |
| `recognize-gated` | Gated recognition: embedding rejector gatekeeper + classifier prediction. |
| `classify` | Classification via embedding + nearest neighbor. |
| `nearest` | Find the most similar sigils (embedding). |
| `synthetic` | Synthetic data generation and review. |
| `curate` | Curate valid/invalid parquet datasets (bidirectional review). |

**EXAMPLES**

```bash
wha --help
wha prepare --config configs/prepare.yaml
wha train configs/transformer.yaml
wha compare
```

**SEE ALSO**

`wha-prepare(1)`, `wha-train(1)`, `wha-calibrate-rejector(1)`, `wha-product-report(1)`, `wha-recognize-gated(1)`, `wha-synthetic(1)`, `wha-curate(1)`

---

## wha-prepare(1)

**NAME**

`wha prepare` — Dataset preparation (splits, quality, statistics)

**SYNOPSIS**

```bash
wha prepare [OPTIONS]
```

**DESCRIPTION**

Loads `dataset.parquet`, runs quality checks (duplicates, invalid samples, class imbalance), creates stratified train/val/test splits, and writes reports to `reports/`.

Without `--config`, default split ratios are 70% / 15% / 15%.

With `--config configs/prepare.yaml`, paths and ratios from the YAML are used (overridable via CLI options).

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `-c`, `--config PATH` | — | Configuration YAML file (`configs/prepare.yaml`). |
| `-i`, `--input PATH` | `dataset.parquet` | Source parquet file. |
| `--splits-dir PATH` | `datasets/splits` | Output directory for splits. |
| `--reports-dir PATH` | `reports` | Reports directory (`dataset_stats.json`, `dataset_report.md`). |
| `--seed INTEGER` | `42` | Random seed for stratified split. |
| `--help` | — | Show help. |

**OUTPUTS**

```
datasets/splits/train.parquet
datasets/splits/val.parquet
datasets/splits/test.parquet
datasets/splits/label_map.json
reports/dataset_stats.json
reports/dataset_report.md
```

**EXAMPLES**

```bash
wha prepare
wha prepare --config configs/prepare.yaml
wha prepare -i dataset.parquet --splits-dir datasets/splits --seed 123
```

---

## wha-train(1)

**NAME**

`wha train` — Model training

**SYNOPSIS**

```bash
wha train [OPTIONS] CONFIG
```

**DESCRIPTION**

Loads a YAML configuration, creates a timestamped run directory under `runs/`, trains the model, and saves config, metrics, weights, and a report.

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `CONFIG` | Path to the training YAML (**required**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--runs-dir PATH` | `runs` | Root directory for runs. |
| `--help` | — | Show help. |

**AVAILABLE CONFIGS**

| File | Model |
|------|-------|
| `configs/rf.yaml` | Random Forest |
| `configs/xgb.yaml` | XGBoost |
| `configs/lstm.yaml` | LSTM |
| `configs/transformer.yaml` | Transformer (classification) |
| `configs/transformer_pose.yaml` | Transformer + `use_pose: true` |
| `configs/transformer_nopose_noaug.yaml` | Ablation without pose or augmentation |
| `configs/transformer_pose_noaug.yaml` | Ablation with pose, without augmentation |
| `configs/embedding.yaml` | 256D embedding (triplet loss) |

**OUTPUTS (per run)**

```
runs/run_YYYYMMDD_HHMMSS_<type>/
├── config.yaml
├── metrics.json
├── label_map.json
├── report.md
├── weights.pt          # lstm, transformer, embedding
├── best_weights.pt     # lstm, transformer (if applicable)
├── model.pkl           # rf, xgb
├── confusion_matrix.png
├── embeddings_index.npz   # embedding only
└── similarity_threshold.json  # embedding only
```

**EXAMPLES**

```bash
wha train configs/rf.yaml
wha train configs/transformer.yaml --runs-dir runs
wha train configs/embedding.yaml
```

---

## wha-evaluate(1)

**NAME**

`wha evaluate` — Evaluate a trained run

**SYNOPSIS**

```bash
wha evaluate [OPTIONS] RUN
```

**DESCRIPTION**

Re-evaluates an existing run on a split (train, val, or test) and prints metrics.

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `RUN` | Run directory (**required**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--split TEXT` | `test` | Split to evaluate: `train`, `val`, or `test`. |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha evaluate runs/run_20260615_192747_transformer
wha evaluate runs/run_20260615_191935_rf --split val
```

---

## wha-compare(1)

**NAME**

`wha compare` — Compare runs

**SYNOPSIS**

```bash
wha compare [OPTIONS]
```

**DESCRIPTION**

Lists all runs containing a `metrics.json` and displays a comparison table: accuracy (or retrieval top-1 for embeddings), F1 macro, inference time.

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--runs-dir PATH` | `runs` | Runs directory. |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha compare
wha compare --runs-dir runs
```

**SAMPLE OUTPUT**

```
Model Comparison
┌──────────────────────────┬─────────────┬──────────┬──────────┬───────────────┐
│ Run                      │ Model       │ Accuracy │ F1 macro │ Inference (s) │
├──────────────────────────┼─────────────┼──────────┼──────────┼───────────────┤
│ run_..._transformer      │ transformer │ 0.921    │ 0.920    │ 1.733         │
│ run_..._lstm             │ lstm        │ 0.893    │ 0.893    │ 1.693         │
└──────────────────────────┴─────────────┴──────────┴──────────┴───────────────┘
```

---

## wha-calibrate-rejector(1)

**NAME**

`wha calibrate-rejector` — Calibrate the embedding rejector (OOD gatekeeper)

**SYNOPSIS**

```bash
wha calibrate-rejector [OPTIONS] RUN
```

**DESCRIPTION**

Entraîne et calibre un rejector logistique sur des features de similarité embedding (top-1, top-2, margin, mean top-5). Utilise le split ID (`val` par défaut) et `rejected.parquet` comme négatifs OOD.

Le rejector est sauvegardé dans le run embedding sous `embedding_rejector.json` et utilisé par `classify`, `nearest` et `recognize-gated`.

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `RUN` | Répertoire du run embedding (**requis**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--rejected PATH` | `datasets/synthetic/rejected.parquet` | Parquet OOD / unknown pour la calibration. |
| `--split TEXT` | `val` | Split in-distribution (`train`/`val`/`test`). |
| `--min-coverage FLOAT` | `0.85` | Couverture ID minimale sous contrainte OOD. |
| `--max-id-samples INTEGER` | all | Limite d'échantillons ID (calibration rapide). |
| `--max-ood-samples INTEGER` | all | Limite d'échantillons OOD. |
| `--help` | — | Aide. |

**EXAMPLES**

```bash
wha calibrate-rejector runs/run_20260615_194348_embedding
wha calibrate-rejector runs/run_20260615_194348_embedding --rejected datasets/synthetic/rejected.parquet --split val --min-coverage 0.85
wha calibrate-rejector runs/run_20260615_194348_embedding --max-id-samples 500 --max-ood-samples 500
```

**SAMPLE OUTPUT**

```
Saved embedding rejector -> runs/run_20260615_194348_embedding/embedding_rejector.json
{'threshold': 0.42, 'coverage_id_at_threshold': 0.874, 'ood_false_accept_rate_at_threshold': 0.0067, ...}
```

**SEE ALSO**

`wha-product-report(1)`, `wha-recognize-gated(1)`, `wha-curate-review-valid(1)`

---

## wha-calibrate-classifier-rejector(1)

**NAME**

`wha calibrate-classifier-rejector` — Calibrate a classifier rejector from softmax stats

**SYNOPSIS**

```bash
wha calibrate-classifier-rejector [OPTIONS] RUN
```

**DESCRIPTION**

Entraîne un rejector logistique sur des statistiques softmax du classifieur (confidence, margin, entropy, etc.) pour distinguer ID vs OOD.

**Note :** cette approche a montré une séparation OOD insuffisante sur les runs transformer testés (FAR OOD élevé). Le pipeline prod recommandé utilise le rejector **embedding** comme gatekeeper (`recognize-gated`), pas ce rejector classifieur.

Sauvegarde `classifier_rejector.json` dans le run classifieur.

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `RUN` | Répertoire du run classifieur (transformer/lstm) (**requis**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--rejected PATH` | `datasets/synthetic/rejected.parquet` | Parquet OOD pour la calibration. |
| `--split TEXT` | `val` | Split in-distribution. |
| `--min-coverage FLOAT` | `0.85` | Couverture ID minimale. |
| `--max-id-samples INTEGER` | all | Limite ID. |
| `--max-ood-samples INTEGER` | all | Limite OOD. |
| `--help` | — | Aide. |

**EXAMPLES**

```bash
wha calibrate-classifier-rejector runs/run_20260615_192747_transformer
wha calibrate-classifier-rejector runs/run_20260615_192747_transformer --split val --min-coverage 0.85
```

**SEE ALSO**

`wha-calibrate-rejector(1)`, `wha-recognize-gated(1)`

---

## wha-recognize(1)

**NAME**

`wha recognize` — Classifier-based recognition

**SYNOPSIS**

```bash
wha recognize [OPTIONS] INPUT
```

**DESCRIPTION**

Recognizes a sigil from a **JSON** or **SVG** file. Uses a classifier model (`rf`, `xgb`, `lstm`, or `transformer`). Without `--run`, automatically selects the classifier run with the best F1/accuracy on the test split.

Displays a top-k of predictions with confidence scores (softmax probability or `predict_proba`).

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `INPUT` | Sample `.json` or `.svg` file (**required**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--run PATH` | best run | Run directory to use. |
| `--runs-dir PATH` | `runs` | Directory for auto-selection. |
| `--top-k INTEGER` | `3` | Number of predictions to display. |
| `--allow-reject` | `false` | Return `NO_MATCH` if top-1 confidence is below the threshold. |
| `--confidence-threshold FLOAT` | run threshold | Override threshold when using `--allow-reject`. If omitted, loads `confidence_threshold.json` from the run (fallback: `0.9`). |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha recognize tests/fixtures/sample.json
wha recognize drawing.svg --run runs/run_20260615_192747_transformer
wha recognize sample.json --allow-reject --confidence-threshold 0.5
```

**SAMPLE OUTPUT**

```
Recognition — sample.json
┌──────┬─────────┬────────────┐
│ Rank │ Sign    │ Confidence │
├──────┼─────────┼────────────┤
│ 1    │ water   │ 87.3%      │
│ 2    │ earth   │  8.1%      │
│ 3    │ column  │  2.4%      │
└──────┴─────────┴────────────┘
Model run: run_20260615_192747_transformer
```

---

## wha-recognize-gated(1)

**NAME**

`wha recognize-gated` — Gated recognition (embedding rejector + classifier)

**SYNOPSIS**

```bash
wha recognize-gated [OPTIONS] INPUT
```

**DESCRIPTION**

Two-stage inference designed for high precision with rejection:

- **Gatekeeper**: embedding rejector (`embedding_rejector.json`) decides **ACCEPT vs NO_MATCH**
- **Classifier**: if accepted, runs the classifier (typically Transformer) to output top‑k predictions

This avoids relying on classifier confidence for OOD detection (which can be structurally poor).

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `INPUT` | Sample `.json` or `.svg` file (**required**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--classifier-run PATH` | best classifier run | Classifier run directory (rf/xgb/lstm/transformer). |
| `--embedding-run PATH` | best embedding run | Embedding run directory (must contain `embedding_rejector.json` for gating). |
| `--runs-dir PATH` | `runs` | Directory for auto-selection. |
| `--top-k INTEGER` | `3` | Number of predictions to display. |
| `--allow-reject / --no-reject` | `--allow-reject` | Enable/disable NO_MATCH gating. |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha recognize-gated tests/fixtures/sample.json
wha recognize-gated drawing.svg --embedding-run runs/run_20260615_194348_embedding --classifier-run runs/run_20260615_192747_transformer
wha recognize-gated sample.json --no-reject
```

---

## wha-classify(1)

**NAME**

`wha classify` — Embedding-based classification (nearest neighbor)

**SYNOPSIS**

```bash
wha classify [OPTIONS] INPUT
```

**DESCRIPTION**

Classifies a sigil via the **embedding** model: computes the drawing embedding, finds the nearest neighbor in the training index (`embeddings_index.npz`), and returns its label.

Unlike `recognize`: no softmax — uses cosine similarity in embedding space.

Without `--run`, selects the `embedding` run with the best metrics.

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `INPUT` | `.json` or `.svg` file (**required**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--run PATH` | best embedding run | Embedding run directory. |
| `--runs-dir PATH` | `runs` | Directory for auto-selection. |
| `--allow-reject` | `false` | Return `NO_MATCH` if similarity is below the threshold. |
| `--threshold FLOAT` | run threshold | Override threshold (`similarity_threshold.json` or `0.5`). |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha classify tests/fixtures/sample.json
wha classify drawing.svg --run runs/run_20260615_194348_embedding
wha classify sample.json --allow-reject
wha classify sample.json --allow-reject --threshold 0.85
```

**SAMPLE OUTPUT**

```
column 90.1%
Model run: run_20260615_194348_embedding
```

With rejection:

```
NO_MATCH
Model run: run_20260615_194348_embedding
```

---

## wha-nearest(1)

**NAME**

`wha nearest` — Embedding similarity search

**SYNOPSIS**

```bash
wha nearest [OPTIONS] RUN INPUT
```

**DESCRIPTION**

Finds the `top-k` sigils most similar to the given sample using cosine similarity between embeddings. Displays sign, score as a percentage, and neighbor ID.

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `RUN` | Embedding run directory (**required**). |
| `INPUT` | `.json` or `.svg` file (**required**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--top-k INTEGER` | `5` | Number of neighbors to display. |
| `--allow-reject` | `false` | Return `NO_MATCH` if the best score is below the threshold. |
| `--threshold FLOAT` | run threshold | Override similarity threshold. |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha nearest runs/run_20260615_194348_embedding tests/fixtures/sample.json
wha nearest runs/run_20260615_194348_embedding drawing.svg --top-k 10
wha nearest runs/run_20260615_194348_embedding sample.json --allow-reject
```

**SAMPLE OUTPUT**

```
Nearest neighbors — sample.json
┌──────┬────────┬────────┬──────────────────┐
│ Rank │ Sign   │ Score  │ ID               │
├──────┼────────┼────────┼──────────────────┤
│ 1    │ column │ 90.1%  │ abc123           │
│ 2    │ water  │ 88.4%  │ def456           │
│ 3    │ earth  │ 85.2%  │ ghi789           │
└──────┴────────┴────────┴──────────────────┘
```

---

## wha-synthetic(1)

**NAME**

`wha synthetic` — Synthetic data generation and review

**SYNOPSIS**

```bash
wha synthetic [OPTIONS] COMMAND [ARGS]...
```

**DESCRIPTION**

Command group to enrich the dataset: generate deformed variants from `dataset.parquet`, then review them interactively.

**COMMANDS**

| Command | Description |
|---------|-------------|
| `generate` | Write JSON proposals to `datasets/synthetic/pending/`. |
| `review` | Interactive GUI review: Accept / Reject (or `--cli` for terminal mode). |
| `merge` | Merge base dataset + accepted synthetic into a new parquet. |

**WORKFLOW**

```
dataset.parquet
    → synthetic generate  →  datasets/synthetic/pending/*.json
    → synthetic review    →  datasets/synthetic/accepted.parquet
                        ↘→  datasets/synthetic/rejected.parquet (rejected / OOD set)
    → synthetic merge     →  datasets/synthetic/merged.parquet (base + accepted)
    → curate review-valid →  excluded.parquet + rejected.parquet (bidirectionnel via review-rejected)
    → curate merge        →  datasets/curated/merged.parquet (base + overlays − excluded)
    → prepare             →  datasets/splits/ (recreated)
    → train               →  runs/ (new run)
    → calibrate-rejector  →  embedding_rejector.json (val + rejected.parquet)
```

**SEE ALSO**

`wha-synthetic-generate(1)`, `wha-synthetic-review(1)`, `wha-synthetic-merge(1)`, `wha-curate(1)`

---

## wha-synthetic-generate(1)

**NAME**

`wha synthetic generate` — Generate synthetic variants

**SYNOPSIS**

```bash
wha synthetic generate [OPTIONS]
```

**DESCRIPTION**

Reads the source parquet, applies transformations (rotation, stretch, jitter, local deformation), and writes JSON files to the output directory. **Does not modify** `dataset.parquet` — proposals await review via `synthetic review`.

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `-i`, `--input PATH` | `dataset.parquet` | Source parquet. |
| `--output-dir PATH` | `datasets/synthetic/pending` | Directory for JSON proposals. |
| `--variants-per-sample INTEGER` | `3` | Number of variants per source sample. |
| `--seed INTEGER` | `42` | Random seed. |
| `--max-samples INTEGER` | all | Randomly sample this many unique source rows (reproducible via `--seed`). |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha synthetic generate
wha synthetic generate --max-samples 50 --variants-per-sample 3
wha synthetic generate -i dataset.parquet --output-dir datasets/synthetic/pending --seed 0
```

**SAMPLE OUTPUT**

```
Generated 150 synthetic samples -> datasets/synthetic/pending
```

---

## wha-synthetic-review(1)

**NAME**

`wha synthetic review` — Human review of synthetic proposals

**SYNOPSIS**

```bash
wha synthetic review [OPTIONS]
```

**DESCRIPTION**

Opens a small graphical review window for pending JSON files in `pending/`. Each sample shows a stroke preview, metadata, and two buttons.

**GUI (default)**

- **Accept** — append a row to `datasets/synthetic/accepted.parquet`, move file to `reviewed/accepted/`
- **Reject** — append a row to `datasets/synthetic/rejected.parquet`, move file to `reviewed/rejected/`
- **Quit** — stop review; remaining files stay pending

**Keyboard shortcuts:** `Enter` or `A` = Accept, `R` = Reject, `Esc` = Quit

**Terminal mode (`--cli`)**

- **`a`** (or `y`) — accept
- **`r`** (or `n`) — reject
- **`v`** — open temporary PNG in system viewer
- **`q`** — quit

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--pending-dir PATH` | `datasets/synthetic/pending` | Directory of pending proposals. |
| `--accepted PATH` | `datasets/synthetic/accepted.parquet` | Parquet where accepted synthetic samples are appended. |
| `--rejected PATH` | `datasets/synthetic/rejected.parquet` | Parquet where rejected proposals are stored (for reject/OOD evaluation). |
| `--cli` | `false` | Use terminal prompts instead of the GUI. |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha synthetic review
wha synthetic review --cli
wha synthetic review --pending-dir datasets/synthetic/pending --accepted datasets/synthetic/accepted.parquet --rejected datasets/synthetic/rejected.parquet
```

**SAMPLE OUTPUT (GUI)**

A window titled *WHA Synthetic Review* with the rendered drawing, sign/source info, and **Accept** / **Reject** buttons. A summary dialog appears when all pending samples are processed.

**SAMPLE OUTPUT (`--cli`)**

```
╭──────────── Synthetic proposal ────────────╮
│ Proposed sign: water                       │
│ Source: orig_abc123                        │
│ Strokes: 4                                 │
│ File: syn_a1b2c3d4e5.json                   │
╰────────────────────────────────────────────╯
Action? [a=accept / r=reject / v=preview / q=quit] a
Review complete: {'accepted': 42, 'rejected': 8, 'skipped': 0, 'previewed': 15}
```

In `--cli` mode, preview PNGs are written to the system temp directory (`%TEMP%` on Windows), e.g. `wha_preview_syn_a1b2c3d4e5.png`.

---

## wha-synthetic-merge(1)

**NAME**

`wha synthetic merge` — Merge base dataset and accepted synthetic samples

**SYNOPSIS**

```bash
wha synthetic merge [OPTIONS]
```

**DESCRIPTION**

Fusionne `dataset.parquet` (ou autre base) avec `accepted.parquet` dans un nouveau parquet de sortie. **Ne modifie pas** la base source.

Les échantillons rejetés (`rejected.parquet`) ne sont **pas** inclus : ce fichier sert au pool OOD / calibration du rejector.

Pour appliquer aussi les overlays de curation (`excluded`, `restored`), utiliser `wha curate merge`.

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--base PATH` | `dataset.parquet` | Parquet de base. |
| `--accepted PATH` | `datasets/synthetic/accepted.parquet` | Overlay synthétique accepté. |
| `--output PATH` | `datasets/synthetic/merged.parquet` | Parquet de sortie. |
| `--help` | — | Aide. |

**EXAMPLES**

```bash
wha synthetic merge
wha synthetic merge --base dataset.parquet --accepted datasets/synthetic/accepted.parquet --output datasets/synthetic/merged.parquet
```

**SAMPLE OUTPUT**

```
Merged dataset written -> datasets/synthetic/merged.parquet
```

**SEE ALSO**

`wha-synthetic-review(1)`, `wha-curate-merge(1)`

---

## wha-curate(1)

**NAME**

`wha curate` — Curate valid and invalid parquet datasets

**SYNOPSIS**

```bash
wha curate [OPTIONS] COMMAND [ARGS]...
```

**DESCRIPTION**

Groupe de commandes pour parcourir un dataset parquet valide ou invalide et déplacer bidirectionnellement des échantillons entre les deux pools, via des overlays (sans modifier les parquets sources).

**COMMANDS**

| Command | Description |
|---------|-------------|
| `review-valid` | Parcourir un parquet valide ; marquer invalide → `rejected` + `excluded`. |
| `review-rejected` | Parcourir `rejected.parquet` ; restaurer valide → `restored` + retrait de `rejected`. |
| `merge` | Reconstruire un parquet valide : base + overlays − exclusions. |

**OVERLAYS**

| Fichier | Rôle |
|---------|------|
| `datasets/curated/excluded.parquet` | IDs retirés du pool valide (via `review-valid`). |
| `datasets/curated/restored.parquet` | Échantillons réintégrés au pool valide (via `review-rejected`). |
| `datasets/curated/merged.parquet` | Sortie de `curate merge` (dataset valide curé). |

**WORKFLOW**

```text
datasets/synthetic/merged.parquet   (ou autre source valide)
    → curate review-valid  →  excluded.parquet + rejected.parquet
    → curate review-rejected  →  restored.parquet (corrections bidirectionnelles)
    → curate merge  →  datasets/curated/merged.parquet
    → prepare / train / calibrate-rejector
```

**SEE ALSO**

`wha-curate-review-valid(1)`, `wha-curate-review-rejected(1)`, `wha-curate-merge(1)`, `wha-synthetic-merge(1)`

---

## wha-curate-review-valid(1)

**NAME**

`wha curate review-valid` — Browse a valid parquet and mark invalid samples

**SYNOPSIS**

```bash
wha curate review-valid SOURCE [OPTIONS]
```

**DESCRIPTION**

Parcours un dataset parquet déjà valide (base, split, merged, etc.) et permet de déplacer bidirectionnellement les échantillons vers le pool invalide/OOD.

- **Marquer invalide** — ajoute la ligne à `rejected.parquet` (calibration OOD / rejector) et à `excluded.parquet` (overlay pour exclure du pool valide au prochain merge)
- **Garder valide** — passe à l’échantillon suivant sans modification

Le parquet source n’est **pas modifié** directement : les exclusions et restaurations passent par des overlays.

**GUI (default)**

- **Keep valid** — conserver dans le pool valide
- **Mark invalid** — rejeter vers `rejected` + `excluded`
- **Quit** — arrêter (échantillons restants non traités)

**Raccourcis clavier :** `Enter` ou `A` = garder valide, `R` = marquer invalide, `Esc` = quitter

**Terminal (`--cli`)**

- **`a`** — garder valide
- **`r`** — marquer invalide
- **`v`** — prévisualisation PNG
- **`q`** — quitter

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `SOURCE` | Parquet valide à parcourir (**requis**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--rejected PATH` | `datasets/synthetic/rejected.parquet` | Parquet OOD / invalides. |
| `--excluded PATH` | `datasets/curated/excluded.parquet` | Overlay des IDs exclus du pool valide. |
| `--max-samples INTEGER` | all | Limite le nombre d’échantillons à parcourir. |
| `--seed INTEGER` | `42` | Graine si sous-échantillonnage. |
| `--cli` | `false` | Mode terminal au lieu de la GUI. |
| `--help` | — | Aide. |

**EXAMPLES**

```bash
wha curate review-valid datasets/synthetic/merged.parquet
wha curate review-valid dataset.parquet --max-samples 200 --cli
wha curate review-valid datasets/prepared/val.parquet --rejected datasets/synthetic/rejected.parquet
```

---

## wha-curate-review-rejected(1)

**NAME**

`wha curate review-rejected` — Browse rejected samples and restore valid ones

**SYNOPSIS**

```bash
wha curate review-rejected [OPTIONS]
```

**DESCRIPTION**

Parcours `rejected.parquet` pour réintégrer des échantillons dans le pool valide.

- **Restore valid** — retire la ligne de `rejected.parquet`, supprime l’ID de `excluded.parquet` si présent, ajoute à `restored.parquet`
- **Keep rejected** — conserver comme invalide/OOD

**GUI (default)**

- **Keep rejected** — garder dans le pool OOD
- **Restore valid** — réintégrer au pool valide
- **Quit** — arrêter

**Raccourcis clavier :** `Enter` ou `A` = garder rejeté, `R` = restaurer valide, `Esc` = quitter

**Terminal (`--cli`)**

- **`a`** — garder rejeté
- **`r`** — restaurer valide
- **`v`** — prévisualisation PNG
- **`q`** — quitter

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--rejected PATH` | `datasets/synthetic/rejected.parquet` | Parquet invalides à parcourir. |
| `--restored PATH` | `datasets/curated/restored.parquet` | Overlay des échantillons réintégrés. |
| `--excluded PATH` | `datasets/curated/excluded.parquet` | Overlay des exclusions (nettoyé à la restauration). |
| `--max-samples INTEGER` | all | Limite le nombre d’échantillons. |
| `--seed INTEGER` | `42` | Graine si sous-échantillonnage. |
| `--cli` | `false` | Mode terminal. |
| `--help` | — | Aide. |

**EXAMPLES**

```bash
wha curate review-rejected
wha curate review-rejected --cli --max-samples 100
```

---

## wha-curate-merge(1)

**NAME**

`wha curate merge` — Build a curated valid dataset from overlays

**SYNOPSIS**

```bash
wha curate merge [OPTIONS]
```

**DESCRIPTION**

Construit un parquet valide curé : `base` + overlays (`accepted`, `restored`) − IDs dans `excluded`.

Ne modifie pas les fichiers sources. Utile après une passe `review-valid` / `review-rejected`.

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--base PATH` | `dataset.parquet` | Dataset de base. |
| `--accepted PATH` | `datasets/synthetic/accepted.parquet` | Overlay synthétique accepté. |
| `--restored PATH` | `datasets/curated/restored.parquet` | Overlay restauré depuis rejected. |
| `--excluded PATH` | `datasets/curated/excluded.parquet` | IDs à exclure du pool valide. |
| `--output PATH` | `datasets/curated/merged.parquet` | Parquet de sortie. |
| `--no-accepted` | `false` | Ignorer l’overlay accepted. |
| `--no-restored` | `false` | Ignorer l’overlay restored. |
| `--help` | — | Aide. |

**EXAMPLES**

```bash
wha curate merge --base dataset.parquet --output datasets/curated/merged.parquet
wha curate merge --base datasets/synthetic/merged.parquet --no-accepted
```

**SEE ALSO**

`wha-curate(1)`, `wha-synthetic-merge(1)`

---

## wha-product-report(1)

**NAME**

`wha product-report` — Product-oriented evaluation report

**SYNOPSIS**

```bash
wha product-report [OPTIONS] RUN
```

**DESCRIPTION**

Generates a JSON report with product-facing metrics:

- calibration (`ece`)
- rejection behavior (`coverage`, `selective_accuracy`, `reject_rate`, `accepted_accuracy`)
- product FP/FN-style rates under rejection (`false_accept_rate`, `false_reject_rate`)
- optional robustness / stress suite (`--robustness`)
- optional objective threshold search (`--objective high-precision`) and persistence (`--save-threshold`)
- optional OOD evaluation on a rejected/unknown parquet (`--ood-rejected`)

**ARGUMENTS**

| Argument | Description |
|----------|-------------|
| `RUN` | Run directory (**required**). |

**OPTIONS**

| Option | Default | Description |
|--------|---------|-------------|
| `--split TEXT` | `test` | Split to evaluate (`train`/`val`/`test`). |
| `--output PATH` | `reports/product_report.json` | Output JSON report path. |
| `--max-samples INTEGER` | all | Limit in-distribution samples for faster runs. |
| `--robustness` | `false` | Include stress tests (scale/shear/drop/time-warp/stroke-shuffle) and `top1_agreement`. |
| `--objective TEXT` | — | Auto-threshold objective. Use `high-precision` to minimize false accepts under min coverage. |
| `--min-coverage FLOAT` | `0.85` | Coverage constraint used by `--objective high-precision`. |
| `--save-threshold` | `false` | Persist chosen threshold in the run folder (`confidence_threshold.json` or `similarity_threshold.json`). |
| `--ood-rejected PATH` | — | Parquet of rejected/unknown samples to measure OOD false-accept rate (NO_MATCH acceptance). |
| `--ood-max-samples INTEGER` | all | Limit OOD samples for faster runs. |
| `--help` | — | Show help. |

**EXAMPLES**

```bash
wha product-report runs/run_20260615_192747_transformer --split test --robustness --max-samples 400 --output reports/product_transformer_test.json
wha product-report runs/run_20260615_192747_transformer --split val --objective high-precision --min-coverage 0.85 --save-threshold --output reports/product_transformer_val_objective.json
wha product-report runs/run_20260615_194348_embedding --split test --robustness --max-samples 200 --ood-rejected datasets/synthetic/rejected.parquet --ood-max-samples 200 --output reports/product_embedding_test_ood.json
```

**SEE ALSO**

`wha-calibrate-rejector(1)`, `wha-recognize-gated(1)`, `wha-evaluate(1)`

---

## Input formats

### JSON (WHA sample)

```json
{
  "id": "sample_001",
  "sign": "water",
  "data": [
    [{"x": 0.1, "y": 0.2, "t": 0}, {"x": 0.5, "y": 0.5, "t": 10}]
  ],
  "pose": {}
}
```

### SVG

SVG file with `<path>`, `<line>`, `<polyline>`, or `<polygon>` elements. Coordinates are automatically normalized to 0–1.

---

## Default paths

| Path | Purpose |
|------|---------|
| `dataset.parquet` | Full source dataset |
| `datasets/splits/` | Train/val/test splits |
| `datasets/synthetic/pending/` | Pending synthetic proposals |
| `datasets/synthetic/accepted.parquet` | Accepted synthetic samples (append-only) |
| `datasets/synthetic/rejected.parquet` | Rejected / unknown samples for OOD evaluation |
| `datasets/synthetic/merged.parquet` | Base + accepted (training input) |
| `datasets/curated/excluded.parquet` | IDs excluded from valid pool (curate overlay) |
| `datasets/curated/restored.parquet` | Samples restored to valid pool (curate overlay) |
| `datasets/curated/merged.parquet` | Curated valid dataset (base + overlays − excluded) |
| `configs/` | YAML configurations |
| `runs/` | Training runs (`embedding_rejector.json`, `confidence_threshold.json`, etc.) |
| `reports/` | Dataset statistics and reports |

---

## Installation and invocation

```bash
# From the project venv
.\venv\Scripts\wha.exe --help

# Or after pip install -e .
wha --help

# Python equivalent
python -m wha.cli.main --help
```
