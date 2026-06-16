# WHA — CLI quick reference

Format: `command` : `main args` : purpose

---

`wha prepare` : `-c config.yaml` `-i dataset.parquet` : create train/val/test splits and quality reports

`wha train` : `configs/<model>.yaml` `--runs-dir runs` : train a model (rf, xgb, lstm, transformer, embedding)

`wha evaluate` : `runs/<run>` `--split test|val|train` : re-evaluate a run and print metrics

`wha compare` : `--runs-dir runs` : comparison table of all runs

`wha calibrate-rejector` : `runs/<embedding_run>` `--rejected rejected.parquet` `--split val` `--min-coverage 0.85` : calibrate and save `embedding_rejector.json` (OOD gatekeeper)

`wha calibrate-classifier-rejector` : `runs/<classifier_run>` `--rejected rejected.parquet` `--split val` : calibrate `classifier_rejector.json` (experimental, weak OOD separation)

`wha product-report` : `runs/<run>` `--split test` `--output reports/...json` `--robustness` `--objective high-precision` `--save-threshold` `--ood-rejected rejected.parquet` : product report (coverage, FAR, latency, rejector)

`wha recognize` : `sample.json|svg` `--run runs/...` `--top-k 3` `--allow-reject` `--confidence-threshold 0.9` : classifier prediction (transformer, etc.)

`wha recognize-gated` : `sample.json|svg` `--embedding-run runs/..._embedding` `--classifier-run runs/..._transformer` `--top-k 3` `--allow-reject` : **prod** — embedding rejector then classifier

`wha classify` : `sample.json|svg` `--run runs/..._embedding` `--allow-reject` `--threshold 0.9` : top-1 via embedding nearest neighbor

`wha nearest` : `runs/<embedding_run>` `sample.json|svg` `--top-k 5` `--allow-reject` `--threshold 0.9` : top-k most similar neighbors

`wha synthetic generate` : `-i dataset.parquet` `--output-dir pending/` `--variants-per-sample 3` `--max-samples N` : generate JSON variants for human review

`wha synthetic review` : `--pending-dir pending/` `--accepted accepted.parquet` `--rejected rejected.parquet` `--cli` : GUI/CLI review of synthetic proposals (accept/reject)

`wha synthetic merge` : `--base dataset.parquet` `--accepted accepted.parquet` `--output merged.parquet` : merge base + accepted synthetic samples

`wha curate review-valid` : `merged.parquet` `--rejected rejected.parquet` `--excluded excluded.parquet` `--max-samples N` `--cli` : browse valid set, mark invalid samples

`wha curate review-rejected` : `--rejected rejected.parquet` `--restored restored.parquet` `--excluded excluded.parquet` `--cli` : browse rejected set, restore valid samples

`wha curate merge` : `--base dataset.parquet` `--accepted accepted.parquet` `--restored restored.parquet` `--excluded excluded.parquet` `--output curated/merged.parquet` : curated valid dataset (base + overlays − excluded)

---

## Typical pipeline

```
prepare > train > evaluate > compare
synthetic generate > review > merge
curate review-valid > review-rejected > merge > prepare > train
calibrate-rejector > product-report > recognize-gated
```

## Prod runs (reference)

- Embedding: `runs/run_20260615_194348_embedding`
- Transformer: `runs/run_20260615_192747_transformer`
