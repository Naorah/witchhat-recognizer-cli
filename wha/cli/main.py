from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from wha.data.prepare import run_prepare
from wha.inference.nearest import NO_MATCH, classify_by_embedding, nearest_neighbors
from wha.inference.gated_recognize import gated_recognize_sample
from wha.inference.recognize import find_best_run, recognize_sample
from wha.synthetic.generator import generate_synthetic_batch
from wha.synthetic.review import review_pending
from wha.synthetic.generator import merge_base_and_accepted
from wha.curate.review import review_rejected, review_valid
from wha.curate.parquet_ops import merge_curated_dataset
from wha.eval.product_report import run_product_report, save_product_report
from wha.training.trainer import evaluate_run, train_from_config
from wha.utils.config import load_config
from wha.utils.runs import create_run_dir, list_runs, load_metrics

console = Console()

app = typer.Typer(help="Witch Hat Atelier sigil recognizer CLI", no_args_is_help=True)
synthetic_app = typer.Typer(help="Synthetic data generation and review")
curate_app = typer.Typer(help="Curate valid/invalid parquet datasets")
app.add_typer(synthetic_app, name="synthetic")
app.add_typer(curate_app, name="curate")


@app.command()
def prepare(
    config: Path | None = typer.Option(None, "--config", "-c", help="Prepare config YAML"),
    input: Path | None = typer.Option(None, "--input", "-i", help="Source parquet dataset"),
    splits_dir: Path | None = typer.Option(None, help="Output splits directory"),
    reports_dir: Path | None = typer.Option(None, help="Output reports directory"),
    seed: int | None = typer.Option(None, help="Random seed for splits"),
):
    """Prepare dataset splits and quality reports."""
    if config:
        cfg = load_config(config)
        input_path = Path(input or cfg.get("input", "dataset.parquet"))
        out_splits = Path(splits_dir or cfg.get("splits_dir", "datasets/splits"))
        out_reports = Path(reports_dir or cfg.get("reports_dir", "reports"))
        random_state = seed if seed is not None else int(cfg.get("random_state", 42))
        train_ratio = float(cfg.get("train_ratio", 0.70))
        val_ratio = float(cfg.get("val_ratio", 0.15))
        test_ratio = float(cfg.get("test_ratio", 0.15))
    else:
        input_path = Path(input or "dataset.parquet")
        out_splits = Path(splits_dir or "datasets/splits")
        out_reports = Path(reports_dir or "reports")
        random_state = seed if seed is not None else 42
        train_ratio, val_ratio, test_ratio = 0.70, 0.15, 0.15

    run_prepare(
        input_path=input_path,
        splits_dir=out_splits,
        reports_dir=out_reports,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )


@app.command()
def train(
    config: Path = typer.Argument(..., help="Training config YAML"),
    runs_dir: Path = typer.Option(Path("runs"), help="Runs output directory"),
):
    """Train a model from config."""
    cfg = load_config(config)
    run_dir = create_run_dir(runs_dir, cfg["model"]["type"])
    console.print(f"[bold green]Run[/bold green] {run_dir}")
    metrics = train_from_config(cfg, run_dir)
    console.print(f"Training complete. Test metrics: {metrics.get('test', metrics)}")


@app.command()
def evaluate(
    run: Path = typer.Argument(..., help="Run directory"),
    split: str = typer.Option("test", help="Split to evaluate"),
):
    """Evaluate a trained run."""
    metrics = evaluate_run(run, split=split)
    console.print(metrics)


@app.command("calibrate-rejector")
def calibrate_rejector(
    run: Path = typer.Argument(..., help="Embedding run directory"),
    rejected: Path = typer.Option(
        Path("datasets/synthetic/rejected.parquet"),
        help="Rejected / unknown parquet used as OOD negatives",
    ),
    split: str = typer.Option("val", help="ID split used for calibration (usually val)"),
    min_coverage: float = typer.Option(0.85, help="Min ID coverage constraint"),
    max_id_samples: int | None = typer.Option(None, help="Limit ID samples for faster calibration"),
    max_ood_samples: int | None = typer.Option(None, help="Limit OOD samples for faster calibration"),
):
    """Calibrate and save an embedding rejector (top-k similarity features)."""
    from wha.inference.rejector import calibrate_embedding_rejector

    info = calibrate_embedding_rejector(
        run_dir=run,
        rejected_parquet=rejected,
        split=split,
        min_coverage=min_coverage,
        max_id_samples=max_id_samples,
        max_ood_samples=max_ood_samples,
    )
    console.print(f"Saved embedding rejector -> {Path(run) / 'embedding_rejector.json'}")
    console.print(info)


@app.command("calibrate-classifier-rejector")
def calibrate_classifier_rejector_cmd(
    run: Path = typer.Argument(..., help="Classifier run directory (transformer/lstm)"),
    rejected: Path = typer.Option(
        Path("datasets/synthetic/rejected.parquet"),
        help="Rejected / unknown parquet used as OOD negatives",
    ),
    split: str = typer.Option("val", help="ID split used for calibration (usually val)"),
    min_coverage: float = typer.Option(0.85, help="Min ID coverage constraint"),
    max_id_samples: int | None = typer.Option(None, help="Limit ID samples for faster calibration"),
    max_ood_samples: int | None = typer.Option(None, help="Limit OOD samples for faster calibration"),
):
    """Calibrate and save a classifier rejector (softmax stats)."""
    from wha.inference.rejector_classifier import calibrate_classifier_rejector

    info = calibrate_classifier_rejector(
        run_dir=run,
        rejected_parquet=rejected,
        split=split,
        min_coverage=min_coverage,
        max_id_samples=max_id_samples,
        max_ood_samples=max_ood_samples,
    )
    console.print(f"Saved classifier rejector -> {Path(run) / 'classifier_rejector.json'}")
    console.print(info)


@app.command("product-report")
def product_report(
    run: Path = typer.Argument(..., help="Run directory"),
    split: str = typer.Option("test", help="Split to evaluate"),
    output: Path = typer.Option(Path("reports/product_report.json"), help="Output JSON report path"),
    max_samples: int | None = typer.Option(None, help="Limit number of samples for faster runs"),
    robustness: bool = typer.Option(False, "--robustness", help="Include robustness/stability checks"),
    objective: str | None = typer.Option(
        None, help="Auto-threshold objective (e.g. 'high-precision' to minimize false accepts)"
    ),
    min_coverage: float = typer.Option(0.85, help="Min coverage constraint for objective threshold"),
    save_threshold: bool = typer.Option(False, "--save-threshold", help="Persist chosen threshold in the run folder"),
    ood_rejected: Path | None = typer.Option(
        None,
        help="Optional rejected/unknown parquet to measure OOD false-accept rates (NO_MATCH acceptance)",
    ),
    ood_max_samples: int | None = typer.Option(None, help="Limit number of OOD samples for faster runs"),
):
    """Generate a product-oriented report (calibration, rejection, latency)."""
    report = run_product_report(
        run,
        split=split,
        max_samples=max_samples,
        include_robustness=robustness,
        objective=objective,
        min_coverage=min_coverage,
        save_threshold=save_threshold,
        ood_rejected_parquet=ood_rejected,
        ood_max_samples=ood_max_samples,
    )
    save_product_report(report, output)
    console.print(f"Saved product report -> {output}")
    console.print(report.to_dict())

@app.command()
def compare(
    runs_dir: Path = typer.Option(Path("runs"), help="Runs directory"),
):
    """Compare metrics across runs."""
    runs = list_runs(runs_dir)
    if not runs:
        console.print("[yellow]No runs found.[/yellow]")
        raise typer.Exit(0)

    table = Table(title="Model Comparison")
    table.add_column("Run")
    table.add_column("Model")
    table.add_column("Accuracy")
    table.add_column("F1 macro")
    table.add_column("Inference (s)")

    for run_dir in runs:
        metrics = load_metrics(run_dir)
        test = metrics.get("test", {})
        acc = test.get("accuracy", test.get("retrieval_top1_accuracy"))
        f1 = test.get("f1_macro", "-")
        infer = test.get("inference_seconds", "-")
        acc_str = f"{acc:.3f}" if isinstance(acc, float) else str(acc)
        f1_str = f"{f1:.3f}" if isinstance(f1, float) else str(f1)
        infer_str = f"{infer:.3f}" if isinstance(infer, float) else str(infer)
        table.add_row(run_dir.name, metrics.get("model_type", "?"), acc_str, f1_str, infer_str)

    console.print(table)


@app.command()
def recognize(
    input: Path = typer.Argument(..., help="Sample JSON or SVG file"),
    run: Path | None = typer.Option(None, help="Run directory (default: best classifier run)"),
    runs_dir: Path = typer.Option(Path("runs"), help="Runs directory when auto-selecting"),
    top_k: int = typer.Option(3, help="Number of predictions"),
    allow_reject: bool = typer.Option(False, "--allow-reject", help="Return NO_MATCH if confidence is low"),
    confidence_threshold: float | None = typer.Option(None, help="Override confidence threshold when --allow-reject"),
):
    """Recognize a sigil from a JSON or SVG sample (classifier models)."""
    run_path = run or find_best_run(runs_dir, model_types={"rf", "xgb", "lstm", "transformer"})
    if run_path is None:
        console.print("[red]No classifier run found.[/red]")
        raise typer.Exit(1)
    predictions = recognize_sample(
        run_path, input, top_k=top_k, allow_reject=allow_reject, confidence_threshold=confidence_threshold
    )
    if allow_reject and predictions and predictions[0][0] == NO_MATCH:
        console.print(NO_MATCH)
        raise typer.Exit(0)
    table = Table(title=f"Recognition — {input.name}")
    table.add_column("Rank")
    table.add_column("Sign")
    table.add_column("Confidence")
    for rank, (sign, score) in enumerate(predictions, start=1):
        table.add_row(str(rank), sign, f"{score * 100:.1f}%")
    console.print(table)
    console.print(f"Model run: {run_path.name}")


@app.command("recognize-gated")
def recognize_gated(
    input: Path = typer.Argument(..., help="Sample JSON or SVG file"),
    classifier_run: Path | None = typer.Option(None, help="Classifier run directory (default: best classifier run)"),
    embedding_run: Path | None = typer.Option(None, help="Embedding run directory (default: best embedding run)"),
    runs_dir: Path = typer.Option(Path("runs"), help="Runs directory when auto-selecting"),
    top_k: int = typer.Option(3, help="Number of predictions"),
    allow_reject: bool = typer.Option(True, "--allow-reject/--no-reject", help="Enable NO_MATCH gating"),
):
    """Gated recognition: embedding rejector as gatekeeper, transformer for final classification."""
    emb_run = embedding_run or find_best_run(runs_dir, model_types={"embedding"})
    if emb_run is None:
        console.print("[red]No embedding run found.[/red]")
        raise typer.Exit(1)
    clf_run = classifier_run or find_best_run(runs_dir, model_types={"rf", "xgb", "lstm", "transformer"})
    if clf_run is None:
        console.print("[red]No classifier run found.[/red]")
        raise typer.Exit(1)

    preds, decision = gated_recognize_sample(
        embedding_run_dir=emb_run,
        classifier_run_dir=clf_run,
        sample_path=input,
        top_k=top_k,
        allow_reject=allow_reject,
    )
    if allow_reject and preds and preds[0][0] == NO_MATCH:
        console.print(NO_MATCH)
        console.print(
            f"[dim]Gate: p_accept={decision.accept_proba:.3f} thr={decision.threshold:.3f} "
            f"(top1={decision.top1_sim:.3f}, margin={decision.margin:.3f})[/dim]"
        )
        raise typer.Exit(0)

    table = Table(title=f"Recognition (gated) — {input.name}")
    table.add_column("Rank")
    table.add_column("Sign")
    table.add_column("Confidence")
    for rank, (sign, score) in enumerate(preds, start=1):
        table.add_row(str(rank), sign, f"{score * 100:.1f}%")
    console.print(table)
    if allow_reject and decision.accept_proba is not None:
        console.print(
            f"[dim]Gate: p_accept={decision.accept_proba:.3f} thr={decision.threshold:.3f} "
            f"(top1={decision.top1_sim:.3f}, margin={decision.margin:.3f})[/dim]"
        )
    console.print(f"Embedding run: {Path(emb_run).name}")
    console.print(f"Classifier run: {Path(clf_run).name}")


@app.command(name="classify")
def classify_cmd(
    input: Path = typer.Argument(..., help="Sample JSON or SVG file"),
    run: Path | None = typer.Option(None, help="Embedding run directory"),
    runs_dir: Path = typer.Option(Path("runs"), help="Runs directory when auto-selecting"),
    allow_reject: bool = typer.Option(False, "--allow-reject", help="Return NO_MATCH below similarity threshold"),
    threshold: float | None = typer.Option(None, help="Override similarity threshold"),
):
    """Classify a sigil via embedding nearest-neighbor (with optional rejection)."""
    run_path = run or find_best_run(runs_dir, model_types={"embedding"})
    if run_path is None:
        console.print("[red]No embedding run found.[/red]")
        raise typer.Exit(1)
    result = classify_by_embedding(run_path, input, allow_reject=allow_reject, threshold=threshold)
    if result.sign == NO_MATCH:
        console.print(NO_MATCH)
    else:
        console.print(f"{result.sign} {result.score * 100:.1f}%")
    console.print(f"Model run: {run_path.name}")


@app.command()
def nearest(
    run: Path = typer.Argument(..., help="Embedding run directory"),
    input: Path = typer.Argument(..., help="Sample JSON or SVG file"),
    top_k: int = typer.Option(5, help="Number of neighbors"),
    allow_reject: bool = typer.Option(False, "--allow-reject", help="Return NO_MATCH below similarity threshold"),
    threshold: float | None = typer.Option(None, help="Override similarity threshold"),
):
    """Find nearest sigils by embedding similarity."""
    results = nearest_neighbors(
        run, input, top_k=top_k, allow_reject=allow_reject, threshold=threshold
    )
    if allow_reject and results and results[0].sign == NO_MATCH:
        console.print(NO_MATCH)
        return

    table = Table(title=f"Nearest neighbors — {input.name}")
    table.add_column("Rank")
    table.add_column("Sign")
    table.add_column("Score")
    table.add_column("ID")
    for rank, neighbor in enumerate(results, start=1):
        table.add_row(str(rank), neighbor.sign, f"{neighbor.score * 100:.1f}%", neighbor.sample_id)
    console.print(table)


@synthetic_app.command("generate")
def synthetic_generate(
    input: Path = typer.Option(Path("dataset.parquet"), "--input", "-i", help="Source parquet (base)"),
    output_dir: Path = typer.Option(Path("datasets/synthetic/pending"), help="Output directory"),
    variants_per_sample: int = typer.Option(3, help="Variants per source sample"),
    seed: int = typer.Option(42, help="Random seed"),
    max_samples: int | None = typer.Option(None, help="Limit source samples (for testing)"),
):
    """Generate synthetic drawing variants for human review."""
    paths = generate_synthetic_batch(
        input, output_dir, variants_per_sample=variants_per_sample, seed=seed, max_samples=max_samples
    )
    console.print(f"Generated {len(paths)} synthetic samples -> {output_dir}")


@synthetic_app.command("review")
def synthetic_review(
    pending_dir: Path = typer.Option(Path("datasets/synthetic/pending"), help="Pending proposals"),
    accepted: Path = typer.Option(
        Path("datasets/synthetic/accepted.parquet"),
        help="Parquet where accepted synthetic samples are appended",
    ),
    rejected: Path = typer.Option(
        Path("datasets/synthetic/rejected.parquet"),
        help="Parquet where rejected proposals are stored (for reject/OOD evaluation)",
    ),
    cli: bool = typer.Option(False, "--cli", help="Use terminal prompts instead of the GUI"),
):
    """Review synthetic proposals in a GUI (Accept / Reject) or via --cli."""
    review_pending(pending_dir, accepted, rejected, use_gui=not cli)


@synthetic_app.command("merge")
def synthetic_merge(
    base: Path = typer.Option(Path("dataset.parquet"), help="Base dataset parquet"),
    accepted: Path = typer.Option(Path("datasets/synthetic/accepted.parquet"), help="Accepted synthetic parquet"),
    output: Path = typer.Option(Path("datasets/synthetic/merged.parquet"), help="Output merged parquet"),
):
    """Merge base dataset + accepted synthetic into a new parquet (does not modify base)."""
    merge_base_and_accepted(base, accepted, output)
    console.print(f"Merged dataset written -> {output}")


@curate_app.command("review-valid")
def curate_review_valid(
    source: Path = typer.Argument(..., help="Valid dataset parquet to browse (e.g. merged or split)"),
    rejected: Path = typer.Option(
        Path("datasets/synthetic/rejected.parquet"),
        help="Parquet where invalid samples are appended (OOD pool)",
    ),
    excluded: Path = typer.Option(
        Path("datasets/curated/excluded.parquet"),
        help="Overlay of IDs removed from the valid pool",
    ),
    max_samples: int | None = typer.Option(None, help="Limit number of samples to review"),
    seed: int = typer.Option(42, help="Random seed when subsampling"),
    cli: bool = typer.Option(False, "--cli", help="Use terminal prompts instead of the GUI"),
):
    """Browse valid samples; mark invalid ones -> rejected + excluded overlays."""
    counts = review_valid(source, rejected, excluded, max_samples=max_samples, seed=seed, use_gui=not cli)
    console.print(f"Valid review complete: {counts}")


@curate_app.command("review-rejected")
def curate_review_rejected(
    rejected: Path = typer.Option(
        Path("datasets/synthetic/rejected.parquet"),
        help="Rejected / invalid parquet to browse",
    ),
    restored: Path = typer.Option(
        Path("datasets/curated/restored.parquet"),
        help="Parquet where restored valid samples are appended",
    ),
    excluded: Path = typer.Option(
        Path("datasets/curated/excluded.parquet"),
        help="Excluded overlay (IDs removed when restoring)",
    ),
    max_samples: int | None = typer.Option(None, help="Limit number of samples to review"),
    seed: int = typer.Option(42, help="Random seed when subsampling"),
    cli: bool = typer.Option(False, "--cli", help="Use terminal prompts instead of the GUI"),
):
    """Browse rejected samples; restore valid ones -> restored overlay + remove from rejected."""
    counts = review_rejected(rejected, restored, excluded, max_samples=max_samples, seed=seed, use_gui=not cli)
    console.print(f"Rejected review complete: {counts}")


@curate_app.command("merge")
def curate_merge(
    base: Path = typer.Option(Path("dataset.parquet"), help="Base dataset parquet"),
    accepted: Path = typer.Option(
        Path("datasets/synthetic/accepted.parquet"),
        help="Accepted synthetic overlay",
    ),
    restored: Path = typer.Option(
        Path("datasets/curated/restored.parquet"),
        help="Restored valid overlay (from rejected review)",
    ),
    excluded: Path = typer.Option(
        Path("datasets/curated/excluded.parquet"),
        help="Excluded IDs overlay (from valid review)",
    ),
    output: Path = typer.Option(
        Path("datasets/curated/merged.parquet"),
        help="Output curated valid dataset",
    ),
    no_accepted: bool = typer.Option(False, "--no-accepted", help="Skip accepted synthetic overlay"),
    no_restored: bool = typer.Option(False, "--no-restored", help="Skip restored overlay"),
):
    """Merge base + overlays into a curated valid dataset (excludes rejected IDs)."""
    stats = merge_curated_dataset(
        base,
        output,
        accepted_parquet_path=None if no_accepted else accepted,
        restored_parquet_path=None if no_restored else restored,
        excluded_parquet_path=excluded,
    )
    console.print(f"Curated dataset written -> {output} ({stats})")


if __name__ == "__main__":
    app()
