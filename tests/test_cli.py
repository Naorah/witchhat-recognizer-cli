from pathlib import Path

from typer.testing import CliRunner

from wha.cli.main import app

runner = CliRunner()


def test_cli_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "prepare" in result.stdout
    assert "classify" in result.stdout
    assert "synthetic" in result.stdout


def test_compare_empty_runs(tmp_path):
    result = runner.invoke(app, ["compare", "--runs-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert "No runs found" in result.stdout


def test_recognize_with_run(tmp_path):
    runs_dir = Path("runs")
    if not list(runs_dir.glob("run_*_rf")):
        return
    run = next(runs_dir.glob("run_*_rf"))
    sample = Path("tests/fixtures/sample.json")
    result = runner.invoke(
        app,
        ["recognize", str(sample), "--run", str(run), "--top-k", "1"],
    )
    assert result.exit_code == 0
    assert "Model run:" in result.stdout


def test_classify_with_embedding_run():
    runs_dir = Path("runs")
    emb_runs = list(runs_dir.glob("run_*_embedding"))
    if not emb_runs:
        return
    run = emb_runs[0]
    sample = Path("tests/fixtures/sample.json")
    result = runner.invoke(app, ["classify", str(sample), "--run", str(run)])
    assert result.exit_code == 0


def test_nearest_with_embedding_run():
    runs_dir = Path("runs")
    emb_runs = list(runs_dir.glob("run_*_embedding"))
    if not emb_runs:
        return
    run = emb_runs[0]
    sample = Path("tests/fixtures/sample.json")
    result = runner.invoke(app, ["nearest", str(run), str(sample), "--top-k", "2"])
    assert result.exit_code == 0
    assert "%" in result.stdout


def test_synthetic_generate(tmp_path):
    if not Path("dataset.parquet").exists():
        return
    out = tmp_path / "pending"
    result = runner.invoke(
        app,
        ["synthetic", "generate", "--input", "dataset.parquet", "--output-dir", str(out), "--max-samples", "2", "--variants-per-sample", "1"],
    )
    assert result.exit_code == 0
    assert len(list(out.glob("*.json"))) >= 1
