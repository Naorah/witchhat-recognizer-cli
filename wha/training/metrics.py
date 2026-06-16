from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def save_confusion_matrix(y_true, y_pred, label_names: list[str], output_path: str | Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(label_names)),
        yticks=np.arange(len(label_names)),
        xticklabels=label_names,
        yticklabels=label_names,
        ylabel="True",
        xlabel="Predicted",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def classification_report_dict(y_true, y_pred, label_names: list[str]) -> dict:
    report = classification_report(y_true, y_pred, target_names=label_names, zero_division=0, output_dict=True)
    return report


def build_report_md(model_name: str, metrics: dict, report: dict | None = None) -> str:
    lines = [
        f"# Run Report — {model_name}",
        "",
        "## Metrics",
        "",
        f"- Accuracy: **{metrics.get('accuracy', 0):.4f}**",
        f"- F1 macro: **{metrics.get('f1_macro', 0):.4f}**",
        f"- F1 weighted: **{metrics.get('f1_weighted', 0):.4f}**",
    ]
    if "inference_seconds" in metrics:
        lines.append(f"- Inference time: **{metrics['inference_seconds']:.4f}s** ({metrics.get('samples', '?')} samples)")
    lines.append("")
    lines.append("![Confusion Matrix](confusion_matrix.png)")
    if report:
        lines.extend(["", "## Per-class F1 (sample)", ""])
        for name, values in report.items():
            if isinstance(values, dict) and "f1-score" in values:
                lines.append(f"- {name}: {values['f1-score']:.3f}")
    return "\n".join(lines)
