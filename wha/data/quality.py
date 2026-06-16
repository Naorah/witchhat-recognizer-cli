from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from wha.data.loader import _as_strokes, count_points, count_strokes, validate_sample


@dataclass
class QualityReport:
    total_samples: int = 0
    duplicate_ids: int = 0
    duplicate_sample_ids: int = 0
    empty_labels: int = 0
    empty_samples: int = 0
    invalid_samples: int = 0
    issue_counts: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    min_class_count: int = 0
    max_class_count: int = 0
    imbalance_ratio: float = 0.0

    def to_dict(self) -> dict:
        return {
            "total_samples": self.total_samples,
            "duplicate_ids": self.duplicate_ids,
            "duplicate_sample_ids": self.duplicate_sample_ids,
            "empty_labels": self.empty_labels,
            "empty_samples": self.empty_samples,
            "invalid_samples": self.invalid_samples,
            "issue_counts": self.issue_counts,
            "class_counts": self.class_counts,
            "min_class_count": self.min_class_count,
            "max_class_count": self.max_class_count,
            "imbalance_ratio": self.imbalance_ratio,
        }


def run_quality_checks(df: pd.DataFrame) -> QualityReport:
    report = QualityReport(total_samples=len(df))
    report.duplicate_ids = int(df["id"].duplicated().sum())
    report.duplicate_sample_ids = int(df["sample_id"].duplicated().sum())
    report.empty_labels = int(df["sign"].isna().sum() + (df["sign"].astype(str).str.strip() == "").sum())

    class_counts = df["sign"].value_counts().to_dict()
    report.class_counts = {str(k): int(v) for k, v in class_counts.items()}
    if class_counts:
        counts = list(class_counts.values())
        report.min_class_count = min(counts)
        report.max_class_count = max(counts)
        report.imbalance_ratio = round(report.max_class_count / max(report.min_class_count, 1), 3)

    for _, row in df.iterrows():
        data = _as_strokes(row["data"])
        if not data or count_strokes(data) == 0 or count_points(data) == 0:
            report.empty_samples += 1
            continue
        issues = validate_sample(data, row.get("pose"))
        if issues:
            report.invalid_samples += 1
            for issue in issues:
                report.issue_counts[issue] = report.issue_counts.get(issue, 0) + 1

    return report
