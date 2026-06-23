from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE2_CONFIG = ROOT / "configs" / "classification" / "chinese_tsr_stage2_experiments.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML file is empty or invalid: {path}")
    return data


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def one_row(path: Path) -> dict[str, str]:
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"CSV has no rows: {path}")
    return rows[0]


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value != "" else 0.0


def count_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    return len(read_csv(path))


def compare_per_class(
    baseline_path: Path,
    stage2_path: Path,
    out_csv: Path,
) -> list[dict[str, Any]]:
    if not baseline_path.exists() or not stage2_path.exists():
        return []
    baseline = {row["folder_name"]: row for row in read_csv(baseline_path)}
    stage2 = {row["folder_name"]: row for row in read_csv(stage2_path)}
    rows: list[dict[str, Any]] = []
    for folder in sorted(set(baseline) | set(stage2)):
        base_row = baseline.get(folder, {})
        stage_row = stage2.get(folder, {})
        base_acc = float(base_row.get("accuracy", "0") or 0)
        stage_acc = float(stage_row.get("accuracy", "0") or 0)
        base_wrong = int(base_row.get("wrong", "0") or 0)
        stage_wrong = int(stage_row.get("wrong", "0") or 0)
        rows.append(
            {
                "folder_name": folder,
                "semantic_name": stage_row.get("semantic_name") or base_row.get("semantic_name", ""),
                "baseline_accuracy": f"{base_acc:.6f}",
                "stage2_accuracy": f"{stage_acc:.6f}",
                "accuracy_delta": f"{stage_acc - base_acc:.6f}",
                "baseline_wrong": str(base_wrong),
                "stage2_wrong": str(stage_wrong),
                "wrong_delta": str(stage_wrong - base_wrong),
                "baseline_total": base_row.get("total", ""),
                "stage2_total": stage_row.get("total", ""),
            }
        )
    rows.sort(key=lambda row: (float(row["accuracy_delta"]), int(row["wrong_delta"])))
    write_csv(
        out_csv,
        rows,
        [
            "folder_name",
            "semantic_name",
            "baseline_accuracy",
            "stage2_accuracy",
            "accuracy_delta",
            "baseline_wrong",
            "stage2_wrong",
            "wrong_delta",
            "baseline_total",
            "stage2_total",
        ],
    )
    return rows


def write_experiment_index(reports_dir: Path, out_csv: Path) -> None:
    rows: list[dict[str, Any]] = []
    for summary in sorted(reports_dir.glob("*_test_summary.csv")):
        row = one_row(summary)
        rows.append(
            {
                "experiment_id": row.get("experiment_id", ""),
                "split": row.get("split", ""),
                "imgsz": row.get("imgsz", ""),
                "top1": row.get("top1", ""),
                "top5": row.get("top5", ""),
                "errors": row.get("errors", ""),
                "summary_csv": str(summary),
            }
        )
    write_csv(out_csv, rows, ["experiment_id", "split", "imgsz", "top1", "top5", "errors", "summary_csv"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare a stage-2 TSRD experiment with the first-stage baseline.")
    parser.add_argument("--stage2-config", default=str(DEFAULT_STAGE2_CONFIG))
    parser.add_argument("--experiment-id", default="stage2_imgsz384")
    parser.add_argument("--split", default="test")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml(Path(args.stage2_config))
    outputs = config["outputs"]
    reports_dir = resolve_project_path(outputs["reports_dir"])
    comparisons_dir = resolve_project_path(outputs["comparisons_dir"])
    comparisons_dir.mkdir(parents=True, exist_ok=True)

    baseline = config["baseline"]
    baseline_summary = one_row(resolve_project_path(baseline["summary"]))
    stage2_summary_path = reports_dir / f"{args.experiment_id}_{args.split}_summary.csv"
    if not stage2_summary_path.exists():
        raise FileNotFoundError(f"Stage-2 summary not found: {stage2_summary_path}")
    stage2_summary = one_row(stage2_summary_path)

    baseline_top1 = as_float(baseline_summary, "top1")
    baseline_top5 = as_float(baseline_summary, "top5")
    stage2_top1 = as_float(stage2_summary, "top1")
    stage2_top5 = as_float(stage2_summary, "top5")

    baseline_errors = count_rows(resolve_project_path(baseline["error_predictions"]))
    stage2_errors_path = reports_dir / f"{args.experiment_id}_{args.split}_error_predictions.csv"
    stage2_errors = count_rows(stage2_errors_path)

    per_class_delta_csv = comparisons_dir / f"{args.experiment_id}_{args.split}_per_class_delta.csv"
    delta_rows = compare_per_class(
        resolve_project_path(baseline["per_class_report"]),
        reports_dir / f"{args.experiment_id}_{args.split}_per_class_report.csv",
        per_class_delta_csv,
    )

    index_csv = comparisons_dir / "stage2_experiment_index.csv"
    write_experiment_index(reports_dir, index_csv)

    decision = "建议保留为候选模型" if stage2_top1 >= baseline_top1 else "暂不建议替换第一阶段模型"
    if baseline_errors is not None and stage2_errors is not None and stage2_errors < baseline_errors:
        decision = "建议保留为候选模型"

    improved = [row for row in delta_rows if float(row["accuracy_delta"]) > 0]
    worsened = [row for row in delta_rows if float(row["accuracy_delta"]) < 0]

    report = comparisons_dir / f"{args.experiment_id}_{args.split}_comparison_report.md"
    lines = [
        f"# Stage-2 Comparison Report: {args.experiment_id}",
        "",
        "## Overall Metrics",
        "",
        "| metric | baseline | stage2 | delta |",
        "|---|---:|---:|---:|",
        f"| Top-1 Accuracy | {baseline_top1:.6f} | {stage2_top1:.6f} | {stage2_top1 - baseline_top1:+.6f} |",
        f"| Top-5 Accuracy | {baseline_top5:.6f} | {stage2_top5:.6f} | {stage2_top5 - baseline_top5:+.6f} |",
    ]
    if baseline_errors is not None and stage2_errors is not None:
        lines.append(f"| Error Images | {baseline_errors} | {stage2_errors} | {stage2_errors - baseline_errors:+d} |")

    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- {decision}。",
            "- 是否最终替换第一阶段权重，还需要结合重点类别是否改善，而不是只看总体 Top-1。",
            "",
            "## Per-Class Changes",
            "",
            f"- improved classes: `{len(improved)}`",
            f"- worsened classes: `{len(worsened)}`",
            f"- per-class delta csv: `{per_class_delta_csv}`",
            "",
            "### Largest Regressions",
            "",
            "| class | delta | baseline | stage2 | wrong delta |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in delta_rows[:8]:
        lines.append(
            f"| {row['semantic_name']} | {row['accuracy_delta']} | {row['baseline_accuracy']} | "
            f"{row['stage2_accuracy']} | {row['wrong_delta']} |"
        )
    lines.extend(
        [
            "",
            "### Largest Improvements",
            "",
            "| class | delta | baseline | stage2 | wrong delta |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(delta_rows, key=lambda item: float(item["accuracy_delta"]), reverse=True)[:8]:
        lines.append(
            f"| {row['semantic_name']} | {row['accuracy_delta']} | {row['baseline_accuracy']} | "
            f"{row['stage2_accuracy']} | {row['wrong_delta']} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- stage2 summary: `{stage2_summary_path}`",
            f"- experiment index: `{index_csv}`",
            f"- comparison report: `{report}`",
        ]
    )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("Stage-2 comparison completed.")
    print(f"Report: {report}")
    print(f"Top1 delta: {stage2_top1 - baseline_top1:+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
