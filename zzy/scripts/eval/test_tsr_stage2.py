from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CONFIG = ROOT / "configs" / "classification" / "chinese_tsr_cls.yaml"
DEFAULT_STAGE2_CONFIG = ROOT / "configs" / "classification" / "chinese_tsr_stage2_experiments.yaml"

EVAL_UTILS = ROOT / "scripts" / "eval"
if str(EVAL_UTILS) not in sys.path:
    sys.path.insert(0, str(EVAL_UTILS))

from test_tsr_cls import (  # noqa: E402
    PREDICTION_FIELDS,
    build_prediction_rows,
    collect_split_images,
    export_sample_predictions,
    get_label,
    load_mapping,
    write_csv,9
)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML file is empty or invalid: {path}")
    return data


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def get_experiment(stage2_config: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    for experiment in stage2_config.get("experiments", []):
        if experiment.get("id") == experiment_id:
            return experiment
    valid = ", ".join(item.get("id", "") for item in stage2_config.get("experiments", []))
    raise ValueError(f"Unknown experiment id: {experiment_id}. Valid ids: {valid}")


def find_weight(stage2_config: dict[str, Any], experiment_id: str, explicit_weight: str | None) -> Path:
    outputs = stage2_config["outputs"]
    candidates: list[Path] = []
    if explicit_weight:
        candidates.append(resolve_project_path(explicit_weight))
    candidates.extend(
        [
            resolve_project_path(str(Path(outputs["weights_dir"]) / f"{experiment_id}.pt")),
            resolve_project_path(str(Path(outputs["runs_dir"]) / experiment_id / "weights" / "best.pt")),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    checked = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(
        "No stage-2 model weight found.\n"
        f"Experiment id: {experiment_id}\n"
        "Please train this stage-2 experiment first, or pass an existing weight with --weights.\n"
        "Example training command:\n"
        '  & "C:\\Users\\34395\\anaconda3\\envs\\deep-yolo11\\python.exe" '
        '"Chinese traffic-sign\\scripts\\train\\train_tsr_stage2.py" --experiment-id '
        f"{experiment_id} --fresh\n"
        "Checked:\n"
        f"{checked}"
    )


def write_stage2_detailed_reports(
    reports_dir: Path,
    prefix: str,
    rows: list[dict[str, str]],
    mapping: dict[str, dict[str, str]],
) -> dict[str, str]:
    all_csv = reports_dir / f"{prefix}_all_predictions.csv"
    write_csv(all_csv, rows, PREDICTION_FIELDS)

    error_rows = [row for row in rows if row["correct"] != "True"]
    errors_csv = reports_dir / f"{prefix}_error_predictions.csv"
    write_csv(errors_csv, error_rows, PREDICTION_FIELDS)

    low_conf_rows = sorted(rows, key=lambda row: float(row["top1_conf"]))[:80]
    low_conf_csv = reports_dir / f"{prefix}_low_confidence_predictions.csv"
    write_csv(low_conf_csv, low_conf_rows, PREDICTION_FIELDS)

    confusion_counter: Counter[tuple[str, str]] = Counter(
        (row["true_folder"], row["pred_folder"]) for row in error_rows
    )
    confusion_rows: list[dict[str, str]] = []
    for (true_folder, pred_folder), count in confusion_counter.most_common():
        confusion_rows.append(
            {
                "true_folder": true_folder,
                "true_semantic_name": get_label(mapping, true_folder, "semantic_name"),
                "true_proposed_name": get_label(mapping, true_folder, "proposed_semantic_name"),
                "pred_folder": pred_folder,
                "pred_semantic_name": get_label(mapping, pred_folder, "semantic_name"),
                "pred_proposed_name": get_label(mapping, pred_folder, "proposed_semantic_name"),
                "count": str(count),
            }
        )
    confusion_csv = reports_dir / f"{prefix}_confusion_pairs.csv"
    write_csv(
        confusion_csv,
        confusion_rows,
        [
            "true_folder",
            "true_semantic_name",
            "true_proposed_name",
            "pred_folder",
            "pred_semantic_name",
            "pred_proposed_name",
            "count",
        ],
    )

    per_class_rows: list[dict[str, str]] = []
    by_true = sorted({row["true_folder"] for row in rows})
    for folder in by_true:
        class_rows = [row for row in rows if row["true_folder"] == folder]
        correct_count = sum(1 for row in class_rows if row["correct"] == "True")
        total = len(class_rows)
        per_class_rows.append(
            {
                "folder_name": folder,
                "semantic_name": get_label(mapping, folder, "semantic_name"),
                "proposed_semantic_name": get_label(mapping, folder, "proposed_semantic_name"),
                "review_status": get_label(mapping, folder, "review_status"),
                "total": str(total),
                "correct": str(correct_count),
                "wrong": str(total - correct_count),
                "accuracy": f"{(correct_count / total if total else 0):.6f}",
            }
        )
    per_class_csv = reports_dir / f"{prefix}_per_class_report.csv"
    write_csv(
        per_class_csv,
        per_class_rows,
        [
            "folder_name",
            "semantic_name",
            "proposed_semantic_name",
            "review_status",
            "total",
            "correct",
            "wrong",
            "accuracy",
        ],
    )

    return {
        "all_predictions_csv": str(all_csv),
        "error_predictions_csv": str(errors_csv),
        "low_confidence_csv": str(low_conf_csv),
        "confusion_pairs_csv": str(confusion_csv),
        "per_class_csv": str(per_class_csv),
        "errors": str(len(error_rows)),
    }


def write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# Stage-2 Test Summary: {summary['experiment_id']}",
        "",
        f"Generated at: {summary['generated_at']}",
        f"Weight: `{summary['weight']}`",
        f"Dataset: `{summary['dataset']}`",
        f"Split: `{summary['split']}`",
        "",
        "## Metrics",
        "",
        f"- Top-1 Accuracy: `{summary['top1']}`",
        f"- Top-5 Accuracy: `{summary['top5']}`",
        f"- Errors: `{summary.get('errors', '')}`",
        "",
        "## Reports",
        "",
        f"- summary csv: `{summary['summary_csv']}`",
        f"- sample predictions: `{summary['sample_csv']}`",
        f"- raw metrics json: `{summary['metrics_json']}`",
    ]
    for key in [
        "all_predictions_csv",
        "error_predictions_csv",
        "low_confidence_csv",
        "confusion_pairs_csv",
        "per_class_csv",
    ]:
        if summary.get(key):
            lines.append(f"- {key}: `{summary[key]}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a stage-2 YOLO11-cls TSRD experiment.")
    parser.add_argument("--base-config", default=str(DEFAULT_BASE_CONFIG))
    parser.add_argument("--stage2-config", default=str(DEFAULT_STAGE2_CONFIG))
    parser.add_argument("--experiment-id", default="stage2_imgsz384")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-samples", type=int, default=120)
    parser.add_argument("--quick", action="store_true", help="Skip full per-image reports.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_config = load_yaml(Path(args.base_config))
    stage2_config = load_yaml(Path(args.stage2_config))
    experiment = get_experiment(stage2_config, args.experiment_id)

    args.imgsz = int(args.imgsz or experiment.get("imgsz") or base_config["training"]["imgsz"])
    args.device = args.device or str(base_config["training"]["device"])

    outputs = stage2_config["outputs"]
    reports_dir = resolve_project_path(outputs["reports_dir"])
    predictions_dir = resolve_project_path(str(Path(outputs["predictions_dir"]) / f"{args.experiment_id}_{args.split}"))
    runs_dir = resolve_project_path(outputs["runs_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = resolve_project_path(base_config["dataset"]["path"])
    try:
        weight = find_weight(stage2_config, args.experiment_id, args.weights)
    except FileNotFoundError as exc:
        print(exc)
        return 2

    from ultralytics import YOLO

    device = None if args.device == "auto" else args.device
    model = YOLO(str(weight))
    metrics = model.val(
        data=str(dataset_root),
        split=args.split,
        imgsz=args.imgsz,
        device=device,
        verbose=False,
        project=str(runs_dir),
        name=f"{args.experiment_id}_{args.split}_eval",
        exist_ok=True,
    )

    items = collect_split_images(dataset_root, args.split)
    class_counts = Counter(folder for _, folder in items)
    mapping = load_mapping(base_config)

    rows_to_predict = items if not args.quick else items[: args.max_samples]
    prediction_rows = build_prediction_rows(model, rows_to_predict, mapping, args.imgsz)
    sample_rows = export_sample_predictions(prediction_rows[: args.max_samples], predictions_dir, args.max_samples)

    prefix = f"{args.experiment_id}_{args.split}"
    sample_csv = reports_dir / f"{prefix}_sample_predictions.csv"
    write_csv(sample_csv, sample_rows, PREDICTION_FIELDS)

    detailed_paths: dict[str, str] = {}
    if not args.quick:
        detailed_paths = write_stage2_detailed_reports(reports_dir, prefix, prediction_rows, mapping)

    top1 = float(getattr(metrics, "top1", 0.0))
    top5 = float(getattr(metrics, "top5", 0.0))
    metrics_json = reports_dir / f"{prefix}_metrics.json"
    summary_csv = reports_dir / f"{prefix}_summary.csv"
    summary = {
        "generated_at": now_text(),
        "experiment_id": args.experiment_id,
        "weight": str(weight),
        "dataset": str(dataset_root),
        "split": args.split,
        "imgsz": str(args.imgsz),
        "top1": f"{top1:.6f}",
        "top5": f"{top5:.6f}",
        "images": str(len(items)),
        "classes_with_images": str(len(class_counts)),
        "sample_csv": str(sample_csv),
        "metrics_json": str(metrics_json),
        "summary_csv": str(summary_csv),
    }
    summary.update(detailed_paths)
    metrics_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "generated_at",
        "experiment_id",
        "weight",
        "dataset",
        "split",
        "imgsz",
        "top1",
        "top5",
        "images",
        "classes_with_images",
        "errors",
        "sample_csv",
        "metrics_json",
        "summary_csv",
        "all_predictions_csv",
        "error_predictions_csv",
        "low_confidence_csv",
        "confusion_pairs_csv",
        "per_class_csv",
    ]
    write_csv(summary_csv, [summary], fieldnames)
    write_summary_md(reports_dir / f"{prefix}_summary.md", summary)

    print("Stage-2 test completed.")
    print(f"Experiment: {args.experiment_id}")
    print(f"Weight: {weight}")
    print(f"Top1: {summary['top1']}")
    print(f"Top5: {summary['top5']}")
    print(f"Summary: {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
