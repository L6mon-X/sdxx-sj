from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "classification" / "chinese_tsr_cls.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


def find_weight(config: dict[str, Any], explicit_weight: str | None) -> Path:
    candidates: list[Path] = []
    if explicit_weight:
        candidates.append(resolve_project_path(explicit_weight))

    output = config["output"]
    candidates.extend(
        [
            resolve_project_path(str(Path(output["weights_dir"]) / "chinese_tsr_cls.pt")),
            resolve_project_path(str(Path(output["project"]) / output["name"] / "weights" / "best.pt")),
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    checked = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(f"No formal model weight found. Checked:\n{checked}")


def read_mapping(mapping_path: Path) -> dict[str, dict[str, str]]:
    if not mapping_path.exists():
        return {}
    with mapping_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {row["folder_name"]: row for row in reader if row.get("folder_name")}


def merge_semantic_labels(
    mapping: dict[str, dict[str, str]],
    semantic_path: Path,
) -> dict[str, dict[str, str]]:
    if not semantic_path.exists():
        return mapping

    with semantic_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            folder = row.get("folder_name", "")
            if not folder:
                continue
            merged = mapping.setdefault(
                folder,
                {
                    "class_id": row.get("class_id", ""),
                    "folder_name": folder,
                    "semantic_name": "",
                },
            )
            for key in [
                "semantic_name",
                "proposed_semantic_name",
                "category",
                "review_status",
                "review_note",
            ]:
                merged[key] = row.get(key, "")
    return mapping


def load_mapping(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    dataset = config["dataset"]
    mapping = read_mapping(resolve_project_path(dataset["mapping"]))
    semantic_text = dataset.get("semantic_labels")
    if semantic_text:
        mapping = merge_semantic_labels(mapping, resolve_project_path(str(semantic_text)))
    return mapping


def get_label(mapping: dict[str, dict[str, str]], folder: str, key: str) -> str:
    return mapping.get(folder, {}).get(key, "")


def collect_split_images(dataset_root: Path, split: str) -> list[tuple[Path, str]]:
    split_root = dataset_root / split
    if not split_root.exists():
        raise FileNotFoundError(f"Missing split directory: {split_root}")

    items: list[tuple[Path, str]] = []
    for class_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
        for image in sorted(p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            items.append((image, class_dir.name))
    if not items:
        raise FileNotFoundError(f"No images found in split: {split_root}")
    return items


def build_prediction_rows(
    model: Any,
    items: list[tuple[Path, str]],
    mapping: dict[str, dict[str, str]],
    imgsz: int,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for image_path, true_folder in items:
        result = model.predict(source=str(image_path), imgsz=imgsz, verbose=False)[0]
        probs = result.probs
        top1 = int(probs.top1)
        top5 = [int(idx) for idx in probs.top5]
        pred_folder = f"class_{top1:03d}"
        confidence = float(probs.top1conf)
        correct = pred_folder == true_folder
        top5_folders = [f"class_{idx:03d}" for idx in top5]
        top5_semantic = [get_label(mapping, folder, "semantic_name") for folder in top5_folders]
        top5_proposed = [get_label(mapping, folder, "proposed_semantic_name") for folder in top5_folders]
        true_status = get_label(mapping, true_folder, "review_status")
        pred_status = get_label(mapping, pred_folder, "review_status")

        rows.append(
            {
                "image": str(image_path.relative_to(ROOT)),
                "true_folder": true_folder,
                "true_semantic_name": mapping.get(true_folder, {}).get("semantic_name", ""),
                "true_proposed_name": mapping.get(true_folder, {}).get("proposed_semantic_name", ""),
                "true_review_status": true_status,
                "pred_folder": pred_folder,
                "pred_semantic_name": mapping.get(pred_folder, {}).get("semantic_name", ""),
                "pred_proposed_name": mapping.get(pred_folder, {}).get("proposed_semantic_name", ""),
                "pred_review_status": pred_status,
                "top1_conf": f"{confidence:.6f}",
                "top5": " ".join(top5_folders),
                "top5_semantic_names": " | ".join(top5_semantic),
                "top5_proposed_names": " | ".join(top5_proposed),
                "correct": str(correct),
                "needs_semantic_review": str("needs_user_review" in {true_status, pred_status}),
                "copied_sample": "",
            }
        )
    return rows


def export_sample_predictions(
    rows: list[dict[str, str]],
    out_dir: Path,
    max_samples: int,
) -> list[dict[str, str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_rows: list[dict[str, str]] = []

    for row in rows[:max_samples]:
        image_path = ROOT / row["image"]
        pred_folder = row["pred_folder"]
        true_folder = row["true_folder"]
        target_name = f"{true_folder}_{image_path.stem}_pred_{pred_folder}{image_path.suffix}"
        target_path = out_dir / target_name
        shutil.copy2(image_path, target_path)
        sample_row = dict(row)
        sample_row["copied_sample"] = str(target_path.relative_to(ROOT))
        sample_rows.append(sample_row)
    return sample_rows


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


PREDICTION_FIELDS = [
    "image",
    "true_folder",
    "true_semantic_name",
    "true_proposed_name",
    "true_review_status",
    "pred_folder",
    "pred_semantic_name",
    "pred_proposed_name",
    "pred_review_status",
    "top1_conf",
    "top5",
    "top5_semantic_names",
    "top5_proposed_names",
    "correct",
    "needs_semantic_review",
    "copied_sample",
]


def write_detailed_reports(
    reports_dir: Path,
    rows: list[dict[str, str]],
    mapping: dict[str, dict[str, str]],
) -> dict[str, str]:
    all_csv = reports_dir / "chinese_tsr_cls_all_predictions.csv"
    write_csv(all_csv, rows, PREDICTION_FIELDS)

    error_rows = [row for row in rows if row["correct"] != "True"]
    errors_csv = reports_dir / "chinese_tsr_cls_error_predictions.csv"
    write_csv(errors_csv, error_rows, PREDICTION_FIELDS)

    low_conf_rows = sorted(rows, key=lambda row: float(row["top1_conf"]))[:80]
    low_conf_csv = reports_dir / "chinese_tsr_cls_low_confidence_predictions.csv"
    write_csv(low_conf_csv, low_conf_rows, PREDICTION_FIELDS)

    review_rows = [row for row in rows if row["needs_semantic_review"] == "True"]
    review_csv = reports_dir / "chinese_tsr_cls_semantic_review_predictions.csv"
    write_csv(review_csv, review_rows, PREDICTION_FIELDS)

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
    confusion_csv = reports_dir / "chinese_tsr_cls_confusion_pairs.csv"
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
    per_class_csv = reports_dir / "chinese_tsr_cls_per_class_report.csv"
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
        "semantic_review_predictions_csv": str(review_csv),
        "confusion_pairs_csv": str(confusion_csv),
        "per_class_csv": str(per_class_csv),
    }


def write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Chinese TSRD Classification Test Summary",
        "",
        f"Generated at: {summary['generated_at']}",
        f"Weight: `{summary['weight']}`",
        f"Dataset: `{summary['dataset']}`",
        f"Split: `{summary['split']}`",
        "",
        "## Metrics",
        "",
        f"- top1 accuracy: `{summary['top1']}`",
        f"- top5 accuracy: `{summary['top5']}`",
        "",
        "## Dataset",
        "",
        f"- images: `{summary['images']}`",
        f"- classes with images: `{summary['classes_with_images']}`",
        f"- confirmed semantic labels: `{summary['semantic_labels_confirmed']}`",
        f"- labels pending user review: `{summary['semantic_labels_pending_review']}`",
        "",
        "## Reports",
        "",
        f"- sample predictions: `{summary['sample_csv']}`",
        f"- raw metrics json: `{summary['metrics_json']}`",
    ]
    optional_reports = [
        ("all_predictions_csv", "all predictions"),
        ("error_predictions_csv", "error predictions"),
        ("low_confidence_csv", "low-confidence predictions"),
        ("semantic_review_predictions_csv", "semantic-review predictions"),
        ("confusion_pairs_csv", "confusion pairs"),
        ("per_class_csv", "per-class report"),
    ]
    for key, label in optional_reports:
        if summary.get(key):
            lines.append(f"- {label}: `{summary[key]}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(config: dict[str, Any]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate formal YOLO11-cls Chinese traffic sign model.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Config yaml.")
    parser.add_argument("--weights", default=None, help="Formal model weight path. Defaults to exported best weight.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=int(config["training"]["imgsz"]))
    parser.add_argument("--device", default=str(config["training"]["device"]))
    parser.add_argument("--max-samples", type=int, default=120)
    parser.add_argument("--full-predictions", action="store_true", help="Export one prediction row for every image.")
    return parser.parse_args()


def main() -> int:
    config_path = Path(sys.argv[sys.argv.index("--config") + 1]) if "--config" in sys.argv else DEFAULT_CONFIG
    config = load_yaml(config_path)
    args = parse_args(config)

    weight = find_weight(config, args.weights)
    dataset_root = resolve_project_path(config["dataset"]["path"])
    reports_dir = resolve_project_path(config["output"]["reports_dir"])
    predictions_dir = resolve_project_path(str(Path(config["output"]["root"]) / "predictions" / "chinese_tsr_cls_test"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    device = None if args.device == "auto" else args.device
    model = YOLO(str(weight))
    output = config["output"]
    metrics = model.val(
        data=str(dataset_root),
        split=args.split,
        imgsz=args.imgsz,
        device=device,
        verbose=False,
        project=str(resolve_project_path(str(output["project"]))),
        name=f"{output['name']}_{args.split}_eval",
        exist_ok=True,
    )

    items = collect_split_images(dataset_root, args.split)
    class_counts = Counter(folder for _, folder in items)
    mapping = load_mapping(config)
    rows_to_predict = items if args.full_predictions else items[: args.max_samples]
    prediction_rows = build_prediction_rows(
        model=model,
        items=rows_to_predict,
        mapping=mapping,
        imgsz=args.imgsz,
    )
    sample_rows = export_sample_predictions(prediction_rows, predictions_dir, args.max_samples)

    sample_csv = reports_dir / "chinese_tsr_cls_sample_predictions.csv"
    write_csv(sample_csv, sample_rows, PREDICTION_FIELDS)

    detailed_paths: dict[str, str] = {}
    if args.full_predictions:
        detailed_paths = write_detailed_reports(reports_dir, prediction_rows, mapping)

    confirmed_labels = sum(1 for row in mapping.values() if row.get("semantic_name"))
    pending_labels = sum(1 for row in mapping.values() if row.get("review_status") == "needs_user_review")

    top1 = float(getattr(metrics, "top1", 0.0))
    top5 = float(getattr(metrics, "top5", 0.0))
    metrics_json = reports_dir / "chinese_tsr_cls_test_metrics.json"
    summary = {
        "generated_at": now_text(),
        "weight": str(weight),
        "dataset": str(dataset_root),
        "split": args.split,
        "top1": f"{top1:.6f}",
        "top5": f"{top5:.6f}",
        "images": len(items),
        "classes_with_images": len(class_counts),
        "semantic_labels_confirmed": confirmed_labels,
        "semantic_labels_pending_review": pending_labels,
        "sample_csv": str(sample_csv),
        "metrics_json": str(metrics_json),
    }
    summary.update(detailed_paths)
    metrics_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_csv = reports_dir / "chinese_tsr_cls_test_summary.csv"
    write_csv(
        summary_csv,
        [summary],
        [
            "generated_at",
            "weight",
            "dataset",
            "split",
            "top1",
            "top5",
            "images",
            "classes_with_images",
            "semantic_labels_confirmed",
            "semantic_labels_pending_review",
            "sample_csv",
            "metrics_json",
            "all_predictions_csv",
            "error_predictions_csv",
            "low_confidence_csv",
            "semantic_review_predictions_csv",
            "confusion_pairs_csv",
            "per_class_csv",
        ],
    )
    write_summary_md(reports_dir / "chinese_tsr_cls_test_summary.md", summary)

    print("Formal test completed.")
    print(f"Weight: {weight}")
    print(f"Top1: {summary['top1']}")
    print(f"Top5: {summary['top5']}")
    print(f"Summary: {summary_csv}")
    print(f"Samples: {predictions_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
