from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "detection" / "tt100k_semantic_yolo11.yaml"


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


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_names(raw_names: Any, nc: int) -> list[str]:
    if isinstance(raw_names, dict):
        return [str(raw_names.get(i, raw_names.get(str(i), i))) for i in range(nc)]
    if isinstance(raw_names, list):
        return [str(raw_names[i]) if i < len(raw_names) else str(i) for i in range(nc)]
    return [str(i) for i in range(nc)]


def read_train_counts(mapping_path: Path | None, nc: int) -> dict[int, int]:
    counts = {class_id: 0 for class_id in range(nc)}

    # Use the original TT100K train split as the frequency baseline for both
    # baseline and long-tail experiments. This keeps frequency groups stable
    # after augmentation and avoids treating unaugmented frequent classes as 0.
    original_train_labels = ROOT / "datasets" / "processed" / "detection" / "labels" / "train"
    if original_train_labels.exists():
        for label_file in original_train_labels.glob("*.txt"):
            with label_file.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    class_id = int(float(stripped.split()[0]))
                    if 0 <= class_id < nc:
                        counts[class_id] += 1
        return counts

    if mapping_path and mapping_path.exists():
        with mapping_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                class_id_text = row.get("class_id") or row.get("yolo_id")
                if class_id_text is None:
                    continue
                class_id = int(class_id_text)
                if not 0 <= class_id < nc:
                    continue
                count_text = (
                    row.get("train_boxes_before")
                    or row.get("train_instances")
                    or row.get("boxes")
                    or row.get("object_count")
                    or "0"
                )
                counts[class_id] = int(float(count_text))
        return counts
    return counts


def frequency_group(count: int) -> str:
    if count == 0:
        return "0"
    if count <= 4:
        return "1-4"
    if count <= 19:
        return "5-19"
    if count <= 49:
        return "20-49"
    return ">=50"


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def write_per_class_reports(
    reports_dir: Path,
    split: str,
    metrics: Any,
    dataset_yaml: Path,
    mapping_path: Path | None,
) -> tuple[Path, Path]:
    dataset_data = load_yaml(dataset_yaml)
    nc = int(dataset_data.get("nc", len(dataset_data.get("names", [])) or 0))
    names = normalize_names(dataset_data.get("names", {}), nc)
    train_counts = read_train_counts(mapping_path, nc)
    ap_index = [int(class_id) for class_id in metrics.box.ap_class_index]
    ap_pos_by_class = {class_id: pos for pos, class_id in enumerate(ap_index)}

    rows: list[dict[str, Any]] = []
    for class_id in range(nc):
        pos = ap_pos_by_class.get(class_id)
        if pos is None:
            precision = recall = map50 = map50_95 = 0.0
            test_instances = 0
        else:
            precision, recall, map50, map50_95 = metrics.box.class_result(pos)
            test_instances = int(metrics.nt_per_class[class_id]) if class_id < len(metrics.nt_per_class) else 0
        train_count = train_counts.get(class_id, 0)
        rows.append(
            {
                "class_id": class_id,
                "class_name": names[class_id],
                "train_boxes_before_aug": train_count,
                "frequency_group": frequency_group(train_count),
                "test_instances": test_instances,
                "precision": f"{safe_float(precision):.6f}",
                "recall": f"{safe_float(recall):.6f}",
                "map50": f"{safe_float(map50):.6f}",
                "map50_95": f"{safe_float(map50_95):.6f}",
            }
        )

    per_class_csv = reports_dir / f"tt100k_semantic_{split}_per_class.csv"
    write_csv(
        per_class_csv,
        rows,
        [
            "class_id",
            "class_name",
            "train_boxes_before_aug",
            "frequency_group",
            "test_instances",
            "precision",
            "recall",
            "map50",
            "map50_95",
        ],
    )

    group_rows: list[dict[str, Any]] = []
    for group in ["0", "1-4", "5-19", "20-49", ">=50"]:
        group_items = [row for row in rows if row["frequency_group"] == group and int(row["test_instances"]) > 0]
        if not group_items:
            group_rows.append(
                {
                    "frequency_group": group,
                    "classes_with_test_instances": 0,
                    "test_instances": 0,
                    "precision_macro": "0.000000",
                    "recall_macro": "0.000000",
                    "map50_macro": "0.000000",
                    "map50_95_macro": "0.000000",
                }
            )
            continue
        group_rows.append(
            {
                "frequency_group": group,
                "classes_with_test_instances": len(group_items),
                "test_instances": sum(int(row["test_instances"]) for row in group_items),
                "precision_macro": f"{sum(float(row['precision']) for row in group_items) / len(group_items):.6f}",
                "recall_macro": f"{sum(float(row['recall']) for row in group_items) / len(group_items):.6f}",
                "map50_macro": f"{sum(float(row['map50']) for row in group_items) / len(group_items):.6f}",
                "map50_95_macro": f"{sum(float(row['map50_95']) for row in group_items) / len(group_items):.6f}",
            }
        )

    group_csv = reports_dir / f"tt100k_semantic_{split}_long_tail_group_summary.csv"
    write_csv(
        group_csv,
        group_rows,
        [
            "frequency_group",
            "classes_with_test_instances",
            "test_instances",
            "precision_macro",
            "recall_macro",
            "map50_macro",
            "map50_95_macro",
        ],
    )
    return per_class_csv, group_csv


def find_weight(config: dict[str, Any], explicit_weight: str | None) -> Path:
    output = config["output"]
    candidates: list[Path] = []
    if explicit_weight:
        candidates.append(resolve_project_path(explicit_weight))
    final_weight = str(output.get("final_weight", "tt100k_semantic.pt"))
    candidates.extend(
        [
            resolve_project_path(str(Path(output["weights_dir"]) / final_weight)),
            resolve_project_path(str(Path(output["weights_dir"]) / "tt100k_semantic.pt")),
            resolve_project_path(str(Path(output["project"]) / output["name"] / "weights" / "best.pt")),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    checked = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(f"No TT100K semantic weight found. Checked:\n{checked}")


def count_split_images(dataset_yaml: Path, split: str) -> int:
    data = load_yaml(dataset_yaml)
    dataset_root = Path(str(data["path"]))
    split_rel = Path(str(data[split]))
    split_dir = dataset_root / split_rel
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sum(1 for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() in image_exts)


def write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TT100K Semantic Detection Test Summary",
        "",
        f"Generated at: {summary['generated_at']}",
        f"Weight: `{summary['weight']}`",
        f"Dataset: `{summary['dataset']}`",
        f"Split: `{summary['split']}`",
        "",
        "## Metrics",
        "",
        f"- Precision(B): `{summary['precision']}`",
        f"- Recall(B): `{summary['recall']}`",
        f"- mAP50(B): `{summary['map50']}`",
        f"- mAP50-95(B): `{summary['map50_95']}`",
        "",
        "## Dataset",
        "",
        f"- images: `{summary['images']}`",
        "",
        "## Files",
        "",
        f"- raw metrics json: `{summary['metrics_json']}`",
        f"- summary csv: `{summary['summary_csv']}`",
        f"- per-class csv: `{summary['per_class_csv']}`",
        f"- long-tail group summary csv: `{summary['long_tail_group_summary_csv']}`",
        f"- Ultralytics run: `{summary['run_dir']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(config: dict[str, Any]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TT100K semantic YOLO11 detector.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=int(config["training"]["imgsz"]))
    parser.add_argument("--batch", type=int, default=8, help="Evaluation batch size. Keep small on 8GB GPUs.")
    parser.add_argument("--workers", type=int, default=0, help="Evaluation dataloader workers.")
    parser.add_argument("--device", default=str(config["training"]["device"]))
    parser.add_argument("--save-json", action="store_true", help="Save COCO-style json if supported by Ultralytics.")
    parser.add_argument("--save-pred", action="store_true", help="Save prediction images.")
    return parser.parse_args()


def main() -> int:
    config_path = Path(DEFAULT_CONFIG)
    raw_args = argparse.ArgumentParser(add_help=False)
    raw_args.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = raw_args.parse_known_args()
    config_path = Path(known.config)
    config = load_yaml(config_path)
    args = parse_args(config)

    output = config["output"]
    reports_dir = resolve_project_path(output["reports_dir"])
    project = resolve_project_path(output["project"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    project.mkdir(parents=True, exist_ok=True)

    weight = find_weight(config, args.weights)
    dataset_yaml = resolve_project_path(config["dataset"]["path"])
    mapping_path = resolve_project_path(config["dataset"]["mapping"]) if config["dataset"].get("mapping") else None
    device = None if args.device == "auto" else args.device

    from ultralytics import YOLO

    model = YOLO(str(weight))
    metrics = model.val(
        data=str(dataset_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        verbose=False,
        save_json=args.save_json,
        save=args.save_pred,
        project=str(project),
        name=f"{output['name']}_{args.split}_eval",
        exist_ok=True,
    )

    box = metrics.box
    run_dir = project / f"{output['name']}_{args.split}_eval"
    metrics_json = reports_dir / f"tt100k_semantic_{args.split}_metrics.json"
    summary_csv = reports_dir / f"tt100k_semantic_{args.split}_summary.csv"
    per_class_csv, group_csv = write_per_class_reports(reports_dir, args.split, metrics, dataset_yaml, mapping_path)
    summary = {
        "generated_at": now_text(),
        "weight": str(weight),
        "dataset": str(dataset_yaml),
        "split": args.split,
        "imgsz": str(args.imgsz),
        "images": str(count_split_images(dataset_yaml, args.split)),
        "precision": f"{float(box.mp):.6f}",
        "recall": f"{float(box.mr):.6f}",
        "map50": f"{float(box.map50):.6f}",
        "map50_95": f"{float(box.map):.6f}",
        "run_dir": str(run_dir),
        "metrics_json": str(metrics_json),
        "summary_csv": str(summary_csv),
        "per_class_csv": str(per_class_csv),
        "long_tail_group_summary_csv": str(group_csv),
    }
    metrics_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(
        summary_csv,
        [summary],
        [
            "generated_at",
            "weight",
            "dataset",
            "split",
            "imgsz",
            "images",
            "precision",
            "recall",
            "map50",
            "map50_95",
            "run_dir",
            "metrics_json",
            "summary_csv",
            "per_class_csv",
            "long_tail_group_summary_csv",
        ],
    )
    write_summary_md(reports_dir / f"tt100k_semantic_{args.split}_summary.md", summary)

    print("TT100K semantic test completed.")
    print(f"Weight: {weight}")
    print(f"Precision: {summary['precision']}")
    print(f"Recall: {summary['recall']}")
    print(f"mAP50: {summary['map50']}")
    print(f"mAP50-95: {summary['map50_95']}")
    print(f"Summary: {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
