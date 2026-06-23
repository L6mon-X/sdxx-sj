from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = ROOT / "datasets" / "processed" / "detection"
DEFAULT_REPORT_DIR = ROOT / "datasets" / "analysis" / "quality_check"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_images(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def check_label_file(path: Path, class_count: int) -> tuple[int, list[str], Counter[int]]:
    issues: list[str] = []
    class_counter: Counter[int] = Counter()
    lines = path.read_text(encoding="utf-8").splitlines()
    box_count = 0
    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            issues.append(f"{path}: line {line_no} has {len(parts)} fields")
            continue
        try:
            cls = int(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError:
            issues.append(f"{path}: line {line_no} has non-numeric values")
            continue
        if cls < 0 or cls >= class_count:
            issues.append(f"{path}: line {line_no} class id {cls} outside 0-{class_count - 1}")
            continue
        if any(value < 0.0 or value > 1.0 for value in values):
            issues.append(f"{path}: line {line_no} box value outside 0-1")
            continue
        if values[2] <= 0.0 or values[3] <= 0.0:
            issues.append(f"{path}: line {line_no} width/height is not positive")
            continue
        box_count += 1
        class_counter[cls] += 1
    return box_count, issues, class_counter


def main() -> int:
    parser = argparse.ArgumentParser(description="Check TT100K YOLO detection dataset integrity.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--expected-classes", type=int, default=201)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    report_dir = Path(args.report_dir)
    summary_csv = dataset_root / "tt100k_dataset_summary.csv"
    expected_summary = read_csv(summary_csv)
    expected = expected_summary[0] if expected_summary else {}

    report: dict[str, Any] = {
        "generated_at": now_text(),
        "dataset_root": str(dataset_root),
        "expected_classes": args.expected_classes,
        "splits": {},
        "issues": [],
        "warnings": [],
    }

    total_images = 0
    total_labels = 0
    total_boxes = 0
    global_class_counter: Counter[int] = Counter()
    class_split_rows: list[dict[str, Any]] = []

    for split in ["train", "val", "test"]:
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        if not image_dir.exists():
            report["issues"].append(f"missing image dir: {image_dir}")
            continue
        if not label_dir.exists():
            report["issues"].append(f"missing label dir: {label_dir}")
            continue

        images = collect_images(image_dir)
        labels = sorted(label_dir.glob("*.txt"))
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        missing_labels = sorted(image_stems - label_stems)
        orphan_labels = sorted(label_stems - image_stems)

        split_boxes = 0
        empty_labels = 0
        split_class_counter: Counter[int] = Counter()
        split_issues: list[str] = []
        for label in labels:
            box_count, issues, class_counter = check_label_file(label, args.expected_classes)
            split_boxes += box_count
            if box_count == 0:
                empty_labels += 1
            split_issues.extend(issues[:20])
            split_class_counter.update(class_counter)
            global_class_counter.update(class_counter)

        if missing_labels:
            report["issues"].append(f"{split}: {len(missing_labels)} images missing labels")
        if orphan_labels:
            report["issues"].append(f"{split}: {len(orphan_labels)} labels without images")
        if split_issues:
            report["issues"].extend(split_issues[:50])

        report["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "boxes": split_boxes,
            "empty_labels": empty_labels,
            "classes_with_boxes": len(split_class_counter),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
        }
        for cls, count in sorted(split_class_counter.items()):
            class_split_rows.append({"split": split, "class_id": cls, "boxes": count})

        total_images += len(images)
        total_labels += len(labels)
        total_boxes += split_boxes

    missing_classes = sorted(set(range(args.expected_classes)) - set(global_class_counter))
    if missing_classes:
        report["warnings"].append(f"{len(missing_classes)} classes have no boxes after conversion")

    if expected:
        for key, actual in [
            ("train_images", report["splits"].get("train", {}).get("images", 0)),
            ("val_images", report["splits"].get("val", {}).get("images", 0)),
            ("test_images", report["splits"].get("test", {}).get("images", 0)),
            ("total_boxes", total_boxes),
        ]:
            expected_value = int(float(expected.get(key, "0") or 0))
            if expected_value != actual:
                report["issues"].append(f"summary mismatch for {key}: expected {expected_value}, actual {actual}")

    report["totals"] = {
        "images": total_images,
        "labels": total_labels,
        "boxes": total_boxes,
        "classes_with_boxes": len(global_class_counter),
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "tt100k_yolo_dataset_check.json"
    md_path = report_dir / "tt100k_yolo_dataset_check.md"
    class_csv = report_dir / "tt100k_yolo_dataset_class_split_counts.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(class_csv, class_split_rows, ["split", "class_id", "boxes"])

    lines = [
        "# TT100K YOLO Dataset Check",
        "",
        f"Generated at: {report['generated_at']}",
        f"Dataset root: `{report['dataset_root']}`",
        f"Expected classes: `{report['expected_classes']}`",
        "",
        "## Split Summary",
        "",
        "| split | images | labels | boxes | empty labels | classes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, item in report["splits"].items():
        lines.append(
            f"| {split} | {item['images']} | {item['labels']} | {item['boxes']} | "
            f"{item['empty_labels']} | {item['classes_with_boxes']} |"
        )
    lines.extend(
        [
            "",
            "## Totals",
            "",
            f"- images: `{total_images}`",
            f"- labels: `{total_labels}`",
            f"- boxes: `{total_boxes}`",
            f"- classes with boxes: `{len(global_class_counter)}`",
            "",
            "## Issues",
            "",
        ]
    )
    if report["issues"]:
        lines.extend(f"- {issue}" for issue in report["issues"][:80])
    else:
        lines.append("No blocking issues found.")
    lines.extend(["", "## Warnings", ""])
    if report["warnings"]:
        lines.extend(f"- {warning}" for warning in report["warnings"])
    else:
        lines.append("No warnings.")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("TT100K YOLO dataset check completed.")
    print(f"Issues: {len(report['issues'])}")
    print(f"Warnings: {len(report['warnings'])}")
    print(f"Report: {md_path}")
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
