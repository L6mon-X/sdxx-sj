from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = ROOT / "datasets" / "raw" / "TT100K" / "tt100k_2021"
DEFAULT_OUTPUT_DIR = ROOT / "datasets" / "analysis" / "class_distribution"


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_annotations(raw_root: Path) -> dict[str, Any]:
    path = raw_root / "annotations_all.json"
    if not path.exists():
        raise FileNotFoundError(f"TT100K annotation file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "imgs" not in data or "types" not in data:
        raise ValueError("annotations_all.json must contain `types` and `imgs`.")
    return data


def split_from_path(path_text: str) -> str:
    return path_text.replace("\\", "/").split("/", 1)[0]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze TT100K class distribution.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_dir = Path(args.output_dir)
    data = load_annotations(raw_root)

    type_codes = list(data["types"])
    type_set = set(type_codes)
    imgs: dict[str, Any] = data["imgs"]

    image_by_split: Counter[str] = Counter()
    object_by_split: Counter[str] = Counter()
    class_total: Counter[str] = Counter()
    class_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    images_with_class: dict[str, set[str]] = defaultdict(set)
    missing_files: list[str] = []
    invalid_boxes = 0
    total_objects = 0

    for image_id, item in imgs.items():
        path_text = str(item.get("path", ""))
        split = split_from_path(path_text)
        image_by_split[split] += 1
        if not (raw_root / path_text).exists():
            missing_files.append(path_text)

        for obj in item.get("objects", []) or []:
            category = str(obj.get("category", ""))
            bbox = obj.get("bbox") or {}
            total_objects += 1
            object_by_split[split] += 1
            class_total[category] += 1
            class_by_split[split][category] += 1
            images_with_class[category].add(str(image_id))

            try:
                xmin = float(bbox["xmin"])
                ymin = float(bbox["ymin"])
                xmax = float(bbox["xmax"])
                ymax = float(bbox["ymax"])
            except (KeyError, TypeError, ValueError):
                invalid_boxes += 1
                continue
            if xmax <= xmin or ymax <= ymin:
                invalid_boxes += 1

    rows: list[dict[str, Any]] = []
    for code in sorted(type_set | set(class_total)):
        total = class_total[code]
        row = {
            "tt100k_code": code,
            "total_objects": total,
            "train_objects": class_by_split["train"][code],
            "test_objects": class_by_split["test"][code],
            "other_objects": class_by_split["other"][code],
            "images_with_class": len(images_with_class.get(code, set())),
            "appears_in_types": str(code in type_set),
            "has_objects": str(total > 0),
            "sample_level": "none",
        }
        if total >= 100:
            row["sample_level"] = "rich"
        elif total >= 20:
            row["sample_level"] = "medium"
        elif total >= 5:
            row["sample_level"] = "low"
        elif total > 0:
            row["sample_level"] = "very_low"
        rows.append(row)

    rows.sort(key=lambda item: (-int(item["total_objects"]), item["tt100k_code"]))
    class_csv = output_dir / "tt100k_class_distribution.csv"
    write_csv(
        class_csv,
        rows,
        [
            "tt100k_code",
            "total_objects",
            "train_objects",
            "test_objects",
            "other_objects",
            "images_with_class",
            "appears_in_types",
            "has_objects",
            "sample_level",
        ],
    )

    summary = {
        "generated_at": now_text(),
        "raw_root": str(raw_root),
        "annotation_file": str(raw_root / "annotations_all.json"),
        "types_count": len(type_codes),
        "annotated_images": len(imgs),
        "image_by_split": dict(image_by_split),
        "total_objects": total_objects,
        "object_by_split": dict(object_by_split),
        "classes_with_objects": sum(1 for count in class_total.values() if count > 0),
        "types_without_objects": len(type_set - set(class_total)),
        "classes_ge_100": sum(1 for count in class_total.values() if count >= 100),
        "classes_ge_50": sum(1 for count in class_total.values() if count >= 50),
        "classes_ge_20": sum(1 for count in class_total.values() if count >= 20),
        "classes_ge_5": sum(1 for count in class_total.values() if count >= 5),
        "classes_lt_5": sum(1 for count in class_total.values() if 0 < count < 5),
        "missing_files": len(missing_files),
        "invalid_boxes": invalid_boxes,
        "class_distribution_csv": str(class_csv),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tt100k_distribution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# TT100K Dataset Distribution Summary",
        "",
        f"Generated at: {summary['generated_at']}",
        f"Raw root: `{summary['raw_root']}`",
        "",
        "## Overview",
        "",
        f"- TT100K type codes: `{summary['types_count']}`",
        f"- annotated images: `{summary['annotated_images']}`",
        f"- total objects: `{summary['total_objects']}`",
        f"- classes with objects: `{summary['classes_with_objects']}`",
        f"- type codes without objects: `{summary['types_without_objects']}`",
        f"- missing image files: `{summary['missing_files']}`",
        f"- invalid boxes: `{summary['invalid_boxes']}`",
        "",
        "## Split Images",
        "",
    ]
    for split, count in sorted(image_by_split.items()):
        lines.append(f"- {split}: `{count}` images")
    lines.extend(["", "## Split Objects", ""])
    for split, count in sorted(object_by_split.items()):
        lines.append(f"- {split}: `{count}` objects")
    lines.extend(
        [
            "",
            "## Class Long-Tail",
            "",
            f"- classes >= 100 objects: `{summary['classes_ge_100']}`",
            f"- classes >= 50 objects: `{summary['classes_ge_50']}`",
            f"- classes >= 20 objects: `{summary['classes_ge_20']}`",
            f"- classes >= 5 objects: `{summary['classes_ge_5']}`",
            f"- classes with 1-4 objects: `{summary['classes_lt_5']}`",
            "",
            "## Top Classes",
            "",
            "| code | total | train | test | other |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows[:20]:
        lines.append(
            f"| {row['tt100k_code']} | {row['total_objects']} | {row['train_objects']} | "
            f"{row['test_objects']} | {row['other_objects']} |"
        )
    lines.extend(["", "## Output", "", f"- `{class_csv}`"])
    (output_dir / "tt100k_distribution_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Annotated images: {len(imgs)}")
    print(f"Total objects: {total_objects}")
    print(f"Classes with objects: {summary['classes_with_objects']}")
    print(f"Summary: {output_dir / 'tt100k_distribution_summary.md'}")
    print(f"Class distribution: {class_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
