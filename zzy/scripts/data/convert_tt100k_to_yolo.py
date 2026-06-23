from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = ROOT / "datasets" / "raw" / "TT100K" / "tt100k_2021"
DEFAULT_OUTPUT_ROOT = ROOT / "datasets" / "processed" / "detection"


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


def ensure_dirs(output_root: Path) -> None:
    for split in ["train", "val", "test"]:
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (ROOT / "datasets" / "analysis" / "quality_check").mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_mapping(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_class_ids(data: dict[str, Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in data["imgs"].values():
        for obj in item.get("objects", []) or []:
            counts[str(obj.get("category", ""))] += 1
    return {code: idx for idx, code in enumerate(sorted(counts))}


def normalize_bbox(bbox: dict[str, Any], width: int, height: int) -> tuple[float, float, float, float] | None:
    try:
        xmin = float(bbox["xmin"])
        ymin = float(bbox["ymin"])
        xmax = float(bbox["xmax"])
        ymax = float(bbox["ymax"])
    except (KeyError, TypeError, ValueError):
        return None

    xmin = max(0.0, min(xmin, float(width)))
    xmax = max(0.0, min(xmax, float(width)))
    ymin = max(0.0, min(ymin, float(height)))
    ymax = max(0.0, min(ymax, float(height)))
    if xmax <= xmin or ymax <= ymin:
        return None

    x_center = ((xmin + xmax) / 2.0) / width
    y_center = ((ymin + ymax) / 2.0) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height
    return x_center, y_center, box_width, box_height


def output_image_name(split: str, source: Path) -> str:
    return f"{split}_{source.name}"


def build_val_split(
    data: dict[str, Any],
    include_other: bool,
    val_ratio: float,
    seed: int,
) -> set[str]:
    if val_ratio <= 0:
        return set()
    if val_ratio >= 0.5:
        raise ValueError("val-ratio should stay below 0.5 for this training setup.")

    train_pool: list[str] = []
    for image_id, item in data["imgs"].items():
        raw_split = split_from_path(str(item.get("path", "")))
        if raw_split == "train" or (raw_split == "other" and include_other):
            train_pool.append(str(image_id))

    rng = random.Random(seed)
    rng.shuffle(train_pool)
    val_count = max(1, round(len(train_pool) * val_ratio)) if train_pool else 0
    return set(train_pool[:val_count])


def write_dataset_yaml(output_root: Path, class_ids: dict[str, int], mapping_rows: list[dict[str, str]]) -> Path:
    semantic_by_code = {row.get("tt100k_code", ""): row.get("semantic_name", "") for row in mapping_rows}
    names: dict[int, str] = {}
    for code, idx in sorted(class_ids.items(), key=lambda item: item[1]):
        semantic = semantic_by_code.get(code) or code
        names[idx] = semantic

    lines = [
        "# TT100K fine-grained semantic traffic-sign detection dataset.",
        f"path: {output_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(names)}",
        "names:",
    ]
    for idx in range(len(names)):
        value = str(names[idx]).replace("'", "''")
        lines.append(f"  {idx}: '{value}'")
    yaml_path = output_root / "tt100k_semantic.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def write_readme(output_root: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TT100K Semantic Detection Dataset",
        "",
        "该目录由 `scripts/data/convert_tt100k_to_yolo.py` 生成，用于 YOLO11 细粒度交通标志语义检测。",
        "",
        "## Task",
        "",
        "输入整张道路图像，模型直接输出交通标志位置框和 TT100K 细粒度类别。中文语义名称由 `tt100k_class_mapping.csv` 逐步人工确认。",
        "",
        "## Split",
        "",
        f"- train images: `{summary['train_images']}`",
        f"- val images: `{summary['val_images']}`",
        f"- test images: `{summary['test_images']}`",
        f"- classes: `{summary['classes']}`",
        f"- total boxes: `{summary['total_boxes']}`",
        "",
        "## Files",
        "",
        "- `tt100k_semantic.yaml`: YOLO 数据集配置。",
        "- `tt100k_class_mapping.csv`: TT100K 类别码、YOLO id 和中文语义复核表。",
        "- `tt100k_dataset_summary.csv`: 数据转换统计。",
        "",
        "## Notes",
        "",
        "- 原始 TT100K 中 `other` 图像可并入训练池，用于增加真实道路场景多样性。",
        "- val 从训练池按固定随机种子划分，官方 test 只用于最终测试。",
        "- TT100K 的 232 个 type code 中，只有实际出现目标框的类别进入 YOLO 训练。",
        "- 未确认中文语义的类别不自动猜测，先保留 TT100K code 作为模型类别名。",
    ]
    (output_root / "README_dataset.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert TT100K annotations to YOLO detection format.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--mapping", default=str(DEFAULT_OUTPUT_ROOT / "tt100k_class_mapping.csv"))
    parser.add_argument("--include-other", action="store_true", help="Put TT100K other split into train.")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation ratio from the train pool.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-mode", choices=["copy", "link"], default="copy")
    parser.add_argument("--dry-run", action="store_true", help="Only write reports and yaml, do not copy images or labels.")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)
    mapping_path = Path(args.mapping)
    data = load_annotations(raw_root)
    ensure_dirs(output_root)

    class_ids = build_class_ids(data)
    val_image_ids = build_val_split(data, args.include_other, args.val_ratio, args.seed)
    mapping_rows = read_mapping(mapping_path)
    if not mapping_rows:
        mapping_rows = [
            {
                "yolo_id": str(idx),
                "tt100k_code": code,
                "object_count": "",
                "category_group": "",
                "category_hint": "",
                "semantic_name": "",
                "semantic_hint": "",
                "review_status": "needs_review",
                "review_note": "",
            }
            for code, idx in sorted(class_ids.items(), key=lambda item: item[1])
        ]
        write_csv(
            mapping_path,
            mapping_rows,
            [
                "yolo_id",
                "tt100k_code",
                "object_count",
                "category_group",
                "category_hint",
                "semantic_name",
                "semantic_hint",
                "review_status",
                "review_note",
            ],
        )

    yaml_path = write_dataset_yaml(output_root, class_ids, mapping_rows)

    split_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    invalid_boxes = 0
    missing_images = 0
    converted_images = 0
    total_boxes = 0
    manifest_rows: list[dict[str, Any]] = []

    for image_id, item in data["imgs"].items():
        path_text = str(item.get("path", ""))
        raw_split = split_from_path(path_text)
        if raw_split == "test":
            split = "test"
        elif raw_split == "train":
            split = "val" if str(image_id) in val_image_ids else "train"
        elif raw_split == "other" and args.include_other:
            split = "val" if str(image_id) in val_image_ids else "train"
        else:
            continue

        source = raw_root / path_text
        if not source.exists():
            missing_images += 1
            continue

        with Image.open(source) as image:
            width, height = image.size

        label_lines: list[str] = []
        for obj in item.get("objects", []) or []:
            code = str(obj.get("category", ""))
            if code not in class_ids:
                continue
            normalized = normalize_bbox(obj.get("bbox") or {}, width, height)
            if normalized is None:
                invalid_boxes += 1
                continue
            cls_id = class_ids[code]
            x, y, w, h = normalized
            label_lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            class_counts[code] += 1

        out_name = output_image_name(raw_split, source)
        out_image = output_root / "images" / split / out_name
        out_label = output_root / "labels" / split / f"{Path(out_name).stem}.txt"

        split_counts[split] += 1
        label_counts[split] += len(label_lines)
        converted_images += 1
        total_boxes += len(label_lines)
        manifest_rows.append(
            {
                "split": split,
                "raw_split": raw_split,
                "source": str(source),
                "image": str(out_image),
                "label": str(out_label),
                "width": width,
                "height": height,
                "boxes": len(label_lines),
            }
        )

        if args.dry_run:
            continue

        if args.copy_mode == "copy":
            shutil.copy2(source, out_image)
        else:
            if out_image.exists():
                out_image.unlink()
            out_image.hardlink_to(source)
        out_label.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

    summary = {
        "generated_at": now_text(),
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "dry_run": str(args.dry_run),
        "include_other": str(args.include_other),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "classes": len(class_ids),
        "train_images": split_counts["train"],
        "val_images": split_counts["val"],
        "test_images": split_counts["test"],
        "train_boxes": label_counts["train"],
        "val_boxes": label_counts["val"],
        "test_boxes": label_counts["test"],
        "total_images": converted_images,
        "total_boxes": total_boxes,
        "missing_images": missing_images,
        "invalid_boxes": invalid_boxes,
        "yaml": str(yaml_path),
        "mapping": str(mapping_path),
    }
    write_csv(output_root / "tt100k_dataset_summary.csv", [summary], list(summary.keys()))
    write_csv(
        output_root / "tt100k_conversion_manifest.csv",
        manifest_rows,
        ["split", "raw_split", "source", "image", "label", "width", "height", "boxes"],
    )

    class_rows = [
        {
            "yolo_id": class_ids[code],
            "tt100k_code": code,
            "boxes": class_counts[code],
        }
        for code in sorted(class_ids, key=lambda item: class_ids[item])
    ]
    write_csv(output_root / "tt100k_yolo_class_counts.csv", class_rows, ["yolo_id", "tt100k_code", "boxes"])
    write_readme(output_root, summary)

    quality_dir = ROOT / "datasets" / "analysis" / "quality_check"
    (quality_dir / "tt100k_conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("TT100K conversion prepared." if args.dry_run else "TT100K conversion completed.")
    print(f"Classes: {len(class_ids)}")
    print(f"Train images: {split_counts['train']}")
    print(f"Test images: {split_counts['test']}")
    print(f"Total boxes: {total_boxes}")
    print(f"YAML: {yaml_path}")
    print(f"Summary: {output_root / 'tt100k_dataset_summary.csv'}")
    if args.dry_run:
        print("Dry run: images and labels were not written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
