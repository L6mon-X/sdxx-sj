from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "datasets" / "raw" / "TSRD"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "processed" / "classification"
ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"
CONFIRMED_SEMANTIC_STATUSES = {"confirmed_visual", "confirmed_by_user"}


@dataclass(frozen=True)
class Record:
    source_split: str
    filename: str
    width: int
    height: int
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    class_id: int
    source_path: Path


def parse_annotation(path: Path, image_dir: Path, source_split: str) -> list[Record]:
    if not path.exists():
        raise FileNotFoundError(f"Missing annotation file: {path}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")

    records: list[Record] = []
    bad_lines: list[str] = []
    missing_images: list[str] = []

    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = [part for part in line.split(";") if part != ""]
        if len(parts) != 8:
            bad_lines.append(f"{line_no}: expected 8 fields, got {len(parts)}")
            continue
        try:
            filename = parts[0]
            width, height, xmin, ymin, xmax, ymax, class_id = map(int, parts[1:])
        except ValueError:
            bad_lines.append(f"{line_no}: non-integer geometry or class id")
            continue

        source_path = image_dir / filename
        if not source_path.exists():
            missing_images.append(filename)
            continue

        records.append(
            Record(
                source_split=source_split,
                filename=filename,
                width=width,
                height=height,
                xmin=xmin,
                ymin=ymin,
                xmax=xmax,
                ymax=ymax,
                class_id=class_id,
                source_path=source_path,
            )
        )

    if bad_lines:
        preview = "; ".join(bad_lines[:5])
        raise ValueError(f"{path.name} has bad annotation lines: {preview}")
    if missing_images:
        preview = ", ".join(missing_images[:5])
        raise FileNotFoundError(f"{path.name} references missing images: {preview}")
    return records


def class_folder(class_id: int) -> str:
    return f"class_{class_id:03d}"


def split_train_val(records: list[Record], val_ratio: float, seed: int) -> tuple[list[Record], list[Record]]:
    rng = random.Random(seed)
    by_class: dict[int, list[Record]] = defaultdict(list)
    for record in records:
        by_class[record.class_id].append(record)

    train_records: list[Record] = []
    val_records: list[Record] = []

    for class_id in sorted(by_class):
        items = list(by_class[class_id])
        rng.shuffle(items)
        n = len(items)
        if n < 4:
            n_val = 0
        elif n < 10:
            n_val = 1
        else:
            n_val = max(1, round(n * val_ratio))
        n_val = min(n_val, n - 1)

        val_records.extend(items[:n_val])
        train_records.extend(items[n_val:])

    train_records.sort(key=lambda item: (item.class_id, item.filename))
    val_records.sort(key=lambda item: (item.class_id, item.filename))
    return train_records, val_records


def ensure_clean_output(output_root: Path, clean: bool) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    managed = ["train", "val", "test"]
    generated = [
        "class_mapping.csv",
        "split_manifest.csv",
        "README_dataset.md",
    ]

    if clean:
        for name in managed:
            target = (output_root / name).resolve()
            if output_root.resolve() not in target.parents:
                raise RuntimeError(f"Refusing to clean outside output root: {target}")
            if target.exists():
                shutil.rmtree(target)
        for name in generated:
            target = output_root / name
            if target.exists():
                target.unlink()

    for name in managed:
        (output_root / name).mkdir(parents=True, exist_ok=True)


def ensure_class_folders(output_root: Path, class_count: int = 58) -> None:
    for split in ["train", "val", "test"]:
        for class_id in range(class_count):
            (output_root / split / class_folder(class_id)).mkdir(parents=True, exist_ok=True)


def copy_records(records: list[Record], split: str, output_root: Path) -> list[dict[str, str]]:
    manifest_rows: list[dict[str, str]] = []
    seen_destinations: set[Path] = set()

    for record in records:
        folder = class_folder(record.class_id)
        target_dir = output_root / split / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / record.filename

        if target in seen_destinations or target.exists():
            raise FileExistsError(f"Output collision: {target}")
        shutil.copy2(record.source_path, target)
        seen_destinations.add(target)

        manifest_rows.append(
            {
                "split": split,
                "source_split": record.source_split,
                "class_id": str(record.class_id),
                "folder_name": folder,
                "filename": record.filename,
                "width": str(record.width),
                "height": str(record.height),
                "xmin": str(record.xmin),
                "ymin": str(record.ymin),
                "xmax": str(record.xmax),
                "ymax": str(record.ymax),
                "source_path": str(record.source_path.relative_to(PROJECT_ROOT)),
                "output_path": str(target.relative_to(PROJECT_ROOT)),
            }
        )

    return manifest_rows


def count_by_class(records: list[Record]) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for record in records:
        counts[record.class_id] += 1
    return dict(counts)


def read_semantic_labels(output_root: Path) -> dict[str, dict[str, str]]:
    labels_path = output_root / "tsrd_semantic_labels.csv"
    if not labels_path.exists():
        return {}
    with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return {row["folder_name"]: row for row in reader if row.get("folder_name")}


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(
    output_root: Path,
    train_records: list[Record],
    val_records: list[Record],
    test_records: list[Record],
    official_train_records: list[Record],
) -> None:
    train_counts = count_by_class(train_records)
    val_counts = count_by_class(val_records)
    test_counts = count_by_class(test_records)
    official_train_counts = count_by_class(official_train_records)
    all_classes = sorted(set(train_counts) | set(val_counts) | set(test_counts) | set(official_train_counts))
    semantic_labels = read_semantic_labels(output_root)

    mapping_rows: list[dict[str, str]] = []
    summary_rows: list[dict[str, str]] = []

    for class_id in all_classes:
        folder = class_folder(class_id)
        train_n = train_counts.get(class_id, 0)
        val_n = val_counts.get(class_id, 0)
        test_n = test_counts.get(class_id, 0)
        official_train_n = official_train_counts.get(class_id, 0)
        total_n = train_n + val_n + test_n
        warning = ""
        if official_train_n < 10:
            warning = "very_low_train_samples"
        elif official_train_n < 30:
            warning = "low_train_samples"

        semantic_name = ""
        label_row = semantic_labels.get(folder)
        if label_row and label_row.get("review_status") in CONFIRMED_SEMANTIC_STATUSES:
            semantic_name = label_row.get("semantic_name", "")

        row = {
            "class_id": str(class_id),
            "folder_name": folder,
            "semantic_name": semantic_name,
            "official_train_count": str(official_train_n),
            "train_count": str(train_n),
            "val_count": str(val_n),
            "test_count": str(test_n),
            "total_count": str(total_n),
            "warning": warning,
        }
        mapping_rows.append(row)
        summary_rows.append(row)

    fields = [
        "class_id",
        "folder_name",
        "semantic_name",
        "official_train_count",
        "train_count",
        "val_count",
        "test_count",
        "total_count",
        "warning",
    ]
    write_csv(output_root / "class_mapping.csv", mapping_rows, fields)
    write_csv(
        ANALYSIS_ROOT / "class_distribution" / "tsrd_classification_distribution.csv",
        summary_rows,
        fields,
    )

    readme = [
        "# TSRD Classification Dataset",
        "",
        "This directory is generated from the original TSRD files.",
        "",
        "## Splits",
        "",
        f"- train: {len(train_records)} images",
        f"- val: {len(val_records)} images",
        f"- test: {len(test_records)} images",
        f"- classes: {len(all_classes)}",
        "",
        "The official TSRD training split is stratified into train/val with a fixed seed.",
        "The official TSRD test split is kept untouched as test.",
        "",
        "## Notes",
        "",
        "- Raw files under `datasets/raw/TSRD` are not modified.",
        "- Folder names use stable ids such as `class_000`.",
        "- Long-tail classes are preserved for a full 58-class semantic-recognition experiment.",
        "- `class_mapping.csv` mirrors only confirmed semantic names; unconfirmed rows stay blank until user review.",
        "",
    ]
    (output_root / "README_dataset.md").write_text("\n".join(readme), encoding="utf-8")

    report_lines = [
        "# TSRD Conversion Report",
        "",
        "Generated task: 58-class traffic sign classification.",
        "",
        "| split | images |",
        "|---|---:|",
        f"| train | {len(train_records)} |",
        f"| val | {len(val_records)} |",
        f"| test | {len(test_records)} |",
        "",
        "## Long-Tail Warning",
        "",
        "Some TSRD classes have very few official training images. Keep the full set for semantic coverage,",
        "but use class-balanced augmentation or a high-frequency subset if validation instability appears.",
        "",
        "See `datasets/analysis/class_distribution/tsrd_classification_distribution.csv` for details.",
        "",
    ]
    (ANALYSIS_ROOT / "quality_check" / "tsrd_conversion_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def make_sample_grid(output_root: Path, max_per_class: int = 4, image_size: int = 96) -> None:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return

    rows: list[tuple[int, list[Path]]] = []
    for class_dir in sorted((output_root / "train").glob("class_*")):
        images = sorted(
            p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )[:max_per_class]
        if images:
            rows.append((int(class_dir.name.split("_")[1]), images))

    if not rows:
        return

    label_h = 20
    pad = 8
    width = pad + max_per_class * (image_size + pad)
    height = pad + len(rows) * (image_size + label_h + pad)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    y = pad
    for class_id, images in rows:
        draw.text((pad, y), class_folder(class_id), fill=(0, 0, 0))
        x = pad
        for image_path in images:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img.thumbnail((image_size, image_size))
                cell = Image.new("RGB", (image_size, image_size), (245, 245, 245))
                ox = (image_size - img.width) // 2
                oy = (image_size - img.height) // 2
                cell.paste(img, (ox, oy))
                canvas.paste(cell, (x, y + label_h))
            x += image_size + pad
        y += image_size + label_h + pad

    target = ANALYSIS_ROOT / "sample_visualization" / "tsrd_class_sample_grid.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=92)


def verify_output(output_root: Path, expected_total: int, expected_classes: int) -> dict[str, int]:
    result: dict[str, int] = {}
    total = 0
    classes_seen: set[str] = set()
    for split in ["train", "val", "test"]:
        count = 0
        for class_dir in sorted((output_root / split).glob("class_*")):
            if class_dir.is_dir():
                classes_seen.add(class_dir.name)
                count += sum(1 for p in class_dir.iterdir() if p.is_file())
        result[split] = count
        total += count
    result["total"] = total
    result["classes"] = len(classes_seen)

    if total != expected_total:
        raise RuntimeError(f"Expected {expected_total} copied images, got {total}")
    if len(classes_seen) != expected_classes:
        raise RuntimeError(f"Expected {expected_classes} classes, got {len(classes_seen)}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert TSRD to an image-classification folder dataset.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Processed classification output directory.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation ratio from official train split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-output", action="store_true", help="Clean managed output splits before conversion.")
    parser.add_argument("--no-grid", action="store_true", help="Skip sample-grid visualization.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = Path(args.output)
    if not output_root.is_absolute():
        output_root = (PROJECT_ROOT / output_root).resolve()

    train_ann = RAW_ROOT / "TSRD-Train Annotation" / "TsignRecgTrain4170Annotation.txt"
    test_ann = RAW_ROOT / "TsignRecgTest1994Annotation.txt"
    train_img_dir = RAW_ROOT / "tsrd-train"
    test_img_dir = RAW_ROOT / "TSRD-Test"

    official_train = parse_annotation(train_ann, train_img_dir, "official_train")
    official_test = parse_annotation(test_ann, test_img_dir, "official_test")
    train_records, val_records = split_train_val(official_train, args.val_ratio, args.seed)

    ensure_clean_output(output_root, args.clean_output)
    ensure_class_folders(output_root, class_count=58)

    manifest_rows: list[dict[str, str]] = []
    manifest_rows.extend(copy_records(train_records, "train", output_root))
    manifest_rows.extend(copy_records(val_records, "val", output_root))
    manifest_rows.extend(copy_records(official_test, "test", output_root))

    manifest_fields = [
        "split",
        "source_split",
        "class_id",
        "folder_name",
        "filename",
        "width",
        "height",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "source_path",
        "output_path",
    ]
    write_csv(output_root / "split_manifest.csv", manifest_rows, manifest_fields)
    write_reports(output_root, train_records, val_records, official_test, official_train)
    if not args.no_grid:
        make_sample_grid(output_root)

    result = verify_output(output_root, expected_total=len(official_train) + len(official_test), expected_classes=58)
    print("TSRD classification conversion completed.")
    print(f"Output: {output_root}")
    print(f"Train: {result['train']}")
    print(f"Val: {result['val']}")
    print(f"Test: {result['test']}")
    print(f"Total: {result['total']}")
    print(f"Classes: {result['classes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
