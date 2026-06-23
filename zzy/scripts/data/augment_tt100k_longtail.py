from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_ROOT = ROOT / "datasets" / "processed" / "detection"
DEFAULT_OUTPUT_ROOT = ROOT / "datasets" / "processed" / "detection_longtail_aug"
DEFAULT_REPORT_DIR = ROOT / "datasets" / "analysis" / "long_tail_augmentation"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class YoloBox:
    cls: int
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class ImageRecord:
    image: Path
    label: Path
    labels: tuple[YoloBox, ...]


@dataclass(frozen=True)
class ObjectRecord:
    cls: int
    image: Path
    label: Path
    box: YoloBox


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml: {path}")
    return data


def read_class_names(source_root: Path) -> dict[int, str]:
    yaml_path = source_root / "tt100k_semantic.yaml"
    data = load_yaml(yaml_path)
    raw_names = data.get("names", {})
    if not isinstance(raw_names, dict):
        raise ValueError(f"Invalid names in {yaml_path}")
    return {int(k): str(v) for k, v in raw_names.items()}


def read_labels(path: Path) -> tuple[YoloBox, ...]:
    labels: list[YoloBox] = []
    if not path.exists():
        return tuple()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            raise ValueError(f"{path}: line {line_no} should contain 5 fields")
        labels.append(YoloBox(int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return tuple(labels)


def write_labels(path: Path, labels: list[YoloBox]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{b.cls} {b.x:.6f} {b.y:.6f} {b.w:.6f} {b.h:.6f}" for b in labels]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def collect_split(source_root: Path, split: str) -> list[ImageRecord]:
    image_dir = source_root / "images" / split
    label_dir = source_root / "labels" / split
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image dir: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Missing label dir: {label_dir}")
    records: list[ImageRecord] = []
    for image in sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        label = label_dir / f"{image.stem}.txt"
        if not label.exists():
            raise FileNotFoundError(f"Missing label for image: {image}")
        records.append(ImageRecord(image=image, label=label, labels=read_labels(label)))
    return records


def count_labels(records: list[ImageRecord]) -> Counter[int]:
    counter: Counter[int] = Counter()
    for record in records:
        for box in record.labels:
            counter[box.cls] += 1
    return counter


def build_object_index(records: list[ImageRecord]) -> dict[int, list[ObjectRecord]]:
    by_class: dict[int, list[ObjectRecord]] = defaultdict(list)
    for record in records:
        for box in record.labels:
            by_class[box.cls].append(ObjectRecord(cls=box.cls, image=record.image, label=record.label, box=box))
    return by_class


def target_for_count(count: int, args: argparse.Namespace) -> int | None:
    if count <= 0 or count > args.max_source_count:
        return None
    if count <= 4:
        return max(count, args.very_low_target)
    if count <= 19:
        return max(count, args.low_target)
    return max(count, args.medium_target)


def build_plan(train_counts: Counter[int], class_names: dict[int, str], args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cls in sorted(class_names):
        count = train_counts.get(cls, 0)
        target = target_for_count(count, args)
        if target is None or target <= count:
            continue
        if count <= 4:
            level = "very_low"
        elif count <= 19:
            level = "low"
        else:
            level = "medium"
        rows.append(
            {
                "class_id": cls,
                "tt100k_code": class_names[cls],
                "level": level,
                "train_boxes_before": count,
                "target_boxes": target,
                "planned_new_boxes": target - count,
            }
        )
    return rows


def remove_tree_checked(path: Path) -> None:
    resolved = path.resolve()
    allowed = (ROOT / "datasets" / "processed").resolve()
    if not resolved.is_relative_to(allowed):
        raise ValueError(f"Refusing to remove output outside processed datasets: {path}")
    if path.exists():
        shutil.rmtree(path)


def copy_or_link_file(source: Path, destination: Path, mode: str) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return "exists"
    if mode == "copy":
        shutil.copy2(source, destination)
        return "copy"
    if mode == "link":
        try:
            os.link(source, destination)
            return "link"
        except OSError:
            shutil.copy2(source, destination)
            return "copy_fallback"
    raise ValueError(f"Unknown copy mode: {mode}")


def materialize_base_dataset(source_root: Path, output_root: Path, copy_mode: str) -> dict[str, int]:
    stats: Counter[str] = Counter()
    for split in ["train", "val", "test"]:
        for kind in ["images", "labels"]:
            src_dir = source_root / kind / split
            dst_dir = output_root / kind / split
            dst_dir.mkdir(parents=True, exist_ok=True)
            for source in sorted(p for p in src_dir.iterdir() if p.is_file()):
                mode_used = copy_or_link_file(source, dst_dir / source.name, copy_mode)
                stats[mode_used] += 1
    return dict(stats)


def yolo_to_xyxy(box: YoloBox, width: int, height: int) -> tuple[float, float, float, float]:
    box_w = box.w * width
    box_h = box.h * height
    cx = box.x * width
    cy = box.y * height
    return cx - box_w / 2, cy - box_h / 2, cx + box_w / 2, cy + box_h / 2


def xyxy_to_yolo(cls: int, xyxy: tuple[float, float, float, float], width: int, height: int) -> YoloBox | None:
    x1, y1, x2, y2 = xyxy
    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    x2 = max(0.0, min(float(width), x2))
    y2 = max(0.0, min(float(height), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return YoloBox(
        cls=cls,
        x=((x1 + x2) / 2) / width,
        y=((y1 + y2) / 2) / height,
        w=(x2 - x1) / width,
        h=(y2 - y1) / height,
    )


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def enhance_image(image: Image.Image, rng: random.Random, args: argparse.Namespace) -> Image.Image:
    out = image.convert("RGB")
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(1.0 - args.brightness, 1.0 + args.brightness))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(1.0 - args.contrast, 1.0 + args.contrast))
    out = ImageEnhance.Color(out).enhance(rng.uniform(1.0 - args.saturation, 1.0 + args.saturation))
    if rng.random() < args.blur_prob:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.1, args.max_blur)))
    return out


def make_edge_mask(size: tuple[int, int], feather: int) -> Image.Image:
    width, height = size
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    margin = max(1, min(feather * 2, width // 8, height // 8))
    draw.rectangle((margin, margin, width - margin, height - margin), fill=255)
    return mask.filter(ImageFilter.GaussianBlur(radius=max(1, feather)))


def save_jpeg(image: Image.Image, path: Path, rng: random.Random, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    quality = rng.randint(args.jpeg_quality_min, args.jpeg_quality_max)
    image.save(path, format="JPEG", quality=quality, optimize=True)


def crop_object(
    source_image: Image.Image,
    source_box: YoloBox,
    rng: random.Random,
    args: argparse.Namespace,
) -> tuple[Image.Image, tuple[float, float, float, float]] | None:
    width, height = source_image.size
    x1, y1, x2, y2 = yolo_to_xyxy(source_box, width, height)
    if x2 <= x1 or y2 <= y1:
        return None
    bw = x2 - x1
    bh = y2 - y1
    pad_x = rng.uniform(args.crop_pad_min, args.crop_pad_max) * bw
    pad_y = rng.uniform(args.crop_pad_min, args.crop_pad_max) * bh
    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(width, int(math.ceil(x2 + pad_x)))
    cy2 = min(height, int(math.ceil(y2 + pad_y)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = source_image.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    rel = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
    return crop, rel


def resize_crop(
    crop: Image.Image,
    rel_box: tuple[float, float, float, float],
    rng: random.Random,
    args: argparse.Namespace,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    scale = rng.uniform(args.scale_min, args.scale_max)
    x1, y1, x2, y2 = rel_box
    object_w = max(1.0, x2 - x1)
    object_h = max(1.0, y2 - y1)
    if object_w * scale < args.min_object_px:
        scale = args.min_object_px / object_w
    if object_h * scale < args.min_object_px:
        scale = max(scale, args.min_object_px / object_h)
    if object_w * scale > args.max_object_px:
        scale = args.max_object_px / object_w
    if object_h * scale > args.max_object_px:
        scale = min(scale, args.max_object_px / object_h)
    scale = max(0.2, min(3.0, scale))
    new_w = max(4, int(round(crop.width * scale)))
    new_h = max(4, int(round(crop.height * scale)))
    resized = crop.resize((new_w, new_h), Image.Resampling.BICUBIC)
    return resized, (x1 * scale, y1 * scale, x2 * scale, y2 * scale)


def choose_paste_position(
    background_size: tuple[int, int],
    crop_size: tuple[int, int],
    rel_box: tuple[float, float, float, float],
    existing_boxes: list[tuple[float, float, float, float]],
    rng: random.Random,
    args: argparse.Namespace,
) -> tuple[int, int, tuple[float, float, float, float]] | None:
    bg_w, bg_h = background_size
    crop_w, crop_h = crop_size
    if crop_w >= bg_w or crop_h >= bg_h:
        return None
    y_min = max(0, int(bg_h * args.paste_y_min_ratio))
    y_max = min(bg_h - crop_h, int(bg_h * args.paste_y_max_ratio))
    if y_max < y_min:
        y_min = 0
        y_max = bg_h - crop_h
    for _ in range(args.placement_attempts):
        px = rng.randint(0, bg_w - crop_w)
        py = rng.randint(y_min, y_max)
        x1, y1, x2, y2 = rel_box
        new_box = (px + x1, py + y1, px + x2, py + y2)
        if all(iou(new_box, existing) <= args.max_overlap for existing in existing_boxes):
            return px, py, new_box
    return None


def copy_paste_one(
    cls: int,
    objects_by_class: dict[int, list[ObjectRecord]],
    train_records: list[ImageRecord],
    output_root: Path,
    aug_index: int,
    rng: random.Random,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    sources = objects_by_class.get(cls, [])
    if not sources:
        return None
    source_object = rng.choice(sources)
    background = rng.choice(train_records)

    with Image.open(source_object.image) as source_image_raw, Image.open(background.image) as background_raw:
        source_image = source_image_raw.convert("RGB")
        background_image = background_raw.convert("RGB")
        cropped = crop_object(source_image, source_object.box, rng, args)
        if cropped is None:
            return None
        crop, rel_box = cropped
        crop, rel_box = resize_crop(enhance_image(crop, rng, args), rel_box, rng, args)

        bg_w, bg_h = background_image.size
        existing_boxes = [yolo_to_xyxy(box, bg_w, bg_h) for box in background.labels]
        placement = choose_paste_position(background_image.size, crop.size, rel_box, existing_boxes, rng, args)
        if placement is None:
            return None
        px, py, target_xyxy = placement

        mask = make_edge_mask(crop.size, args.feather)
        background_image.paste(crop, (px, py), mask)
        new_box = xyxy_to_yolo(cls, target_xyxy, bg_w, bg_h)
        if new_box is None:
            return None
        output_stem = f"aug_lt_{aug_index:06d}_c{cls:03d}"
        output_image = output_root / "images" / "train" / f"{output_stem}.jpg"
        output_label = output_root / "labels" / "train" / f"{output_stem}.txt"
        new_labels = list(background.labels) + [new_box]
        save_jpeg(background_image, output_image, rng, args)
        write_labels(output_label, new_labels)

    return {
        "kind": "copy_paste",
        "output_image": str(output_image),
        "output_label": str(output_label),
        "target_class_id": cls,
        "source_image": str(source_object.image),
        "background_image": str(background.image),
        "new_box_count": len(new_labels),
    }


def image_level_one(
    cls: int,
    objects_by_class: dict[int, list[ObjectRecord]],
    record_by_image: dict[Path, ImageRecord],
    output_root: Path,
    aug_index: int,
    rng: random.Random,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    sources = objects_by_class.get(cls, [])
    if not sources:
        return None
    source_object = rng.choice(sources)
    record = record_by_image[source_object.image]
    with Image.open(record.image) as raw:
        image = enhance_image(raw.convert("RGB"), rng, args)
        output_stem = f"aug_img_{aug_index:06d}_c{cls:03d}"
        output_image = output_root / "images" / "train" / f"{output_stem}.jpg"
        output_label = output_root / "labels" / "train" / f"{output_stem}.txt"
        save_jpeg(image, output_image, rng, args)
        write_labels(output_label, list(record.labels))
    return {
        "kind": "image_level",
        "output_image": str(output_image),
        "output_label": str(output_label),
        "target_class_id": cls,
        "source_image": str(record.image),
        "background_image": "",
        "new_box_count": len(record.labels),
    }


def write_dataset_yaml(output_root: Path, class_names: dict[int, str]) -> Path:
    lines = [
        "# TT100K fine-grained semantic traffic-sign detection dataset with train-only long-tail augmentation.",
        f"path: {output_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for cls in sorted(class_names):
        value = class_names[cls].replace("'", "''")
        lines.append(f"  {cls}: '{value}'")
    yaml_path = output_root / "tt100k_semantic_longtail_aug.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def summarize_dataset(output_root: Path, class_names: dict[int, str]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "generated_at": now_text(),
        "output_root": str(output_root),
        "classes": len(class_names),
    }
    total_images = 0
    total_boxes = 0
    for split in ["train", "val", "test"]:
        image_dir = output_root / "images" / split
        label_dir = output_root / "labels" / split
        image_count = sum(1 for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        label_count = sum(1 for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        box_count = 0
        class_counter: Counter[int] = Counter()
        for label in label_dir.glob("*.txt"):
            labels = read_labels(label)
            box_count += len(labels)
            for box in labels:
                class_counter[box.cls] += 1
        summary[f"{split}_images"] = image_count
        summary[f"{split}_labels"] = label_count
        summary[f"{split}_boxes"] = box_count
        summary[f"{split}_classes"] = len(class_counter)
        total_images += image_count
        total_boxes += box_count
    summary["total_images"] = total_images
    summary["total_boxes"] = total_boxes
    return summary


def write_dataset_summary_csv(output_root: Path, summary: dict[str, Any], yaml_path: Path) -> Path:
    row = {
        "generated_at": summary["generated_at"],
        "raw_root": "",
        "output_root": summary["output_root"],
        "dry_run": "False",
        "include_other": "True",
        "val_ratio": "",
        "seed": "",
        "classes": summary["classes"],
        "train_images": summary["train_images"],
        "val_images": summary["val_images"],
        "test_images": summary["test_images"],
        "train_boxes": summary["train_boxes"],
        "val_boxes": summary["val_boxes"],
        "test_boxes": summary["test_boxes"],
        "total_images": summary["total_images"],
        "total_boxes": summary["total_boxes"],
        "missing_images": 0,
        "invalid_boxes": 0,
        "yaml": str(yaml_path),
        "mapping": str(DEFAULT_SOURCE_ROOT / "tt100k_class_mapping.csv"),
    }
    path = output_root / "tt100k_dataset_summary.csv"
    write_csv(path, [row], list(row.keys()))
    return path


def write_readme(output_root: Path, summary: dict[str, Any], args: argparse.Namespace) -> None:
    lines = [
        "# TT100K Long-Tail Augmented Detection Dataset",
        "",
        "This dataset is generated from the original TT100K YOLO detection dataset.",
        "Only the train split contains synthetic long-tail samples. The val and test splits are copied or linked unchanged.",
        "",
        "## Policy",
        "",
        "- Source split for augmentation: `train` only.",
        "- No val/test samples are used to create augmented images.",
        "- No horizontal or vertical flip is used, because direction is part of traffic-sign semantics.",
        "- Photometric changes are intentionally mild to avoid changing traffic-sign color semantics.",
        "",
        "## Summary",
        "",
        f"- train images: `{summary['train_images']}`",
        f"- val images: `{summary['val_images']}`",
        f"- test images: `{summary['test_images']}`",
        f"- train boxes: `{summary['train_boxes']}`",
        f"- classes: `{summary['classes']}`",
        "",
        "## Generation",
        "",
        f"- seed: `{args.seed}`",
        f"- mode: `{args.mode}`",
        f"- max source count: `{args.max_source_count}`",
        f"- very low target: `{args.very_low_target}`",
        f"- low target: `{args.low_target}`",
        f"- medium target: `{args.medium_target}`",
    ]
    (output_root / "README_dataset.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_reports(
    report_dir: Path,
    plan_rows: list[dict[str, Any]],
    class_names: dict[int, str],
    before_counts: Counter[int],
    after_counts: Counter[int],
    manifest_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    args: argparse.Namespace,
    dry_run: bool,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    plan_path = report_dir / "tt100k_long_tail_aug_plan.csv"
    write_csv(
        plan_path,
        plan_rows,
        ["class_id", "tt100k_code", "level", "train_boxes_before", "target_boxes", "planned_new_boxes"],
    )

    after_rows: list[dict[str, Any]] = []
    for row in plan_rows:
        cls = int(row["class_id"])
        after_rows.append(
            {
                "class_id": cls,
                "tt100k_code": class_names[cls],
                "level": row["level"],
                "train_boxes_before": before_counts.get(cls, 0),
                "train_boxes_after": after_counts.get(cls, before_counts.get(cls, 0)),
                "target_boxes": row["target_boxes"],
                "planned_new_boxes": row["planned_new_boxes"],
            }
        )
    write_csv(
        report_dir / "tt100k_long_tail_aug_after_counts.csv",
        after_rows,
        ["class_id", "tt100k_code", "level", "train_boxes_before", "train_boxes_after", "target_boxes", "planned_new_boxes"],
    )
    if manifest_rows:
        fieldnames = [
            "kind",
            "output_image",
            "output_label",
            "target_class_id",
            "target_code",
            "source_image",
            "background_image",
            "new_box_count",
        ]
        write_csv(report_dir / "tt100k_long_tail_aug_manifest.csv", manifest_rows, fieldnames)

    report = {
        "generated_at": now_text(),
        "dry_run": dry_run,
        "source_root": str(args.source_root),
        "output_root": str(args.output_root),
        "report_dir": str(report_dir),
        "seed": args.seed,
        "mode": args.mode,
        "target_classes": len(plan_rows),
        "planned_new_boxes": sum(int(r["planned_new_boxes"]) for r in plan_rows),
        "generated_images": len(manifest_rows),
        "summary": summary,
    }
    (report_dir / "tt100k_long_tail_aug_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    level_counts = Counter(str(row["level"]) for row in plan_rows)
    lines = [
        "# TT100K Long-Tail Augmentation Summary",
        "",
        f"Generated at: {report['generated_at']}",
        f"Dry run: `{dry_run}`",
        f"Mode: `{args.mode}`",
        "",
        "## Plan",
        "",
        f"- target classes: `{len(plan_rows)}`",
        f"- planned new boxes: `{report['planned_new_boxes']}`",
        f"- very low classes: `{level_counts.get('very_low', 0)}`",
        f"- low classes: `{level_counts.get('low', 0)}`",
        f"- medium classes: `{level_counts.get('medium', 0)}`",
        "",
        "## Output",
        "",
        f"- output root: `{args.output_root}`",
        f"- generated images: `{len(manifest_rows)}`",
        f"- plan csv: `{plan_path}`",
    ]
    if summary:
        lines.extend(
            [
                "",
                "## Dataset Summary",
                "",
                f"- train images: `{summary.get('train_images', '')}`",
                f"- val images: `{summary.get('val_images', '')}`",
                f"- test images: `{summary.get('test_images', '')}`",
                f"- train boxes: `{summary.get('train_boxes', '')}`",
                f"- total boxes: `{summary.get('total_boxes', '')}`",
            ]
        )
    (report_dir / "tt100k_long_tail_aug_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def choose_next_class(deficits: dict[int, int], rng: random.Random) -> int | None:
    active = [(cls, deficit) for cls, deficit in deficits.items() if deficit > 0]
    if not active:
        return None
    max_deficit = max(deficit for _, deficit in active)
    candidates = [cls for cls, deficit in active if deficit == max_deficit]
    return rng.choice(candidates)


def generate_augmented_samples(
    output_root: Path,
    train_records: list[ImageRecord],
    objects_by_class: dict[int, list[ObjectRecord]],
    class_names: dict[int, str],
    plan_rows: list[dict[str, Any]],
    train_counts: Counter[int],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], Counter[int]]:
    rng = random.Random(args.seed)
    after_counts = Counter(train_counts)
    deficits = {int(row["class_id"]): int(row["target_boxes"]) - after_counts[int(row["class_id"])] for row in plan_rows}
    manifest_rows: list[dict[str, Any]] = []
    record_by_image = {record.image: record for record in train_records}
    failures = 0

    while len(manifest_rows) < args.max_aug_images:
        cls = choose_next_class(deficits, rng)
        if cls is None:
            break
        result: dict[str, Any] | None = None
        if args.mode in {"copy-paste", "hybrid"}:
            result = copy_paste_one(cls, objects_by_class, train_records, output_root, len(manifest_rows) + 1, rng, args)
        if result is None and args.mode in {"image", "hybrid"}:
            result = image_level_one(cls, objects_by_class, record_by_image, output_root, len(manifest_rows) + 1, rng, args)
        if result is None:
            failures += 1
            if failures >= args.max_failures:
                raise RuntimeError(f"Too many augmentation placement failures: {failures}")
            deficits[cls] = max(0, deficits[cls] - 1)
            continue

        labels = read_labels(Path(result["output_label"]))
        for box in labels:
            after_counts[box.cls] += 1
        for target_cls in deficits:
            deficits[target_cls] = max(0, int(next((r["target_boxes"] for r in plan_rows if int(r["class_id"]) == target_cls), 0)) - after_counts[target_cls])
        result["target_code"] = class_names[cls]
        manifest_rows.append(result)

    return manifest_rows, after_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a train-only long-tail augmented TT100K YOLO dataset.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--copy-mode", choices=["copy", "link"], default="link")
    parser.add_argument("--mode", choices=["copy-paste", "image", "hybrid"], default="hybrid")
    parser.add_argument("--dry-run", action="store_true", help="Only write augmentation plan reports.")
    parser.add_argument("--clean", action="store_true", help="Remove the output dataset before generation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-source-count", type=int, default=49)
    parser.add_argument("--very-low-target", type=int, default=30)
    parser.add_argument("--low-target", type=int, default=50)
    parser.add_argument("--medium-target", type=int, default=60)
    parser.add_argument("--max-aug-images", type=int, default=6000)
    parser.add_argument("--max-failures", type=int, default=200)
    parser.add_argument("--placement-attempts", type=int, default=30)
    parser.add_argument("--max-overlap", type=float, default=0.12)
    parser.add_argument("--paste-y-min-ratio", type=float, default=0.06)
    parser.add_argument("--paste-y-max-ratio", type=float, default=0.68)
    parser.add_argument("--crop-pad-min", type=float, default=0.25)
    parser.add_argument("--crop-pad-max", type=float, default=0.65)
    parser.add_argument("--scale-min", type=float, default=0.75)
    parser.add_argument("--scale-max", type=float, default=1.35)
    parser.add_argument("--min-object-px", type=int, default=18)
    parser.add_argument("--max-object-px", type=int, default=180)
    parser.add_argument("--brightness", type=float, default=0.12)
    parser.add_argument("--contrast", type=float, default=0.12)
    parser.add_argument("--saturation", type=float, default=0.08)
    parser.add_argument("--blur-prob", type=float, default=0.15)
    parser.add_argument("--max-blur", type=float, default=0.6)
    parser.add_argument("--feather", type=int, default=3)
    parser.add_argument("--jpeg-quality-min", type=int, default=82)
    parser.add_argument("--jpeg-quality-max", type=int, default=96)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_root = args.source_root
    output_root = args.output_root
    report_dir = args.report_dir

    class_names = read_class_names(source_root)
    train_records = collect_split(source_root, "train")
    val_records = collect_split(source_root, "val")
    test_records = collect_split(source_root, "test")
    train_counts = count_labels(train_records)
    plan_rows = build_plan(train_counts, class_names, args)
    after_counts = Counter(train_counts)

    dry_summary: dict[str, Any] = {
        "train_images": len(train_records),
        "val_images": len(val_records),
        "test_images": len(test_records),
        "train_boxes": sum(train_counts.values()),
        "total_boxes": sum(train_counts.values()) + sum(count_labels(val_records).values()) + sum(count_labels(test_records).values()),
    }

    if args.dry_run:
        write_reports(report_dir, plan_rows, class_names, train_counts, after_counts, [], dry_summary, args, dry_run=True)
        print("TT100K long-tail augmentation dry run completed.")
        print(f"Target classes: {len(plan_rows)}")
        print(f"Planned new boxes: {sum(int(r['planned_new_boxes']) for r in plan_rows)}")
        print(f"Report: {report_dir / 'tt100k_long_tail_aug_summary.md'}")
        return 0

    if output_root.exists() and not args.clean:
        raise FileExistsError(f"Output dataset already exists. Use --clean to recreate it: {output_root}")
    if args.clean:
        remove_tree_checked(output_root)

    output_root.mkdir(parents=True, exist_ok=True)
    materialized = materialize_base_dataset(source_root, output_root, args.copy_mode)
    objects_by_class = build_object_index(train_records)
    manifest_rows, after_counts = generate_augmented_samples(
        output_root,
        train_records,
        objects_by_class,
        class_names,
        plan_rows,
        train_counts,
        args,
    )

    yaml_path = write_dataset_yaml(output_root, class_names)
    summary = summarize_dataset(output_root, class_names)
    write_dataset_summary_csv(output_root, summary, yaml_path)
    write_readme(output_root, summary, args)
    shutil.copy2(source_root / "tt100k_class_mapping.csv", output_root / "tt100k_class_mapping.csv")
    write_reports(report_dir, plan_rows, class_names, train_counts, after_counts, manifest_rows, summary, args, dry_run=False)

    print("TT100K long-tail augmentation completed.")
    print(f"Output: {output_root}")
    print(f"YAML: {yaml_path}")
    print(f"Generated images: {len(manifest_rows)}")
    print(f"Materialized files: {materialized}")
    print(f"Report: {report_dir / 'tt100k_long_tail_aug_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
