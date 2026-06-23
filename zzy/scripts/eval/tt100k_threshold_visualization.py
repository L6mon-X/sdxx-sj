from __future__ import annotations

import argparse
import csv
import gc
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "detection" / "tt100k_semantic_longtail_aug_yolo11s_960.yaml"
DEFAULT_THRESHOLDS = "0.20,0.25,0.30,0.40,0.50"


@dataclass
class BoxItem:
    class_id: int
    class_name: str
    xyxy: tuple[float, float, float, float]
    conf: float = 1.0


@dataclass
class ImageRecord:
    image_path: Path
    label_path: Path
    width: int
    height: int
    gts: list[BoxItem]
    preds: list[BoxItem]


@dataclass
class ImageEval:
    tp: int
    fp: int
    fn: int
    pred_count: int
    gt_count: int
    wrong_class: int
    matched_pred_to_gt: dict[int, int]
    wrong_pred_indices: set[int]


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


def resolve_cli_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    cwd_path = (Path.cwd() / path).resolve()
    if str(path).lower().startswith("chinese traffic-sign"):
        return cwd_path
    return (ROOT / path).resolve()


def parse_thresholds(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("At least one threshold is required.")
    return sorted(set(values))


def normalize_names(raw_names: Any, nc: int) -> list[str]:
    if isinstance(raw_names, dict):
        return [str(raw_names.get(i, raw_names.get(str(i), i))) for i in range(nc)]
    if isinstance(raw_names, list):
        return [str(raw_names[i]) if i < len(raw_names) else str(i) for i in range(nc)]
    return [str(i) for i in range(nc)]


def find_weight(config: dict[str, Any], explicit_weight: str | None) -> Path:
    output = config["output"]
    candidates: list[Path] = []
    if explicit_weight:
        candidates.append(resolve_project_path(explicit_weight))

    final_weight = str(output.get("final_weight", "tt100k_semantic.pt"))
    candidates.extend(
        [
            resolve_project_path(str(Path(output["weights_dir"]) / final_weight)),
            resolve_project_path(str(Path(output["project"]) / output["name"] / "weights" / "best.pt")),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate

    checked = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(f"No TT100K semantic weight found. Checked:\n{checked}")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def clear_inference_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def yolo_to_xyxy(values: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x_center, y_center, box_w, box_h = values
    x1 = (x_center - box_w / 2.0) * width
    y1 = (y_center - box_h / 2.0) * height
    x2 = (x_center + box_w / 2.0) * width
    y2 = (y_center + box_h / 2.0) * height
    return x1, y1, x2, y2


def read_gts(label_path: Path, names: list[str], width: int, height: int) -> list[BoxItem]:
    if not label_path.exists():
        return []

    items: list[BoxItem] = []
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(float(parts[0]))
            coords = [float(item) for item in parts[1:5]]
            class_name = names[class_id] if 0 <= class_id < len(names) else str(class_id)
            items.append(BoxItem(class_id=class_id, class_name=class_name, xyxy=yolo_to_xyxy(coords, width, height)))
    return items


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def evaluate_image(gts: list[BoxItem], preds: list[BoxItem], threshold: float, iou_threshold: float) -> ImageEval:
    filtered = [(idx, pred) for idx, pred in enumerate(preds) if pred.conf >= threshold]
    filtered.sort(key=lambda item: item[1].conf, reverse=True)

    matched_gts: set[int] = set()
    matched_pred_to_gt: dict[int, int] = {}
    wrong_pred_indices: set[int] = set()

    for pred_idx, pred in filtered:
        best_gt_idx: int | None = None
        best_iou = 0.0
        for gt_idx, gt in enumerate(gts):
            if gt_idx in matched_gts or gt.class_id != pred.class_id:
                continue
            overlap = iou_xyxy(pred.xyxy, gt.xyxy)
            if overlap > best_iou:
                best_iou = overlap
                best_gt_idx = gt_idx
        if best_gt_idx is not None and best_iou >= iou_threshold:
            matched_gts.add(best_gt_idx)
            matched_pred_to_gt[pred_idx] = best_gt_idx

    for pred_idx, pred in filtered:
        if pred_idx in matched_pred_to_gt:
            continue
        best_any_iou = 0.0
        best_any_class: int | None = None
        for gt in gts:
            overlap = iou_xyxy(pred.xyxy, gt.xyxy)
            if overlap > best_any_iou:
                best_any_iou = overlap
                best_any_class = gt.class_id
        if best_any_iou >= iou_threshold and best_any_class is not None and best_any_class != pred.class_id:
            wrong_pred_indices.add(pred_idx)

    tp = len(matched_pred_to_gt)
    pred_count = len(filtered)
    gt_count = len(gts)
    fp = pred_count - tp
    fn = gt_count - tp
    return ImageEval(
        tp=tp,
        fp=fp,
        fn=fn,
        pred_count=pred_count,
        gt_count=gt_count,
        wrong_class=len(wrong_pred_indices),
        matched_pred_to_gt=matched_pred_to_gt,
        wrong_pred_indices=wrong_pred_indices,
    )


def metric_row(threshold: float, totals: dict[str, int]) -> dict[str, Any]:
    tp = totals["tp"]
    fp = totals["fp"]
    fn = totals["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": f"{threshold:.2f}",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_boxes": totals["gt_boxes"],
        "pred_boxes": totals["pred_boxes"],
        "wrong_class_preds": totals["wrong_class_preds"],
        "images": totals["images"],
        "images_success": totals["images_success"],
        "images_with_miss": totals["images_with_miss"],
        "images_with_fp": totals["images_with_fp"],
        "images_with_wrong_class": totals["images_with_wrong_class"],
        "precision": f"{precision:.6f}",
        "recall": f"{recall:.6f}",
        "f1": f"{f1:.6f}",
    }


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, color: tuple[int, int, int]) -> None:
    font = ImageFont.load_default()
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 3
    bg = (max(color[0] - 40, 0), max(color[1] - 40, 0), max(color[2] - 40, 0))
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill=bg)
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    text: str,
    color: tuple[int, int, int],
    width: int = 3,
) -> None:
    x1, y1, x2, y2 = box
    draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
    draw_label(draw, (x1, max(0, y1 - 14)), text, color)


def scale_box(box: tuple[float, float, float, float], scale: float) -> tuple[float, float, float, float]:
    return tuple(value * scale for value in box)  # type: ignore[return-value]


def visualize_record(
    record: ImageRecord,
    image_eval: ImageEval,
    threshold: float,
    category: str,
    output_path: Path,
    max_size: int,
) -> None:
    image = Image.open(record.image_path).convert("RGB")
    scale = 1.0
    if max(image.size) > max_size:
        scale = max_size / max(image.size)
        image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(image)
    unmatched_gt_indices = set(range(len(record.gts))) - set(image_eval.matched_pred_to_gt.values())

    for gt_idx, gt in enumerate(record.gts):
        color = (255, 193, 7) if gt_idx in unmatched_gt_indices else (31, 180, 84)
        prefix = "MISS GT" if gt_idx in unmatched_gt_indices else "GT"
        draw_box(draw, scale_box(gt.xyxy, scale), f"{prefix}:{gt.class_name}", color, width=3)

    for pred_idx, pred in enumerate(record.preds):
        if pred.conf < threshold:
            continue
        if pred_idx in image_eval.matched_pred_to_gt:
            color = (0, 170, 255)
            prefix = "TP"
        elif pred_idx in image_eval.wrong_pred_indices:
            color = (255, 128, 0)
            prefix = "WRONG"
        else:
            color = (220, 53, 69)
            prefix = "FP"
        draw_box(draw, scale_box(pred.xyxy, scale), f"{prefix}:{pred.class_name} {pred.conf:.2f}", color, width=4)

    banner = (
        f"{category} | conf={threshold:.2f} | "
        f"TP={image_eval.tp} FP={image_eval.fp} FN={image_eval.fn} WRONG={image_eval.wrong_class}"
    )
    draw_label(draw, (8, 8), banner, (40, 40, 40))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=92)


def prediction_items_from_result(result: Any, names: list[str]) -> list[BoxItem]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    xyxy_values = boxes.xyxy.cpu().numpy().tolist()
    conf_values = boxes.conf.cpu().numpy().tolist()
    cls_values = boxes.cls.cpu().numpy().tolist()
    items: list[BoxItem] = []
    for xyxy, conf, class_value in zip(xyxy_values, conf_values, cls_values):
        class_id = int(class_value)
        class_name = names[class_id] if 0 <= class_id < len(names) else str(class_id)
        items.append(
            BoxItem(
                class_id=class_id,
                class_name=class_name,
                xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                conf=float(conf),
            )
        )
    return items


def record_to_payload(record: ImageRecord) -> dict[str, Any]:
    return {
        "image": str(record.image_path),
        "label": str(record.label_path),
        "width": record.width,
        "height": record.height,
        "gt_count": len(record.gts),
        "ground_truths": [
            {
                "class_id": gt.class_id,
                "class_name": gt.class_name,
                "xyxy": [round(value, 2) for value in gt.xyxy],
            }
            for gt in record.gts
        ],
        "predictions": [
            {
                "class_id": pred.class_id,
                "class_name": pred.class_name,
                "conf": round(pred.conf, 6),
                "xyxy": [round(value, 2) for value in pred.xyxy],
            }
            for pred in record.preds
        ],
    }


def record_from_payload(payload: dict[str, Any], names: list[str]) -> ImageRecord:
    image_path = Path(str(payload["image"]))
    label_path = Path(str(payload["label"]))
    width = int(payload["width"])
    height = int(payload["height"])

    if "ground_truths" in payload:
        gts = [
            BoxItem(
                class_id=int(item["class_id"]),
                class_name=str(item.get("class_name", names[int(item["class_id"])] if int(item["class_id"]) < len(names) else item["class_id"])),
                xyxy=tuple(float(value) for value in item["xyxy"]),  # type: ignore[arg-type]
            )
            for item in payload["ground_truths"]
        ]
    else:
        gts = read_gts(label_path, names, width, height)

    preds = [
        BoxItem(
            class_id=int(item["class_id"]),
            class_name=str(item.get("class_name", names[int(item["class_id"])] if int(item["class_id"]) < len(names) else item["class_id"])),
            xyxy=tuple(float(value) for value in item["xyxy"]),  # type: ignore[arg-type]
            conf=float(item.get("conf", 1.0)),
        )
        for item in payload.get("predictions", [])
    ]
    return ImageRecord(image_path=image_path, label_path=label_path, width=width, height=height, gts=gts, preds=preds)


def load_cached_records(cache_path: Path, names: list[str]) -> dict[str, ImageRecord]:
    records: dict[str, ImageRecord] = {}
    if not cache_path.exists():
        return records

    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                record = record_from_payload(payload, names)
            except Exception:
                continue
            records[str(record.image_path.resolve())] = record
    return records


def append_prediction_record(cache_path: Path, record: ImageRecord) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record_to_payload(record), ensure_ascii=False) + "\n")
        f.flush()


def predict_records_for_paths(
    model: Any,
    image_paths: list[Path],
    label_dir: Path,
    names: list[str],
    min_conf: float,
    imgsz: int,
    batch: int,
    device: str | None,
) -> list[ImageRecord]:
    predict_kwargs: dict[str, Any] = {
        "source": [str(path) for path in image_paths],
        "imgsz": imgsz,
        "conf": min_conf,
        "batch": batch,
        "stream": True,
        "verbose": False,
        "save": False,
    }
    if device:
        predict_kwargs["device"] = device

    records: list[ImageRecord] = []
    results = model.predict(**predict_kwargs)
    for index, (image_path, result) in enumerate(zip(image_paths, results), start=1):
        with Image.open(image_path) as img:
            width, height = img.size
        label_path = label_dir / f"{image_path.stem}.txt"
        gts = read_gts(label_path, names, width, height)
        preds = prediction_items_from_result(result, names)
        records.append(ImageRecord(image_path=image_path, label_path=label_path, width=width, height=height, gts=gts, preds=preds))
    return records


def build_image_records(
    model: Any,
    image_paths: list[Path],
    label_dir: Path,
    names: list[str],
    min_conf: float,
    imgsz: int,
    batch: int,
    device: str | None,
    cache_path: Path,
    chunk_size: int,
    resume_cache: bool,
) -> list[ImageRecord]:
    if resume_cache:
        cached_records = load_cached_records(cache_path, names)
        print(f"Loaded cached predictions: {len(cached_records)}")
    else:
        cached_records = {}
        if cache_path.exists():
            cache_path.unlink()

    ordered_records: list[ImageRecord] = []
    missing_paths: list[Path] = []
    for image_path in image_paths:
        record = cached_records.get(str(image_path.resolve()))
        if record is None:
            missing_paths.append(image_path)
        else:
            ordered_records.append(record)

    completed = len(ordered_records)
    total = len(image_paths)
    print(f"Images already done: {completed}/{total}")
    print(f"Images to predict: {len(missing_paths)}")

    for start in range(0, len(missing_paths), chunk_size):
        chunk_paths = missing_paths[start : start + chunk_size]
        chunk_records = predict_records_for_paths(
            model=model,
            image_paths=chunk_paths,
            label_dir=label_dir,
            names=names,
            min_conf=min_conf,
            imgsz=imgsz,
            batch=batch,
            device=device,
        )
        for record in chunk_records:
            append_prediction_record(cache_path, record)
            cached_records[str(record.image_path.resolve())] = record
        completed += len(chunk_records)
        print(f"Predicted {completed}/{total} images")
        clear_inference_memory()

    ordered_records = []
    missing_after_predict: list[Path] = []
    for image_path in image_paths:
        record = cached_records.get(str(image_path.resolve()))
        if record is None:
            missing_after_predict.append(image_path)
        else:
            ordered_records.append(record)
    if missing_after_predict:
        raise RuntimeError(f"Missing predictions for {len(missing_after_predict)} images after prediction.")
    return ordered_records


def safe_name(path: Path) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in path.stem)


def write_prediction_cache(path: Path, records: list[ImageRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record_to_payload(record), ensure_ascii=False) + "\n")


def write_summary_md(path: Path, rows: list[dict[str, Any]], recommended: dict[str, Any], output_dir: Path) -> None:
    lines = [
        "# TT100K Threshold And Visualization Summary",
        "",
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Output directory: `{output_dir}`",
        "",
        "## Threshold Metrics",
        "",
        "| conf | Precision | Recall | F1 | TP | FP | FN | success images | miss images | fp images | wrong-class images |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {threshold} | {precision} | {recall} | {f1} | {tp} | {fp} | {fn} | "
            "{images_success} | {images_with_miss} | {images_with_fp} | {images_with_wrong_class} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Recommended Display Threshold",
            "",
            f"- Recommended conf: `{recommended['threshold']}`",
            f"- Precision: `{recommended['precision']}`",
            f"- Recall: `{recommended['recall']}`",
            f"- F1: `{recommended['f1']}`",
            "",
            "This recommendation is based on the highest fixed-threshold F1 in the tested threshold list.",
            "For classroom demonstration, this threshold usually gives a better balance between missed detections and extra boxes.",
            "",
            "## Visualization Legend",
            "",
            "- `GT`: matched ground-truth box.",
            "- `MISS GT`: ground-truth box missed at the selected confidence threshold.",
            "- `TP`: prediction matched to a ground-truth box with the same class.",
            "- `FP`: extra prediction not matched to a ground-truth box.",
            "- `WRONG`: prediction overlaps a ground-truth box but predicts a different class.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TT100K fixed-threshold comparison and prediction visualization.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=800, help="Default is 800 for low-memory visualization; use 960 if GPU memory allows.")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=4, help="Number of images sent to YOLO predict per chunk.")
    parser.add_argument("--resume-cache", action="store_true", help="Reuse existing prediction_records.jsonl and only predict missing images.")
    parser.add_argument("--device", default=None, help="Example: 0, cpu. Default follows Ultralytics auto device.")
    parser.add_argument("--limit", type=int, default=None, help="Optional quick debug limit.")
    parser.add_argument("--sample-per-type", type=int, default=8)
    parser.add_argument("--max-vis-size", type=int, default=1600)
    parser.add_argument("--output-dir", default=None, help="Exact output directory. If omitted, uses the final model predictions/threshold_analysis folder.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = load_yaml(config_path)
    thresholds = parse_thresholds(args.thresholds)
    min_conf = min(thresholds)
    dataset_yaml = resolve_project_path(config["dataset"]["path"])
    dataset = load_yaml(dataset_yaml)
    dataset_root = Path(str(dataset["path"]))
    split_dir = dataset_root / str(dataset[args.split])
    label_dir = dataset_root / "labels" / args.split
    names = normalize_names(dataset.get("names", {}), int(dataset.get("nc", 0)))
    imgsz = args.imgsz if args.imgsz is not None else int(config["training"]["imgsz"])
    weight = find_weight(config, args.weights)

    if args.output_dir:
        output_dir = resolve_cli_path(args.output_dir)
    else:
        output_dir = (
            resolve_project_path(config["output"].get("predictions_dir", str(Path(config["output"]["root"]) / "predictions")))
            / "threshold_analysis"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = sorted(path for path in split_dir.iterdir() if path.is_file() and path.suffix.lower() in image_exts)
    if args.limit is not None:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise FileNotFoundError(f"No images found in split directory: {split_dir}")

    print(f"Weight: {weight}")
    print(f"Dataset: {dataset_yaml}")
    print(f"Split: {args.split}, images: {len(image_paths)}")
    print(f"Image size: {imgsz}, batch: {args.batch}, chunk size: {args.chunk_size}")
    print(f"Thresholds: {', '.join(f'{value:.2f}' for value in thresholds)}")
    print(f"Output: {output_dir}")

    from ultralytics import YOLO

    model = YOLO(str(weight))
    records = build_image_records(
        model=model,
        image_paths=image_paths,
        label_dir=label_dir,
        names=names,
        min_conf=min_conf,
        imgsz=imgsz,
        batch=args.batch,
        device=args.device,
        cache_path=output_dir / "prediction_records.jsonl",
        chunk_size=max(1, args.chunk_size),
        resume_cache=args.resume_cache,
    )
    write_prediction_cache(output_dir / "prediction_records.jsonl", records)

    threshold_rows: list[dict[str, Any]] = []
    per_threshold_evals: dict[float, list[ImageEval]] = {}
    for threshold in thresholds:
        totals = {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "gt_boxes": 0,
            "pred_boxes": 0,
            "wrong_class_preds": 0,
            "images": len(records),
            "images_success": 0,
            "images_with_miss": 0,
            "images_with_fp": 0,
            "images_with_wrong_class": 0,
        }
        evals: list[ImageEval] = []
        for record in records:
            image_eval = evaluate_image(record.gts, record.preds, threshold, args.iou)
            evals.append(image_eval)
            totals["tp"] += image_eval.tp
            totals["fp"] += image_eval.fp
            totals["fn"] += image_eval.fn
            totals["gt_boxes"] += image_eval.gt_count
            totals["pred_boxes"] += image_eval.pred_count
            totals["wrong_class_preds"] += image_eval.wrong_class
            if image_eval.gt_count > 0 and image_eval.tp == image_eval.gt_count and image_eval.fp == 0:
                totals["images_success"] += 1
            if image_eval.fn > 0:
                totals["images_with_miss"] += 1
            if image_eval.fp > 0:
                totals["images_with_fp"] += 1
            if image_eval.wrong_class > 0:
                totals["images_with_wrong_class"] += 1
        per_threshold_evals[threshold] = evals
        threshold_rows.append(metric_row(threshold, totals))

    write_csv(
        output_dir / "threshold_metrics.csv",
        threshold_rows,
        [
            "threshold",
            "tp",
            "fp",
            "fn",
            "gt_boxes",
            "pred_boxes",
            "wrong_class_preds",
            "images",
            "images_success",
            "images_with_miss",
            "images_with_fp",
            "images_with_wrong_class",
            "precision",
            "recall",
            "f1",
        ],
    )

    recommended = max(threshold_rows, key=lambda row: (float(row["f1"]), float(row["recall"]), float(row["precision"])))
    recommended_threshold = float(recommended["threshold"])
    selected_evals = per_threshold_evals[recommended_threshold]

    per_image_rows: list[dict[str, Any]] = []
    for record, image_eval in zip(records, selected_evals):
        per_image_rows.append(
            {
                "image": str(record.image_path),
                "label": str(record.label_path),
                "gt_boxes": image_eval.gt_count,
                "pred_boxes": image_eval.pred_count,
                "tp": image_eval.tp,
                "fp": image_eval.fp,
                "fn": image_eval.fn,
                "wrong_class_preds": image_eval.wrong_class,
                "success": int(image_eval.gt_count > 0 and image_eval.tp == image_eval.gt_count and image_eval.fp == 0),
            }
        )
    write_csv(
        output_dir / "per_image_eval_at_recommended_threshold.csv",
        per_image_rows,
        ["image", "label", "gt_boxes", "pred_boxes", "tp", "fp", "fn", "wrong_class_preds", "success"],
    )

    categories: dict[str, list[tuple[ImageRecord, ImageEval]]] = {
        "success": [],
        "miss": [],
        "false_positive": [],
        "wrong_class": [],
    }
    for record, image_eval in zip(records, selected_evals):
        if image_eval.gt_count > 0 and image_eval.tp == image_eval.gt_count and image_eval.fp == 0:
            categories["success"].append((record, image_eval))
        if image_eval.fn > 0:
            categories["miss"].append((record, image_eval))
        if image_eval.fp > 0 and image_eval.wrong_class == 0:
            categories["false_positive"].append((record, image_eval))
        if image_eval.wrong_class > 0:
            categories["wrong_class"].append((record, image_eval))

    categories["success"].sort(key=lambda item: (item[1].tp, -item[1].fp), reverse=True)
    categories["miss"].sort(key=lambda item: (item[1].fn, item[1].gt_count), reverse=True)
    categories["false_positive"].sort(key=lambda item: (item[1].fp, item[1].pred_count), reverse=True)
    categories["wrong_class"].sort(key=lambda item: (item[1].wrong_class, item[1].fp), reverse=True)

    sample_rows: list[dict[str, Any]] = []
    samples_dir = output_dir / "samples"
    for category, items in categories.items():
        for rank, (record, image_eval) in enumerate(items[: args.sample_per_type], start=1):
            output_path = samples_dir / category / f"{rank:02d}_{safe_name(record.image_path)}.jpg"
            visualize_record(
                record=record,
                image_eval=image_eval,
                threshold=recommended_threshold,
                category=category,
                output_path=output_path,
                max_size=args.max_vis_size,
            )
            sample_rows.append(
                {
                    "category": category,
                    "rank": rank,
                    "image": str(record.image_path),
                    "visualization": str(output_path),
                    "gt_boxes": image_eval.gt_count,
                    "pred_boxes": image_eval.pred_count,
                    "tp": image_eval.tp,
                    "fp": image_eval.fp,
                    "fn": image_eval.fn,
                    "wrong_class_preds": image_eval.wrong_class,
                }
            )

    write_csv(
        output_dir / "selected_visualization_samples.csv",
        sample_rows,
        ["category", "rank", "image", "visualization", "gt_boxes", "pred_boxes", "tp", "fp", "fn", "wrong_class_preds"],
    )
    write_summary_md(output_dir / "threshold_visualization_summary.md", threshold_rows, recommended, output_dir)

    print("Threshold comparison and visualization completed.")
    print(f"Recommended conf: {recommended['threshold']}")
    print(f"Metrics: {output_dir / 'threshold_metrics.csv'}")
    print(f"Summary: {output_dir / 'threshold_visualization_summary.md'}")
    print(f"Samples: {samples_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
