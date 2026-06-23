from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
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


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def parse_batch(value: str | int | float) -> int | float:
    if isinstance(value, (int, float)):
        return value
    if "." in value:
        parsed_float = float(value)
        if parsed_float <= 0:
            raise argparse.ArgumentTypeError("batch fraction must be positive")
        return parsed_float
    parsed_int = int(value)
    if parsed_int == -1:
        return parsed_int
    if parsed_int <= 0:
        raise argparse.ArgumentTypeError("batch size must be positive, or use -1 for autobatch")
    return parsed_int


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def get_image_files(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def read_mapping(mapping_path: Path) -> dict[str, dict[str, str]]:
    if not mapping_path.exists():
        return {}
    with mapping_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {row["folder_name"]: row for row in reader if row.get("folder_name")}


def check_classification_dataset(dataset_root: Path, expected_classes: int, mapping_path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at": now_text(),
        "dataset_root": str(dataset_root),
        "expected_classes": expected_classes,
        "splits": {},
        "issues": [],
        "warnings": [],
    }

    mapping = read_mapping(mapping_path)
    if mapping and len(mapping) != expected_classes:
        report["issues"].append(f"class_mapping.csv has {len(mapping)} classes, expected {expected_classes}")

    train_classes: set[str] = set()

    for split in ["train", "val", "test"]:
        split_dir = dataset_root / split
        split_summary: dict[str, Any] = {
            "classes": 0,
            "images": 0,
            "empty_classes": 0,
            "class_images": {},
        }
        if not split_dir.exists():
            report["issues"].append(f"{split}: missing directory {split_dir}")
            report["splits"][split] = split_summary
            continue

        class_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
        split_summary["classes"] = len(class_dirs)

        for class_dir in class_dirs:
            images = get_image_files(class_dir)
            split_summary["class_images"][class_dir.name] = len(images)
            split_summary["images"] += len(images)
            if len(images) == 0:
                split_summary["empty_classes"] += 1
            if split == "train":
                train_classes.add(class_dir.name)

        report["splits"][split] = split_summary

    if len(train_classes) != expected_classes:
        report["issues"].append(f"train split has {len(train_classes)} class folders, expected {expected_classes}")

    expected_names = {f"class_{i:03d}" for i in range(expected_classes)}
    missing_train = sorted(expected_names - train_classes)
    if missing_train:
        report["issues"].append(f"train split is missing classes: {', '.join(missing_train[:10])}")

    for split in ["val", "test"]:
        split_classes = set(report["splits"].get(split, {}).get("class_images", {}).keys())
        missing = sorted(expected_names - split_classes)
        if missing:
            report["warnings"].append(
                f"{split} split misses {len(missing)} long-tail classes; this is acceptable but affects per-class analysis"
            )

    low_sample_rows = [
        row
        for row in mapping.values()
        if row.get("warning") in {"very_low_train_samples", "low_train_samples"}
    ]
    if low_sample_rows:
        report["warnings"].append(
            f"{len(low_sample_rows)} classes are long-tail according to class_mapping.csv; monitor confusion matrix"
        )

    return report


def write_dataset_report(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Chinese TSRD Classification Dataset Check",
        "",
        f"Generated at: {report['generated_at']}",
        "",
        f"Dataset root: `{report['dataset_root']}`",
        f"Expected classes: `{report['expected_classes']}`",
        "",
        "## Split Summary",
        "",
        "| split | classes | images | empty_classes |",
        "|---|---:|---:|---:|",
    ]
    for split, item in report["splits"].items():
        lines.append(f"| {split} | {item['classes']} | {item['images']} | {item['empty_classes']} |")

    lines.extend(["", "## Issues", ""])
    if report["issues"]:
        lines.extend(f"- {issue}" for issue in report["issues"])
    else:
        lines.append("No blocking dataset issues found.")

    lines.extend(["", "## Warnings", ""])
    if report["warnings"]:
        lines.extend(f"- {warning}" for warning in report["warnings"])
    else:
        lines.append("No warnings.")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_experiment_card(config: dict[str, Any], args: argparse.Namespace, output_path: Path) -> None:
    experiment = config["experiment"]
    dataset = config["dataset"]
    training = config["training"]
    augmentation = config["augmentation"]

    lines = [
        "# Chinese Traffic Sign Semantic Recognition Experiment Card",
        "",
        f"Generated at: {now_text()}",
        "",
        "## Framework",
        "",
        f"- Name: {experiment['framework_name']}",
        f"- Task: {experiment['task']}",
        f"- Description: {experiment['description'].strip()}",
        "",
        "## Dataset",
        "",
        f"- Name: `{dataset['name']}`",
        f"- Path: `{args.data}`",
        f"- Classes: `{dataset['classes']}`",
        "- Split: official TSRD train -> stratified train/val; official TSRD test -> test.",
        "- Class ids use stable folders `class_000` to `class_057`.",
        "",
        "## Training Setup",
        "",
        f"- Model: `{training['model']}`",
        f"- Image size: `{args.imgsz}`",
        f"- Epochs: `{args.epochs}`",
        f"- Batch: `{args.batch}`",
        f"- Seed: `{args.seed}`",
        f"- Resume: `{args.resume}`",
        f"- Run name: `{args.name}`",
        "",
        "## Conservative Augmentation",
        "",
    ]
    for key in sorted(augmentation):
        lines.append(f"- `{key}`: `{augmentation[key]}`")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This is a fine-grained 58-class semantic-recognition branch.",
            "- Color and shape are semantic signals, so augmentation is intentionally conservative.",
            "- If training is interrupted, rerun the same command with `--resume auto`.",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_best_weight(run_dir: Path, weights_dir: Path, final_name: str) -> Path | None:
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        return None
    destination = weights_dir / final_name
    shutil.copy2(best, destination)
    return destination


def remove_if_exists(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def prepare_fresh_start(dataset_root: Path, output_root: Path, project: Path, run_name: str) -> None:
    remove_if_exists(project / run_name)
    remove_if_exists(output_root / "weights" / "chinese_tsr_cls.pt")
    remove_if_exists(output_root / "reports" / "chinese_tsr_cls_metrics_summary.csv")
    remove_if_exists(output_root / "reports" / "chinese_tsr_cls_test_summary.csv")
    remove_if_exists(output_root / "reports" / "chinese_tsr_cls_test_summary.md")
    remove_if_exists(output_root / "reports" / "chinese_tsr_cls_sample_predictions.csv")
    remove_if_exists(output_root / "predictions" / "chinese_tsr_cls_test")

    for cache_path in dataset_root.glob("*.cache"):
        remove_if_exists(cache_path)
    for split in ("train", "val", "test"):
        cache_path = dataset_root / f"{split}.cache"
        remove_if_exists(cache_path)


def write_metrics_summary(run_dir: Path, reports_dir: Path, args: argparse.Namespace) -> Path:
    results_csv = run_dir / "results.csv"
    out_csv = reports_dir / "chinese_tsr_cls_metrics_summary.csv"
    fieldnames = [
        "generated_at",
        "task",
        "run_name",
        "model",
        "imgsz",
        "epochs",
        "batch",
        "seed",
        "best_weight",
        "last_epoch",
        "metrics_source",
    ]
    row = {
        "generated_at": now_text(),
        "task": "chinese_traffic_sign_classification",
        "run_name": args.name,
        "model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "seed": args.seed,
        "best_weight": str((run_dir / "weights" / "best.pt").resolve()),
        "last_epoch": "",
        "metrics_source": str(results_csv.resolve()) if results_csv.exists() else "missing results.csv",
    }

    if results_csv.exists():
        with results_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if rows:
            last = rows[-1]
            row["last_epoch"] = last.get("epoch", "")
            for key, value in last.items():
                clean_key = key.strip()
                if clean_key not in fieldnames:
                    fieldnames.append(clean_key)
                row[clean_key] = value

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    return out_csv


def find_resume_checkpoint(project: Path, name: str, explicit_resume: str) -> str | bool:
    explicit_resume = explicit_resume.lower() if explicit_resume else "auto"
    if explicit_resume in {"false", "none", "no", "0"}:
        return False
    if explicit_resume not in {"auto", "true", "yes", "1"}:
        checkpoint = Path(explicit_resume)
        if not checkpoint.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint}")
        return str(checkpoint)

    last = project / name / "weights" / "last.pt"
    if last.exists():
        return str(last)
    return False


def parse_args(config: dict[str, Any]) -> argparse.Namespace:
    training = config["training"]
    output = config["output"]
    dataset = config["dataset"]

    parser = argparse.ArgumentParser(description="Train YOLO11-cls on TSRD Chinese traffic signs.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Training config yaml.")
    parser.add_argument("--model", default=training["model"], help="Base YOLO11-cls weight.")
    parser.add_argument("--data", default=dataset["path"], help="Classification dataset root.")
    parser.add_argument("--imgsz", type=int, default=int(training["imgsz"]))
    parser.add_argument("--epochs", type=int, default=int(training["epochs"]))
    parser.add_argument("--batch", type=parse_batch, default=training["batch"])
    parser.add_argument("--seed", type=int, default=int(training["seed"]))
    parser.add_argument("--device", default=str(training["device"]), help="auto, cpu, 0, 0,1, etc.")
    parser.add_argument("--workers", type=int, default=int(training["workers"]))
    parser.add_argument("--patience", type=int, default=int(training["patience"]))
    parser.add_argument("--project", default=output["project"])
    parser.add_argument("--name", default=output["name"])
    parser.add_argument("--resume", default="false", help="false, auto, or checkpoint path.")
    parser.add_argument("--fresh", action="store_true", help="Remove prior run artifacts before training.")
    parser.add_argument("--smoke", action="store_true", help="Run a short 3-epoch smoke training test.")
    parser.add_argument("--check-only", action="store_true", help="Only check dataset and write reports.")
    return parser.parse_args()


def main() -> int:
    config_path = Path(sys.argv[sys.argv.index("--config") + 1]) if "--config" in sys.argv else DEFAULT_CONFIG
    config = load_yaml(config_path)
    args = parse_args(config)

    if args.smoke and "--epochs" not in sys.argv:
        args.epochs = 3
    if args.smoke and "--batch" not in sys.argv:
        args.batch = 16
    if args.smoke:
        args.name = f"{args.name}_smoke"

    output_cfg = config["output"]
    output_root = resolve_project_path(output_cfg["root"])
    project = resolve_project_path(args.project)
    weights_dir = resolve_project_path(output_cfg["weights_dir"])
    reports_dir = resolve_project_path(output_cfg["reports_dir"])
    ensure_dirs(output_root, project, weights_dir, reports_dir)

    random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    dataset_root = resolve_project_path(args.data)
    mapping_path = resolve_project_path(config["dataset"]["mapping"])
    dataset_report = check_classification_dataset(
        dataset_root,
        expected_classes=int(config["dataset"]["classes"]),
        mapping_path=mapping_path,
    )
    write_dataset_report(dataset_report, reports_dir / "chinese_tsr_cls_dataset_check.md")
    (reports_dir / "chinese_tsr_cls_dataset_check.json").write_text(
        json.dumps(dataset_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_experiment_card(config, args, reports_dir / "chinese_tsr_cls_experiment_card.md")

    if dataset_report["issues"]:
        print("Dataset check found blocking issues. Fix them before training:")
        for issue in dataset_report["issues"]:
            print(f"- {issue}")
        return 2

    if dataset_report["warnings"]:
        print("Dataset check warnings:")
        for warning in dataset_report["warnings"]:
            print(f"- {warning}")

    if args.check_only:
        print("Dataset check completed. No training started.")
        print(f"Reports: {reports_dir}")
        return 0

    if args.fresh:
        prepare_fresh_start(dataset_root, output_root, project, args.name)

    from ultralytics import YOLO

    train_cfg = config["training"]
    aug_cfg = config["augmentation"]
    resume_value = find_resume_checkpoint(project, args.name, str(args.resume))
    device = None if args.device == "auto" else args.device

    print("Starting YOLO11-cls Chinese traffic sign training")
    print(f"Run: {args.name}")
    print(f"Dataset: {dataset_root}")
    print(f"Project: {project}")
    print(f"Resume: {resume_value}")

    model_source = resume_value if resume_value else args.model
    model = YOLO(model_source)
    model.train(
        data=str(dataset_root),
        task="classify",
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        seed=args.seed,
        patience=args.patience,
        workers=args.workers,
        project=str(project),
        name=args.name,
        exist_ok=True,
        resume=bool(resume_value),
        device=device,
        optimizer=train_cfg["optimizer"],
        cos_lr=bool(train_cfg["cos_lr"]),
        pretrained=bool(train_cfg["pretrained"]),
        deterministic=bool(train_cfg["deterministic"]),
        **aug_cfg,
    )

    run_dir = project / args.name
    final_weight_name = "chinese_tsr_cls_smoke.pt" if args.smoke else "chinese_tsr_cls.pt"
    exported = export_best_weight(run_dir, weights_dir, final_weight_name)
    metrics_csv = write_metrics_summary(run_dir, reports_dir, args)

    print("Training finished.")
    print(f"Run directory: {run_dir}")
    print(f"Best weight: {exported if exported else 'best.pt not found yet'}")
    print(f"Metrics summary: {metrics_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
