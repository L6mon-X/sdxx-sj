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
DEFAULT_CONFIG = ROOT / "configs" / "detection" / "tt100k_semantic_yolo11.yaml"

ANALYSIS_UTILS = ROOT / "scripts" / "analysis"
if str(ANALYSIS_UTILS) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_UTILS))

from check_tt100k_yolo_dataset import main as check_dataset_main  # noqa: E402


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


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


def parse_float_range(value: str | int | float, *, min_value: float, max_value: float, name: str) -> float:
    parsed = float(value)
    if not min_value <= parsed <= max_value:
        raise argparse.ArgumentTypeError(f"{name} must be in the range [{min_value}, {max_value}]")
    return parsed


def remove_if_exists(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def prepare_fresh_start(
    output_root: Path,
    project: Path,
    run_name: str,
    weights_dir: Path,
    reports_dir: Path,
    final_weight_name: str,
) -> None:
    allowed_root = output_root.resolve()
    for path in [
        project / run_name,
        weights_dir / "tt100k_semantic.pt",
        weights_dir / "tt100k_semantic_smoke.pt",
        weights_dir / final_weight_name,
        reports_dir / "tt100k_semantic_training_summary.csv",
        reports_dir / "tt100k_semantic_experiment_card.md",
    ]:
        if path.exists() and not path.resolve().is_relative_to(allowed_root):
            raise ValueError(f"Refusing to remove path outside output root: {path}")
        remove_if_exists(path)


def get_dataset_base(dataset_yaml: Path, dataset_data: dict[str, Any]) -> Path:
    base = Path(str(dataset_data.get("path", dataset_yaml.parent)))
    if base.is_absolute():
        return base.resolve()
    yaml_relative = (dataset_yaml.parent / base).resolve()
    if yaml_relative.exists():
        return yaml_relative
    return (ROOT / base).resolve()


def get_split_image_dir(dataset_yaml: Path, dataset_data: dict[str, Any], split: str) -> Path:
    base = get_dataset_base(dataset_yaml, dataset_data)
    split_path = Path(str(dataset_data[split]))
    if split_path.is_absolute():
        return split_path.resolve()
    return (base / split_path).resolve()


def image_dir_to_label_dir(image_dir: Path) -> Path:
    parts = image_dir.parts
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].lower() == "images":
            return Path(*parts[:index], "labels", *parts[index + 1 :])
    return image_dir.parent.parent / "labels" / image_dir.name


def normalize_names(raw_names: Any, nc: int) -> list[str]:
    if isinstance(raw_names, dict):
        return [str(raw_names.get(i, raw_names.get(str(i), i))) for i in range(nc)]
    if isinstance(raw_names, list):
        return [str(raw_names[i]) if i < len(raw_names) else str(i) for i in range(nc)]
    return [str(i) for i in range(nc)]


def class_frequency_group(count: int) -> str:
    if count == 0:
        return "0"
    if count <= 4:
        return "1-4"
    if count <= 19:
        return "5-19"
    if count <= 49:
        return "20-49"
    return ">=50"


def compute_class_weight_rows(dataset_yaml: Path, cls_pw: float) -> list[dict[str, Any]]:
    dataset_data = load_yaml(dataset_yaml)
    nc = int(dataset_data.get("nc", len(dataset_data.get("names", [])) or 0))
    if nc <= 0:
        raise ValueError(f"Cannot infer class count from dataset yaml: {dataset_yaml}")

    train_label_dir = image_dir_to_label_dir(get_split_image_dir(dataset_yaml, dataset_data, "train"))
    counts = [0 for _ in range(nc)]
    for label_file in sorted(train_label_dir.glob("*.txt")):
        with label_file.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                class_id = int(float(stripped.split()[0]))
                if not 0 <= class_id < nc:
                    raise ValueError(f"Class id out of range in {label_file}:{line_number}: {class_id}")
                counts[class_id] += 1

    safe_counts = [max(1, count) for count in counts]
    raw_weights = [(1.0 / count) ** cls_pw for count in safe_counts]
    mean_weight = sum(raw_weights) / len(raw_weights)
    weights = [weight / mean_weight for weight in raw_weights]
    total_instances = sum(counts)
    names = normalize_names(dataset_data.get("names", {}), nc)

    rows: list[dict[str, Any]] = []
    for class_id, count in enumerate(counts):
        rows.append(
            {
                "class_id": class_id,
                "class_name": names[class_id],
                "train_instances": count,
                "frequency_ratio": f"{(count / total_instances) if total_instances else 0.0:.8f}",
                "effective_count": safe_counts[class_id],
                "cls_pw": f"{cls_pw:.4f}",
                "class_weight": f"{weights[class_id]:.8f}",
                "frequency_group": class_frequency_group(count),
            }
        )
    return rows


def write_class_weight_report(dataset_yaml: Path, reports_dir: Path, cls_pw: float) -> Path:
    rows = compute_class_weight_rows(dataset_yaml, cls_pw)
    output_path = reports_dir / "tt100k_semantic_train_class_weights.csv"
    write_csv(
        output_path,
        rows,
        [
            "class_id",
            "class_name",
            "train_instances",
            "frequency_ratio",
            "effective_count",
            "cls_pw",
            "class_weight",
            "frequency_group",
        ],
    )
    return output_path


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


def write_experiment_card(config: dict[str, Any], args: argparse.Namespace, output_path: Path) -> None:
    experiment = config["experiment"]
    dataset = config["dataset"]
    training = config["training"]
    augmentation = config["augmentation"]
    lines = [
        "# TT100K Semantic YOLO11 Training Card",
        "",
        f"Generated at: {now_text()}",
        "",
        "## Experiment",
        "",
        f"- Name: `{experiment['name']}`",
        f"- Framework: `{experiment['framework_name']}`",
        f"- Task: `{experiment['task']}`",
        f"- Description: {experiment['description'].strip()}",
        "",
        "## Dataset",
        "",
        f"- Dataset yaml: `{args.data}`",
        f"- Mapping: `{dataset['mapping']}`",
        f"- Classes policy: `{dataset['classes_policy']}`",
        "",
        "## Training Setup",
        "",
        f"- Model: `{args.model}`",
        f"- Image size: `{args.imgsz}`",
        f"- Epochs: `{args.epochs}`",
        f"- Batch: `{args.batch}`",
        f"- Class weight power cls_pw: `{args.cls_pw}`",
        f"- Seed: `{args.seed}`",
        f"- Workers: `{args.workers}`",
        f"- Resume: `{args.resume}`",
        f"- Run name: `{args.name}`",
        f"- Early stop enabled: `{args.allow_early_stop}`",
        f"- Effective patience: `{args.effective_patience}`",
        f"- Class weight report: `{getattr(args, 'class_weight_report', '')}`",
        "",
        "## Augmentation",
        "",
    ]
    for key in sorted(augmentation):
        lines.append(f"- `{key}`: `{augmentation[key]}`")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- TT100K is the detection training source.",
            "- TSRD remains a semantic reference and is not directly mixed into this first detection run.",
            "- `cls_pw > 0` enables inverse-frequency class weighting in Ultralytics classification BCE loss.",
            "- Early stopping is disabled by default so the run completes the full epoch budget.",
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


def write_metrics_summary(run_dir: Path, reports_dir: Path, args: argparse.Namespace, exported: Path | None) -> Path:
    results_csv = run_dir / "results.csv"
    out_csv = reports_dir / "tt100k_semantic_training_summary.csv"
    fieldnames = [
        "generated_at",
        "task",
        "run_name",
        "model",
        "imgsz",
        "epochs",
        "batch",
        "cls_pw",
        "seed",
        "best_weight",
        "last_epoch",
        "metrics_source",
        "class_weight_report",
    ]
    row: dict[str, Any] = {
        "generated_at": now_text(),
        "task": "tt100k_semantic_detection",
        "run_name": args.name,
        "model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "cls_pw": args.cls_pw,
        "seed": args.seed,
        "best_weight": str(exported) if exported else "",
        "last_epoch": "",
        "metrics_source": str(results_csv) if results_csv.exists() else "missing results.csv",
        "class_weight_report": getattr(args, "class_weight_report", ""),
    }

    if results_csv.exists():
        with results_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            last = rows[-1]
            row["last_epoch"] = last.get("epoch", "")
            for key, value in last.items():
                clean_key = key.strip()
                if clean_key not in fieldnames:
                    fieldnames.append(clean_key)
                row[clean_key] = value

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    return out_csv


def register_stop_callback(model: Any, stop_file: Path) -> None:
    def on_train_epoch_end(trainer: Any) -> None:
        if stop_file.exists():
            trainer.stop = True
            print(f"Stop file detected: {stop_file}")
            print("Training will stop after the current epoch and preserve the latest checkpoint.")

    model.add_callback("on_train_epoch_end", on_train_epoch_end)


def run_dataset_check(dataset_yaml: Path, report_dir: Path | None = None) -> int:
    dataset_data = load_yaml(dataset_yaml)
    expected_classes = int(dataset_data.get("nc", 201))
    dataset_root = dataset_yaml.parent
    old_argv = sys.argv[:]
    try:
        sys.argv = [
            "check_tt100k_yolo_dataset.py",
            "--dataset-root",
            str(dataset_root),
            "--expected-classes",
            str(expected_classes),
        ]
        if report_dir is not None:
            sys.argv.extend(["--report-dir", str(report_dir)])
        return int(check_dataset_main())
    finally:
        sys.argv = old_argv


def parse_args(config: dict[str, Any]) -> argparse.Namespace:
    training = config["training"]
    output = config["output"]
    dataset = config["dataset"]
    parser = argparse.ArgumentParser(description="Train YOLO11 on TT100K fine-grained semantic detection.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Training config yaml.")
    parser.add_argument("--model", default=training["model"])
    parser.add_argument("--data", default=dataset["path"])
    parser.add_argument("--imgsz", type=int, default=int(training["imgsz"]))
    parser.add_argument("--epochs", type=int, default=int(training["epochs"]))
    parser.add_argument("--batch", type=parse_batch, default=training["batch"])
    parser.add_argument(
        "--cls-pw",
        type=lambda value: parse_float_range(value, min_value=0.0, max_value=1.0, name="cls_pw"),
        default=float(training.get("cls_pw", 0.0)),
        help="Class weight power for inverse-frequency class reweighting. 0 disables, 1 uses full inverse frequency.",
    )
    parser.add_argument("--seed", type=int, default=int(training["seed"]))
    parser.add_argument("--device", default=str(training["device"]))
    parser.add_argument("--workers", type=int, default=int(training["workers"]))
    parser.add_argument("--patience", type=int, default=int(training["patience"]))
    parser.add_argument("--project", default=output["project"])
    parser.add_argument("--name", default=output["name"])
    parser.add_argument("--resume", default="false", help="false, auto, or checkpoint path.")
    parser.add_argument("--fresh", action="store_true", help="Remove prior TT100K semantic run artifacts before training.")
    parser.add_argument("--smoke", action="store_true", help="Run a short 2-epoch smoke training test.")
    parser.add_argument("--check-only", action="store_true", help="Only check dataset and write reports.")
    parser.add_argument(
        "--stop-file",
        default=str(ROOT / "output" / "tt100k_semantic" / "STOP_TT100K_TRAINING.txt"),
        help="Create this file to stop training after the current epoch.",
    )
    parser.add_argument(
        "--allow-early-stop",
        action="store_true",
        help="Allow Ultralytics patience-based early stopping. Disabled by default.",
    )
    return parser.parse_args()


def main() -> int:
    config_path = Path(sys.argv[sys.argv.index("--config") + 1]) if "--config" in sys.argv else DEFAULT_CONFIG
    config = load_yaml(config_path)
    args = parse_args(config)

    if args.smoke and "--epochs" not in sys.argv:
        args.epochs = 2
    if args.smoke and "--imgsz" not in sys.argv:
        args.imgsz = 640
    if args.smoke and "--batch" not in sys.argv:
        args.batch = 8
    if args.smoke:
        args.name = f"{args.name}_smoke"
    args.effective_patience = int(args.patience if args.allow_early_stop else max(int(args.epochs) + 1, int(args.patience)))

    output_cfg = config["output"]
    output_root = resolve_project_path(output_cfg["root"])
    project = resolve_project_path(args.project)
    weights_dir = resolve_project_path(output_cfg["weights_dir"])
    reports_dir = resolve_project_path(output_cfg["reports_dir"])
    stop_file = resolve_project_path(args.stop_file)
    args.class_weight_report = ""
    ensure_dirs(output_root, project, weights_dir, reports_dir)
    stop_file.parent.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    data_path = resolve_project_path(args.data)
    check_report_dir = reports_dir / "dataset_check"
    check_code = run_dataset_check(data_path, check_report_dir)
    args.class_weight_report = str(write_class_weight_report(data_path, reports_dir, float(args.cls_pw)))
    write_experiment_card(config, args, reports_dir / "tt100k_semantic_experiment_card.md")
    if check_code != 0:
        print("Dataset check failed. Fix dataset issues before training.")
        return check_code
    if args.check_only:
        print("Dataset check completed. No training started.")
        print(f"Reports: {reports_dir}")
        return 0

    if args.fresh:
        prepare_fresh_start(
            output_root,
            project,
            args.name,
            weights_dir,
            reports_dir,
            str(output_cfg.get("final_weight", "tt100k_semantic.pt")),
        )
        if stop_file.exists():
            remove_if_exists(stop_file)

    from ultralytics import YOLO

    training = config["training"]
    augmentation = config["augmentation"]
    resume_value = find_resume_checkpoint(project, args.name, str(args.resume))
    device = None if args.device == "auto" else args.device
    write_experiment_card(config, args, reports_dir / "tt100k_semantic_experiment_card.md")

    print("Starting TT100K semantic YOLO11 training")
    print(f"Run: {args.name}")
    print(f"Dataset: {data_path}")
    print(f"Project: {project}")
    print(f"Resume: {resume_value}")
    print(f"Stop file: {stop_file}")

    model_source = resume_value if resume_value else args.model
    model = YOLO(model_source)
    register_stop_callback(model, stop_file)
    try:
        model.train(
            data=str(data_path),
            task="detect",
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            seed=args.seed,
            patience=args.effective_patience,
            workers=args.workers,
            project=str(project),
            name=args.name,
            exist_ok=True,
            resume=bool(resume_value),
            device=device,
            optimizer=training["optimizer"],
            cos_lr=bool(training["cos_lr"]),
            pretrained=bool(training["pretrained"]),
            deterministic=bool(training["deterministic"]),
            cls_pw=float(args.cls_pw),
            **augmentation,
        )
    except KeyboardInterrupt:
        print("Training interrupted by user.")
        print(f"Resume with: --resume auto")
        print(f"If you want an orderly stop next time, create: {stop_file}")
        return 130

    run_dir = project / args.name
    default_final_weight = output_cfg.get("final_weight", "tt100k_semantic.pt")
    final_weight_name = "tt100k_semantic_smoke.pt" if args.smoke else str(default_final_weight)
    exported = export_best_weight(run_dir, weights_dir, final_weight_name)
    metrics_csv = write_metrics_summary(run_dir, reports_dir, args, exported)

    print("TT100K semantic training finished.")
    print(f"Run directory: {run_dir}")
    print(f"Best weight: {exported if exported else 'best.pt not found yet'}")
    print(f"Metrics summary: {metrics_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
