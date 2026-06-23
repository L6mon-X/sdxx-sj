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
DEFAULT_BASE_CONFIG = ROOT / "configs" / "classification" / "chinese_tsr_cls.yaml"
DEFAULT_STAGE2_CONFIG = ROOT / "configs" / "classification" / "chinese_tsr_stage2_experiments.yaml"

TRAIN_UTILS = ROOT / "scripts" / "train"
if str(TRAIN_UTILS) not in sys.path:
    sys.path.insert(0, str(TRAIN_UTILS))

from train_tsr_cls import (  # noqa: E402
    check_classification_dataset,
    find_resume_checkpoint,
    parse_batch,
    write_dataset_report,
)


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


def get_experiment(stage2_config: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    for experiment in stage2_config.get("experiments", []):
        if experiment.get("id") == experiment_id:
            return experiment
    valid = ", ".join(item.get("id", "") for item in stage2_config.get("experiments", []))
    raise ValueError(f"Unknown experiment id: {experiment_id}. Valid ids: {valid}")


def ensure_under(path: Path, parent: Path) -> None:
    resolved = path.resolve()
    parent_resolved = parent.resolve()
    if not resolved.is_relative_to(parent_resolved):
        raise ValueError(f"Refusing to remove path outside {parent_resolved}: {resolved}")


def safe_remove(path: Path, allowed_root: Path) -> None:
    if not path.exists():
        return
    ensure_under(path, allowed_root)
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def clean_experiment_outputs(
    experiment_id: str,
    stage2_root: Path,
    runs_dir: Path,
    weights_dir: Path,
    reports_dir: Path,
    predictions_dir: Path,
    comparisons_dir: Path,
) -> None:
    safe_remove(runs_dir / experiment_id, stage2_root)
    safe_remove(weights_dir / f"{experiment_id}.pt", stage2_root)
    safe_remove(predictions_dir / experiment_id, stage2_root)

    for path in reports_dir.glob(f"{experiment_id}_*"):
        safe_remove(path, stage2_root)
    for path in comparisons_dir.glob(f"{experiment_id}_*"):
        safe_remove(path, stage2_root)


def merge_augmentation(base_config: dict[str, Any], experiment: dict[str, Any]) -> dict[str, Any]:
    augmentation = dict(base_config.get("augmentation", {}))
    augmentation.update(experiment.get("augmentation", {}) or {})
    augmentation["flipud"] = 0.0
    augmentation["fliplr"] = 0.0
    return augmentation


def write_training_card(
    path: Path,
    experiment: dict[str, Any],
    args: argparse.Namespace,
    dataset_root: Path,
    run_dir: Path,
    augmentation: dict[str, Any],
) -> None:
    lines = [
        f"# Stage-2 Training Card: {args.experiment_id}",
        "",
        f"Generated at: {now_text()}",
        "",
        "## Experiment",
        "",
        f"- id: `{args.experiment_id}`",
        f"- description: {experiment.get('description', '')}",
        f"- expected effect: {experiment.get('expected_effect', '')}",
        "",
        "## Training",
        "",
        f"- model: `{args.model}`",
        f"- dataset: `{dataset_root}`",
        f"- imgsz: `{args.imgsz}`",
        f"- epochs: `{args.epochs}`",
        f"- batch: `{args.batch}`",
        f"- seed: `{args.seed}`",
        f"- patience: `{args.patience}`",
        f"- workers: `{args.workers}`",
        f"- resume: `{args.resume}`",
        f"- run directory: `{run_dir}`",
        "",
        "## Semantic-Safe Augmentation",
        "",
    ]
    for key in sorted(augmentation):
        lines.append(f"- `{key}`: `{augmentation[key]}`")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Horizontal and vertical flips are forced to 0 because direction is semantic.",
            "- This run writes only to `output/stage2` and does not overwrite the first-stage baseline.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_best_weight(run_dir: Path, weights_dir: Path, experiment_id: str) -> Path | None:
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        return None
    destination = weights_dir / f"{experiment_id}.pt"
    shutil.copy2(best, destination)
    return destination


def write_metrics_summary(
    run_dir: Path,
    reports_dir: Path,
    experiment: dict[str, Any],
    args: argparse.Namespace,
    exported_weight: Path | None,
) -> Path:
    results_csv = run_dir / "results.csv"
    out_csv = reports_dir / f"{args.experiment_id}_training_summary.csv"
    fieldnames = [
        "generated_at",
        "experiment_id",
        "description",
        "model",
        "imgsz",
        "epochs",
        "batch",
        "seed",
        "best_weight",
        "last_epoch",
        "metrics_source",
    ]
    row: dict[str, Any] = {
        "generated_at": now_text(),
        "experiment_id": args.experiment_id,
        "description": experiment.get("description", ""),
        "model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "seed": args.seed,
        "best_weight": str(exported_weight) if exported_weight else "",
        "last_epoch": "",
        "metrics_source": str(results_csv) if results_csv.exists() else "missing results.csv",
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

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    return out_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a stage-2 YOLO11-cls TSRD experiment.")
    parser.add_argument("--base-config", default=str(DEFAULT_BASE_CONFIG))
    parser.add_argument("--stage2-config", default=str(DEFAULT_STAGE2_CONFIG))
    parser.add_argument("--experiment-id", default="stage2_imgsz384")
    parser.add_argument("--model", default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=parse_batch, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--resume", default="false", help="false, auto, or checkpoint path.")
    parser.add_argument("--fresh", action="store_true", help="Clean only this stage-2 experiment before training.")
    parser.add_argument("--smoke", action="store_true", help="Run a short 3-epoch smoke test.")
    parser.add_argument("--check-only", action="store_true", help="Only validate the dataset and write the card.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_config = load_yaml(Path(args.base_config))
    stage2_config = load_yaml(Path(args.stage2_config))
    experiment = get_experiment(stage2_config, args.experiment_id)
    base_training = base_config["training"]

    args.model = args.model or experiment.get("model") or base_training["model"]
    args.imgsz = int(args.imgsz or experiment.get("imgsz") or base_training["imgsz"])
    args.epochs = int(args.epochs or experiment.get("epochs") or base_training["epochs"])
    args.batch = args.batch if args.batch is not None else experiment.get("batch", base_training["batch"])
    args.seed = int(args.seed if args.seed is not None else base_training["seed"])
    args.device = args.device or str(base_training["device"])
    args.workers = int(args.workers if args.workers is not None else base_training["workers"])
    args.patience = int(args.patience if args.patience is not None else base_training["patience"])

    if args.smoke:
        args.experiment_id = f"{args.experiment_id}_smoke"
        args.epochs = 3
        if args.batch is None:
            args.batch = 16

    stage2_outputs = stage2_config["outputs"]
    stage2_root = resolve_project_path(stage2_outputs["root"])
    runs_dir = resolve_project_path(stage2_outputs["runs_dir"])
    weights_dir = resolve_project_path(stage2_outputs["weights_dir"])
    reports_dir = resolve_project_path(stage2_outputs["reports_dir"])
    predictions_dir = resolve_project_path(stage2_outputs["predictions_dir"])
    comparisons_dir = resolve_project_path(stage2_outputs["comparisons_dir"])
    ensure_dirs(stage2_root, runs_dir, weights_dir, reports_dir, predictions_dir, comparisons_dir)

    dataset_root = resolve_project_path(base_config["dataset"]["path"])
    mapping_path = resolve_project_path(base_config["dataset"]["mapping"])
    run_dir = runs_dir / args.experiment_id

    if args.fresh:
        clean_experiment_outputs(
            args.experiment_id,
            stage2_root,
            runs_dir,
            weights_dir,
            reports_dir,
            predictions_dir,
            comparisons_dir,
        )

    random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    dataset_report = check_classification_dataset(
        dataset_root,
        expected_classes=int(base_config["dataset"]["classes"]),
        mapping_path=mapping_path,
    )
    write_dataset_report(dataset_report, reports_dir / f"{args.experiment_id}_dataset_check.md")
    (reports_dir / f"{args.experiment_id}_dataset_check.json").write_text(
        json.dumps(dataset_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    augmentation = merge_augmentation(base_config, experiment)
    write_training_card(
        reports_dir / f"{args.experiment_id}_training_card.md",
        experiment,
        args,
        dataset_root,
        run_dir,
        augmentation,
    )

    if dataset_report["issues"]:
        print("Dataset check found blocking issues. Fix them before training:")
        for issue in dataset_report["issues"]:
            print(f"- {issue}")
        return 2

    if args.check_only:
        print("Stage-2 dataset check completed. No training started.")
        print(f"Reports: {reports_dir}")
        return 0

    from ultralytics import YOLO

    resume_value = find_resume_checkpoint(runs_dir, args.experiment_id, str(args.resume))
    device = None if args.device == "auto" else args.device
    model_source = resume_value if resume_value else args.model

    print("Starting stage-2 YOLO11-cls experiment")
    print(f"Experiment: {args.experiment_id}")
    print(f"Dataset: {dataset_root}")
    print(f"Run directory: {run_dir}")
    print(f"Resume: {resume_value}")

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
        project=str(runs_dir),
        name=args.experiment_id,
        exist_ok=True,
        resume=bool(resume_value),
        device=device,
        optimizer=base_training["optimizer"],
        cos_lr=bool(base_training["cos_lr"]),
        pretrained=bool(base_training["pretrained"]),
        deterministic=bool(base_training["deterministic"]),
        **augmentation,
    )

    exported = export_best_weight(run_dir, weights_dir, args.experiment_id)
    metrics_csv = write_metrics_summary(run_dir, reports_dir, experiment, args, exported)

    print("Stage-2 training finished.")
    print(f"Run directory: {run_dir}")
    print(f"Best weight: {exported if exported else 'best.pt not found'}")
    print(f"Metrics summary: {metrics_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
