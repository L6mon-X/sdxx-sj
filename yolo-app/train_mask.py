"""Train a YOLOv8 mask detector and export the best weight for this app."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
WORK_DIR = APP_DIR.parent
DEFAULT_DATA = WORK_DIR / "datasets" / "mask" / "mask.yaml"
DEFAULT_MODEL = APP_DIR / "weights" / "yolov8n.pt"
DEFAULT_PROJECT = WORK_DIR / "runs" / "mask"
DEFAULT_EXPORT = APP_DIR / "weights" / "mask.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 for mask detection.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="YOLO dataset YAML path.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Base .pt model path.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size. Use smaller values on low memory.")
    parser.add_argument("--name", default="yolov8n-mask", help="Run name under the training project.")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT, help="Directory for training runs.")
    parser.add_argument("--device", default=None, help="Device, for example cpu, 0, or 0,1. Defaults to CUDA if available.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers. 0 is safest on desktop/WSL.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Training data fraction, useful for smoke tests.")
    parser.add_argument("--no-val", action="store_true", help="Skip validation during training.")
    parser.add_argument("--export", type=Path, default=DEFAULT_EXPORT, help="Where to copy best.pt after training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = args.data.resolve()
    model_path = args.model.resolve()
    export_path = args.export.resolve()
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")

    if not data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data}")
    if not model_path.exists():
        raise FileNotFoundError(f"Base model not found: {model_path}")

    model = YOLO(str(model_path))
    results = model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project.resolve()),
        name=args.name,
        device=device,
        workers=args.workers,
        patience=args.patience,
        fraction=args.fraction,
        val=not args.no_val,
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best_weight = save_dir / "weights" / "best.pt"
    if not best_weight.exists():
        raise FileNotFoundError(f"Training finished, but best weight was not found: {best_weight}")

    export_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weight, export_path)

    print(f"Best weight: {best_weight}")
    print(f"Copied to: {export_path}")
    print("The backend will list this model as 'mask' after restart.")


if __name__ == "__main__":
    main()
