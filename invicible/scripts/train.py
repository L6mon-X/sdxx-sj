#!/usr/bin/env python3
"""
MSA-YOLO11 训练脚本
Multi-Scenario Adaptive YOLO11 Training Framework
最高指令来源: www 需求文档

用法:
    # 安全帽检测 (www 六: 第一轮命令)
    python scripts/train.py --data ./datasets/helmet/helmet.yaml --epochs 80 --name helmet_yolo11n

    # 口罩检测
    python scripts/train.py --data ./datasets/mask/mask.yaml --epochs 80 --name mask_yolo11n

    # 交通标志检测 (增强版, imgsz=768)
    python scripts/train.py --data ./datasets/traffic_sign/traffic_sign.yaml \
        --imgsz 768 --epochs 100 --name traffic_sign_aug_yolo11n

    # 从配置文件加载任务
    python scripts/train.py --config configs/experiments.yaml --task helmet_yolo11n
"""

import argparse
import yaml
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="MSA-YOLO11 训练")

    # 基本参数
    parser.add_argument("--model", type=str, default="yolo11n",
                        choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l"],
                        help="YOLO11 模型版本 (www: 仅 YOLO11)")
    parser.add_argument("--data", type=str, required=False,
                        help="数据集 yaml 路径")
    parser.add_argument("--name", type=str, default=None,
                        help="实验名称 (默认自动生成)")

    # 训练参数 (www 六: 统一原则)
    parser.add_argument("--epochs", type=int, default=80, help="训练轮数 (www: helmet/mask=80, traffic_sign=100)")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸 (www: helmet/mask=640, traffic_sign=768)")
    parser.add_argument("--batch", type=int, default=16, help="Batch Size (显存不足改为 8)")
    parser.add_argument("--lr", type=float, default=0.001, help="初始学习率")
    parser.add_argument("--optimizer", type=str, default="AdamW",
                        choices=["AdamW", "SGD", "Adam"], help="优化器")
    parser.add_argument("--weight_decay", type=float, default=0.0005, help="权重衰减")
    parser.add_argument("--momentum", type=float, default=0.937, help="SGD momentum")
    parser.add_argument("--warmup_epochs", type=int, default=3, help="预热轮数")

    # 增强 & 正则化
    parser.add_argument("--no_augment", action="store_true",
                        help="关闭数据增强")
    parser.add_argument("--cos_lr", action="store_true", default=True,
                        help="使用 Cosine LR scheduler")
    parser.add_argument("--close_mosaic", type=int, default=10,
                        help="最后 N 轮关闭 Mosaic 增强")
    parser.add_argument("--patience", type=int, default=10,
                        help="早停等待轮数")

    # www: 全部使用 YOLO11 预训练权重, 不做 scratch 训练
    parser.add_argument("--weights", type=str, default=None,
                        help="指定权重文件路径 (覆盖默认预训练 yolo11n.pt)")

    # 系统
    parser.add_argument("--device", type=str, default="0",
                        help="设备: 0,1,2,... 或 cpu")
    parser.add_argument("--workers", type=int, default=4,
                        help="DataLoader 进程数")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (www: 固定保证可复现)")

    # 从配置文件加载任务 (www 任务配置)
    parser.add_argument("--config", type=str, default=None,
                        help="实验配置文件 (configs/experiments.yaml)")
    parser.add_argument("--task", type=str, default=None,
                        help="要运行的任务名称 (如 helmet_yolo11n)")

    # 保存
    parser.add_argument("--project", type=str,
                        default=str(Path(__file__).resolve().parent.parent / "train_framework" / "runs"),
                        help="训练输出根目录")
    parser.add_argument("--save_period", type=int, default=10,
                        help="每 N 轮保存一次检查点")
    parser.add_argument("--val_period", type=int, default=1,
                        help="每 N 轮验证一次")

    return parser.parse_args()


def train_single(args, extra_overrides=None):
    """单次训练任务 (www: YOLO11 迁移学习)"""

    # 检查设备
    device = args.device
    if device.isdigit():
        if not torch.cuda.is_available():
            print("⚠ CUDA 不可用，回退到 CPU")
            device = "cpu"
        elif int(device) >= torch.cuda.device_count():
            print(f"⚠ GPU {device} 不存在，使用 GPU 0")
            device = "0"

    if device != "cpu":
        gpu_name = torch.cuda.get_device_name(int(device))
        gpu_mem = torch.cuda.get_device_properties(int(device)).total_memory / 1024**3
        print(f"🖥 使用设备: GPU {device} ({gpu_name}, {gpu_mem:.1f} GB)")
    else:
        print("🖥 使用设备: CPU")

    # 确定实验名称
    exp_name = args.name or f"{Path(args.data).parent.name}_yolo11n"

    # 检查是否有中断的检查点可以续训
    last_pt = Path(args.project) / exp_name / "weights" / "last.pt"
    is_resume = last_pt.exists()

    if is_resume:
        print(f"📦 发现检查点，续训: {last_pt}")
        model = YOLO(str(last_pt))
    elif args.weights:
        print(f"📦 从指定权重加载: {args.weights}")
        model = YOLO(args.weights)
    else:
        model_weights = f"{args.model}.pt"
        print(f"📦 加载 YOLO11 预训练权重: {model_weights}")
        model = YOLO(model_weights)

    # 训练参数 (www: 统一原则)
    train_args = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "amp": False,               # 禁用 AMP 检查避免下载阻塞
        "lr0": args.lr,
        "optimizer": args.optimizer,
        "weight_decay": args.weight_decay,
        "momentum": args.momentum,
        "warmup_epochs": args.warmup_epochs,
        "cos_lr": args.cos_lr,
        "close_mosaic": args.close_mosaic,
        "patience": args.patience,
        "augment": not args.no_augment,
        "device": device,
        "workers": args.workers,
        "seed": args.seed,
        "project": args.project,
        "name": exp_name,
        "exist_ok": True,
        "pretrained": True,           # www: 固定使用预训练
        "verbose": True,
        "save": True,
        "save_period": args.save_period,
        "val": True,
        "plots": True,
        "resume": is_resume,           # 中断后自动从 last.pt 续训
    }

    # WSL2 稳定性: 临时文件放主硬盘，避免 /tmp tmpfs 爆满
    import os as _os
    _os.environ.setdefault("TMPDIR", "/home/xxrcareful/tmp")
    _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if extra_overrides:
        train_args.update(extra_overrides)

    print(f"\n{'='*60}")
    print(f"🚀 MSA-YOLO11 开始训练: {exp_name}")
    print(f"   模型: {args.model} | 数据集: {args.data}")
    print(f"   Epochs: {args.epochs} | Batch: {args.batch} | LR: {args.lr}")
    print(f"   Img Size: {args.imgsz} | Seed: {args.seed}")
    print(f"   预训练: YOLO11 ✓ (迁移学习)")
    print(f"{'='*60}\n")

    start_time = time.time()
    results = model.train(**train_args)
    elapsed = time.time() - start_time

    best_weight = Path(args.project) / exp_name / "weights" / "best.pt"
    last_weight = Path(args.project) / exp_name / "weights" / "last.pt"

    print(f"\n✅ 训练完成! 耗时: {elapsed/60:.1f} 分钟")
    print(f"   最佳模型: {best_weight}")
    print(f"   最终模型: {last_weight}")

    return results


def load_config(path):
    """加载 YAML 配置文件"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_task(config_path, task_name, base_args):
    """运行单个训练任务 (www 风格)"""
    config = load_config(config_path)

    if task_name not in config.get("tasks", {}):
        print(f"❌ 任务 '{task_name}' 不存在于配置文件中!")
        print(f"   可用任务: {list(config['tasks'].keys())}")
        sys.exit(1)

    task_config = config["tasks"][task_name]
    print(f"\n📋 任务: {task_name}")
    print(f"   描述: {task_config['description']}")

    # 从配置解析参数
    dataset_key = task_config["dataset"]
    model_key = task_config["model"]

    if dataset_key not in config.get("datasets", {}):
        print(f"❌ 数据集 '{dataset_key}' 未定义!")
        sys.exit(1)
    if model_key not in config.get("models", {}):
        print(f"❌ 模型 '{model_key}' 未定义!")
        sys.exit(1)

    # 构建运行参数
    run_args = argparse.Namespace(**vars(base_args))
    run_args.model = model_key
    run_args.data = config["datasets"][dataset_key]["yaml"]
    run_args.epochs = task_config.get("epochs", 80)
    run_args.imgsz = task_config.get("imgsz", 640)
    run_args.batch = task_config.get("batch", 16)
    run_args.name = task_config.get("name", task_name)

    return train_single(run_args)


def main():
    args = parse_args()

    # 显示系统信息
    print(f"MSA-YOLO11: Multi-Scenario Adaptive YOLO11 Training Framework")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Count: {torch.cuda.device_count()}")

    # 从配置文件加载任务模式
    if args.config and args.task:
        run_task(args.config, args.task, args)
        return

    # 单次训练模式
    if not args.data:
        print("❌ 请指定数据集: --data <dataset.yaml>")
        print("   或使用 --config + --task 运行配置任务")
        print("\n   示例:")
        print("   python scripts/train.py --data ./datasets/helmet/helmet.yaml --epochs 80 --name helmet_yolo11n")
        print("   python scripts/train.py --config configs/experiments.yaml --task helmet_yolo11n")
        sys.exit(1)

    train_single(args)


if __name__ == "__main__":
    main()
