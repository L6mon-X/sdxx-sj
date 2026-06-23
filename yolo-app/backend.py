"""YOLO 交互式目标检测 — 后端服务 (invicible 集成版)"""
import base64
import csv
import io
import json
import logging
import os
import random
import tempfile
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# ── 修复大批量上传：覆盖 Starlette 默认的 max_files=1000 限制 ──
# 700 张图片 + 700 个标注文件 = 1400 个文件部件，远超默认上限。
# 此处将 Request.form() 的默认参数提升到 5000，同时增大单文件上限至 10MB。
import starlette.requests
_original_form = starlette.requests.Request.form

async def _patched_form(
    self,
    *,
    max_files: int | float = 5000,
    max_fields: int | float = 5000,
    max_part_size: int = 10 * 1024 * 1024,
):
    return await _original_form(
        self,
        max_files=max_files,
        max_fields=max_fields,
        max_part_size=max_part_size,
    )

starlette.requests.Request.form = _patched_form

# 日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("yolo-eval")

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

app = FastAPI(title="YOLO 多场景目标检测系统 — invicible 驱动")

# 新增：发布到 GitHub 后不能依赖 yolo-app/weights 中的本机绝对路径软链接，统一读取仓库内 invicible/weights 交付权重。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "invicible" / "weights"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
# 新增：实践数据目录已由 1 重命名为 zzy，所有 TT100K 最终模型路径统一从这里派生。
TT100K_PROJECT_DIR = PROJECT_ROOT / "zzy"
TT100K_FINAL_MODEL = (
    TT100K_PROJECT_DIR
    / "output"
    / "tt100k_semantic_longtail_aug_yolo11s960"
    / "weights"
    / "tt100k_semantic_longtail_aug_yolo11s960.pt"
)
TT100K_FINAL_EVAL_ROOT = (
    TT100K_PROJECT_DIR
    / "output"
    / "tt100k_semantic_longtail_aug_yolo11s960"
)
TT100K_FINAL_REPORT_DIR = TT100K_FINAL_EVAL_ROOT / "reports"
TT100K_FINAL_RUN_DIR = TT100K_FINAL_EVAL_ROOT / "runs" / "tt100k_semantic_longtail_aug_yolo11s960"
TT100K_FINAL_TEST_EVAL_DIR = TT100K_FINAL_EVAL_ROOT / "runs" / "tt100k_semantic_longtail_aug_yolo11s960_test_eval"
TT100K_FINAL_THRESHOLD_DIR = TT100K_FINAL_EVAL_ROOT / "predictions" / "threshold_analysis"

TRAFFIC_SIGN_MODELS = {
    "traffic_sign_3class": {
        "model_id": "traffic_sign_3class",
        "model_name": "MSA-YOLO11s (invicible)",
        "desc": "prohibitory + danger + mandatory 3类",
        "model_path": str(MODEL_DIR / "traffic_sign.pt"),
        "classes": ["prohibitory", "danger", "mandatory"],
        "class_count": 3,
        "imgsz": 768,
        "mAP50": 0.9937,
        "mAP50_95": 0.8780,
        "default_conf": 0.25,
    },
    "traffic_sign_tt100k": {
        "model_id": "traffic_sign_tt100k",
        "model_name": "YOLO11s-960 TT100K 长尾增强最终模型",
        "desc": "TT100K 201类中国交通标志细粒度检测",
        "model_path": str(TT100K_FINAL_MODEL),
        "classes": [],
        "class_count": 201,
        "imgsz": 960,
        "mAP50": 0.7682,
        "mAP50_95": 0.619679,
        "default_conf": 0.40,
    },
}

# ── 场景定义 (来自 invicible / MSA-YOLO11 训练框架) ──
# 安全帽和口罩固定模型；交通标志允许在两个模型间切换。
SCENES = {
    "helmet": {
        "name": "安全帽检测",
        "desc": "安全帽佩戴检测，head + helmet 2类",
        "model_path": str(MODEL_DIR / "helmet.pt"),
        "classes": ["head", "helmet"],
        "imgsz": 640,
        "mAP50": 0.9763,
        "mAP50_95": 0.6790,
        "model_name": "MSA-YOLO11n (invicible)",
    },
    "mask": {
        "name": "口罩检测",
        "desc": "人脸口罩佩戴检测，with_mask + without_mask 2类",
        "model_path": str(MODEL_DIR / "mask.pt"),
        "classes": ["without_mask", "with_mask"],
        "imgsz": 640,
        "mAP50": 0.9856,
        "mAP50_95": 0.7523,
        "model_name": "MSA-YOLO11n (invicible)",
    },
    "traffic_sign": {
        "name": "交通标志检测",
        "desc": "交通标志检测，可选择3类模型或TT100K 201类细粒度模型",
        "default_model_id": "traffic_sign_3class",
        "models": TRAFFIC_SIGN_MODELS,
        **TRAFFIC_SIGN_MODELS["traffic_sign_3class"],
    },
}


def resolve_scene_config(scene_id: str, model_id: str = ""):
    scene = SCENES.get(scene_id)
    if not scene:
        return None
    if scene_id != "traffic_sign":
        return {**scene, "model_id": scene_id}

    selected_id = model_id or scene["default_model_id"]
    model_cfg = scene["models"].get(selected_id)
    if not model_cfg:
        return None
    return {**scene, **model_cfg, "model_id": selected_id}


def load_scene_model(scene_id: str, model_id: str = ""):
    """加载 invicible 场景对应的 YOLO 模型"""
    if not HAS_YOLO:
        return None
    scene = resolve_scene_config(scene_id, model_id)
    if not scene:
        return None
    path = scene["model_path"]
    if os.path.exists(path):
        return YOLO(path)
    return None


# 缓存已加载的模型
_model_cache: dict[str, Any] = {}


def get_scene_model(scene_id: str, model_id: str = ""):
    scene = resolve_scene_config(scene_id, model_id)
    if not scene:
        return None
    cache_key = f"{scene_id}:{scene['model_id']}"
    if cache_key not in _model_cache:
        _model_cache[cache_key] = load_scene_model(scene_id, scene["model_id"])
    return _model_cache[cache_key]


# ── Evaluation Helpers ──

def compute_iou(box1, box2):
    """计算两个边界框的 IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-9)


def parse_yolo_label(txt_path: Path, img_w: int, img_h: int) -> list[dict]:
    """解析 YOLO 格式标注文件"""
    labels = []
    if not txt_path.exists():
        return labels
    for line in txt_path.read_text().strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        labels.append({"cls_id": cls_id, "bbox": [x1, y1, x2, y2]})
    return labels


def match_predictions(preds: list[dict], gts: list[dict], iou_thresh: float = 0.5):
    """将预测框与真实框进行匹配，返回 TP / FP / FN 统计"""
    matched_gt = set()
    tp_per_class: dict[int, int] = defaultdict(int)
    fp_per_class: dict[int, int] = defaultdict(int)
    fn_per_class: dict[int, int] = defaultdict(int)

    gt_count: dict[int, int] = defaultdict(int)
    for gt in gts:
        gt_count[gt["cls_id"]] += 1

    preds_sorted = sorted(preds, key=lambda p: p["confidence"], reverse=True)
    tp_list = []

    for pred in preds_sorted:
        cls_id = pred["cls_id"]
        best_iou = 0.0
        best_gt_idx = -1
        for j, gt in enumerate(gts):
            if j in matched_gt:
                continue
            iou = compute_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = j

        if best_iou >= iou_thresh and best_gt_idx not in matched_gt:
            if gts[best_gt_idx]["cls_id"] == cls_id:
                matched_gt.add(best_gt_idx)
                tp_per_class[cls_id] += 1
                tp_list.append((pred["confidence"], cls_id, True))
            else:
                fp_per_class[cls_id] += 1
                tp_list.append((pred["confidence"], cls_id, False))
        else:
            fp_per_class[cls_id] += 1
            tp_list.append((pred["confidence"], cls_id, False))

    for j, gt in enumerate(gts):
        if j not in matched_gt:
            fn_per_class[gt["cls_id"]] += 1

    return dict(tp_per_class), dict(fp_per_class), dict(fn_per_class), gt_count, tp_list


def compute_ap(recalls: np.ndarray, precisions: np.ndarray):
    """11-point interpolated AP"""
    if len(recalls) == 0:
        return 0.0
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        prec_at_t = precisions[recalls >= t]
        if len(prec_at_t) > 0:
            ap += np.max(prec_at_t)
    return ap / 11.0


def compute_pr_curve_data(tp_list: list, gt_count: dict[int, int], num_classes: int):
    """从 TP/FP 列表中计算 PR 曲线数据点"""
    by_class: dict[int, list] = defaultdict(list)
    for conf, cls_id, is_tp in tp_list:
        by_class[cls_id].append((conf, is_tp))

    pr_data: dict[int, dict] = {}
    for cls_id in range(num_classes):
        items = sorted(by_class.get(cls_id, []), key=lambda x: x[0], reverse=True)
        tp_cum = 0
        fp_cum = 0
        n_gt = gt_count.get(cls_id, 0)
        points = []
        for _, is_tp in items:
            if is_tp:
                tp_cum += 1
            else:
                fp_cum += 1
            recall = tp_cum / n_gt if n_gt > 0 else 0.0
            precision = tp_cum / (tp_cum + fp_cum) if (tp_cum + fp_cum) > 0 else 1.0
            points.append({"r": round(recall, 4), "p": round(precision, 4)})
        if len(points) > 50:
            step = len(points) // 50
            points = points[::step] + [points[-1]]
        pr_data[cls_id] = points

    return pr_data


def compute_eval_metrics(preds: list[dict], gts: list[dict], iou_thresh: float = 0.5):
    """综合评估：计算 mAP, Precision, Recall, F1, PR 曲线"""
    tp_pc, fp_pc, fn_pc, gt_count, tp_list = match_predictions(preds, gts, iou_thresh)

    total_tp = sum(tp_pc.values())
    total_fp = sum(fp_pc.values())
    total_fn = sum(fn_pc.values())

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    all_cls = set(list(gt_count.keys()) + list(tp_pc.keys()) + list(fp_pc.keys()))
    all_cls = sorted(all_cls)

    per_class_ap = {}
    per_class_metrics = []

    tp_by_cls: dict[int, list] = defaultdict(list)
    for conf, cls_id, is_tp in tp_list:
        tp_by_cls[cls_id].append((conf, is_tp))

    for cls_id in all_cls:
        items = sorted(tp_by_cls.get(cls_id, []), key=lambda x: x[0], reverse=True)
        n_gt = gt_count.get(cls_id, 0)
        if n_gt == 0:
            per_class_ap[cls_id] = None
            continue

        recalls, precisions = [], []
        tp_cum, fp_cum = 0, 0
        for _, is_tp in items:
            if is_tp:
                tp_cum += 1
            else:
                fp_cum += 1
            recalls.append(tp_cum / n_gt)
            precisions.append(tp_cum / (tp_cum + fp_cum))

        ap = compute_ap(np.array(recalls), np.array(precisions)) if recalls else 0.0
        per_class_ap[cls_id] = round(ap, 4)

        tp_c = tp_pc.get(cls_id, 0)
        fp_c = fp_pc.get(cls_id, 0)
        fn_c = fn_pc.get(cls_id, 0)
        p_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
        r_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
        f1_c = 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) > 0 else 0.0
        per_class_metrics.append({
            "cls_id": cls_id,
            "tp": tp_c, "fp": fp_c, "fn": fn_c,
            "precision": round(p_c, 4), "recall": round(r_c, 4),
            "f1": round(f1_c, 4), "ap50": round(ap, 4),
        })

    valid_aps = [v for v in per_class_ap.values() if v is not None]
    mAP50 = round(np.mean(valid_aps), 4) if valid_aps else 0.0

    pr_data = compute_pr_curve_data(tp_list, gt_count, max(all_cls) + 1 if all_cls else 2)

    # 混淆矩阵
    conf_matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    matched_gt_set = set()
    preds_sorted = sorted(preds, key=lambda p: p["confidence"], reverse=True)
    for pred in preds_sorted:
        best_iou = 0.0
        best_gt_idx = -1
        for j, gt in enumerate(gts):
            if j in matched_gt_set:
                continue
            iou = compute_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = j
        if best_iou >= iou_thresh and best_gt_idx not in matched_gt_set:
            matched_gt_set.add(best_gt_idx)
            gt_cls = str(gts[best_gt_idx]["cls_id"])
            pred_cls = str(pred["cls_id"])
            conf_matrix[gt_cls][pred_cls] += 1

    return {
        "mAP50": mAP50,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "total_gt": len(gts),
        "total_pred": len(preds),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "per_class": per_class_metrics,
        "confusion_matrix": {k: dict(v) for k, v in conf_matrix.items()},
        "pr_curve": {str(k): v for k, v in pr_data.items() if v},
    }


def read_csv_rows(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def file_info(path: Path) -> dict[str, Any]:
    return {
        "name": path.name,
        "path": str(path),
        "exists": path.exists(),
        "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0,
    }


def image_file_info(path: Path) -> dict[str, Any]:
    info = file_info(path)
    if path.exists():
        info["url"] = "/api/tt100k/final-eval/file?path=" + quote(str(path), safe="")
    return info


# ── API Endpoints ──

@app.get("/api/scenes")
def list_scenes():
    """返回可用检测场景列表（invicible 模型）"""
    scene_items = []
    for scene_id, scene_def in SCENES.items():
        scene = resolve_scene_config(scene_id)
        item = {
            "id": scene_id,
            "name": scene["name"],
            "desc": scene_def["desc"],
            "classes": scene["classes"],
            "class_count": scene.get("class_count", len(scene["classes"])),
            "mAP50": scene["mAP50"],
            "mAP50_95": scene["mAP50_95"],
            "model_id": scene["model_id"],
            "model_name": scene["model_name"],
        }
        if scene_id == "traffic_sign":
            item["default_model_id"] = scene_def["default_model_id"]
            item["selectable_models"] = [
                {
                    "model_id": m["model_id"],
                    "model_name": m["model_name"],
                    "desc": m["desc"],
                    "classes": m["classes"],
                    "class_count": m.get("class_count", len(m["classes"])),
                    "imgsz": m["imgsz"],
                    "mAP50": m["mAP50"],
                    "mAP50_95": m["mAP50_95"],
                    "default_conf": m["default_conf"],
                }
                for m in scene_def["models"].values()
            ]
        scene_items.append(item)
    return JSONResponse(scene_items)


@app.get("/api/models")
def list_models():
    """兼容旧接口：重定向到场景列表"""
    return list_scenes()


@app.get("/api/tt100k/final-eval/file")
def tt100k_final_eval_file(path: str):
    """新增：只允许读取 TT100K 最终评估目录内的报告/图片文件。"""
    requested = Path(path).resolve()
    allowed_roots = [
        TT100K_FINAL_REPORT_DIR.resolve(),
        TT100K_FINAL_RUN_DIR.resolve(),
        TT100K_FINAL_TEST_EVAL_DIR.resolve(),
        TT100K_FINAL_THRESHOLD_DIR.resolve(),
    ]
    if not any(str(requested).startswith(str(root)) for root in allowed_roots):
        return JSONResponse({"error": "文件不在允许的 TT100K 评估目录内"}, status_code=403)
    if not requested.exists() or not requested.is_file():
        return JSONResponse({"error": "文件不存在"}, status_code=404)
    return FileResponse(requested)


@app.get("/api/tt100k/final-eval")
def tt100k_final_eval():
    """新增：读取 YOLO11s-960 TT100K 长尾增强最终模型的离线评估结果。"""
    metrics_path = TT100K_FINAL_REPORT_DIR / "tt100k_semantic_test_metrics.json"
    per_class_path = TT100K_FINAL_REPORT_DIR / "tt100k_semantic_test_per_class.csv"
    threshold_path = TT100K_FINAL_THRESHOLD_DIR / "threshold_metrics.csv"

    if not metrics_path.exists():
        return JSONResponse({"error": f"未找到 TT100K 评估指标文件: {metrics_path}"}, status_code=404)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    per_class_rows = read_csv_rows(per_class_path)
    threshold_rows = read_csv_rows(threshold_path)
    best_threshold = max(
        threshold_rows,
        key=lambda row: float(row.get("f1") or 0),
        default={},
    )

    per_class = []
    class_count: dict[str, int] = {}
    for row in per_class_rows:
        cls_id = int(row.get("class_id") or 0)
        class_name = row.get("class_name") or f"class_{cls_id}"
        test_instances = int(float(row.get("test_instances") or 0))
        class_count[class_name] = test_instances
        precision = float(row.get("precision") or 0)
        recall = float(row.get("recall") or 0)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        per_class.append({
            "cls_id": cls_id,
            "class_name": class_name,
            "tp": "",
            "fp": "",
            "fn": "",
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "ap50": round(float(row.get("map50") or 0), 4),
        })

    curve_images = [
        image_file_info(TT100K_FINAL_TEST_EVAL_DIR / name)
        for name in ["BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png"]
    ]
    matrix_images = [
        image_file_info(TT100K_FINAL_TEST_EVAL_DIR / name)
        for name in ["confusion_matrix.png", "confusion_matrix_normalized.png"]
    ]
    visual_images = [
        image_file_info(TT100K_FINAL_TEST_EVAL_DIR / name)
        for name in ["val_batch0_pred.jpg", "val_batch1_pred.jpg", "val_batch2_pred.jpg"]
    ]

    per_image = [
        {
            "filename": item["name"],
            "detection_count": "离线评估图",
            "infer_time_ms": "",
            "result_image": item.get("url"),
            "offline_artifact": True,
        }
        for item in visual_images
        if item["exists"]
    ]

    precision = float(metrics.get("precision") or 0)
    recall = float(metrics.get("recall") or 0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    map50 = float(metrics.get("map50") or metrics.get("mAP50") or 0)
    map50_95 = float(metrics.get("map50_95") or metrics.get("mAP50_95") or 0)
    image_count = int(float(metrics.get("images") or 0))

    model_result = {
        "scene_id": "traffic_sign",
        "model_id": "traffic_sign_tt100k",
        "model_name": "YOLO11s-960 TT100K 长尾增强最终模型",
        "scene_name": "交通标志检测",
        "total_detections": int(float(best_threshold.get("pred_boxes") or 0)),
        "total_images": image_count,
        "avg_infer_time_ms": 0,
        "total_infer_time_ms": 0,
        "class_count": dict(sorted(class_count.items(), key=lambda x: -x[1])),
        "classes_detected": [row["class_name"] for row in per_class if class_count.get(row["class_name"], 0) > 0],
        "per_image": per_image,
        "visualized_images": len(per_image),
        "metrics": {
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "total_gt": int(float(best_threshold.get("gt_boxes") or 0)),
            "total_pred": int(float(best_threshold.get("pred_boxes") or 0)),
            "total_tp": int(float(best_threshold.get("tp") or 0)),
            "total_fp": int(float(best_threshold.get("fp") or 0)),
            "total_fn": int(float(best_threshold.get("fn") or 0)),
            "per_class": per_class,
            "confusion_matrix": {},
            "pr_curve": {},
        },
        "offline_artifacts": {
            "reports_dir": str(TT100K_FINAL_REPORT_DIR),
            "core_metrics": [
                file_info(metrics_path),
                file_info(TT100K_FINAL_REPORT_DIR / "tt100k_semantic_test_summary.md"),
                file_info(per_class_path),
            ],
            "train_val_curves_dir": str(TT100K_FINAL_RUN_DIR),
            "test_eval_dir": str(TT100K_FINAL_TEST_EVAL_DIR),
            "threshold_dir": str(TT100K_FINAL_THRESHOLD_DIR),
            "curve_images": curve_images,
            "matrix_images": matrix_images,
            "threshold_files": [
                file_info(threshold_path),
                file_info(TT100K_FINAL_THRESHOLD_DIR / "threshold_visualization_summary.md"),
                file_info(TT100K_FINAL_THRESHOLD_DIR / "selected_visualization_samples.csv"),
                file_info(TT100K_FINAL_THRESHOLD_DIR / "per_image_eval_at_recommended_threshold.csv"),
            ],
            "best_threshold": best_threshold,
        },
    }

    comparison = {
        "labels_provided": True,
        "labels_received": image_count,
        "labels_matched": image_count,
        "image_count": image_count,
        "scene_id": "traffic_sign",
        "model_id": "traffic_sign_tt100k",
        "scene_name": "交通标志检测",
        "source": "TT100K 最终模型离线评估结果",
        "models": [{
            "model_id": model_result["model_id"],
            "model_name": model_result["model_name"],
            "total_detections": model_result["total_detections"],
            "avg_infer_time_ms": model_result["avg_infer_time_ms"],
            "classes_detected": len(model_result["classes_detected"]),
            "mAP50": model_result["metrics"]["mAP50"],
            "precision": model_result["metrics"]["precision"],
            "recall": model_result["metrics"]["recall"],
            "f1": model_result["metrics"]["f1"],
        }],
    }

    return JSONResponse({
        "comparison": comparison,
        "model_results": [model_result],
    })


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    scene_id: str = Form("mask"),
    model_id: str = Form(""),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
):
    """执行目标检测 — 按场景加载 invicible 模型"""
    if not HAS_YOLO:
        return JSONResponse({"error": "ultralytics 未安装，请运行: pip install ultralytics"}, status_code=500)

    scene = resolve_scene_config(scene_id, model_id)
    if not scene:
        if scene_id == "traffic_sign":
            return JSONResponse(
                {"error": f"未知交通标志模型: {model_id}，可选: {list(TRAFFIC_SIGN_MODELS.keys())}"},
                status_code=400,
            )
        return JSONResponse({"error": f"未知场景: {scene_id}，可选: {list(SCENES.keys())}"}, status_code=400)

    model = get_scene_model(scene_id, scene["model_id"])
    if model is None:
        return JSONResponse(
            {"error": f"场景 {scene['name']} 的模型权重未找到: {scene['model_path']}"},
            status_code=400,
        )

    # 读取上传图片
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "无法解析图片，请上传 JPG/PNG 格式"}, status_code=400)

    # inference
    t0 = time.time()
    results = model(img, conf=conf, iou=iou, imgsz=scene["imgsz"], verbose=False)
    infer_time = (time.time() - t0) * 1000

    result = results[0]
    boxes_data = []
    class_count: dict[str, int] = {}
    class_names = scene["classes"]

    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            # 使用 invicible 场景的类别名
            name = class_names[cls_id] if cls_id < len(class_names) else result.names.get(cls_id, str(cls_id))

            boxes_data.append({
                "x1": round(x1, 1), "y1": round(y1, 1),
                "x2": round(x2, 1), "y2": round(y2, 1),
                "class": name, "cls_id": cls_id,
                "confidence": round(score, 3),
            })
            class_count[name] = class_count.get(name, 0) + 1

    # 绘制结果图
    plotted = result.plot()
    _, buf = cv2.imencode(".jpg", plotted, [cv2.IMWRITE_JPEG_QUALITY, 90])

    return JSONResponse({
        "scene_id": scene_id,
        "model_id": scene["model_id"],
        "model_name": scene["model_name"],
        "scene_name": scene["name"],
        "detections": boxes_data,
        "class_count": class_count,
        "total": len(boxes_data),
        "infer_time_ms": round(infer_time, 1),
        "image_size": {"width": img.shape[1], "height": img.shape[0]},
        "result_image": f"data:image/jpeg;base64,{base64.b64encode(buf).decode()}",
    })


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    scene_id: str = Form("mask"),
    model_id: str = Form(""),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
):
    """执行目标检测，返回标注后的图片"""
    if not HAS_YOLO:
        return JSONResponse({"error": "ultralytics 未安装"}, status_code=500)

    scene = resolve_scene_config(scene_id, model_id)
    if not scene:
        return JSONResponse({"error": f"未知场景"}, status_code=400)

    model = get_scene_model(scene_id, scene["model_id"])
    if model is None:
        return JSONResponse({"error": "模型不存在"}, status_code=400)

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model(img, conf=conf, iou=iou, imgsz=scene["imgsz"], verbose=False)
    plotted = results[0].plot()
    _, buf = cv2.imencode(".jpg", plotted, [cv2.IMWRITE_JPEG_QUALITY, 90])

    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/jpeg")


@app.get("/api/reload-mtime")
def reload_mtime():
    """返回 index.html 的修改时间，前端轮询用于热重载"""
    html_path = Path(__file__).parent / "index.html"
    return JSONResponse({"mtime": html_path.stat().st_mtime if html_path.exists() else 0})


@app.get("/")
def index():
    html = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.post("/api/evaluate/full")
async def evaluate_full(
    images: list[UploadFile] = File(...),
    labels: list[UploadFile] = File(default=[]),
    scene_id: str = Form("mask"),
    model_id: str = Form(""),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    visual_limit: int = Form(12),
):
    """
    完整模型评估接口（invicible 场景版）：
    - 对指定场景使用其固定 invicible 模型进行评估
    - 上传多张测试图片 + 对应 YOLO 格式标注文件
    - 返回量化指标、图表数据、可视化图片
    """
    if not HAS_YOLO:
        return JSONResponse({"error": "ultralytics 未安装"}, status_code=500)

    scene = resolve_scene_config(scene_id, model_id)
    if not scene:
        if scene_id == "traffic_sign":
            return JSONResponse(
                {"error": f"未知交通标志模型: {model_id}，可选: {list(TRAFFIC_SIGN_MODELS.keys())}"},
                status_code=400,
            )
        return JSONResponse({"error": f"未知场景: {scene_id}"}, status_code=400)

    if not images:
        return JSONResponse({"error": "请至少上传一张测试图片"}, status_code=400)

    visual_limit = max(0, min(int(visual_limit), 24))

    model = get_scene_model(scene_id, scene["model_id"])
    if model is None:
        return JSONResponse({"error": f"模型加载失败"}, status_code=400)

    class_names = scene["classes"]

    tmp = Path(tempfile.mkdtemp())
    try:
        img_dir = tmp / "images"
        img_dir.mkdir()
        saved_images: list[dict] = []
        for f in images:
            if not f.filename:
                continue
            data = await f.read()
            dest = img_dir / f.filename
            dest.write_bytes(data)
            np_arr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is not None:
                saved_images.append({
                    "filename": f.filename,
                    "path": str(dest),
                    "width": img.shape[1],
                    "height": img.shape[0],
                })

        if not saved_images:
            return JSONResponse({"error": "无法解析上传的图片"}, status_code=400)

        has_labels = len(labels) > 0
        label_dir = tmp / "labels"
        label_dir.mkdir()
        gt_map: dict[str, list[dict]] = defaultdict(list)

        logger.info(f"[eval] 收到 {len(labels)} 个标注文件, 图片 {len(saved_images)} 张")

        for f in labels:
            if not f.filename:
                continue
            dest = label_dir / f.filename
            dest.write_bytes(await f.read())

        matched_label_count = 0
        unmatched_images: list[str] = []
        for simg in saved_images:
            stem = Path(simg["filename"]).stem
            label_path = label_dir / f"{stem}.txt"
            if label_path.exists():
                gts = parse_yolo_label(label_path, simg["width"], simg["height"])
                gt_map[simg["filename"]] = gts
                matched_label_count += 1
            else:
                gt_map[simg["filename"]] = []
                unmatched_images.append(simg["filename"])

        logger.info(f"[eval] 标注-图片匹配: {matched_label_count}/{len(saved_images)}")
        if unmatched_images:
            logger.warning(
                f"[eval] {len(unmatched_images)} 张图片未找到对应标注, "
                f"前5个: {unmatched_images[:5]}"
            )

        all_preds: list[dict] = []
        all_gts: list[dict] = []
        total_infer_ms = 0.0
        per_image: list[dict] = []
        # 新增：大批量评估时随机抽取少量图片生成可视化，避免固定展示前 8 张。
        visual_indices = set(random.sample(
            range(len(saved_images)),
            min(visual_limit, len(saved_images)),
        )) if visual_limit else set()

        for img_idx, simg in enumerate(saved_images):
            img_data = Path(simg["path"]).read_bytes()
            np_arr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                continue

            t0 = time.time()
            res = model(img, conf=conf, iou=iou, imgsz=scene["imgsz"], verbose=False)
            infer_ms = (time.time() - t0) * 1000
            total_infer_ms += infer_ms

            r = res[0]
            img_preds = []
            if r.boxes is not None:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    score = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    bbox = [x1, y1, x2, y2]
                    name = class_names[cls_id] if cls_id < len(class_names) else r.names.get(cls_id, str(cls_id))

                    pred_entry = {
                        "cls_id": cls_id,
                        "class_name": name,
                        "confidence": round(score, 3),
                        "bbox": [round(v, 1) for v in bbox],
                    }
                    img_preds.append(pred_entry)
                    all_preds.append(pred_entry)

            image_result = {
                "filename": simg["filename"],
                "detection_count": len(img_preds),
                "infer_time_ms": round(infer_ms, 1),
            }
            if img_idx in visual_indices:
                plotted = r.plot()
                _, buf = cv2.imencode(".jpg", plotted, [cv2.IMWRITE_JPEG_QUALITY, 78])
                det_img_b64 = base64.b64encode(buf).decode()
                image_result["result_image"] = f"data:image/jpeg;base64,{det_img_b64}"
                image_result["visualized"] = True
            per_image.append(image_result)

            gts_for_img = gt_map.get(simg["filename"], [])
            all_gts.extend(gts_for_img)

        # 计算评价指标
        eval_metrics = None
        if has_labels and all_gts:
            eval_metrics = compute_eval_metrics(all_preds, all_gts, iou_thresh=0.5)
            eval_metrics["eval_images"] = len(saved_images)
            eval_metrics["eval_note"] = f"基于 {len(all_gts)} 个标注框在 {len(saved_images)} 张图片上评估"
        elif not has_labels:
            eval_metrics = {
                "mAP50": None, "precision": None, "recall": None, "f1": None,
                "eval_note": "未上传标注文件，无法计算定量指标。请上传 YOLO 格式的 .txt 标注文件。",
                "per_class": [], "confusion_matrix": {}, "pr_curve": {},
            }

        class_count: dict[str, int] = defaultdict(int)
        for p in all_preds:
            class_count[p["class_name"]] += 1

        # 诊断：收集标注和预测的类别 ID，帮助排查指标全 0% 问题
        label_cls_ids = sorted(set(gt["cls_id"] for gt in all_gts)) if all_gts else []
        pred_cls_ids = sorted(set(p["cls_id"] for p in all_preds)) if all_preds else []
        overlap = len(set(label_cls_ids) & set(pred_cls_ids)) if all_gts and all_preds else 0
        cls_id_diag = {
            "label_class_ids": label_cls_ids[:50],
            "pred_class_ids": pred_cls_ids[:50],
            "label_class_count": len(label_cls_ids),
            "pred_class_count": len(pred_cls_ids),
            "overlap_count": overlap,
        }
        if all_gts and all_preds and overlap == 0:
            cls_id_diag["warning"] = (
                f"标注类别ID与模型输出类别ID完全不重叠！"
                f"标注ID范围: {label_cls_ids[:10]}…"
                f"，模型输出ID范围: {pred_cls_ids[:10]}…"
            )

        model_result = {
            "scene_id": scene_id,
            "model_id": scene["model_id"],
            "model_name": scene["model_name"],
            "scene_name": scene["name"],
            "total_detections": len(all_preds),
            "total_images": len(saved_images),
            "avg_infer_time_ms": round(total_infer_ms / len(saved_images), 1),
            "total_infer_time_ms": round(total_infer_ms, 1),
            "class_count": dict(sorted(class_count.items(), key=lambda x: -x[1])),
            "classes_detected": sorted(set(p["class_name"] for p in all_preds)),
            "per_image": per_image,
            "visualized_images": min(visual_limit, len(per_image)),
            "metrics": eval_metrics,
            "cls_id_diag": cls_id_diag,
        }

        comparison = {
            "labels_provided": has_labels,
            "labels_received": len(labels),
            "labels_matched": matched_label_count,
            "image_count": len(saved_images),
            "scene_id": scene_id,
            "model_id": scene["model_id"],
            "scene_name": scene["name"],
            "models": [{
                "model_id": model_result["model_id"],
                "model_name": model_result["model_name"],
                "total_detections": model_result["total_detections"],
                "avg_infer_time_ms": model_result["avg_infer_time_ms"],
                "classes_detected": len(model_result["classes_detected"]),
                "mAP50": eval_metrics.get("mAP50") if eval_metrics else None,
                "precision": eval_metrics.get("precision") if eval_metrics else None,
                "recall": eval_metrics.get("recall") if eval_metrics else None,
                "f1": eval_metrics.get("f1") if eval_metrics else None,
            }],
        }

        return JSONResponse({
            "comparison": comparison,
            "model_results": [model_result],
        })

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/api/evaluate/visual-sample")
async def evaluation_visual_sample(
    images: list[UploadFile] = File(...),
    scene_id: str = Form("helmet"),
    model_id: str = Form(""),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    visual_limit: int = Form(8),
):
    """新增：仅对随机抽样图片生成可视化结果，用于前端“换一批”。"""
    if not HAS_YOLO:
        return JSONResponse({"error": "ultralytics 未安装"}, status_code=500)

    scene = resolve_scene_config(scene_id, model_id)
    if not scene:
        return JSONResponse({"error": f"未知场景或模型: {scene_id}/{model_id}"}, status_code=400)

    if not images:
        return JSONResponse({"error": "请至少提供一张图片"}, status_code=400)

    visual_limit = max(1, min(int(visual_limit), 24))
    sampled_files = random.sample(images, min(visual_limit, len(images)))
    model = get_scene_model(scene_id, scene["model_id"])
    if model is None:
        return JSONResponse({"error": "模型加载失败"}, status_code=400)

    per_image: list[dict] = []
    for f in sampled_files:
        data = await f.read()
        np_arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            continue

        t0 = time.time()
        res = model(img, conf=conf, iou=iou, imgsz=scene["imgsz"], verbose=False)
        infer_ms = (time.time() - t0) * 1000

        r = res[0]
        detection_count = 0
        if r.boxes is not None:
            detection_count = len(r.boxes)

        plotted = r.plot()
        _, buf = cv2.imencode(".jpg", plotted, [cv2.IMWRITE_JPEG_QUALITY, 78])
        det_img_b64 = base64.b64encode(buf).decode()
        per_image.append({
            "filename": f.filename,
            "detection_count": detection_count,
            "infer_time_ms": round(infer_ms, 1),
            "result_image": f"data:image/jpeg;base64,{det_img_b64}",
            "visualized": True,
        })

    return JSONResponse({
        "model_id": scene["model_id"],
        "model_name": scene["model_name"],
        "per_image": per_image,
    })


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "yolo_available": HAS_YOLO,
        "scenes": list(SCENES.keys()),
        "framework": "invicible (MSA-YOLO11)",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8060)
