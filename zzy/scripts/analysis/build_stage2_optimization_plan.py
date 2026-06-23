from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "output" / "reports"
OUTPUT = ROOT / "output" / "stage2" / "reports"


@dataclass(frozen=True)
class ClassReport:
    folder: str
    semantic_name: str
    total: int
    wrong: int
    accuracy: float


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_class_reports(rows: list[dict[str, str]]) -> list[ClassReport]:
    reports: list[ClassReport] = []
    for row in rows:
        reports.append(
            ClassReport(
                folder=row["folder_name"],
                semantic_name=row["semantic_name"],
                total=int(row["total"]),
                wrong=int(row["wrong"]),
                accuracy=float(row["accuracy"]),
            )
        )
    return reports


def read_label_categories() -> dict[str, str]:
    labels_path = ROOT / "datasets" / "processed" / "classification" / "tsrd_semantic_labels.csv"
    if not labels_path.exists():
        return {}
    rows = read_csv(labels_path)
    return {row["folder_name"]: row.get("category", "") for row in rows if row.get("folder_name")}


def focus_reason(item: ClassReport) -> str:
    reasons: list[str] = []
    if item.accuracy < 0.85:
        reasons.append("accuracy_below_0.85")
    if item.wrong >= 4:
        reasons.append("wrong_count_ge_4")
    if item.total <= 12:
        reasons.append("small_test_count")
    return ";".join(reasons)


def recommended_action(name: str, category: str) -> str:
    if category == "warning":
        return "警告标志局部形状增强；保留颜色和方向语义；检查同类混淆样本。"
    if any(token in name for token in ["左", "右", "直行", "掉头", "转弯"]):
        return "方向类标志专项复查；避免水平翻转；优先尝试更高输入尺寸和定向增强。"
    if "限速" in name:
        return "限速数字细节增强；尝试更高输入尺寸或清晰度增强。"
    if "危险" in name or "事故" in name:
        return "补充低置信度样本检查；关注图标主体是否过小或模糊。"
    return "保留为长尾/低准确率监控类别，结合错误样本进一步判断。"


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    per_class = parse_class_reports(read_csv(REPORTS / "chinese_tsr_cls_per_class_report.csv"))
    categories = read_label_categories()
    confusion_rows = read_csv(REPORTS / "chinese_tsr_cls_confusion_pairs.csv")
    errors = read_csv(REPORTS / "chinese_tsr_cls_error_predictions.csv")
    low_conf = read_csv(REPORTS / "chinese_tsr_cls_low_confidence_predictions.csv")

    focus_classes = [
        item
        for item in per_class
        if item.accuracy < 0.85 or item.wrong >= 4
    ]
    focus_classes.sort(key=lambda item: (item.accuracy, -item.wrong, item.folder))

    focus_rows = [
        {
            "folder_name": item.folder,
            "semantic_name": item.semantic_name,
            "total": str(item.total),
            "wrong": str(item.wrong),
            "accuracy": f"{item.accuracy:.6f}",
            "category": categories.get(item.folder, ""),
            "focus_reason": focus_reason(item),
            "recommended_action": recommended_action(item.semantic_name, categories.get(item.folder, "")),
        }
        for item in focus_classes
    ]
    write_csv(
        OUTPUT / "stage2_focus_classes.csv",
        focus_rows,
        [
            "folder_name",
            "semantic_name",
            "total",
            "wrong",
            "accuracy",
            "category",
            "focus_reason",
            "recommended_action",
        ],
    )

    top_confusions = confusion_rows[:12]
    write_csv(
        OUTPUT / "stage2_top_confusions.csv",
        top_confusions,
        list(top_confusions[0].keys()) if top_confusions else [],
    )

    error_counter = Counter(row["true_semantic_name"] for row in errors)
    low_conf_counter = Counter(row["true_semantic_name"] for row in low_conf)

    md = [
        "# 第二阶段优化计划",
        "",
        "## 基线结果",
        "",
        "- 模型：YOLO11n-cls",
        "- 数据集：TSRD 58 类中国交通标志语义识别",
        "- 测试集：1994 张官方 test 图像",
        "- Top-1 Accuracy：0.912738",
        "- Top-5 Accuracy：0.984955",
        "- 错误预测：174 张",
        "",
        "## 第二阶段目标",
        "",
        "第二阶段不重新定义任务，而是在第一阶段已完成的语义识别闭环上做可验证优化。核心目标是降低相似方向类标志、弯道警示类标志和长尾小样本类别的错误率。",
        "",
        "## 重点优化类别",
        "",
        "| 类别 | 测试数 | 错误数 | 准确率 | 建议动作 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in focus_rows[:15]:
        md.append(
            f"| {row['semantic_name']} | {row['total']} | {row['wrong']} | {row['accuracy']} | {row['recommended_action']} |"
        )

    md.extend(
        [
            "",
            "## 主要混淆对",
            "",
            "| 真实语义 | 预测语义 | 次数 |",
            "|---|---|---:|",
        ]
    )
    for row in top_confusions:
        md.append(f"| {row['true_semantic_name']} | {row['pred_semantic_name']} | {row['count']} |")

    md.extend(
        [
            "",
            "## 推荐实验顺序",
            "",
            "1. 先做 `stage2_imgsz384`：提高输入尺寸，验证能否改善箭头、数字和局部形状细节。",
            "2. 再做 `stage2_focus_aug`：围绕重点类别做不破坏语义的增强或重采样。",
            "3. 最后按时间决定是否做 `stage2_yolo11s_cls`：用更强模型验证容量是否是瓶颈。",
            "",
            "## 增强边界",
            "",
            "- 不使用水平翻转或垂直翻转，因为方向就是交通标志语义的一部分。",
            "- 可使用轻微旋转、亮度对比度变化、轻微模糊、少量噪声和小尺度裁剪。",
            "- 所有实验必须和第一阶段基线在同一 test split 上比较。",
            "",
            "## 需要重点查看的错误来源",
            "",
        ]
    )
    for name, count in error_counter.most_common(10):
        md.append(f"- {name}: {count} 个错误样本")
    md.extend(["", "## 低置信度类别分布", ""])
    for name, count in low_conf_counter.most_common(10):
        md.append(f"- {name}: {count} 个低置信度样本")

    md.extend(
        [
            "",
            "## 输出文件",
            "",
            "- `output/stage2/reports/stage2_focus_classes.csv`",
            "- `output/stage2/reports/stage2_top_confusions.csv`",
        ]
    )

    (ROOT / "docs" / "第二阶段优化计划.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Focus classes: {len(focus_rows)}")
    print(f"Top confusions: {len(top_confusions)}")
    print(f"Plan: {ROOT / 'docs' / '第二阶段优化计划.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
