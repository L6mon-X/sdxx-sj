from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
BASELINE_PER_CLASS = ROOT / "output" / "tt100k_semantic" / "reports" / "tt100k_semantic_test_per_class.csv"
LONGTAIL_PER_CLASS = (
    ROOT / "output" / "tt100k_semantic_longtail_aug" / "reports" / "tt100k_semantic_test_per_class.csv"
)
OUTPUT_DIR = ROOT / "output" / "comparisons" / "tt100k_longtail_vs_baseline"
ORIGINAL_TRAIN_LABELS = ROOT / "datasets" / "processed" / "detection" / "labels" / "train"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def original_train_counts(nc: int) -> dict[int, int]:
    counts = {class_id: 0 for class_id in range(nc)}
    for label_file in ORIGINAL_TRAIN_LABELS.glob("*.txt"):
        with label_file.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                class_id = int(float(stripped.split()[0]))
                if 0 <= class_id < nc:
                    counts[class_id] += 1
    return counts


def frequency_group(count: int) -> str:
    if count == 0:
        return "0"
    if count <= 4:
        return "1-4"
    if count <= 19:
        return "5-19"
    if count <= 49:
        return "20-49"
    return ">=50"


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    baseline = {int(row["class_id"]): row for row in read_csv(BASELINE_PER_CLASS)}
    longtail = {int(row["class_id"]): row for row in read_csv(LONGTAIL_PER_CLASS)}
    nc = max(max(baseline), max(longtail)) + 1
    train_counts = original_train_counts(nc)

    per_class_rows: list[dict[str, Any]] = []
    for class_id in range(nc):
        base = baseline[class_id]
        long = longtail[class_id]
        train_count = train_counts.get(class_id, 0)
        test_instances = int(base["test_instances"])
        row = {
            "class_id": class_id,
            "class_name": base["class_name"],
            "train_boxes_original": train_count,
            "frequency_group": frequency_group(train_count),
            "test_instances": test_instances,
            "baseline_precision": base["precision"],
            "baseline_recall": base["recall"],
            "baseline_map50": base["map50"],
            "baseline_map50_95": base["map50_95"],
            "longtail_precision": long["precision"],
            "longtail_recall": long["recall"],
            "longtail_map50": long["map50"],
            "longtail_map50_95": long["map50_95"],
            "delta_precision": f"{float(long['precision']) - float(base['precision']):.6f}",
            "delta_recall": f"{float(long['recall']) - float(base['recall']):.6f}",
            "delta_map50": f"{float(long['map50']) - float(base['map50']):.6f}",
            "delta_map50_95": f"{float(long['map50_95']) - float(base['map50_95']):.6f}",
        }
        per_class_rows.append(row)

    write_csv(
        OUTPUT_DIR / "tt100k_longtail_per_class_delta.csv",
        per_class_rows,
        [
            "class_id",
            "class_name",
            "train_boxes_original",
            "frequency_group",
            "test_instances",
            "baseline_precision",
            "baseline_recall",
            "baseline_map50",
            "baseline_map50_95",
            "longtail_precision",
            "longtail_recall",
            "longtail_map50",
            "longtail_map50_95",
            "delta_precision",
            "delta_recall",
            "delta_map50",
            "delta_map50_95",
        ],
    )

    group_rows: list[dict[str, Any]] = []
    for group in ["0", "1-4", "5-19", "20-49", ">=50"]:
        items = [row for row in per_class_rows if row["frequency_group"] == group and int(row["test_instances"]) > 0]
        group_rows.append(
            {
                "frequency_group": group,
                "classes_with_test_instances": len(items),
                "test_instances": sum(int(row["test_instances"]) for row in items),
                "baseline_precision_macro": f"{mean([float(row['baseline_precision']) for row in items]):.6f}",
                "baseline_recall_macro": f"{mean([float(row['baseline_recall']) for row in items]):.6f}",
                "baseline_map50_macro": f"{mean([float(row['baseline_map50']) for row in items]):.6f}",
                "baseline_map50_95_macro": f"{mean([float(row['baseline_map50_95']) for row in items]):.6f}",
                "longtail_precision_macro": f"{mean([float(row['longtail_precision']) for row in items]):.6f}",
                "longtail_recall_macro": f"{mean([float(row['longtail_recall']) for row in items]):.6f}",
                "longtail_map50_macro": f"{mean([float(row['longtail_map50']) for row in items]):.6f}",
                "longtail_map50_95_macro": f"{mean([float(row['longtail_map50_95']) for row in items]):.6f}",
                "delta_precision_macro": f"{mean([float(row['delta_precision']) for row in items]):.6f}",
                "delta_recall_macro": f"{mean([float(row['delta_recall']) for row in items]):.6f}",
                "delta_map50_macro": f"{mean([float(row['delta_map50']) for row in items]):.6f}",
                "delta_map50_95_macro": f"{mean([float(row['delta_map50_95']) for row in items]):.6f}",
                "classes_recall_improved": sum(float(row["delta_recall"]) > 0 for row in items),
                "classes_map50_improved": sum(float(row["delta_map50"]) > 0 for row in items),
                "classes_map50_95_improved": sum(float(row["delta_map50_95"]) > 0 for row in items),
            }
        )

    write_csv(
        OUTPUT_DIR / "tt100k_longtail_group_delta.csv",
        group_rows,
        [
            "frequency_group",
            "classes_with_test_instances",
            "test_instances",
            "baseline_precision_macro",
            "baseline_recall_macro",
            "baseline_map50_macro",
            "baseline_map50_95_macro",
            "longtail_precision_macro",
            "longtail_recall_macro",
            "longtail_map50_macro",
            "longtail_map50_95_macro",
            "delta_precision_macro",
            "delta_recall_macro",
            "delta_map50_macro",
            "delta_map50_95_macro",
            "classes_recall_improved",
            "classes_map50_improved",
            "classes_map50_95_improved",
        ],
    )

    print(f"Per-class delta: {OUTPUT_DIR / 'tt100k_longtail_per_class_delta.csv'}")
    print(f"Group delta: {OUTPUT_DIR / 'tt100k_longtail_group_delta.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
