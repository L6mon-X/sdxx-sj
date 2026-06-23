from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = ROOT / "datasets" / "raw" / "TT100K" / "tt100k_2021"
DEFAULT_OUTPUT = ROOT / "datasets" / "processed" / "detection" / "tt100k_class_mapping.csv"


# Conservative, code-pattern-based hints. These are not treated as confirmed Chinese
# semantic names; uncertain fields stay review_status=needs_review.
PREFIX_HINTS = {
    "pl": ("prohibition_speed_limit", "限速类"),
    "pr": ("prohibition_release", "解除限制类"),
    "pa": ("prohibition", "禁令类"),
    "pb": ("prohibition", "禁令类"),
    "pc": ("prohibition", "禁令类"),
    "pd": ("prohibition", "禁令类"),
    "pe": ("prohibition", "禁令类"),
    "pg": ("prohibition", "禁令类"),
    "ph": ("prohibition_height_or_weight", "限高/限重类"),
    "pm": ("prohibition", "禁令类"),
    "pn": ("prohibition", "禁令类"),
    "pne": ("prohibition", "禁令类"),
    "pnl": ("prohibition", "禁令类"),
    "ps": ("prohibition_stop", "停车/让行类"),
    "p": ("prohibition", "禁令类"),
    "il": ("mandatory_lane_or_speed", "指示/车道类"),
    "i": ("mandatory", "指示类"),
    "w": ("warning", "警告类"),
}


def load_annotations(raw_root: Path) -> dict[str, Any]:
    path = raw_root / "annotations_all.json"
    if not path.exists():
        raise FileNotFoundError(f"TT100K annotation file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "imgs" not in data or "types" not in data:
        raise ValueError("annotations_all.json must contain `types` and `imgs`.")
    return data


def prefix_hint(code: str) -> tuple[str, str]:
    for prefix in sorted(PREFIX_HINTS, key=len, reverse=True):
        if code.startswith(prefix):
            return PREFIX_HINTS[prefix]
    return ("unknown", "待复核")


def speed_limit_hint(code: str) -> str:
    if code.startswith("pl") and code[2:].isdigit():
        return f"限速{code[2:]}公里/小时"
    if code.startswith("pr") and code[2:].isdigit():
        return f"解除限速{code[2:]}公里/小时"
    return ""


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build TT100K semantic mapping review template.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--only-present", action="store_true", help="Only export classes that appear in annotations.")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output = Path(args.output)
    data = load_annotations(raw_root)

    object_counts: dict[str, int] = {}
    for item in data["imgs"].values():
        for obj in item.get("objects", []) or []:
            code = str(obj.get("category", ""))
            object_counts[code] = object_counts.get(code, 0) + 1

    codes = sorted(object_counts) if args.only_present else sorted(set(data["types"]) | set(object_counts))
    rows: list[dict[str, str]] = []
    yolo_id = 0
    for code in codes:
        count = object_counts.get(code, 0)
        if args.only_present and count == 0:
            continue
        category_group, category_hint = prefix_hint(code)
        semantic_hint = speed_limit_hint(code)
        review_status = "needs_review"
        if semantic_hint:
            review_status = "auto_hint_needs_confirm"
        rows.append(
            {
                "yolo_id": str(yolo_id) if count > 0 else "",
                "tt100k_code": code,
                "object_count": str(count),
                "category_group": category_group,
                "category_hint": category_hint,
                "semantic_name": "",
                "semantic_hint": semantic_hint,
                "review_status": review_status,
                "review_note": "",
            }
        )
        if count > 0:
            yolo_id += 1

    write_csv(
        output,
        rows,
        [
            "yolo_id",
            "tt100k_code",
            "object_count",
            "category_group",
            "category_hint",
            "semantic_name",
            "semantic_hint",
            "review_status",
            "review_note",
        ],
    )
    print(f"Mapping template: {output}")
    print(f"Rows: {len(rows)}")
    print(f"YOLO classes with objects: {yolo_id}")
    print("Unconfirmed semantic names are intentionally left blank.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
