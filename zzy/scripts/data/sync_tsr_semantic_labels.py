from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "datasets" / "processed" / "classification" / "tsrd_semantic_labels.csv"
TARGETS = [
    ROOT / "datasets" / "processed" / "classification" / "class_mapping.csv",
    ROOT / "datasets" / "analysis" / "class_distribution" / "tsrd_classification_distribution.csv",
]
SUMMARY = ROOT / "datasets" / "analysis" / "quality_check" / "tsrd_semantic_label_sync_summary.md"
CONFIRMED_STATUSES = {"confirmed_visual", "confirmed_by_user"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    if not LABELS.exists():
        raise FileNotFoundError(f"Missing semantic label file: {LABELS}")

    labels = {row["folder_name"]: row for row in read_csv(LABELS)}
    confirmed = [
        row
        for row in labels.values()
        if row.get("semantic_name") and row.get("review_status") in CONFIRMED_STATUSES
    ]
    pending = [row for row in labels.values() if row.get("review_status") == "needs_user_review"]

    for target in TARGETS:
        if not target.exists():
            continue
        rows = read_csv(target)
        fields = list(rows[0].keys()) if rows else []
        for row in rows:
            label = labels.get(row.get("folder_name", ""))
            if not label:
                continue
            if label.get("review_status") in CONFIRMED_STATUSES:
                row["semantic_name"] = label.get("semantic_name", "")
            else:
                row["semantic_name"] = ""
        write_csv(target, rows, fields)

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TSRD Semantic Label Sync Summary",
        "",
        f"- semantic label file: `{LABELS.relative_to(ROOT)}`",
        f"- confirmed semantic labels: `{len(confirmed)}`",
        f"- labels pending user review: `{len(pending)}`",
        "",
        "Pending classes:",
        "",
    ]
    for row in pending:
        lines.append(
            f"- `{row['folder_name']}`: proposed `{row.get('proposed_semantic_name', '')}`; {row.get('review_note', '')}"
        )
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Confirmed labels: {len(confirmed)}")
    print(f"Pending labels: {len(pending)}")
    print(f"Summary: {SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
