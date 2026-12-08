#!/usr/bin/env python3
"""Build a de-identified point-cloud manifest from labels and prepared cases."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None, help="CSV: patient_id,label")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model-name", default="result_pipeline_batch")
    parser.add_argument("--iteration", type=int, default=2000)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    labels = args.labels or data_root / "mvi_labels.csv"
    output = args.output or data_root / "mvi_manifest_spt.csv"

    rows: list[dict[str, str | int]] = []
    errors: list[dict[str, str]] = []
    seen: set[str] = set()
    with labels.open(encoding="utf-8-sig", newline="") as handle:
        for line_number, source in enumerate(csv.DictReader(handle), start=2):
            patient_id = (source.get("patient_id") or "").strip()
            try:
                label = int((source.get("label") or "").strip())
            except ValueError:
                label = -1
            if not patient_id or label not in (0, 1) or patient_id in seen:
                errors.append({"line": str(line_number), "patient_id": patient_id,
                               "error": "invalid or duplicate patient_id/label"})
                continue
            seen.add(patient_id)
            pickle_path = (data_root / patient_id / args.model_name / "point_cloud" /
                           f"iteration_{args.iteration}" / "point_cloud_with_hu4.pickle")
            if not pickle_path.is_file():
                errors.append({"line": str(line_number), "patient_id": patient_id,
                               "error": "prepared point cloud is missing"})
                continue
            rows.append({"patient_id": patient_id, "pickle_path": str(pickle_path.resolve()),
                         "label": label})

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["patient_id", "pickle_path", "label"])
        writer.writeheader(); writer.writerows(rows)
    error_path = output.with_suffix(".errors.csv")
    with error_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["line", "patient_id", "error"])
        writer.writeheader(); writer.writerows(errors)
    print(f"wrote {len(rows)} rows to {output}; skipped {len(errors)}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
