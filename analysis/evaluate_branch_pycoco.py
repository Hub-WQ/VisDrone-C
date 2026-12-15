#!/usr/bin/env python3
"""Evaluate pycocotools metrics for a five-condition augmentation branch."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.paths import V3_OUTPUT_ROOT  # noqa: E402
from utils.detection_store import load_detections  # noqa: E402
from reconcile_pycoco import evaluate_pycoco  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", required=True)
    parser.add_argument(
        "--detections",
        type=Path,
        default=PROJECT / "outputs" / "results" / "detections",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=V3_OUTPUT_ROOT / "branch_pycoco",
    )
    parser.add_argument(
        "--conditions",
        default="clean,rain_L2,C2_L2,LL2_R2,C2_L3",
    )
    args = parser.parse_args()

    conditions = [
        item.strip() for item in args.conditions.split(",") if item.strip()
    ]
    rows = []
    for condition in conditions:
        path = args.detections / f"{args.branch}_{condition}.json"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        image_ids, detections, ground_truths = load_detections(str(path))
        metrics = evaluate_pycoco(
            image_ids,
            detections,
            ground_truths,
            max_det=300,
        )
        rows.append(
            {
                "status": "complete",
                "branch": args.branch,
                "condition": condition,
                "n_images": len(image_ids),
                "n_gt": int(
                    sum(len(ground_truths[str(image_id)]) for image_id in image_ids)
                ),
                "n_det": int(
                    sum(len(detections[str(image_id)]) for image_id in image_ids)
                ),
                "detection_path": str(path),
                "detection_sha256": __import__("hashlib").sha256(
                    path.read_bytes()
                ).hexdigest(),
                **metrics,
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.branch}_results.json"
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(rows, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    print(f"BRANCH_PYCOCO_COMPLETE branch={args.branch} rows={len(rows)}")


if __name__ == "__main__":
    main()
