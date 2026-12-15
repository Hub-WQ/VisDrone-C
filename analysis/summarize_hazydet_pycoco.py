#!/usr/bin/env python3
"""Create compact pycocotools real-fog boundary tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    ANALYSIS_OUTPUT_ROOT,
)

AN = ANALYSIS_OUTPUT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=AN / "q4_hazydet_validation_pycoco.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=AN / "q4_hazydet_pycoco_headline.json",
    )
    args = parser.parse_args()
    result = json.loads(args.input.read_text(encoding="utf-8"))
    rows = []
    for model in result["models"]:
        row = {
            "model": model["model"],
            "clean_mAP50": model["clean"]["mAP50"],
            "hazy_mAP50": model["hazy"]["mAP50"],
            "real_mAP50": model["real"]["mAP50"],
            "hazy_RD_full": model["hazy_full_rd"],
            "real_RD_full": model["full_rd"],
            "real_minus_hazy_RD_full": model[
                "real_minus_hazy_full_rd"
            ],
            "clean_noexact_mAP50": model["clean_nohash"]["mAP50"],
            "hazy_noexact_mAP50": model["hazy_nohash"]["mAP50"],
            "real_RD_clean_noexact": model["nohash_vs_real_rd"],
            "hazy_RD_clean_noexact": model["hazy_nohash_rd"],
            "real_minus_hazy_RD_clean_noexact": model[
                "real_minus_hazy_nohash_rd"
            ],
        }
        if "strict10_real_rd" in model:
            row.update(
                {
                    "clean_strict10_mAP50": model["clean_strict10"][
                        "mAP50"
                    ],
                    "hazy_strict10_mAP50": model["hazy_strict10"][
                        "mAP50"
                    ],
                    "real_strict10_mAP50": model["real_strict10"][
                        "mAP50"
                    ],
                    "real_RD_strict10": model["strict10_real_rd"],
                    "hazy_RD_strict10": model["hazy_strict10_rd"],
                    "real_minus_hazy_RD_strict10": model[
                        "real_minus_hazy_strict10_rd"
                    ],
                    "n_test_strict10": model["n_test_strict10"],
                    "n_real_strict10": model["n_real_strict10"],
                }
            )
        rows.append(row)
    rows.sort(key=lambda row: row["model"])

    real_nohash = [row["real_RD_clean_noexact"] for row in rows]
    real_strict = [
        row["real_RD_strict10"]
        for row in rows
        if "real_RD_strict10" in row
    ]
    summary = {
        "status": "complete",
        "evaluator": "pycocotools",
        "n_models": len(rows),
        "real_RD_clean_noexact_range": [
            min(real_nohash),
            max(real_nohash),
        ],
        "real_RD_strict10_range": (
            [min(real_strict), max(real_strict)]
            if real_strict
            else None
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    csv_path = args.output.with_name(f"{args.output.stem}.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE {args.output}")
    print(f"WROTE {csv_path}")


if __name__ == "__main__":
    main()
