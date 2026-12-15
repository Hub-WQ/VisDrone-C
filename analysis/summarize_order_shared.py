#!/usr/bin/env python3
"""Create compact component-shared order tables from bootstrap output."""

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
    V3_OUTPUT_ROOT,
)

OUT = V3_OUTPUT_ROOT


def sign_value(value: float) -> int:
    return 1 if value > 0 else -1 if value < 0 else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bootstrap",
        type=Path,
        default=OUT / "order_shared_bootstrap.json",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=OUT / "order_metrics" / "all_metrics.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT / "order_shared_headline.json",
    )
    args = parser.parse_args()

    bootstrap = json.loads(args.bootstrap.read_text(encoding="utf-8"))
    metric_rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    metrics = {
        (row["model"], row["condition"]): row
        for row in metric_rows
    }
    endpoint_rows = []
    model_rows = []
    largest = None
    for case, levels in bootstrap["cases"].items():
        for level_text, endpoint in levels.items():
            level = int(level_text)
            signs = []
            metric_matches = 0
            metric_compared = 0
            metric_zero_pairs = 0
            for model_row in endpoint["models"]:
                forward = model_row["forward"]
                reverse = model_row["reverse"]
                effect = (
                    float(metrics[(model_row["model"], reverse)]["mAP50"])
                    - float(metrics[(model_row["model"], forward)]["mAP50"])
                )
                effect95 = (
                    float(
                        metrics[(model_row["model"], reverse)]["mAP50_95"]
                    )
                    - float(
                        metrics[(model_row["model"], forward)]["mAP50_95"]
                    )
                )
                sign = 1 if effect > 0 else -1 if effect < 0 else 0
                signs.append(sign)
                sign95 = sign_value(effect95)
                if sign == 0 or sign95 == 0:
                    metric_zero_pairs += 1
                else:
                    metric_compared += 1
                    metric_matches += int(sign == sign95)
                row = {
                    "case": case,
                    "level": level,
                    "model": model_row["model"],
                    "forward": forward,
                    "reverse": reverse,
                    "reverse_minus_forward_mAP50": effect,
                    "reverse_minus_forward_mAP50_95": effect95,
                    "ci95_low": model_row["ci95"][0],
                    "ci95_high": model_row["ci95"][1],
                    "q_BH": model_row["q_BH_model_level"],
                    "holm": model_row["p_holm_model_level"],
                    "fast_selfcheck_maxdiff": model_row[
                        "fast_selfcheck_maxdiff"
                    ],
                }
                model_rows.append(row)
                if largest is None or abs(effect) > abs(
                    largest["reverse_minus_forward_mAP50"]
                ):
                    largest = row
            endpoint_rows.append(
                {
                    "case": case,
                    "level": level,
                    "pooled_reverse_minus_forward_mAP50": endpoint[
                        "pooled_point_pycoco"
                    ],
                    "ci95_low": endpoint["pooled_ci95"][0],
                    "ci95_high": endpoint["pooled_ci95"][1],
                    "p_two_sided_empirical": endpoint[
                        "p_two_sided_empirical"
                    ],
                    "q_BH_pooled_21": endpoint["q_BH_pooled_21"],
                    "holm_pooled_21": endpoint["p_holm_pooled_21"],
                    "positive_models": signs.count(1),
                    "negative_models": signs.count(-1),
                    "zero_models": signs.count(0),
                    "model_sign_agreement": max(
                        signs.count(1),
                        signs.count(-1),
                    ),
                    "metric_sign_matches": metric_matches,
                    "metric_sign_compared": metric_compared,
                    "metric_sign_zero_pairs": metric_zero_pairs,
                }
            )

    endpoint_rows.sort(key=lambda row: (row["case"], row["level"]))
    model_rows.sort(key=lambda row: (row["case"], row["level"], row["model"]))
    result = {
        "status": "complete",
        "bootstrap_B": bootstrap["B"],
        "bootstrap_seed": bootstrap["seed"],
        "largest_abs_model_effect": largest,
        "endpoints": endpoint_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    endpoint_csv = args.output.with_name(
        f"{args.output.stem}_endpoints.csv"
    )
    with endpoint_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(endpoint_rows[0]))
        writer.writeheader()
        writer.writerows(endpoint_rows)
    model_csv = args.output.with_name(f"{args.output.stem}_models.csv")
    with model_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(model_rows[0]))
        writer.writeheader()
        writer.writerows(model_rows)
    print(f"WROTE {args.output}")
    print(f"WROTE {endpoint_csv}")
    print(f"WROTE {model_csv}")


if __name__ == "__main__":
    main()
