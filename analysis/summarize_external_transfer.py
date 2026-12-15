#!/usr/bin/env python3
"""Create compact external-transfer tables from the frozen analysis."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from itertools import permutations
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    V3_OUTPUT_ROOT,
)

OUT = V3_OUTPUT_ROOT


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    output = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + 1 + end) / 2.0
        for position in range(index, end):
            output[order[position]] = rank
        index = end
    return output


def spearman(left: list[float], right: list[float]) -> float:
    rx = ranks(left)
    ry = ranks(right)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    numerator = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    denominator = math.sqrt(
        sum((x - mx) ** 2 for x in rx)
        * sum((y - my) ** 2 for y in ry)
    )
    return numerator / denominator if denominator > 0 else 0.0


def exact_spearman_p(left: list[float], right: list[float]) -> float:
    observed = abs(spearman(left, right))
    total = 0
    extreme = 0
    for candidate in permutations(right):
        total += 1
        extreme += abs(spearman(left, list(candidate))) >= observed - 1e-15
    return extreme / total


def mean_external_rd(row: dict) -> float:
    values = []
    for level in ("L2", "L4"):
        values.extend(row["family_RD"][level]["mAP50"]["external_RD"])
    return sum(values) / len(values)


def binomial_upper_tail(matches: int, total: int) -> float:
    denominator = 2**total
    return sum(
        math.comb(total, index)
        for index in range(matches, total + 1)
    ) / denominator


def bh_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    adjusted = [1.0] * count
    running = 1.0
    for reverse_index in range(count - 1, -1, -1):
        index = order[reverse_index]
        value = min(1.0, p_values[index] * count / (reverse_index + 1))
        running = min(running, value)
        adjusted[index] = running
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=OUT / "external_transfer_summary.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT / "external_transfer_headline.json",
    )
    args = parser.parse_args()

    rows = json.loads(args.input.read_text(encoding="utf-8"))
    compact = []
    largest_composites = []
    for row in rows:
        compact_row = {
            "dataset": row["dataset"],
            "model": row["model"],
            "external_clean_mAP50": row["external_clean_mAP50"],
            "external_clean_mAP50_95": row["external_clean_mAP50_95"],
            "visdrone_common_clean_mAP50": row[
                "visdrone_common_clean_mAP50"
            ],
            "spearman_L2": row["spearman_L2"],
            "spearman_L4": row["spearman_L4"],
            "spearman_p_L2": row["spearman_p_L2"],
            "spearman_p_L4": row["spearman_p_L4"],
            "spearman_q_BH_L2": row["spearman_q_BH_L2"],
            "spearman_q_BH_L4": row["spearman_q_BH_L4"],
            "top3_hits_L2": row["top3_hits_L2"],
            "top3_hits_L4": row["top3_hits_L4"],
            "spearman_95_L2": row["spearman_95_L2"],
            "spearman_95_L4": row["spearman_95_L4"],
            "composite_sign_agreement": row["composite_sign_agreement"],
            "composite_sign_matches": row["composite_sign_matches"],
            "composite_sign_compared": row["composite_sign_compared"],
            "composite_95_sign_agreement": row[
                "composite_95_sign_agreement"
            ],
            "composite_95_sign_matches": row[
                "composite_95_sign_matches"
            ],
            "composite_95_sign_compared": row[
                "composite_95_sign_compared"
            ],
            "order_sign_agreement": row["order_sign_agreement"],
            "order_sign_matches": row["order_sign_matches"],
            "order_sign_compared": row["order_sign_compared"],
            "order_95_sign_agreement": row["order_95_sign_agreement"],
            "order_95_sign_matches": row["order_95_sign_matches"],
            "order_95_sign_compared": row["order_95_sign_compared"],
        }
        compact_row["composite_binomial_p"] = binomial_upper_tail(
            int(compact_row["composite_sign_matches"]),
            int(compact_row["composite_sign_compared"]),
        )
        compact_row["composite_95_binomial_p"] = binomial_upper_tail(
            int(compact_row["composite_95_sign_matches"]),
            int(compact_row["composite_95_sign_compared"]),
        )
        compact_row["order_binomial_p"] = binomial_upper_tail(
            int(compact_row["order_sign_matches"]),
            int(compact_row["order_sign_compared"]),
        )
        compact_row["order_95_binomial_p"] = binomial_upper_tail(
            int(compact_row["order_95_sign_matches"]),
            int(compact_row["order_95_sign_compared"]),
        )
        for level in (2, 4):
            compact_row[f"replicates_L{level}"] = bool(
                row[f"spearman_q_BH_L{level}"] <= 0.05
                and row[f"top3_hits_L{level}"] >= 2
                and row[f"spearman_95_L{level}"] > 0
            )
        compact.append(compact_row)
        for case, result in row["composite_delta_max"].items():
            largest_composites.append(
                {
                    "dataset": row["dataset"],
                    "model": row["model"],
                    "case": case,
                    "external_delta_max": result["mAP50"][
                        "external_delta_max"
                    ],
                    "visdrone_delta_max": result["mAP50"][
                        "visdrone_delta_max"
                    ],
                }
            )

    for prefix in ("composite", "composite_95", "order", "order_95"):
        q_values = bh_adjust(
            [float(row[f"{prefix}_binomial_p"]) for row in compact]
        )
        for row, q_value in zip(compact, q_values):
            row[f"{prefix}_q_BH_8"] = q_value
    largest_composites.sort(
        key=lambda item: abs(item["external_delta_max"]),
        reverse=True,
    )
    replication_counts = {}
    for dataset in ("UAVDT", "DroneVehicle"):
        subset = [row for row in compact if row["dataset"] == dataset]
        replication_counts[dataset] = {
            "L2": sum(row["replicates_L2"] for row in subset),
            "L4": sum(row["replicates_L4"] for row in subset),
            "n_models": len(subset),
        }
    clean_robustness = {}
    for dataset in ("UAVDT", "DroneVehicle"):
        subset = [row for row in rows if row["dataset"] == dataset]
        external_clean = [
            float(row["external_clean_mAP50"]) for row in subset
        ]
        internal_clean = [
            float(row["visdrone_common_clean_mAP50"]) for row in subset
        ]
        robustness = [mean_external_rd(row) for row in subset]
        clean_robustness[dataset] = {
            "n_models": len(subset),
            "spearman_external_clean_vs_mean_RD": spearman(
                external_clean, robustness
            ),
            "exact_permutation_p_external_clean": exact_spearman_p(
                external_clean, robustness
            ),
            "spearman_internal_common_clean_vs_mean_RD": spearman(
                internal_clean, robustness
            ),
            "exact_permutation_p_internal_clean": exact_spearman_p(
                internal_clean, robustness
            ),
            "warning": (
                "Descriptive rank test over four fixed model instances; "
                "not a population-level architecture inference."
            ),
        }
    result = {
        "status": "complete",
        "replication_counts": replication_counts,
        "clean_vs_robustness": clean_robustness,
        "mean_spearman_L2": sum(row["spearman_L2"] for row in compact)
        / len(compact),
        "mean_spearman_L4": sum(row["spearman_L4"] for row in compact)
        / len(compact),
        "sign_agreement_note": (
            "Exact binomial one-sided p-values describe fixed model/case "
            "agreement and do not treat correlated cases as independent "
            "population samples."
        ),
        "rows": compact,
        "largest_composite_delta_max": largest_composites[:20],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(
        f".{args.output.name}.{os.getpid()}.tmp"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, args.output)
    csv_path = args.output.with_name(f"{args.output.stem}.csv")
    temporary_csv = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(compact[0]))
        writer.writeheader()
        writer.writerows(compact)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_csv, csv_path)
    print(f"WROTE {args.output}")
    print(f"WROTE {csv_path}")


if __name__ == "__main__":
    main()
