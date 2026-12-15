#!/usr/bin/env python3
"""Summarize external transfer rank, composite, and order agreement."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    V3_OUTPUT_ROOT,
)

import numpy as np

SINGLE_FAMILIES = [
    "low_light",
    "overexposure",
    "contrast_drop",
    "motion_blur",
    "gaussian_blur",
    "gaussian_noise",
    "salt_pepper",
    "fog",
    "rain",
    "snow",
    "lens_flare",
    "jpeg_compression",
    "resolution_drop",
    "color_shift",
]
COMPOSITES = {
    "C1": ("low_light", "fog"),
    "C2": ("low_light", "rain"),
    "C3": ("motion_blur", "gaussian_noise"),
    "C4": ("fog", "resolution_drop"),
    "C5": ("low_light", "gaussian_noise"),
    "C6": ("rain", "motion_blur"),
    "C7": ("jpeg_compression", "gaussian_noise"),
    "C8": (
        "low_light",
        "fog",
        "gaussian_noise",
        "resolution_drop",
    ),
}
F2_REALIZATIONS = {
    "F2_fog_rain_L2": ("fog", "rain"),
    "F2_fog_motion_blur_L2": ("fog", "motion_blur"),
    "F2_fog_low_light_L2": ("fog", "low_light"),
    "F2_rain_motion_blur_L2": ("rain", "motion_blur"),
    "F2_rain_low_light_L2": ("rain", "low_light"),
    "F2_motion_blur_low_light_L2": ("motion_blur", "low_light"),
}
MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def external_value(row: dict, metric: str) -> float:
    return float(row["max_det_300"][metric])


def reference_map(row: dict, dataset: str, metric: str) -> float:
    prefix = "vehicle3" if dataset == "UAVDT" else "vehicle4"
    return float(row[f"{prefix}_{metric}"])


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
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


def pearson(left: list[float], right: list[float]) -> float:
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (x - left_mean) * (y - right_mean)
        for x, y in zip(left, right)
    )
    left_ss = sum((x - left_mean) ** 2 for x in left)
    right_ss = sum((y - right_mean) ** 2 for y in right)
    denominator = math.sqrt(left_ss * right_ss)
    return numerator / denominator if denominator > 0 else 0.0


def spearman(left: list[float], right: list[float]) -> float:
    return pearson(ranks(left), ranks(right))


def kendall_tau_b(left: list[float], right: list[float]) -> float:
    concordant = discordant = left_ties = right_ties = 0
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            left_delta = left[i] - left[j]
            right_delta = right[i] - right[j]
            if left_delta == 0 and right_delta == 0:
                continue
            if left_delta == 0:
                left_ties += 1
            elif right_delta == 0:
                right_ties += 1
            elif left_delta * right_delta > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt(
        (concordant + discordant + left_ties)
        * (concordant + discordant + right_ties)
    )
    return (concordant - discordant) / denominator if denominator else 0.0


def top3_hits(internal: list[float], external: list[float]) -> int:
    internal_top = set(sorted(range(len(internal)), key=internal.__getitem__, reverse=True)[:3])
    external_top = set(sorted(range(len(external)), key=external.__getitem__, reverse=True)[:3])
    return len(internal_top & external_top)


def rd(clean: float, degraded: float) -> float:
    return (clean - degraded) / clean if clean > 0 else float("nan")


def sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def spearman_permutation_p(
    left: list[float],
    right: list[float],
    *,
    draws: int = 100_000,
    seed: int = 20261112,
) -> float:
    observed = abs(spearman(left, right))
    left_ranked = np.asarray(ranks(left), dtype=np.float64)
    right_ranked = np.asarray(ranks(right), dtype=np.float64)
    left_centered = left_ranked - left_ranked.mean()
    right_centered = right_ranked - right_ranked.mean()
    rng = np.random.default_rng(seed)
    permutations = rng.random((draws, len(right))).argsort(axis=1)
    permuted = right_centered[permutations]
    numerator = permuted @ left_centered
    denominator = math.sqrt(
        float(np.dot(left_centered, left_centered))
        * float(np.dot(right_centered, right_centered))
    )
    if denominator == 0:
        return 1.0
    null = np.abs(numerator / denominator)
    extreme = int(np.count_nonzero(null >= observed - 1e-15))
    return (1.0 + extreme) / (draws + 1.0)


def benjamini_hochberg(
    p_values: list[float],
) -> list[float]:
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
        "--external-metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "external_metrics_v2"
        ),
    )
    parser.add_argument(
        "--reference-metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "reference_metrics_all124/all_metrics.json"
        ),
    )
    parser.add_argument(
        "--order-metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "order_metrics/all_metrics.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "external_transfer_summary.json"
        ),
    )
    args = parser.parse_args()

    reference_rows = read_json(args.reference_metrics)
    reference = {
        (row["model"], row["condition"]): row
        for row in reference_rows
    }
    order_metrics = {}
    if args.order_metrics.is_file():
        order_metrics = {
            (row["model"], row["condition"]): row
            for row in read_json(args.order_metrics)
        }

    if not order_metrics:
        raise SystemExit(
            f"Order metrics are required but missing: {args.order_metrics}"
        )

    required_reference_conditions = {"clean"}
    required_reference_conditions.update(
        f"{family}_L{level}"
        for family in SINGLE_FAMILIES
        for level in (2, 4)
    )
    required_reference_conditions.update(
        f"C{case}_L2" for case in range(1, 9)
    )
    required_reference_conditions.update(
        {
            "low_light_L1",
            "fog_L1",
            "gaussian_noise_L1",
            "resolution_drop_L1",
        }
    )
    required_reference_conditions.update(F2_REALIZATIONS)
    required_external_conditions = set(required_reference_conditions)
    required_external_conditions.update(
        f"C{case}R_L2" for case in range(1, 8)
    )

    datasets = {}
    for dataset in ("UAVDT", "DroneVehicle"):
        metrics_path = args.external_metrics / dataset / "all_metrics.json"
        if not metrics_path.is_file():
            raise SystemExit(f"External metrics are missing: {metrics_path}")
        external = {
            (row["model"], row["condition"]): row
            for row in read_json(metrics_path)
        }
        missing_external = sorted(
            (model, condition)
            for model in MODELS
            for condition in required_external_conditions
            if (model, condition) not in external
        )
        missing_reference = sorted(
            (model, condition)
            for model in MODELS
            for condition in required_reference_conditions
            if (model, condition) not in reference
        )
        order_conditions = {
            f"{prefix}_L2"
            for case in range(1, 8)
            for prefix in (f"C{case}", f"C{case}R")
        }
        missing_order = sorted(
            (model, condition)
            for model in MODELS
            for condition in order_conditions
            if (model, condition) not in order_metrics
        )
        if missing_external or missing_reference or missing_order:
            raise SystemExit(
                f"Incomplete endpoint tables for {dataset}: "
                f"external={missing_external[:5]}, "
                f"reference={missing_reference[:5]}, "
                f"order={missing_order[:5]}"
            )
        datasets[dataset] = external

    summaries = []
    for dataset, external in datasets.items():
        for model in MODELS:
            clean_metrics = {}
            clean_reference_metrics = {}
            for metric in ("mAP50", "mAP50_95"):
                clean_metrics[metric] = external_value(
                    external[(model, "clean")],
                    metric,
                )
                clean_reference_metrics[metric] = reference_map(
                    reference[(model, "clean")],
                    dataset,
                    metric,
                )
                if clean_metrics[metric] <= 0 or clean_reference_metrics[metric] <= 0:
                    raise RuntimeError(
                        f"Non-positive clean {metric} for {dataset}/{model}"
                    )

            row = {
                "dataset": dataset,
                "model": model,
                "external_clean_mAP50": clean_metrics["mAP50"],
                "external_clean_mAP50_95": clean_metrics["mAP50_95"],
                "visdrone_common_clean_mAP50": clean_reference_metrics["mAP50"],
                "visdrone_common_clean_mAP50_95": clean_reference_metrics[
                    "mAP50_95"
                ],
            }
            family_rds = {}
            for level in (2, 4):
                names = []
                curves = {
                    "mAP50": {"visdrone_RD": [], "external_RD": []},
                    "mAP50_95": {"visdrone_RD": [], "external_RD": []},
                }
                for family in SINGLE_FAMILIES:
                    condition = f"{family}_L{level}"
                    names.append(family)
                    for metric in ("mAP50", "mAP50_95"):
                        curves[metric]["visdrone_RD"].append(
                            rd(
                                clean_reference_metrics[metric],
                                reference_map(
                                    reference[(model, condition)],
                                    dataset,
                                    metric,
                                ),
                            )
                        )
                        curves[metric]["external_RD"].append(
                            rd(
                                clean_metrics[metric],
                                external_value(
                                    external[(model, condition)],
                                    metric,
                                ),
                            )
                        )
                family_rds[f"L{level}"] = {
                    "families": names,
                    **curves,
                }
                for metric, suffix in (
                    ("mAP50", ""),
                    ("mAP50_95", "95_"),
                ):
                    internal_values = curves[metric]["visdrone_RD"]
                    external_values = curves[metric]["external_RD"]
                    row[f"spearman_{suffix}L{level}"] = spearman(
                        internal_values,
                        external_values,
                    )
                    row[f"kendall_{suffix}L{level}"] = kendall_tau_b(
                        internal_values,
                        external_values,
                    )
                    row[f"top3_hits_{suffix}L{level}"] = top3_hits(
                        internal_values,
                        external_values,
                    )
                row[f"spearman_p_L{level}"] = spearman_permutation_p(
                    curves["mAP50"]["visdrone_RD"],
                    curves["mAP50"]["external_RD"],
                )

            composite_rows = {}
            composite_counts = {
                metric: {"matches": 0, "compared": 0, "zeros": 0}
                for metric in ("mAP50", "mAP50_95")
            }
            composite_metric_consistency = {
                side: {"matches": 0, "compared": 0, "zeros": 0}
                for side in ("internal", "external")
            }
            cross_metric_count = {"matches": 0, "compared": 0, "zeros": 0}
            for case, components in COMPOSITES.items():
                condition = f"{case}_L2"
                single_level = 1 if case == "C8" else 2
                case_result = {
                    "components": list(components),
                    "single_level": single_level,
                }
                deltas = {}
                for metric in ("mAP50", "mAP50_95"):
                    internal_single_rd = {
                        component: rd(
                            clean_reference_metrics[metric],
                            reference_map(
                                reference[
                                    (model, f"{component}_L{single_level}")
                                ],
                                dataset,
                                metric,
                            ),
                        )
                        for component in components
                    }
                    external_single_rd = {
                        component: rd(
                            clean_metrics[metric],
                            external_value(
                                external[
                                    (model, f"{component}_L{single_level}")
                                ],
                                metric,
                            ),
                        )
                        for component in components
                    }
                    internal_delta = rd(
                        clean_reference_metrics[metric],
                        reference_map(
                            reference[(model, condition)],
                            dataset,
                            metric,
                        ),
                    ) - max(internal_single_rd.values())
                    external_delta = rd(
                        clean_metrics[metric],
                        external_value(
                            external[(model, condition)],
                            metric,
                        ),
                    ) - max(external_single_rd.values())
                    deltas[metric] = (internal_delta, external_delta)
                    internal_sign = sign(internal_delta)
                    external_sign = sign(external_delta)
                    if internal_sign == 0 or external_sign == 0:
                        composite_counts[metric]["zeros"] += 1
                    else:
                        composite_counts[metric]["compared"] += 1
                        composite_counts[metric]["matches"] += int(
                            internal_sign == external_sign
                        )
                    case_result[metric] = {
                        "visdrone_delta_max": internal_delta,
                        "external_delta_max": external_delta,
                    }
                internal_50 = sign(deltas["mAP50"][0])
                internal_95 = sign(deltas["mAP50_95"][0])
                external_50 = sign(deltas["mAP50"][1])
                external_95 = sign(deltas["mAP50_95"][1])
                for side, first, second in (
                    ("internal", internal_50, internal_95),
                    ("external", external_50, external_95),
                ):
                    if first == 0 or second == 0:
                        composite_metric_consistency[side]["zeros"] += 1
                    else:
                        composite_metric_consistency[side]["compared"] += 1
                        composite_metric_consistency[side]["matches"] += int(
                            first == second
                        )
                if 0 in (internal_50, internal_95, external_50, external_95):
                    cross_metric_count["zeros"] += 1
                else:
                    cross_metric_count["compared"] += 1
                    cross_metric_count["matches"] += int(
                        internal_50 == external_50
                        and internal_95 == external_95
                        and internal_50 == internal_95
                        and external_50 == external_95
                    )
                composite_rows[case] = case_result

            row["composite_delta_max"] = composite_rows
            f2_rows = {}
            for condition, components in F2_REALIZATIONS.items():
                case_result = {"components": list(components)}
                for metric in ("mAP50", "mAP50_95"):
                    internal_single_rd = [
                        rd(
                            clean_reference_metrics[metric],
                            reference_map(
                                reference[(model, f"{component}_L2")],
                                dataset,
                                metric,
                            ),
                        )
                        for component in components
                    ]
                    external_single_rd = [
                        rd(
                            clean_metrics[metric],
                            external_value(
                                external[(model, f"{component}_L2")],
                                metric,
                            ),
                        )
                        for component in components
                    ]
                    case_result[metric] = {
                        "visdrone_delta_max": (
                            rd(
                                clean_reference_metrics[metric],
                                reference_map(
                                    reference[(model, condition)],
                                    dataset,
                                    metric,
                                ),
                            )
                            - max(internal_single_rd)
                        ),
                        "external_delta_max": (
                            rd(
                                clean_metrics[metric],
                                external_value(
                                    external[(model, condition)],
                                    metric,
                                ),
                            )
                            - max(external_single_rd)
                        ),
                    }
                f2_rows[condition] = case_result
            row["f2_delta_max_realizations"] = f2_rows
            for metric, prefix in (
                ("mAP50", ""),
                ("mAP50_95", "95_"),
            ):
                counts = composite_counts[metric]
                row[f"composite_{prefix}sign_matches"] = counts["matches"]
                row[f"composite_{prefix}sign_compared"] = counts["compared"]
                row[f"composite_{prefix}sign_zero_pairs"] = counts["zeros"]
                row[f"composite_{prefix}sign_agreement"] = (
                    counts["matches"] / counts["compared"]
                    if counts["compared"]
                    else None
                )
            row["composite_cross_metric_sign_matches"] = cross_metric_count[
                "matches"
            ]
            row["composite_cross_metric_compared"] = cross_metric_count[
                "compared"
            ]
            row["composite_cross_metric_zero_pairs"] = cross_metric_count[
                "zeros"
            ]
            for side, counts in composite_metric_consistency.items():
                row[f"composite_{side}_metric_sign_matches"] = counts["matches"]
                row[f"composite_{side}_metric_compared"] = counts["compared"]
                row[f"composite_{side}_metric_zero_pairs"] = counts["zeros"]

            order_rows = {}
            order_counts = {
                metric: {"matches": 0, "compared": 0, "zeros": 0}
                for metric in ("mAP50", "mAP50_95")
            }
            order_metric_consistency = {
                side: {"matches": 0, "compared": 0, "zeros": 0}
                for side in ("internal", "external")
            }
            order_cross_metric = {"matches": 0, "compared": 0, "zeros": 0}
            for case in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"):
                condition_fwd = f"{case}_L2"
                condition_rev = f"{case}R_L2"
                case_result = {}
                effects = {}
                for metric in ("mAP50", "mAP50_95"):
                    internal_effect = (
                        float(order_metrics[(model, condition_rev)][metric])
                        - float(order_metrics[(model, condition_fwd)][metric])
                    )
                    external_effect = (
                        external_value(external[(model, condition_rev)], metric)
                        - external_value(external[(model, condition_fwd)], metric)
                    )
                    effects[metric] = (internal_effect, external_effect)
                    internal_sign = sign(internal_effect)
                    external_sign = sign(external_effect)
                    if internal_sign == 0 or external_sign == 0:
                        order_counts[metric]["zeros"] += 1
                    else:
                        order_counts[metric]["compared"] += 1
                        order_counts[metric]["matches"] += int(
                            internal_sign == external_sign
                        )
                    case_result[metric] = {
                        "visdrone_reverse_minus_forward": internal_effect,
                        "external_reverse_minus_forward": external_effect,
                    }
                signs = {
                    "internal_50": sign(effects["mAP50"][0]),
                    "internal_95": sign(effects["mAP50_95"][0]),
                    "external_50": sign(effects["mAP50"][1]),
                    "external_95": sign(effects["mAP50_95"][1]),
                }
                for side, first, second in (
                    ("internal", signs["internal_50"], signs["internal_95"]),
                    ("external", signs["external_50"], signs["external_95"]),
                ):
                    if first == 0 or second == 0:
                        order_metric_consistency[side]["zeros"] += 1
                    else:
                        order_metric_consistency[side]["compared"] += 1
                        order_metric_consistency[side]["matches"] += int(
                            first == second
                        )
                if 0 in signs.values():
                    order_cross_metric["zeros"] += 1
                else:
                    order_cross_metric["compared"] += 1
                    order_cross_metric["matches"] += int(len(set(signs.values())) == 1)
                order_rows[case] = case_result
            row["order_effects"] = order_rows
            for metric, prefix in (
                ("mAP50", ""),
                ("mAP50_95", "95_"),
            ):
                counts = order_counts[metric]
                row[f"order_{prefix}sign_matches"] = counts["matches"]
                row[f"order_{prefix}sign_compared"] = counts["compared"]
                row[f"order_{prefix}sign_zero_pairs"] = counts["zeros"]
                row[f"order_{prefix}sign_agreement"] = (
                    counts["matches"] / counts["compared"]
                    if counts["compared"]
                    else None
                )
            row["order_cross_metric_sign_matches"] = order_cross_metric[
                "matches"
            ]
            row["order_cross_metric_compared"] = order_cross_metric[
                "compared"
            ]
            row["order_cross_metric_zero_pairs"] = order_cross_metric["zeros"]
            for side, counts in order_metric_consistency.items():
                row[f"order_{side}_metric_sign_matches"] = counts["matches"]
                row[f"order_{side}_metric_compared"] = counts["compared"]
                row[f"order_{side}_metric_zero_pairs"] = counts["zeros"]
            row["family_RD"] = family_rds
            summaries.append(row)

    correlation_tests = [
        (row, level)
        for row in summaries
        for level in (2, 4)
    ]
    if len(correlation_tests) != 16:
        raise RuntimeError(
            f"Expected 16 Spearman tests, found {len(correlation_tests)}"
        )
    adjusted = benjamini_hochberg(
        [float(row[f"spearman_p_L{level}"]) for row, level in correlation_tests]
    )
    for (row, level), q_value in zip(correlation_tests, adjusted):
        row[f"spearman_q_BH_L{level}"] = q_value
        row[f"spearman_BH_significant_L{level}"] = q_value <= 0.05

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_name(
        f".{args.output.name}.{os.getpid()}.tmp"
    )
    with temporary_output.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(summaries, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_output, args.output)
    csv_path = args.output.with_suffix(".csv")
    fields = [
        "dataset",
        "model",
        "external_clean_mAP50",
        "external_clean_mAP50_95",
        "visdrone_common_clean_mAP50",
        "visdrone_common_clean_mAP50_95",
        "spearman_L2",
        "spearman_L4",
        "spearman_p_L2",
        "spearman_p_L4",
        "spearman_q_BH_L2",
        "spearman_q_BH_L4",
        "kendall_L2",
        "kendall_L4",
        "spearman_95_L2",
        "spearman_95_L4",
        "kendall_95_L2",
        "kendall_95_L4",
        "top3_hits_L2",
        "top3_hits_L4",
        "top3_hits_95_L2",
        "top3_hits_95_L4",
        "composite_sign_matches",
        "composite_sign_compared",
        "composite_sign_zero_pairs",
        "composite_sign_agreement",
        "composite_95_sign_matches",
        "composite_95_sign_compared",
        "composite_95_sign_zero_pairs",
        "composite_95_sign_agreement",
        "composite_cross_metric_sign_matches",
        "composite_cross_metric_compared",
        "composite_cross_metric_zero_pairs",
        "composite_internal_metric_sign_matches",
        "composite_internal_metric_compared",
        "composite_internal_metric_zero_pairs",
        "composite_external_metric_sign_matches",
        "composite_external_metric_compared",
        "composite_external_metric_zero_pairs",
        "order_sign_matches",
        "order_sign_compared",
        "order_sign_zero_pairs",
        "order_sign_agreement",
        "order_95_sign_matches",
        "order_95_sign_compared",
        "order_95_sign_zero_pairs",
        "order_95_sign_agreement",
        "order_cross_metric_sign_matches",
        "order_cross_metric_compared",
        "order_cross_metric_zero_pairs",
        "order_internal_metric_sign_matches",
        "order_internal_metric_compared",
        "order_internal_metric_zero_pairs",
        "order_external_metric_sign_matches",
        "order_external_metric_compared",
        "order_external_metric_zero_pairs",
    ]
    temporary_csv = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_csv, csv_path)
    print(f"WROTE {args.output}")
    print(f"WROTE {csv_path}")


if __name__ == "__main__":
    main()
