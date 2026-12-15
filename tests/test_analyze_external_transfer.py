#!/usr/bin/env python3
"""Structural regression test for the external transfer analysis."""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import analyze_external_transfer as analysis
import summarize_external_transfer as summarize


def required_reference_conditions() -> list[str]:
    conditions = {"clean"}
    conditions.update(
        f"{family}_L{level}"
        for family in analysis.SINGLE_FAMILIES
        for level in (2, 4)
    )
    conditions.update(f"C{case}_L2" for case in range(1, 9))
    conditions.update(
        {
            "low_light_L1",
            "fog_L1",
            "gaussian_noise_L1",
            "resolution_drop_L1",
        }
    )
    conditions.update(analysis.F2_REALIZATIONS)
    return sorted(conditions)


def degraded_value(condition: str, model_index: int) -> float:
    if condition == "clean":
        return 1.0
    family = condition.split("_L")[0].replace("R", "")
    severity = 0.04 + (sum(family.encode("utf-8")) % 13) / 100.0
    if condition.startswith("C") and "_L" in condition:
        severity += 0.03
    level = condition.rsplit("_L", 1)[-1]
    if level == "1":
        severity *= 0.5
    elif level == "4":
        severity *= 1.5
    return max(0.01, 1.0 - severity - model_index * 0.002)


def main() -> None:
    assert analysis.benjamini_hochberg([0.01, 0.04, 0.03, 0.002]) == [
        0.02,
        0.04,
        0.04,
        0.008,
    ]
    reference_conditions = required_reference_conditions()
    external_conditions = sorted(
        set(reference_conditions)
        | {f"C{case}R_L2" for case in range(1, 8)}
    )
    rng = random.Random(42)

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        external_root = root / "external"
        reference_path = root / "reference.json"
        order_path = root / "order.json"
        output_path = root / "summary.json"

        reference = []
        for model_index, model in enumerate(analysis.MODELS):
            for condition in reference_conditions:
                value = degraded_value(condition, model_index)
                reference.append(
                    {
                        "model": model,
                        "condition": condition,
                        "vehicle3_mAP50": value,
                        "vehicle3_mAP50_95": max(0.01, value - 0.12),
                        "vehicle4_mAP50": value - 0.01,
                        "vehicle4_mAP50_95": max(0.01, value - 0.13),
                    }
                )
        reference_path.write_text(json.dumps(reference), encoding="utf-8")

        for dataset in ("UAVDT", "DroneVehicle"):
            rows = []
            for model_index, model in enumerate(analysis.MODELS):
                for condition in external_conditions:
                    value = degraded_value(condition, model_index)
                    value += rng.uniform(-0.005, 0.005)
                    rows.append(
                        {
                            "model": model,
                            "condition": condition,
                            "max_det_300": {
                                "mAP50": value,
                                "mAP50_95": max(0.01, value - 0.12),
                            },
                        }
                    )
            dataset_dir = external_root / dataset
            dataset_dir.mkdir(parents=True)
            (dataset_dir / "all_metrics.json").write_text(
                json.dumps(rows),
                encoding="utf-8",
            )

        order = []
        for model_index, model in enumerate(analysis.MODELS):
            for case in range(1, 8):
                for level in (1, 2, 3):
                    forward = 0.4 - case * 0.01 - level * 0.02
                    reverse = forward + 0.005 * ((-1) ** case)
                    order.append(
                        {
                            "model": model,
                            "condition": f"C{case}_L{level}",
                            "mAP50": forward,
                            "mAP50_95": forward - 0.1,
                        }
                    )
                    order.append(
                        {
                            "model": model,
                            "condition": f"C{case}R_L{level}",
                            "mAP50": reverse,
                            "mAP50_95": reverse - 0.1,
                        }
                    )
        order_path.write_text(json.dumps(order), encoding="utf-8")

        sys.argv = [
            "analyze_external_transfer.py",
            "--external-metrics",
            str(external_root),
            "--reference-metrics",
            str(reference_path),
            "--order-metrics",
            str(order_path),
            "--output",
            str(output_path),
        ]
        analysis.main()
        result = json.loads(output_path.read_text(encoding="utf-8"))
        assert len(result) == 8
        assert all(row["spearman_q_BH_L2"] is not None for row in result)
        assert all(row["spearman_q_BH_L4"] is not None for row in result)
        assert all(row["composite_sign_compared"] > 0 for row in result)
        assert all(row["order_sign_compared"] > 0 for row in result)
        assert all(len(row["f2_delta_max_realizations"]) == 6 for row in result)
        headline_path = root / "headline.json"
        sys.argv = [
            "summarize_external_transfer.py",
            "--input",
            str(output_path),
            "--output",
            str(headline_path),
        ]
        summarize.main()
        headline = json.loads(headline_path.read_text(encoding="utf-8"))
        assert set(headline["clean_vs_robustness"]) == {
            "UAVDT",
            "DroneVehicle",
        }
        print("EXTERNAL_ANALYSIS_REGRESSION_OK rows=8")


if __name__ == "__main__":
    main()
