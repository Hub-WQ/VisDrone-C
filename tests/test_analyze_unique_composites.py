from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import analyze_unique_composites as analysis


def main() -> None:
    families = (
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
    )
    conditions = {"clean"}
    conditions.update(
        f"{family}_L{level}"
        for family in families
        for level in range(5)
    )
    conditions.update(
        f"{case}_L{level}"
        for case, levels in (
            ("C1", (1, 2, 3)),
            ("C2", (1, 2, 3)),
            ("C3", (1, 2, 3)),
            ("C4", (1, 2, 3)),
            ("C5", (1, 2, 3)),
            ("C6", (1, 2, 3)),
            ("C7", (1, 2, 3)),
            ("C8", (0, 1, 2)),
        )
        for level in levels
    )
    conditions.update(
        f"{prefix}_L{level}"
        for prefix in analysis.F2_COMPONENTS
        for level in (1, 2, 3)
    )
    values = []
    for model in analysis.MODELS:
        for condition in conditions:
            composite = condition.startswith("C") or condition.startswith("F2_")
            value = 0.8 if composite else 1.0
            values.append(
                {
                    "model": model,
                    "condition": condition,
                    "mAP50": value,
                    "mAP50_95": value,
                }
            )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        metrics_path = root / "metrics.json"
        output_path = root / "unique.json"
        metrics_path.write_text(json.dumps(values), encoding="utf-8")
        sys.argv = [
            "analyze_unique_composites.py",
            "--metrics",
            str(metrics_path),
            "--output",
            str(output_path),
        ]
        analysis.main()
        result = json.loads(output_path.read_text(encoding="utf-8"))
        assert result["status"] == "complete"
        assert len(result["rows"]) == 132
        assert all(summary["n_unique_units"] == 33 for summary in result["model_summary"])
        assert all(
            abs(summary["mean_delta_max_mAP50"] - 0.2) < 1e-12
            for summary in result["model_summary"]
        )
        assert result["canonical_summary"] == {
            "n_unique_units": 33,
            "n_model_unit_observations": 132,
            "n_positive_mAP50": 132,
            "positive_fraction_mAP50": 1.0,
        }
        assert result["nominal_summary"] == {
            "n_composite_conditions": 42,
            "n_model_observations": 168,
            "n_positive_mAP50": 168,
            "positive_fraction_mAP50": 1.0,
        }
        assert result["repeated_realization_summary"] == {
            "n_repeated_units": 9,
            "n_repeated_model_unit_cases": 36,
            "n_canonical_positive_mAP50": 36,
            "n_all_realizations_positive_mAP50": 36,
        }
    print("ANALYZE_UNIQUE_COMPOSITES_REGRESSION_OK")


if __name__ == "__main__":
    main()
