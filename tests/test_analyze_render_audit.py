#!/usr/bin/env python3
"""Regression test for controlled render-grid analysis."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import analyze_render_audit as analysis


def metric_value(tag: str, spec: dict, model_index: int) -> float:
    if spec["condition"] == "clean":
        return 0.4 - model_index * 0.01
    if tag == "C2Alpha" and spec.get("kind") == "near":
        return (
            0.4
            - model_index * 0.01
            - 0.2 * float(spec["alpha"])
        )
    return 0.38 - model_index * 0.01 - 0.01 * (sum(spec["condition"].encode()) % 5)


def main() -> None:
    config = analysis.load_config(
        str(analysis.PROJECT / "configs" / "corruptions.yaml")
    )
    specs = {
        **{
            grid: analysis.grids.condition_specs(grid, config)
            for grid in analysis.GRID_TAGS
        },
        "C2Factor": analysis.factor.specs(),
        "C2Alpha": analysis.alpha.specs(),
    }
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for tag, tag_specs in specs.items():
            rows = []
            for model_index, model in enumerate(analysis.MODELS):
                for spec in tag_specs:
                    value = metric_value(tag, spec, model_index)
                    rows.append(
                        {
                            "model": model,
                            "condition": spec["condition"],
                            "mAP50": value,
                            "mAP50_95": value - 0.1,
                        }
                    )
            target = root / tag
            target.mkdir(parents=True)
            (target / "all_metrics.json").write_text(
                json.dumps(rows),
                encoding="utf-8",
            )
        output = root / "analysis.json"
        sys.argv = [
            "analyze_render_audit.py",
            "--metrics-root",
            str(root),
            "--output",
            str(output),
        ]
        analysis.main()
        result = json.loads(output.read_text(encoding="utf-8"))
        assert result["status"] == "complete"
        assert len(result["condition_rows"]) == 556
        assert all(
            len(result["grid_order_effects"][grid][model]) == 9
            for grid in analysis.GRID_TAGS
            for model in analysis.MODELS
        )
        assert all(
            result["alpha_response"][model][
                "interpolated_alpha_50pct_range"
            ] is not None
            for model in analysis.MODELS
        )
        print("RENDER_AUDIT_ANALYSIS_REGRESSION_OK conditions=139")


if __name__ == "__main__":
    main()
