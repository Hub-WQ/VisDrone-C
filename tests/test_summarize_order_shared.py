from __future__ import annotations

import json
import csv
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import summarize_order_shared as summary


def main() -> None:
    models = ["m1", "m2"]
    metrics = []
    order_models = []
    for model in models:
        for condition, value in (
            ("C1_L2", 0.40),
            ("C1R_L2", 0.40),
        ):
            metrics.append(
                {
                    "model": model,
                    "condition": condition,
                    "mAP50": value,
                    "mAP50_95": value - 0.1,
                }
            )
        order_models.append(
            {
                "model": model,
                "forward": "C1_L2",
                "reverse": "C1R_L2",
                "ci95": [0.0, 0.0],
                "q_BH_model_level": 0.5,
                "p_holm_model_level": 0.5,
                "fast_selfcheck_maxdiff": 0.0,
            }
        )
    bootstrap = {
        "B": 10000,
        "seed": 42,
        "cases": {
            "C1": {
                "2": {
                    "models": order_models,
                    "pooled_point_pycoco": 0.0,
                    "pooled_ci95": [0.0, 0.0],
                    "p_two_sided_empirical": 1.0,
                    "q_BH_pooled_21": 1.0,
                    "p_holm_pooled_21": 1.0,
                }
            }
        },
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        bootstrap_path = root / "bootstrap.json"
        metrics_path = root / "metrics.json"
        output_path = root / "headline.json"
        bootstrap_path.write_text(json.dumps(bootstrap), encoding="utf-8")
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        sys.argv = [
            "summarize_order_shared.py",
            "--bootstrap",
            str(bootstrap_path),
            "--metrics",
            str(metrics_path),
            "--output",
            str(output_path),
        ]
        summary.main()
        result = json.loads(output_path.read_text(encoding="utf-8"))
        row = result["endpoints"][0]
        assert row["metric_sign_zero_pairs"] == 2
        assert row["metric_sign_compared"] == 0
        with (root / "headline_models.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            model_rows = list(csv.DictReader(handle))
        assert model_rows[0]["reverse_minus_forward_mAP50_95"] == "0.0"
    print("SUMMARIZE_ORDER_SHARED_REGRESSION_OK")


if __name__ == "__main__":
    main()
