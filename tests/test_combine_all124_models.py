#!/usr/bin/env python3
"""Regression test for the 4+4+4 all-condition merge."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import combine_all124_models as combine


def make_rows(models: tuple[str, ...], offset: float) -> list[dict]:
    conditions = ["clean"] + [f"condition_{index:03d}" for index in range(1, 124)]
    rows = []
    for model_index, model in enumerate(models):
        for condition_index, condition in enumerate(conditions):
            map50 = (
                0.45
                - model_index * 0.003
                - (0.0 if condition == "clean" else 0.002 * (condition_index % 7))
                + offset
            )
            rows.append(
                {
                    "status": "complete",
                    "model": model,
                    "condition": condition,
                    "mAP50": map50,
                    "mAP50_95": map50 - 0.1,
                }
            )
    return rows


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        paths = {}
        for name, models, offset in (
            ("old", combine.OLD_MODELS, 0.0),
            ("extra", combine.EXTRA_MODELS, -0.001),
            ("new", combine.NEW_MODELS, -0.002),
        ):
            path = root / f"{name}.json"
            path.write_text(
                json.dumps(make_rows(models, offset)),
                encoding="utf-8",
            )
            paths[name] = path
        output = root / "output"
        sys.argv = [
            "combine_all124_models.py",
            "--old",
            str(paths["old"]),
            "--extra",
            str(paths["extra"]),
            "--new",
            str(paths["new"]),
            "--output-dir",
            str(output),
        ]
        combine.main()
        audit = json.loads(
            (output / "all124_combine_audit.json").read_text(encoding="utf-8")
        )
        assert audit["status"] == "complete"
        assert audit["conditions"] == 124
        assert audit["rows"] == 12 * 124
        assert len(audit["models"]) == 12
        families = json.loads(
            (output / "all124_family_summary_12.json").read_text(encoding="utf-8")
        )
        assert len(families) == 4
        assert all(row["n_seeds"] == 3 for row in families)
        print("COMBINE_ALL124_MODELS_REGRESSION_OK models=12 rows=1488")


if __name__ == "__main__":
    main()
