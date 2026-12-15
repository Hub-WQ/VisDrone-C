#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def as_finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite value: {value!r}")
    return number


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close_enough(left: Any, right: Any, tolerance: float = 1e-12) -> bool:
    return abs(as_finite_float(left) - as_finite_float(right)) <= tolerance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bootstrap", type=Path)
    parser.add_argument("--expected-B", type=int, default=10000)
    parser.add_argument("--expected-endpoints", type=int)
    parser.add_argument("--expected-model-rows", type=int)
    parser.add_argument("--expected-models-per-endpoint", type=int)
    parser.add_argument(
        "--expected-models",
        help="Comma-separated exact model set required at every endpoint",
    )
    parser.add_argument("--pooled-csv", type=Path)
    parser.add_argument("--models-csv", type=Path)
    parser.add_argument("--max-fast-selfcheck", type=float, default=5e-4)
    args = parser.parse_args()

    data = json.loads(args.bootstrap.read_text(encoding="utf-8"))
    errors: list[str] = []
    if data.get("B") != args.expected_B:
        errors.append(
            f"Unexpected B: expected {args.expected_B}, got {data.get('B')}"
        )
    cases = data.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise SystemExit(f"Invalid or empty cases object: {cases!r}")

    expected_models: set[str] | None = None
    if args.expected_models:
        expected_models = {
            item.strip()
            for item in args.expected_models.split(",")
            if item.strip()
        }
        if len(expected_models) != args.expected_models_per_endpoint:
            errors.append(
                "expected-models count does not match "
                "expected-models-per-endpoint"
            )

    endpoints: list[tuple[str, str]] = []
    model_keys: list[tuple[str, str, str]] = []
    seen_endpoint_keys: set[tuple[str, str]] = set()
    seen_model_keys: set[tuple[str, str, str]] = set()
    duplicate_endpoint_keys: list[tuple[str, str]] = []
    duplicate_model_keys: list[tuple[str, str, str]] = []
    ci_bad: list[tuple[Any, ...]] = []
    custom_sign_bad: list[tuple[Any, ...]] = []
    p_bad: list[tuple[Any, ...]] = []
    q_bad: list[tuple[Any, ...]] = []
    metadata_bad: list[tuple[Any, ...]] = []
    fast_selfcheck_bad: list[tuple[Any, ...]] = []
    pooled_mean_bad: list[tuple[Any, ...]] = []
    endpoint_rows: dict[tuple[str, str], dict[str, Any]] = {}

    for case, levels in cases.items():
        if not isinstance(levels, dict):
            errors.append(f"cases[{case!r}] is not an object")
            continue
        for level, endpoint in levels.items():
            endpoint_key = (str(case), str(level))
            if endpoint_key in seen_endpoint_keys:
                duplicate_endpoint_keys.append(endpoint_key)
            seen_endpoint_keys.add(endpoint_key)
            endpoints.append(endpoint_key)
            if not isinstance(endpoint, dict):
                errors.append(f"endpoint {endpoint_key} is not an object")
                continue
            endpoint_rows[endpoint_key] = endpoint

            try:
                pooled_point = as_finite_float(
                    endpoint["pooled_point_pycoco"]
                )
                pooled_custom = as_finite_float(
                    endpoint["pooled_point_custom"]
                )
                pooled_low = as_finite_float(endpoint["pooled_ci95"][0])
                pooled_high = as_finite_float(endpoint["pooled_ci95"][1])
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                errors.append(f"invalid pooled fields at {endpoint_key}: {exc}")
                continue
            if pooled_low > pooled_high:
                ci_bad.append(
                    (
                        *endpoint_key,
                        "pooled",
                        pooled_point,
                        pooled_low,
                        pooled_high,
                    )
                )
            elif not (
                pooled_low - 1e-12
                <= pooled_point
                <= pooled_high + 1e-12
            ):
                ci_bad.append(
                    (
                        *endpoint_key,
                        "pooled",
                        pooled_point,
                        pooled_low,
                        pooled_high,
                    )
                )
            for field, target in (
                ("p_two_sided_empirical", p_bad),
                ("q_BH_pooled_21", q_bad),
                ("p_holm_pooled_21", q_bad),
            ):
                try:
                    value = as_finite_float(endpoint[field])
                    if not 0.0 <= value <= 1.0:
                        raise ValueError(f"outside [0,1]: {value}")
                except (KeyError, TypeError, ValueError) as exc:
                    target.append((*endpoint_key, "pooled", field, str(exc)))

            rows = endpoint.get("models")
            if not isinstance(rows, list):
                errors.append(f"{endpoint_key} models is not a list")
                continue
            if (
                args.expected_models_per_endpoint is not None
                and len(rows) != args.expected_models_per_endpoint
            ):
                errors.append(
                    f"{endpoint_key} has {len(rows)} model rows, "
                    f"expected {args.expected_models_per_endpoint}"
                )
            endpoint_model_names: set[str] = set()
            pycoco_values: list[float] = []
            custom_values: list[float] = []
            for row in rows:
                if not isinstance(row, dict):
                    errors.append(f"{endpoint_key} contains a non-object row")
                    continue
                model = str(row.get("model", ""))
                key = (*endpoint_key, model)
                model_keys.append(key)
                if key in seen_model_keys:
                    duplicate_model_keys.append(key)
                seen_model_keys.add(key)
                endpoint_model_names.add(model)
                if str(row.get("case", "")) != str(case):
                    metadata_bad.append((key, "case", row.get("case")))
                if str(row.get("level", "")) != str(level):
                    metadata_bad.append((key, "level", row.get("level")))
                try:
                    pycoco = as_finite_float(row["point_pycoco"])
                    custom = as_finite_float(row["point_custom"])
                    low = as_finite_float(row["ci95"][0])
                    high = as_finite_float(row["ci95"][1])
                    as_finite_float(
                        row["bootstrap_bias_pycoco_minus_fast"]
                    )
                    fast_diff = as_finite_float(
                        row["fast_selfcheck_maxdiff"]
                    )
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    errors.append(f"invalid model fields at {key}: {exc}")
                    continue
                pycoco_values.append(pycoco)
                custom_values.append(custom)
                if (
                    abs(pycoco) > 1e-3
                    and abs(custom) > 1e-6
                    and pycoco * custom < 0
                ):
                    custom_sign_bad.append((*key, custom, pycoco))
                if low > high:
                    ci_bad.append((*key, pycoco, low, high))
                elif not (low - 1e-12 <= pycoco <= high + 1e-12):
                    ci_bad.append((*key, pycoco, low, high))
                if fast_diff < 0.0 or fast_diff > args.max_fast_selfcheck + 1e-12:
                    fast_selfcheck_bad.append((*key, fast_diff))
                for field, target in (
                    ("p_two_sided_empirical", p_bad),
                    ("q_BH_model_level", q_bad),
                    ("p_holm_model_level", q_bad),
                ):
                    try:
                        value = as_finite_float(row[field])
                        if not 0.0 <= value <= 1.0:
                            raise ValueError(f"outside [0,1]: {value}")
                    except (KeyError, TypeError, ValueError) as exc:
                        target.append((*key, field, str(exc)))

            if args.expected_models_per_endpoint is not None:
                if len(endpoint_model_names) != len(rows):
                    errors.append(
                        f"{endpoint_key} has duplicate model names in models"
                    )
                if (
                    expected_models is not None
                    and endpoint_model_names != expected_models
                ):
                    errors.append(
                        f"{endpoint_key} model set mismatch: "
                        f"missing={sorted(expected_models - endpoint_model_names)} "
                        f"extra={sorted(endpoint_model_names - expected_models)}"
                    )
            if pycoco_values and not close_enough(
                sum(pycoco_values) / len(pycoco_values), pooled_point
            ):
                pooled_mean_bad.append(
                    (
                        *endpoint_key,
                        "pycoco",
                        sum(pycoco_values) / len(pycoco_values),
                        pooled_point,
                    )
                )
            if custom_values and not close_enough(
                sum(custom_values) / len(custom_values), pooled_custom
            ):
                pooled_mean_bad.append(
                    (
                        *endpoint_key,
                        "custom",
                        sum(custom_values) / len(custom_values),
                        pooled_custom,
                    )
                )

    if (
        args.expected_endpoints is not None
        and len(endpoints) != args.expected_endpoints
    ):
        errors.append(
            f"Unexpected endpoints: expected {args.expected_endpoints}, "
            f"got {len(endpoints)}"
        )
    if (
        args.expected_model_rows is not None
        and len(model_keys) != args.expected_model_rows
    ):
        errors.append(
            f"Unexpected model rows: expected {args.expected_model_rows}, "
            f"got {len(model_keys)}"
        )
    if duplicate_endpoint_keys:
        errors.append(f"duplicate endpoint keys: {duplicate_endpoint_keys[:5]}")
    if duplicate_model_keys:
        errors.append(f"duplicate model keys: {duplicate_model_keys[:5]}")

    if args.pooled_csv:
        rows = csv_rows(args.pooled_csv)
        if len(rows) != len(endpoint_rows):
            errors.append(
                f"pooled CSV has {len(rows)} rows, expected {len(endpoint_rows)}"
            )
        csv_keys: set[tuple[str, str]] = set()
        for index, row in enumerate(rows, 2):
            key = (row["case"], row["level"])
            if key in csv_keys:
                errors.append(f"pooled CSV duplicate key at line {index}: {key}")
            csv_keys.add(key)
            endpoint = endpoint_rows.get(key)
            if endpoint is None:
                errors.append(f"pooled CSV unknown key at line {index}: {key}")
                continue
            comparisons = (
                ("pooled_point_custom", endpoint["pooled_point_custom"]),
                ("pooled_point_pycoco", endpoint["pooled_point_pycoco"]),
                ("pooled_ci95_low", endpoint["pooled_ci95"][0]),
                ("pooled_ci95_high", endpoint["pooled_ci95"][1]),
                ("p_two_sided_empirical", endpoint["p_two_sided_empirical"]),
                ("q_BH_pooled_21", endpoint["q_BH_pooled_21"]),
                ("p_holm_pooled_21", endpoint["p_holm_pooled_21"]),
            )
            for field, expected in comparisons:
                if not close_enough(row[field], expected):
                    errors.append(
                        f"pooled CSV mismatch {key} {field}: "
                        f"{row[field]} != {expected}"
                    )

    if args.models_csv:
        rows = csv_rows(args.models_csv)
        if len(rows) != len(model_keys):
            errors.append(
                f"models CSV has {len(rows)} rows, expected {len(model_keys)}"
            )
        csv_keys: set[tuple[str, str, str]] = set()
        for index, row in enumerate(rows, 2):
            key = (row["case"], row["level"], row["model"])
            if key in csv_keys:
                errors.append(f"models CSV duplicate key at line {index}: {key}")
            csv_keys.add(key)
            endpoint = endpoint_rows.get((key[0], key[1]))
            source_rows = endpoint.get("models", []) if endpoint else []
            source = next(
                (item for item in source_rows if item.get("model") == key[2]),
                None,
            )
            if source is None:
                errors.append(f"models CSV unknown key at line {index}: {key}")
                continue
            comparisons = (
                ("point_custom", source["point_custom"]),
                ("point_pycoco", source["point_pycoco"]),
                ("ci95_low", source["ci95"][0]),
                ("ci95_high", source["ci95"][1]),
                ("p_two_sided_empirical", source["p_two_sided_empirical"]),
                ("q_BH_model_level", source["q_BH_model_level"]),
                ("p_holm_model_level", source["p_holm_model_level"]),
                (
                    "bootstrap_bias_pycoco_minus_fast",
                    source["bootstrap_bias_pycoco_minus_fast"],
                ),
                ("fast_selfcheck_maxdiff", source["fast_selfcheck_maxdiff"]),
            )
            for field, expected in comparisons:
                if not close_enough(row[field], expected):
                    errors.append(
                        f"models CSV mismatch {key} {field}: "
                        f"{row[field]} != {expected}"
                    )

    print("bootstrap_B", data.get("B"))
    print("cases", len(cases))
    print("endpoints", len(endpoints))
    print("unique_endpoint_keys", len(seen_endpoint_keys))
    print("model_rows", len(model_keys))
    print("unique_model_keys", len(seen_model_keys))
    print("ci_bad", len(ci_bad))
    print("custom_sign_bad", len(custom_sign_bad))
    print("p_bad", len(p_bad))
    print("q_bad", len(q_bad))
    print("metadata_bad", len(metadata_bad))
    print("fast_selfcheck_bad", len(fast_selfcheck_bad))
    print("pooled_mean_bad", len(pooled_mean_bad))
    print("structural_errors", len(errors))
    for label, failures in (
        ("errors", errors),
        ("ci_bad_examples", [str(item) for item in ci_bad[:5]]),
        ("custom_bad_examples", [str(item) for item in custom_sign_bad[:5]]),
        ("p_bad_examples", [str(item) for item in p_bad[:5]]),
        ("q_bad_examples", [str(item) for item in q_bad[:5]]),
        ("metadata_bad_examples", [str(item) for item in metadata_bad[:5]]),
        (
            "fast_selfcheck_bad_examples",
            [str(item) for item in fast_selfcheck_bad[:5]],
        ),
        (
            "pooled_mean_bad_examples",
            [str(item) for item in pooled_mean_bad[:5]],
        ),
    ):
        if failures:
            print(label, failures)
    if any(
        (
            errors,
            ci_bad,
            custom_sign_bad,
            p_bad,
            q_bad,
            metadata_bad,
            fast_selfcheck_bad,
            pooled_mean_bad,
        )
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
