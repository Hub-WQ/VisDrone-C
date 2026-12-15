#!/usr/bin/env python3
"""Merge point, rank-Bootstrap, and multiplicity results into final calls."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


def atomic_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headline", type=Path, required=True)
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    headline = json.loads(args.headline.read_text(encoding="utf-8"))
    bootstrap = json.loads(args.bootstrap.read_text(encoding="utf-8"))
    if bootstrap.get("draws") != 10_000:
        raise RuntimeError("Expected the final B=10,000 external rank bootstrap")
    headline_rows = {
        (row["dataset"], row["model"]): row for row in headline["rows"]
    }
    bootstrap_rows = {
        (row["dataset"], row["model"]): row for row in bootstrap["rows"]
    }
    if set(headline_rows) != set(bootstrap_rows):
        raise RuntimeError("Headline and bootstrap model/dataset keys differ")

    rows = []
    for key in sorted(headline_rows):
        point = headline_rows[key]
        boot = bootstrap_rows[key]
        for level in ("L2", "L4"):
            rho = float(point[f"spearman_{level}"])
            ci_low, ci_high = boot["results"][level]["spearman_ci95"]
            q_value = float(point[f"spearman_q_BH_{level}"])
            top3 = int(point[f"top3_hits_{level}"])
            rho95 = float(point[f"spearman_95_{level}"])
            criteria = {
                "rho_positive": rho > 0,
                "ci_excludes_zero": float(ci_low) > 0,
                "BH_q_below_0.05": q_value < 0.05,
                "top3_at_least_2": top3 >= 2,
                "mAP95_rho_positive": rho95 > 0,
            }
            rows.append(
                {
                    "dataset": key[0],
                    "model": key[1],
                    "level": level,
                    "spearman": rho,
                    "ci95_low": float(ci_low),
                    "ci95_high": float(ci_high),
                    "q_BH_16": q_value,
                    "top3_hits": top3,
                    "spearman_mAP50_95": rho95,
                    **criteria,
                    "replicates": all(criteria.values()),
                }
            )

    counts = {}
    for dataset in ("UAVDT", "DroneVehicle"):
        subset = [row for row in rows if row["dataset"] == dataset]
        counts[dataset] = {
            "L2_replicates": sum(
                row["level"] == "L2" and row["replicates"] for row in subset
            ),
            "L4_replicates": sum(
                row["level"] == "L4" and row["replicates"] for row in subset
            ),
            "n_models": len(subset) // 2,
        }
    result = {
        "status": "complete",
        "bootstrap_draws": bootstrap["draws"],
        "bootstrap_seed": bootstrap["seed"],
        "criteria": (
            "positive Spearman, positive 95% CI lower bound, BH q<0.05, "
            "Top-3 hits>=2, and positive mAP50-95 Spearman"
        ),
        "replication_counts": counts,
        "rows": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_dir / "external_replication_final.json", result)
    atomic_csv(args.output_dir / "external_replication_final.csv", rows)
    print(
        "EXTERNAL_REPLICATION_FINAL "
        + " ".join(
            f"{dataset}=L2:{value['L2_replicates']}/{value['n_models']},"
            f"L4:{value['L4_replicates']}/{value['n_models']}"
            for dataset, value in counts.items()
        )
    )


if __name__ == "__main__":
    main()
