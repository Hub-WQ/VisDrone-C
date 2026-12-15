"""Portable path defaults for VisDrone-C.

All paths can be overridden without editing source files:

* ``VISDRONE_C_ROOT``: repository root.
* ``VISDRONE_C_DATA_ROOT``: input data and generated benchmark images.
* ``VISDRONE_C_OUTPUT_ROOT``: detections, metrics, logs, and trained weights.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


REPO_ROOT = _env_path("VISDRONE_C_ROOT", Path(__file__).resolve().parents[1])
DATA_ROOT = _env_path("VISDRONE_C_DATA_ROOT", REPO_ROOT / "data")
OUTPUT_ROOT = _env_path("VISDRONE_C_OUTPUT_ROOT", REPO_ROOT / "outputs")

VISDRONE_DATASET_ROOT = DATA_ROOT / "VisDrone"
VISDRONE_C_ROOT = DATA_ROOT / "VisDrone-C"
GENERATED_ROOT = DATA_ROOT / "generated"
EXTERNAL_DATASETS_ROOT = DATA_ROOT / "external"
HAZYDET_ROOT = EXTERNAL_DATASETS_ROOT / "HazyDet"
DRONEVEHICLE_DAY_ROOT = EXTERNAL_DATASETS_ROOT / "DroneVehicle-DayTest-v1"
DETECTIONS_ROOT = DATA_ROOT / "detections"

RUNS_ROOT = OUTPUT_ROOT / "runs"
V3_OUTPUT_ROOT = OUTPUT_ROOT / "v3_order_shared"
ANALYSIS_OUTPUT_ROOT = OUTPUT_ROOT / "analysis"
