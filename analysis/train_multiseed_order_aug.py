#!/usr/bin/env python3
"""Train five corruption-order branches for the missing model seeds."""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
sys.path.insert(0, str(ROOT))

import train_order_aug as augmentation  # noqa: E402
import torch  # noqa: E402
from ultralytics import RTDETR, YOLO  # noqa: E402
from utils.paths import RUNS_ROOT  # noqa: E402

RUNS = RUNS_ROOT
BRANCHES = {
    "b1_cont": None,
    "b5_rain_dim": "rain_dim",
}
ARCHES = {
    "yolo11n": {
        "prefix": "yolo11n",
        "class": YOLO,
        "batch": 16,
    },
    "rtdetr_l": {
        "prefix": "rtdetr_l",
        "class": RTDETR,
        "batch": 4,
    },
}


def evaluate_branch(name: str, checkpoint: Path) -> None:
    conditions = ("clean", "rain_L2", "C2_L2", "LL2_R2", "C2_L3")
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(ROOT / "scripts" / "06_eval_corruptions.py"),
            "--model",
            str(checkpoint),
            "--name",
            name,
            "--conditions",
            *conditions,
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(ROOT / "v3_order_shared" / "evaluate_branch_pycoco.py"),
            "--branch",
            name,
            "--conditions",
            ",".join(conditions),
        ],
        cwd=ROOT,
        check=True,
    )


def main() -> None:
    for arch, arch_spec in ARCHES.items():
        for seed in (123, 456):
            base = RUNS / f"{arch_spec['prefix']}_seed{seed}" / "weights" / "best.pt"
            if not base.is_file():
                raise FileNotFoundError(base)
            for branch, corruption in BRANCHES.items():
                free_bytes = shutil.disk_usage(str(PROJECT)).free
                if free_bytes < 12 * 1024**3:
                    raise RuntimeError(
                        f"Refusing to continue with only {free_bytes / 1024**3:.1f} GiB free"
                    )
                name = f"{arch_spec['prefix']}_seed{seed}_{branch}"
                output = RUNS / name
                marker = RUNS / f"{name}.complete"
                checkpoint = output / "weights" / "best.pt"
                if marker.is_file():
                    print(
                        f"MULTISEED_BRANCH_SKIP arch={arch} seed={seed} "
                        f"branch={branch}",
                        flush=True,
                    )
                    continue
                augmentation._CORRUPT_FN = augmentation.make_corrupt_fn(
                    corruption
                )
                if output.exists():
                    results = output / "results.csv"
                    trained_rows = (
                        len(results.read_text(encoding="utf-8").splitlines()) - 1
                        if results.is_file()
                        else 0
                    )
                    if checkpoint.is_file() and trained_rows >= 20:
                        print(
                            f"MULTISEED_BRANCH_RECOVER_EVAL arch={arch} "
                            f"seed={seed} branch={branch}",
                            flush=True,
                        )
                        evaluate_branch(name, checkpoint)
                        (output / "weights" / "last.pt").unlink(missing_ok=True)
                        marker.write_text(
                            f"{name}\n",
                            encoding="utf-8",
                        )
                        continue
                    last = output / "weights" / "last.pt"
                    if last.is_file():
                        print(
                            f"MULTISEED_BRANCH_RESUME arch={arch} seed={seed} "
                            f"branch={branch} trained_rows={trained_rows}",
                            flush=True,
                        )
                        model = arch_spec["class"](str(last))
                        model.train(resume=True)
                        if not checkpoint.is_file():
                            raise FileNotFoundError(checkpoint)
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()
                        evaluate_branch(name, checkpoint)
                        last.unlink(missing_ok=True)
                        marker.write_text(f"{name}\n", encoding="utf-8")
                        print(
                            f"MULTISEED_BRANCH_COMPLETE arch={arch} "
                            f"seed={seed} branch={branch} resumed=true",
                            flush=True,
                        )
                        continue
                    quarantine = output.with_name(
                        f"{output.name}.incomplete_"
                        f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
                    )
                    if quarantine.exists():
                        raise FileExistsError(quarantine)
                    print(
                        f"MULTISEED_BRANCH_QUARANTINE_INCOMPLETE "
                        f"arch={arch} seed={seed} branch={branch} "
                        f"from={output} to={quarantine}",
                        flush=True,
                    )
                    output.rename(quarantine)
                print(
                    f"MULTISEED_BRANCH_START arch={arch} seed={seed} "
                    f"branch={branch}",
                    flush=True,
                )
                model = arch_spec["class"](str(base))
                model.train(
                    data=str(ROOT / "data" / "VisDrone" / "visdrone.yaml"),
                    epochs=20,
                    imgsz=640,
                    batch=arch_spec["batch"],
                    optimizer="SGD",
                    lr0=0.001,
                    lrf=0.01,
                    momentum=0.937,
                    weight_decay=0.0005,
                    warmup_epochs=3,
                    patience=0,
                    seed=seed,
                    deterministic=True,
                    project=str(RUNS),
                    name=name,
                    exist_ok=False,
                    plots=False,
                    val=True,
                    workers=8,
                    device=0,
                )
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
                del model
                gc.collect()
                torch.cuda.empty_cache()
                evaluate_branch(name, checkpoint)
                (output / "weights" / "last.pt").unlink(missing_ok=True)
                marker.write_text(f"{name}\n", encoding="utf-8")
                print(
                    f"MULTISEED_BRANCH_COMPLETE arch={arch} seed={seed} "
                    f"branch={branch}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
