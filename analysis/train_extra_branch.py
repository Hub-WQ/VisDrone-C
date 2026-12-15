#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import os
import shutil
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import train_multiseed_order_aug as shared

EXTRA_BRANCHES = {
    "b2_rain": "rain",
    "b3_dim": "dim",
    "b4_dim_rain": "dim_rain",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=tuple(shared.ARCHES), required=True)
    parser.add_argument("--seed", type=int, choices=(123, 456), required=True)
    parser.add_argument(
        "--branch", choices=tuple(EXTRA_BRANCHES), required=True
    )
    args = parser.parse_args()

    arch_spec = shared.ARCHES[args.arch]
    corruption = EXTRA_BRANCHES[args.branch]
    prefix = arch_spec["prefix"]
    name = f"{prefix}_seed{args.seed}_{args.branch}"
    base_checkpoint = (
        shared.RUNS / f"{prefix}_seed{args.seed}" / "weights" / "best.pt"
    )
    if not base_checkpoint.is_file():
        raise FileNotFoundError(base_checkpoint)

    output = shared.RUNS / name
    marker = shared.RUNS / f"{name}.complete"
    checkpoint = output / "weights" / "best.pt"
    if marker.is_file():
        print(f"EXTRA_BRANCH_SKIP {name}", flush=True)
        return

    free_bytes = shutil.disk_usage(str(PROJECT)).free
    if free_bytes < 12 * 1024**3:
        raise RuntimeError(f"Only {free_bytes / 1024**3:.1f} GiB free")

    shared.augmentation._CORRUPT_FN = shared.augmentation.make_corrupt_fn(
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
                f"EXTRA_BRANCH_RECOVER_EVAL {name} rows={trained_rows}",
                flush=True,
            )
            shared.evaluate_branch(name, checkpoint)
            (output / "weights" / "last.pt").unlink(missing_ok=True)
            marker.write_text(f"{name}\n", encoding="utf-8")
            return
        last = output / "weights" / "last.pt"
        if last.is_file():
            print(
                f"EXTRA_BRANCH_RESUME {name} rows={trained_rows}",
                flush=True,
            )
            model = arch_spec["class"](str(last))
            model.train(resume=True)
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            del model
            gc.collect()
            shared.torch.cuda.empty_cache()
            shared.evaluate_branch(name, checkpoint)
            last.unlink(missing_ok=True)
            marker.write_text(f"{name}\n", encoding="utf-8")
            return
        quarantine = output.with_name(
            f"{output.name}.incomplete_"
            f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
        )
        if quarantine.exists():
            raise FileExistsError(quarantine)
        print(f"EXTRA_BRANCH_QUARANTINE {name} -> {quarantine}", flush=True)
        output.rename(quarantine)

    print(
        f"EXTRA_BRANCH_START arch={args.arch} seed={args.seed} "
        f"branch={args.branch}",
        flush=True,
    )
    model = arch_spec["class"](str(base_checkpoint))
    model.train(
        data=str(shared.ROOT / "data" / "VisDrone" / "visdrone.yaml"),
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
        seed=args.seed,
        deterministic=True,
        project=str(shared.RUNS),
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
    shared.torch.cuda.empty_cache()
    shared.evaluate_branch(name, checkpoint)
    (output / "weights" / "last.pt").unlink(missing_ok=True)
    marker.write_text(f"{name}\n", encoding="utf-8")
    print(f"EXTRA_BRANCH_COMPLETE {name}", flush=True)


if __name__ == "__main__":
    main()
