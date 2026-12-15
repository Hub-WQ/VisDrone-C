#!/usr/bin/env python3
"""Build dataset manifests and COCO GT for the frozen external datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2

VISDRONE_CATEGORIES = {
    3: "car",
    4: "van",
    5: "truck",
    8: "bus",
}
UAVDT_CLASSES = {3, 5, 8}
DRONEVEHICLE_CLASSES = {3, 4, 5, 8}
DRONEVEHICLE_NAME_MAP = {
    "car": 3,
    "van": 4,
    "truck": 5,
    "bus": 8,
    "freightcar": "ignore",
    "freight_car": "ignore",
    "feright_car": "ignore",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def image_size(path: Path) -> tuple[int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unreadable image: {path}")
    height, width = image.shape[:2]
    return int(width), int(height)


def add_annotation(
    annotations: list[dict[str, Any]],
    next_id: int,
    image_id: int,
    class_id: int,
    bbox: list[float],
    *,
    crowd: bool,
) -> int:
    x1, y1, x2, y2 = map(float, bbox)
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    if width <= 0 or height <= 0:
        return next_id
    annotations.append(
        {
            "id": next_id,
            "image_id": image_id,
            "category_id": class_id + 1,
            "bbox": [x1, y1, width, height],
            "area": width * height,
            "iscrowd": int(crowd),
        }
    )
    return next_id + 1


def build_uavdt(manifest_path: Path, output_root: Path) -> None:
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = source["records"]
    images = []
    annotations: list[dict[str, Any]] = []
    dataset_records = []
    next_annotation_id = 1
    allowed = UAVDT_CLASSES

    for index, record in enumerate(records):
        image_path = Path(record["image_path"])
        label_path = Path(record["label_path"])
        ignore_path = Path(record["ignore_path"])
        width, height = image_size(image_path)
        image_id = index + 1
        images.append(
            {
                "id": image_id,
                "file_name": f"{record['image_id']}.jpg",
                "width": width,
                "height": height,
            }
        )
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            if class_id not in allowed:
                continue
            cx, cy, box_width, box_height = map(float, parts[1:])
            next_annotation_id = add_annotation(
                annotations,
                next_annotation_id,
                image_id,
                class_id,
                [
                    (cx - box_width / 2) * width,
                    (cy - box_height / 2) * height,
                    (cx + box_width / 2) * width,
                    (cy + box_height / 2) * height,
                ],
                crowd=False,
            )
        for line in ignore_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 4:
                continue
            x, y, box_width, box_height = map(float, parts)
            crowd_box = [x, y, x + box_width, y + box_height]
            for class_id in sorted(allowed):
                next_annotation_id = add_annotation(
                    annotations,
                    next_annotation_id,
                    image_id,
                    class_id,
                    crowd_box,
                    crowd=True,
                )
        dataset_records.append(
            {
                "image_id": image_id,
                "stem": record["image_id"],
                "image_path": str(image_path),
                "width": width,
                "height": height,
                "crop_box": [0, 0, width, height],
                "sequence": record["sequence"],
                "mapped_classes": sorted(allowed),
            }
        )

    build_common(
        output_root,
        name="UAVDT",
        source_manifest=manifest_path,
        images=images,
        annotations=annotations,
        records=dataset_records,
        classes=allowed,
    )


def parse_polygon(obj: ET.Element) -> tuple[list[float] | None, bool]:
    if obj.find("point") is not None:
        return None, False
    polygon = obj.find("polygon")
    if polygon is not None:
        xs = [float(polygon.find(f"x{i}").text) for i in range(1, 5)]
        ys = [float(polygon.find(f"y{i}").text) for i in range(1, 5)]
        return [min(xs), min(ys), max(xs), max(ys)], False
    box = obj.find("bndbox")
    if box is None:
        raise RuntimeError("XML object has neither polygon nor bndbox")
    return [
        float(box.find("xmin").text),
        float(box.find("ymin").text),
        float(box.find("xmax").text),
        float(box.find("ymax").text),
    ], True


def clip_box_to_crop(
    box: list[float],
    crop: tuple[float, float, float, float],
) -> list[float] | None:
    x1, y1, x2, y2 = box
    cx1, cy1, cx2, cy2 = crop
    ix1 = max(x1, cx1)
    iy1 = max(y1, cy1)
    ix2 = min(x2, cx2)
    iy2 = min(y2, cy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return [ix1 - cx1, iy1 - cy1, ix2 - cx1, iy2 - cy1]


def build_dronevehicle(manifest_path: Path, output_root: Path) -> None:
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source["status"] != "complete":
        raise SystemExit("DroneVehicle extractor manifest is not complete")
    records = source["records"]
    images = []
    annotations: list[dict[str, Any]] = []
    dataset_records = []
    next_annotation_id = 1
    allowed = DRONEVEHICLE_CLASSES
    crop = (100.0, 100.0, 740.0, 612.0)
    crop_width = int(crop[2] - crop[0])
    crop_height = int(crop[3] - crop[1])
    class_counts: dict[str, int] = {}
    ignored_freight = 0
    dropped_outside = 0
    point_objects_excluded = 0

    image_root = manifest_path.parent / "images"
    annotation_root = manifest_path.parent / "annotations_xml"
    for index, record in enumerate(records):
        stem = str(record["stem"])
        image_path = image_root / f"{stem}.jpg"
        annotation_path = annotation_root / f"{stem}.xml"
        image_id = index + 1
        images.append(
            {
                "id": image_id,
                "file_name": f"{stem}.jpg",
                "width": crop_width,
                "height": crop_height,
            }
        )
        root = ET.fromstring(annotation_path.read_bytes())
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower().replace(" ", "_")
            class_id = DRONEVEHICLE_NAME_MAP.get(name)
            if class_id is None:
                raise RuntimeError(f"Unknown DroneVehicle class: {name!r}")
            box, _is_bndbox = parse_polygon(obj)
            if box is None:
                point_objects_excluded += 1
                continue
            clipped = clip_box_to_crop(box, crop)
            if clipped is None:
                dropped_outside += 1
                continue
            class_counts[name] = class_counts.get(name, 0) + 1
            difficult = int(float(obj.findtext("difficult") or "0"))
            if class_id == "ignore":
                ignored_freight += 1
                for mapped_class in sorted(allowed):
                    next_annotation_id = add_annotation(
                        annotations,
                        next_annotation_id,
                        image_id,
                        mapped_class,
                        clipped,
                        crowd=True,
                    )
                continue
            next_annotation_id = add_annotation(
                annotations,
                next_annotation_id,
                image_id,
                int(class_id),
                clipped,
                crowd=bool(difficult),
            )
        dataset_records.append(
            {
                "image_id": image_id,
                "stem": stem,
                "image_path": str(image_path),
                "width": crop_width,
                "height": crop_height,
                "crop_box": [int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3])],
                "sequence": None,
                "mapped_classes": sorted(allowed),
            }
        )

    build_common(
        output_root,
        name="DroneVehicle",
        source_manifest=manifest_path,
        images=images,
        annotations=annotations,
        records=dataset_records,
        classes=allowed,
        extra={
            "source_class_counts_after_crop": class_counts,
            "freight_car_ignore_instances": ignored_freight,
            "objects_fully_outside_crop": dropped_outside,
            "point_objects_excluded": point_objects_excluded,
            "crop_box_original": [100, 100, 740, 612],
        },
    )


def build_common(
    output_root: Path,
    *,
    name: str,
    source_manifest: Path,
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    records: list[dict[str, Any]],
    classes: set[int],
    extra: dict[str, Any] | None = None,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    categories = [
        {
            "id": class_id + 1,
            "name": VISDRONE_CATEGORIES[class_id],
            "visdrone_class_id": class_id,
        }
        for class_id in sorted(classes)
    ]
    coco = {
        "info": {
            "description": f"{name} frozen external detection set",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    coco_path = output_root / "gt_coco.json"
    atomic_json(coco_path, coco)
    manifest = {
        "schema_version": 1,
        "dataset": name,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256_file(source_manifest),
        "n_images": len(images),
        "n_gt_non_crowd": int(
            sum(annotation["iscrowd"] == 0 for annotation in annotations)
        ),
        "n_crowd_records": int(
            sum(annotation["iscrowd"] == 1 for annotation in annotations)
        ),
        "mapped_classes": sorted(classes),
        "categories": categories,
        "gt_coco": str(coco_path),
        "gt_coco_sha256": sha256_file(coco_path),
        "records": records,
    }
    if extra:
        manifest.update(extra)
    manifest_path = output_root / "dataset_manifest.json"
    atomic_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "dataset": name,
                "n_images": manifest["n_images"],
                "n_gt_non_crowd": manifest["n_gt_non_crowd"],
                "n_crowd_records": manifest["n_crowd_records"],
                "gt_coco_sha256": manifest["gt_coco_sha256"],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uavdt-manifest", type=Path)
    parser.add_argument("--dronevehicle-manifest", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    if args.uavdt_manifest:
        build_uavdt(args.uavdt_manifest, args.output_root / "UAVDT")
    if args.dronevehicle_manifest:
        build_dronevehicle(
            args.dronevehicle_manifest,
            args.output_root / "DroneVehicle",
        )


if __name__ == "__main__":
    main()
