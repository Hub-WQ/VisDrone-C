# Data Layout

No dataset images or model weights are stored in this repository.

## Required local layout

Place the official VisDrone2019-DET train and validation downloads under:

```text
data/VisDrone/
  VisDrone2019-DET-train/
    images/
    annotations/
  VisDrone2019-DET-val/
    images/
    annotations/
```

`scripts/01_download_visdrone.py` converts annotations to YOLO format and
creates `data/VisDrone/visdrone.yaml`. Subsequent scripts write generated
conditions to `data/VisDrone-C/`.

External validation datasets are expected under `data/external/`. The frozen
split and protocol metadata needed to reconstruct those subsets are in
`data/manifests/external/`.

## Included manifests

- `manifests/attrib_manifest.json`: low-light attribution controls.
- `manifests/f2_matrix_manifest.json`: 18 systematic F2 pairwise conditions.
- `manifests/external/Transfer-Core50.csv`: frozen transfer condition list.
- `manifests/external/C8-Anchors4.csv`: external anchor definitions.
- `manifests/external/DroneVehicle_day_test_filenames.txt`: daylight/non-night
  DroneVehicle test split.
- `manifests/external/dronevehicle_night_test_filenames.txt`: night subset.
- `manifests/external/UAVDT_day_test_manifest.json`: daylight UAVDT test
  manifest.

All images remain subject to the original dataset licenses.
