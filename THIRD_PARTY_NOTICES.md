# Third-Party Notices

This repository contains code and aggregate results only. It does not
redistribute source images from VisDrone or any external validation dataset.

## Datasets

- **VisDrone / VisDrone-DET**: source images and annotations remain governed by
  the original VisDrone dataset license and terms. Obtain them from the
  official VisDrone distribution. Cite the VisDrone benchmark and challenge
  papers when using the benchmark.
- **UAVDT, DroneVehicle, HazyDet, and RD-DTS**: external validation uses only
  frozen split manifests, image identifiers, and aggregate results. The images
  and annotations remain governed by their original providers' licenses.

The MIT license in this repository applies to the original code and
documentation authored for VisDrone-C. It does not override the licenses or
terms of third-party datasets.

## Vendored code

- `vendor/remotezip.py`: vendored from the MIT-licensed `remotezip` project and
  retained for deterministic HTTP range extraction of the public DroneVehicle
  archive. Copyright and license terms remain with the upstream authors.

## Runtime dependencies

The scripts depend on externally installed packages listed in
`requirements.txt` and `requirements-mmdet.txt`. Each dependency retains its
own license.
