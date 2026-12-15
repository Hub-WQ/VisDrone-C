from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401

SCRIPT = _bootstrap.REPO_ROOT / "analysis" / "compress_external_predictions.py"


def run_compressor(root: Path, manifest: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(root),
            "--manifest",
            str(manifest),
            "--workers",
            "2",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_compress_and_resume(tmp_path: Path) -> None:
    root = tmp_path / "predictions"
    root.mkdir()
    manifest = tmp_path / "manifest.json"
    first = root / "a.json"
    first.write_text(json.dumps([{"image_id": 1}]), encoding="utf-8")

    run_compressor(root, manifest)
    assert not first.exists()
    assert first.with_name("a.json.gz").is_file()
    first_manifest = read_manifest(manifest)
    assert first_manifest["n_files"] == 1
    assert first_manifest["records"][0]["storage"] == "gzip"

    first_gzip_sha = first_manifest["records"][0]["gzip_sha256"]
    run_compressor(root, manifest)
    resumed_manifest = read_manifest(manifest)
    assert resumed_manifest["n_files"] == 1
    assert resumed_manifest["records"][0]["storage"] == "gzip-only-resumed"
    assert resumed_manifest["records"][0]["gzip_sha256"] == first_gzip_sha

    second = root / "b.json"
    second.write_text(json.dumps([{"image_id": 2}]), encoding="utf-8")
    run_compressor(root, manifest)
    mixed_manifest = read_manifest(manifest)
    assert mixed_manifest["n_files"] == 2
    assert [row["plain_name"] for row in mixed_manifest["records"]] == [
        "a.json",
        "b.json",
    ]


def test_existing_gzip_mismatch_fails(tmp_path: Path) -> None:
    root = tmp_path / "predictions"
    root.mkdir()
    plain = root / "a.json"
    plain.write_text(json.dumps([{"image_id": 1}]), encoding="utf-8")
    with gzip.open(root / "a.json.gz", "wt", encoding="utf-8") as handle:
        json.dump([{"image_id": 2}], handle)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(root),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--workers",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Existing gzip mismatch" in result.stderr


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        test_compress_and_resume(Path(directory))
    with tempfile.TemporaryDirectory() as directory:
        test_existing_gzip_mismatch_fails(Path(directory))
    print("COMPRESS_EXTERNAL_PREDICTIONS_TESTS_OK")
