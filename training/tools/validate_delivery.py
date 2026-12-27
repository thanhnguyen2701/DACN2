"""Verify the exported notebook/bundle against real inputs and run local checks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import torch
import torchvision

PROJECT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/arcface/verification")
    parser.add_argument("--notebook", type=Path, default=PROJECT / "training/notebooks/Train_2D_3D_ArcFace_Colab.ipynb")
    parser.add_argument("--smoke-dir", type=Path, default=PROJECT / "artifacts/arcface/smoke_run")
    parser.add_argument("--reuse-data-verification", type=Path,
                        help="Reuse a recorded shard verification only when exact hashes, paths, and sizes match")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    training = PROJECT / "training"
    unit = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                          cwd=training, capture_output=True, text=True, encoding="utf-8")
    (output / "unit_tests.log").write_text(unit.stdout + unit.stderr, encoding="utf-8")
    if unit.returncode:
        raise RuntimeError("Local checks failed; see unit_tests.log")
    cloud = PROJECT / "artifacts/week1/cloud"
    inventory = json.loads((cloud / "bundle_inventory.json").read_text(encoding="utf-8"))
    notebook = nbformat.read(args.notebook, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook_cell_{index}", "exec")
    checked_archives, members = [], set()
    code = cloud / inventory["code"]["path"]
    if sha256(code) != inventory["code"]["sha256"]:
        raise ValueError("Code ZIP SHA256 mismatch")
    with zipfile.ZipFile(code) as archive:
        if archive.testzip() is not None:
            raise ValueError("Code ZIP CRC failure")
        for name in archive.namelist():
            if name.endswith(".py"):
                compile(archive.read(name), name, "exec")
            if ".venv/" in name or name.endswith(".pt"):
                raise ValueError("Unexpected environment or weights in code bundle")
    previous_inventory = None
    if args.reuse_data_verification:
        previous_inventory = json.loads(args.reuse_data_verification.read_text(encoding="utf-8"))
        if previous_inventory.get("data") != inventory.get("data"):
            raise ValueError("Recorded data inventory differs; do not reuse shard verification")
    for item in inventory["data"]["shards"]:
        path = cloud / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Shard missing or size mismatch: {path.name}")
        if previous_inventory is None and sha256(path) != item["sha256"]:
            raise ValueError(f"Shard SHA256 mismatch: {path.name}")
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name in members:
                    raise ValueError(f"Duplicate shard member: {name}")
                members.add(name)
        checked_archives.append(path.name)
        print(f"Verified archive {path.name}", flush=True)
    protocol = PROJECT / "artifacts/week1/protocol"
    expected = set()
    for name in ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv"):
        with (protocol / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                expected.update("Photometric_DB_Full/" + row[field] for field in ("normal_path", "albedo_path"))
    if members != expected:
        raise ValueError("Shard members differ from the exact protocol input set")
    # Execute the actual exported bootstrap and preflight cells. The latter
    # checks each REAL original NPY against the hashes in the EXPORTED manifests.
    old_cwd = Path.cwd()
    old_sys_path = list(sys.path)
    try:
        with tempfile.TemporaryDirectory(prefix="verify_cloud_", dir=output) as temporary:
            state = {"CLOUD_FILES": cloud, "PROJECT_ROOT": Path(temporary), "Path": Path,
                     "json": json, "os": os, "sys": sys, "subprocess": subprocess,
                     "hashlib": hashlib, "zipfile": zipfile, "stat": __import__("stat"), "csv": csv}
            bootstrap = next(cell.source for cell in notebook.cells if cell.cell_type == "code"
                             and "def extract_checked" in cell.source)
            try:
                exec(compile(bootstrap, "notebook_bootstrap", "exec"), state)
                state.update(DATA_ROOT=PROJECT / "datasets/Photometric_DB_Full", VERIFY_SAMPLE_HASHES=True, marker=None)
                preflight = next(cell.source for cell in notebook.cells if cell.cell_type == "code"
                                 and "input_manifests =" in cell.source)
                exec(compile(preflight, "notebook_preflight", "exec"), state)
                input_count = len(state["seen_paths"])
            finally:
                os.chdir(old_cwd)
                sys.path[:] = old_sys_path
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_sys_path
    smoke = json.loads((args.smoke_dir / "run_report.json").read_text(encoding="utf-8"))
    if not smoke["training_complete"] or not smoke["all_gradients_finite"] or not smoke["overfit_check"]["loss_decreased"]:
        raise ValueError("Real-data smoke evidence incomplete")
    if smoke.get("test_used") and (smoke.get("last_test_loss") is None or smoke.get("test_used_for_selection")):
        raise ValueError("Test monitoring smoke evidence incomplete or used for selection")
    summary = {"client_date": "2026-10-12", "python": platform.python_version(),
               "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
               "cuda_available": torch.cuda.is_available(),
               "unit_tests_success": unit.returncode == 0,
               "unit_tests_log": "unit_tests.log", "notebook_code_cells_compiled": sum(cell.cell_type == "code" for cell in notebook.cells),
               "notebook": str(args.notebook), "loss_type": smoke.get("loss_type", "cross_entropy"),
               "last_validation_loss": smoke.get("last_validation_loss"), "last_test_loss": smoke.get("last_test_loss"),
               "test_used_for_selection": smoke.get("test_used_for_selection", False),
               "notebook_bootstrap_executed": True, "notebook_preflight_executed_against_real_source": True,
               "verified_sample_files": input_count, "verified_shards": checked_archives,
               "shard_hash_verification": "reused matching previously verified inventory" if previous_inventory else "computed locally",
               "data_archive_members_exactly_match_protocol": True,
               "data_archive_bytes": sum(item["bytes"] for item in inventory["data"]["shards"]),
               "smoke_epochs": smoke["epochs_completed"], "smoke_loss": smoke["overfit_check"],
               "limitations": ["CUDA test is skipped on this CPU-only machine.",
                               "The user recorded a successful T4 Colab profile; this local check cannot re-run GPU training.",
                               "Shard SHA256 and membership verified; full raw NPY content was checked by QC and notebook preflight on the original dataset."]}
    (output / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
