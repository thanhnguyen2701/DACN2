"""Execute exported experiment preflights and verify the small updated bundle."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

import nbformat

from tools.compare_experiments import compare

PROJECT = Path(__file__).resolve().parents[2]


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/experiments/verification")
    parser.add_argument("--previous-inventory", type=Path, help="Inventory recorded before the code-only update")
    parser.add_argument("--client-date", default="2026-10-12", help="Date recorded for this verification")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cloud = PROJECT / "artifacts/week1/cloud"
    inventory = json.loads((cloud / "bundle_inventory.json").read_text())
    previous_path = args.previous_inventory or output / "previous_cloud/bundle_inventory.json"
    previous = json.loads(previous_path.read_text())
    if inventory["data"] != previous["data"] or inventory["protocol_summary_sha256"] != previous["protocol_summary_sha256"]:
        raise ValueError("Original protocol/data shards changed")
    code_path = cloud / inventory["code"]["path"]
    if digest(code_path) != inventory["code"]["sha256"]:
        raise ValueError("Code inventory SHA256 mismatch")
    with zipfile.ZipFile(code_path) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Code ZIP CRC failure")
        for name in bundle.namelist():
            if ".venv/" in name or name.endswith(".pt"):
                raise ValueError("Unexpected environment/checkpoint in code ZIP")
            if name.endswith(".py"):
                compile(bundle.read(name), name, "exec")
    shard_members = set()
    for item in inventory["data"]["shards"]:
        path = cloud / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError("Missing or resized data shard")
        with zipfile.ZipFile(path) as bundle:
            names = set(bundle.namelist())
            if shard_members & names:
                raise ValueError("Duplicate data shard members")
            shard_members.update(names)
    expected = set()
    for name in ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv"):
        with (PROJECT / "artifacts/week1/protocol" / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                expected.update("Photometric_DB_Full/" + row[field] for field in ("normal_path", "albedo_path"))
    if shard_members != expected:
        raise ValueError("Data shard membership differs from unchanged original protocol")
    notebooks_root = PROJECT / "training/notebooks/experiments"
    notebooks = sorted(notebooks_root.glob("*.ipynb"))
    original_cwd, original_path = Path.cwd(), list(sys.path)
    executed = []
    try:
        with ExitStack() as cleanup:
            directory = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="exported_notebooks_", dir=output))
            # On Windows the cwd must leave staging before its context deletes it.
            cleanup.callback(os.chdir, original_cwd)
            root = Path(directory)
            with zipfile.ZipFile(code_path) as bundle:
                first_name = "training/notebooks/experiments/" + next(path for path in notebooks if path.name.startswith("A2_")).name
                first = nbformat.reads(bundle.read(first_name).decode("utf-8"), as_version=4)
            state = {"EXPERIMENT_ID": "A2", "CLOUD_FILES": cloud, "PROJECT_ROOT": root, "Path": Path, "json": json,
                     "os": os, "sys": sys, "subprocess": __import__("subprocess"), "hashlib": hashlib,
                     "zipfile": zipfile, "stat": stat, "time": __import__("time"), "csv": csv}
            bootstrap = next(cell.source for cell in first.cells if cell.cell_type == "code" and "def extract_checked" in cell.source)
            exec(compile(bootstrap, "exported_bootstrap", "exec"), state)
            runtime_root = state.get("RUNTIME_ROOT", root)
            state.update(DATA_ROOT=PROJECT / "datasets/Photometric_DB_Full", VERIFY_SAMPLE_HASHES=True, marker=None)
            preflight = next(cell.source for cell in first.cells if cell.cell_type == "code" and "input_manifests =" in cell.source)
            exec(compile(preflight, "exported_input_preflight", "exec"), state)
            input_count = len(state["seen_paths"])
            catalog = json.loads((runtime_root / "training/configs/experiments/catalog.json").read_text())
            for entry in catalog["experiments"]:
                with zipfile.ZipFile(code_path) as bundle:
                    notebook = nbformat.reads(bundle.read("training/notebooks/experiments/" + entry["notebook"]).decode("utf-8"), as_version=4)
                if state.get("RUNTIME_BUNDLE_SHA256") and notebook.metadata.get("faceid_runtime_sha256") != state["RUNTIME_BUNDLE_SHA256"]:
                    if entry["experiment_id"] != "A1" or not any(cell.get("outputs") for cell in notebook.cells if cell.cell_type == "code"):
                        raise ValueError(f"Notebook runtime version differs: {entry['notebook']}")
                    # Retain the completed A1 notebook. Only diagnostics outside
                    # the training pipeline may differ in the next runtime.
                    old_bootstrap = next(cell.source for cell in notebook.cells if cell.cell_type == "code" and "RUNTIME_BUNDLE_B64 =" in cell.source)
                    old_payload = old_bootstrap.split("RUNTIME_BUNDLE_B64 = (", 1)[1].split("\n)", 1)[0]
                    old_bytes = base64.b64decode(__import__("ast").literal_eval("(" + old_payload + ")"))
                    if hashlib.sha256(old_bytes).hexdigest() != notebook.metadata["faceid_runtime_sha256"]:
                        raise ValueError("Retained A1 runtime SHA256 mismatch")
                    with zipfile.ZipFile(io.BytesIO(old_bytes)) as retained:
                        for member in retained.namelist():
                            if member.startswith("training/faceid/") or member == "training/tools/profile_gpu.py":
                                if retained.read(member) != (runtime_root / member).read_bytes():
                                    raise ValueError(f"Future runtime changes A1 training source: {member}")
                config = json.loads((runtime_root / "training/configs/experiments" / entry["config"]).read_text())
                state.update(EXPERIMENT_ID=entry["experiment_id"], RUN_ROOT=root / "check_runs" / entry["run_dir"],
                             TRAIN_EPOCHS=20, BATCH_SIZE=config["batch_size"], NUM_WORKERS=0,
                             PK_IDENTITIES=4, PK_SESSIONS=2, BATCHES_PER_EPOCH=config["batches_per_epoch"],
                             MONITOR_TEST=True, RESUME_CHECKPOINT=None)
                cell = next(cell.source for cell in notebook.cells if cell.cell_type == "code" and "CATALOG_PATH =" in cell.source)
                exec(compile(cell, entry["notebook"] + ":config", "exec"), state)
                executed.append(entry["experiment_id"])
            comparison = compare(runtime_root / "training/configs/experiments/catalog.json", root / "absent_gpu_runs", root / "summary")
            if any(row["run_status"] != "pending" for row in comparison["rows"][1:]):
                raise ValueError("Unmeasured model appeared as completed")
    finally:
        os.chdir(original_cwd)
        sys.path[:] = original_path
    result = {"client_date": args.client_date, "code_zip_sha256": inventory["code"]["sha256"],
              "code_bytes": inventory["code"]["bytes"], "code_crc_and_python_syntax": True,
              "exported_notebook_config_preflights_executed": executed,
              "exported_bootstrap_executed": True, "original_npy_hashes_verified": input_count,
              "embedded_runtime_sha256": state.get("RUNTIME_BUNDLE_SHA256"),
              "derived_manifest_provenance_checked": True, "comparison_from_exported_catalog_executed": True,
              "data_inventory_unchanged": True, "data_shards_membership_matches_original_protocol": True,
              "data_shard_hash_note": "Unchanged hashes/sizes from previously verified inventory; all source NPY hashes rechecked",
              "original_ce_notebook_sha256": digest(PROJECT / "training/notebooks/Train_2D_3D_Colab.ipynb"),
              "gpu_training_performed": False}
    (output / "delivery_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
