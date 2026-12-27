"""Verify the exported ZIP adapter against existing inputs without extracting data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import nbformat

PROJECT = Path(__file__).resolve().parents[2]
NAMES = ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output = PROJECT / "artifacts/full_dataset_colab"
    cloud = PROJECT / "artifacts/week1/cloud"
    inventory = json.loads((cloud / "bundle_inventory.json").read_text(encoding="utf-8"))
    code = cloud / inventory["code"]["path"]
    code_sha = digest(code)
    if code_sha != inventory["code"]["sha256"]:
        raise ValueError("Exported code ZIP SHA256 differs from inventory")
    protocol = PROJECT / "artifacts/week1/protocol"
    source_ce = PROJECT / "training/notebooks/Train_2D_3D_Colab.ipynb"
    if digest(source_ce) != "d606d9de71b3263dbc72e2c8199155900b025ccb489e66d0d5d3a91d473b2e6e":
        raise ValueError("Original CE notebook changed")
    checked_notebooks = []
    with zipfile.ZipFile(code) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Exported code ZIP CRC check failed")
        for name in bundle.namelist():
            if name.endswith(".py"):
                compile(bundle.read(name), name, "exec")
            elif name.endswith(".ipynb"):
                notebook = nbformat.reads(bundle.read(name).decode("utf-8"), as_version=4)
                nbformat.validate(notebook)
                for cell in notebook.cells:
                    if cell.cell_type == "code":
                        compile(cell.source, name, "exec")
                if name.endswith("Train_2D_3D_ArcFace_Colab.ipynb") or (
                    "/experiments/" in name and not name.endswith("00_Compare_Experiments.ipynb")
                ):
                    text = "\n".join(cell.source for cell in notebook.cells)
                    if "ORIGINAL_ARCHIVES_ROOT =" not in text or "stage_protocol_inputs(" not in text:
                        raise ValueError(f"Original-archive support missing in {name}")
                    checked_notebooks.append(name)
        if len(checked_notebooks) != 7:
            raise ValueError("Expected original-archive support in ArcFace and six experiment notebooks")
        for name in (*NAMES, "summary.json"):
            exported = bundle.read("artifacts/week1/protocol/" + name)
            if hashlib.sha256(exported).hexdigest() != digest(protocol / name):
                raise ValueError(f"Exported protocol differs from current protocol: {name}")
        if digest(protocol / "summary.json") != inventory["protocol_summary_sha256"]:
            raise ValueError("Locked protocol summary hash differs")
        adapter = {"__name__": "original_archives_export_check"}
        name = "training/faceid/original_archives.py"
        exec(compile(bundle.read(name), name, "exec"), adapter)
    # This mode checks every existing selected input and raises if any is missing.
    # It cannot create directories, extract members, or replace dataset files.
    report = adapter["stage_protocol_inputs"](
        PROJECT / "datasets", PROJECT / "datasets", [protocol / name for name in NAMES],
        expected_file_count=5954, verify_only=True,
    )
    if report["extracted_file_count"] != 0 or report["existing_verified_file_count"] != 5954:
        raise ValueError("Read-only verification unexpectedly staged input files")
    result = {**report, "code_zip_sha256": code_sha, "exported_code_crc_and_python_syntax": True,
              "exported_protocol_matches_source": True, "notebooks_with_original_zip_support": checked_notebooks,
              "original_ce_notebook_unchanged": True, "gpu_training_performed": False}
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol_input_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
