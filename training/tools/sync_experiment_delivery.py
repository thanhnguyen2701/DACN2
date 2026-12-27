"""Synchronize runnable experiment notebooks and the existing code-only bundle.

Keep the user's configuration cells, preserve executed notebook evidence, and
leave dataset archives and the locked experiment configurations untouched.
This command prepares local files; it does not upload, profile, or train.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import date
import hashlib
import json
from pathlib import Path
import uuid

import nbformat

from tools import build_experiment_notebooks as builder
from tools import pack_cloud
from tools.runtime_bundle import build_runtime_bundle


PROJECT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT / "training/configs/experiments"
NOTEBOOKS = PROJECT / "training/notebooks/experiments"
PROTOCOL = PROJECT / "artifacts/week1/protocol"


def digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def digest_file(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.sync-{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def settings_cell(notebook):
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"
             and "CLOUD_FILES" in cell.source and "PROJECT_ROOT" in cell.source
             and "drive.mount(" in cell.source]
    if len(cells) != 1:
        raise ValueError("Expected exactly one user configuration cell with CLOUD_FILES, PROJECT_ROOT and drive.mount")
    return cells[0]


def experiment_id(source: str) -> str | None:
    values = []
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                                               and target.id == "EXPERIMENT_ID" for target in node.targets)):
            try:
                values.append(ast.literal_eval(node.value))
            except (ValueError, TypeError) as error:
                raise ValueError("EXPERIMENT_ID must be an explicit literal matching the catalog") from error
    if len(values) != 1:
        raise ValueError("Expected one explicit EXPERIMENT_ID in the experiment configuration cell")
    return values[0]


def preserve_settings(old, fresh, expected_id: str | None):
    original_settings, replacement_settings = settings_cell(old), settings_cell(fresh)
    if expected_id is not None and experiment_id(original_settings.source) != expected_id:
        raise ValueError(f"Existing notebook EXPERIMENT_ID does not match catalog entry {expected_id}")
    replacement_settings.source = original_settings.source
    replacement_settings.metadata = copy.deepcopy(original_settings.metadata)
    runtime_sha = fresh.metadata.get("faceid_runtime_sha256")
    fresh.metadata = copy.deepcopy(old.metadata)
    if runtime_sha is not None:
        fresh.metadata["faceid_runtime_sha256"] = runtime_sha
    for cell in fresh.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    builder.validate_notebook(fresh)
    return fresh


def _reset_run_controls(notebook) -> None:
    """Change only the two run controls; keep all other user cell text exact."""
    cell = settings_cell(notebook)
    source = cell.source
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    replacements = []
    found = set()
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name not in {"RESUME_CHECKPOINT", "STOP_AFTER_EPOCHS"}:
            continue
        if name in found:
            raise ValueError(f"Duplicate run-control assignment: {name}")
        found.add(name)
        value = node.value
        start_column = len(lines[value.lineno - 1].encode("utf-8")[:value.col_offset].decode("utf-8"))
        end_column = len(lines[value.end_lineno - 1].encode("utf-8")[:value.end_col_offset].decode("utf-8"))
        replacements.append((offsets[value.lineno - 1] + start_column,
                             offsets[value.end_lineno - 1] + end_column,
                             "None" if name == "RESUME_CHECKPOINT" else "1"))
    if found != {"RESUME_CHECKPOINT", "STOP_AFTER_EPOCHS"}:
        raise ValueError("Selected run settings must define RESUME_CHECKPOINT and STOP_AFTER_EPOCHS")
    for start, end, value in sorted(replacements, reverse=True):
        source = source[:start] + value + source[end:]
    cell.source = source
    builder.validate_notebook(notebook)


def validate_catalog(catalog_path: Path) -> tuple[dict, dict[str, str]]:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    entries = catalog.get("experiments")
    if not isinstance(entries, list) or len(entries) != 6:
        raise ValueError("Synchronization requires the locked six-experiment catalog")
    ids, notebooks, hashes = set(), set(), {}
    for entry in entries:
        identity, name, notebook = entry["experiment_id"], entry["config"], entry["notebook"]
        if identity in ids or notebook in notebooks:
            raise ValueError("Catalog contains duplicate experiment IDs or notebook names")
        ids.add(identity)
        notebooks.add(notebook)
        for value, suffix in ((name, ".json"), (notebook, ".ipynb")):
            if not value.endswith(suffix) or value in (".", "..") or any(token in value for token in ("/", "\\", ":")):
                raise ValueError(f"Unsafe catalog filename: {value}")
        path = catalog_path.parent / name
        actual = digest_file(path)
        if actual != entry["config_sha256"]:
            raise ValueError(f"Config/catalog SHA256 mismatch: {name}; synchronization never resets experiment configs")
        hashes[name] = actual
    return catalog, hashes


def archive_stats(cloud: Path, inventory: dict) -> dict:
    result = {}
    for shard in inventory.get("data", {}).get("shards", []):
        name = shard["path"]
        if any(token in name for token in ("/", "\\", ":")) or name in (".", ".."):
            raise ValueError(f"Unsafe data-shard filename: {name}")
        path = cloud / name
        info = path.stat()
        if info.st_size != shard["bytes"]:
            raise ValueError(f"Existing data shard size differs from inventory: {name}")
        result[name] = {"bytes": info.st_size, "modified_ns": info.st_mtime_ns}
    return result


def synchronization(client_date: str = "2026-10-15", *, cloud_output: Path | None = None,
                    output_report: Path | None = None, experiments: list[str] | None = None,
                    include_comparison: bool = False, reset_run_controls: bool = False) -> dict:
    if date.fromisoformat(client_date).isoformat() != client_date:
        raise ValueError("client_date must use YYYY-MM-DD")
    cloud = (cloud_output or PROJECT / "artifacts/week1/cloud").resolve()
    report_path = (output_report or PROJECT / f"artifacts/a1_debug/{client_date}/synchronization.json").resolve()
    dataset_root = (PROJECT / "datasets").resolve()
    if cloud.is_relative_to(dataset_root) or report_path.is_relative_to(dataset_root):
        raise ValueError("Synchronization outputs must stay outside the dataset and original archive folder")
    backup_root = PROJECT / f"artifacts/a1_debug/{client_date}/sync_before"
    inventory_path = cloud / "bundle_inventory.json"
    prior_inventory_bytes = inventory_path.read_bytes()
    prior_inventory = json.loads(prior_inventory_bytes.decode("utf-8-sig"))
    protocol_sha = digest_file(PROTOCOL / "summary.json")
    if prior_inventory.get("protocol_summary_sha256") != protocol_sha:
        raise ValueError("Existing cloud inventory uses a different protocol; synchronization preserves data/protocol")
    data_before = archive_stats(cloud, prior_inventory)
    catalog_path = CONFIGS / "catalog.json"
    catalog_sha = digest_file(catalog_path)
    catalog, config_hashes = validate_catalog(catalog_path)
    known_ids = {entry["experiment_id"] for entry in catalog["experiments"]}
    requested = set(experiments) if experiments is not None else known_ids
    unknown = requested - known_ids
    if unknown:
        raise ValueError(f"Unknown experiment IDs: {', '.join(sorted(unknown))}")
    comparison_selected = experiments is None or include_comparison
    if not requested and not comparison_selected:
        raise ValueError("Select at least one experiment or the comparison notebook")
    selected_entries = [entry for entry in catalog["experiments"] if entry["experiment_id"] in requested]
    entries = selected_entries + ([None] if comparison_selected else [])
    selected_names = {entry["notebook"] for entry in selected_entries}
    if comparison_selected:
        selected_names.add("00_Compare_Experiments.ipynb")
    untouched = []
    for name in [entry["notebook"] for entry in catalog["experiments"]] + ["00_Compare_Experiments.ipynb"]:
        path = NOTEBOOKS / name
        if name not in selected_names:
            payload = path.read_bytes() if path.is_file() else None
            old = nbformat.reads(payload.decode("utf-8-sig"), as_version=4) if payload is not None else None
            untouched.append({"path": path, "payload": payload,
                              "execution_counts": [cell.get("execution_count") for cell in old.cells
                                                   if cell.cell_type == "code"] if old else [],
                              "output_count": sum(len(cell.get("outputs", [])) for cell in old.cells) if old else 0})
    # Build once. Every training and comparison notebook receives these exact
    # bytes rather than a separate capsule with possibly different sources.
    runtime_bundle = build_runtime_bundle()
    embedded_protocol_sha = runtime_bundle["inventory"]["protocol_summary_sha256"]
    if embedded_protocol_sha != protocol_sha:
        raise ValueError("Embedded runtime protocol differs from the existing cloud data protocol")
    if runtime_bundle["inventory"].get("data") != prior_inventory.get("data"):
        raise ValueError("Embedded runtime and target cloud inventory require different data shards")
    plans = []
    for entry in entries:
        path = NOTEBOOKS / (entry["notebook"] if entry else "00_Compare_Experiments.ipynb")
        original_bytes = path.read_bytes() if path.is_file() else None
        original = nbformat.reads(original_bytes.decode("utf-8-sig"), as_version=4) if original_bytes is not None else None
        fresh = (builder.make_experiment_notebook(entry, runtime_bundle=runtime_bundle) if entry
                 else builder.make_comparison_notebook(runtime_bundle=runtime_bundle))
        if original is not None:
            preserve_settings(original, fresh, entry["experiment_id"] if entry else None)
        else:
            builder.validate_notebook(fresh)
        if reset_run_controls and entry is not None:
            _reset_run_controls(fresh)
        payload = nbformat.writes(fresh, version=4).encode("utf-8")
        executed = original is not None and any(cell.get("outputs") or cell.get("execution_count") is not None
                                                for cell in original.cells if cell.cell_type == "code")
        plans.append({"path": path, "original_bytes": original_bytes, "payload": payload,
                      "executed": executed, "experiment_id": entry["experiment_id"] if entry else None,
                      "run_controls_reset": bool(reset_run_controls and entry is not None)})
    # Complete all validation before replacing any user notebook.
    for plan in plans:
        if plan["original_bytes"] is not None and plan["path"].read_bytes() != plan["original_bytes"]:
            raise RuntimeError(f"Notebook changed while synchronization was prepared: {plan['path']}")
        if plan["executed"]:
            backup = backup_root / f"{plan['path'].stem}_{digest_bytes(plan['original_bytes'])}.ipynb"
            if backup.is_file() and backup.read_bytes() != plan["original_bytes"]:
                raise ValueError(f"Executed notebook backup conflicts: {backup}")
    if inventory_path.read_bytes() != prior_inventory_bytes:
        raise RuntimeError("Cloud inventory changed while synchronization was prepared")
    notebooks = []
    backups = []
    for plan in plans:
        source_sha = digest_bytes(plan["original_bytes"]) if plan["original_bytes"] is not None else None
        backup = None
        if plan["executed"]:
            backup = backup_root / f"{plan['path'].stem}_{source_sha}.ipynb"
            if backup.is_file():
                if backup.read_bytes() != plan["original_bytes"]:
                    raise ValueError(f"Executed notebook backup conflicts: {backup}")
            else:
                atomic_write(backup, plan["original_bytes"])
            backups.append({"path": str(backup.resolve()), "sha256": source_sha, "bytes": len(plan["original_bytes"])})
        atomic_write(plan["path"], plan["payload"])
        notebooks.append({"path": str(plan["path"].resolve()), "experiment_id": plan["experiment_id"],
                          "before_sha256": source_sha, "sha256": digest_file(plan["path"]),
                          "bytes": len(plan["payload"]), "previously_executed": plan["executed"],
                          "backup_path": str(backup.resolve()) if backup else None,
                          "settings_preserved": plan["original_bytes"] is not None,
                          "run_controls_reset": plan["run_controls_reset"],
                          "outputs_cleared": True, "runtime_sha256": runtime_bundle["sha256"]})
    # Update only the existing inventory's code field. No data packing is called.
    cloud.mkdir(parents=True, exist_ok=True)
    new_inventory = copy.deepcopy(prior_inventory)
    new_inventory["code"] = pack_cloud.pack_code(cloud, PROTOCOL)
    if {key: value for key, value in new_inventory.items() if key != "code"} != {
            key: value for key, value in prior_inventory.items() if key != "code"}:
        raise AssertionError("Synchronization modified non-code inventory metadata")
    if archive_stats(cloud, prior_inventory) != data_before:
        raise AssertionError("Data shard sizes or modification times changed during code synchronization")
    if digest_file(PROTOCOL / "summary.json") != protocol_sha or digest_file(catalog_path) != catalog_sha:
        raise AssertionError("Locked protocol/catalog changed during synchronization")
    _, after_config_hashes = validate_catalog(catalog_path)
    if after_config_hashes != config_hashes:
        raise AssertionError("Experiment configurations changed during synchronization")
    untouched_report = []
    for item in untouched:
        after = item["path"].read_bytes() if item["path"].is_file() else None
        if after != item["payload"]:
            raise AssertionError(f"Unselected notebook changed during synchronization: {item['path']}")
        untouched_report.append({"path": str(item["path"].resolve()),
                                 "before_sha256": digest_bytes(item["payload"]) if item["payload"] is not None else None,
                                 "sha256": digest_bytes(after) if after is not None else None,
                                 "bytes_preserved": True, "execution_preserved": True,
                                 "execution_counts": item["execution_counts"], "output_count": item["output_count"]})
    atomic_write(inventory_path, json.dumps(new_inventory, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    files = runtime_bundle["files"]
    result = {"version": 1, "client_date": client_date, "notebook_count": len(notebooks),
              "selected_experiments": [entry["experiment_id"] for entry in selected_entries],
              "include_comparison": comparison_selected, "reset_run_controls": reset_run_controls,
              "notebooks": notebooks, "untouched_notebooks": untouched_report,
              "backup_count": len(backups), "backup_files": backups,
              "previously_executed_notebook_count": sum(plan["executed"] for plan in plans),
              "runtime": {"version": runtime_bundle.get("version", 1), "sha256": runtime_bundle["sha256"],
                          "bytes": runtime_bundle["bytes"], "file_count": len(files) if isinstance(files, list) else files},
              "catalog": {"path": str(catalog_path.resolve()), "sha256": catalog_sha,
                          "source_config_sha256": config_hashes, "unchanged": True},
              "cloud": {"path": str(cloud), "code": new_inventory["code"],
                        "inventory_path": str(inventory_path), "inventory_sha256": digest_file(inventory_path)},
              "protocol_summary_sha256": protocol_sha, "protocol_preserved": True,
              "data_inventory_preserved": new_inventory.get("data") == prior_inventory.get("data"),
              "data_archive_stats_preserved": True, "data_archive_count": len(data_before),
              "data_archive_stats": data_before, "raw_dataset_modified": False,
              "gpu_used": False, "training_performed": False, "external_upload_performed": False}
    atomic_write(report_path, json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-date", default="2026-10-15")
    parser.add_argument("--cloud-output", type=Path, default=PROJECT / "artifacts/week1/cloud")
    parser.add_argument("--output-report", type=Path)
    parser.add_argument("--experiments", nargs="+", help="Regenerate only these experiment IDs; default regenerates all seven notebooks")
    parser.add_argument("--include-comparison", action="store_true", help="Also regenerate the comparison notebook with a selected subset")
    parser.add_argument("--reset-run-controls", action="store_true", help="For selected experiment notebooks set resume=None and stop-after-epochs=1")
    args = parser.parse_args()
    result = synchronization(args.client_date, cloud_output=args.cloud_output, output_report=args.output_report,
                             experiments=args.experiments, include_comparison=args.include_comparison,
                             reset_run_controls=args.reset_run_controls)
    print(json.dumps({"notebooks": result["notebook_count"], "backups": result["backup_count"],
                      "runtime_sha256": result["runtime"]["sha256"], "code": result["cloud"]["code"],
                      "data_preserved": result["data_inventory_preserved"], "gpu_used": False}, indent=2))


if __name__ == "__main__":
    main()
