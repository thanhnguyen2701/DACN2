"""Build a deterministic, self-contained experiment runtime entirely in memory.

Only small source/config/protocol assets are read. No notebook, builder, test,
checkpoint, dataset input, or external ZIP is copied into the runtime payload.
The returned inventory is assembled after ZIP hashing and stays outside the ZIP.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path, PurePosixPath

PROJECT = Path(__file__).resolve().parents[2]
EXPERIMENT_IDS = {"A1", "A2", "A3", "A4", "B1", "B2"}
PROTOCOL = "artifacts/week1/protocol"
CATALOG = "training/configs/experiments/catalog.json"
MULTI = "artifacts/experiments/protocol"
BASELINES = "artifacts/experiments/baselines"
REQUIRED_MEMBERS = {
    "training/faceid/__init__.py", "training/faceid/data.py", "training/faceid/models.py",
    "training/faceid/train.py", "training/faceid/evaluate.py", "training/faceid/losses.py",
    "training/faceid/sampling.py", "training/faceid/runtime.py", "training/faceid/original_archives.py",
    "training/tools/profile_gpu.py", "training/tools/compare_experiments.py",
    "training/configs/fusion_convnext_tiny.json", CATALOG,
    f"{PROTOCOL}/summary.json", f"{PROTOCOL}/train.csv",
    f"{PROTOCOL}/validation_gallery.csv", f"{PROTOCOL}/validation_probe.csv",
    f"{PROTOCOL}/test_gallery.csv", f"{PROTOCOL}/test_probe.csv",
    f"{MULTI}/train_multisession.csv", f"{MULTI}/multisession_provenance.json",
    f"{BASELINES}/B0_ce_epochs.csv", f"{BASELINES}/B0_ce_summary.json",
}


def _safe_member(name: str) -> str:
    path = PurePosixPath(name)
    if (not name or "\\" in name or ":" in name or "\x00" in name or path.is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))
            or path.as_posix() != name):
        raise ValueError(f"Unsafe runtime member path: {name!r}")
    return name


def _basename(name: str, description: str) -> str:
    if not isinstance(name, str) or "/" in name:
        raise ValueError(f"Invalid {description}: {name!r}")
    return _safe_member(name)


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _collect(project: Path) -> dict[str, bytes]:
    paths = set((project / "training/faceid").glob("*.py"))
    paths.add(project / "training/configs/fusion_convnext_tiny.json")
    paths.update((project / "training/configs/experiments").glob("*.json"))
    paths.update(project / "training/tools" / name for name in ("profile_gpu.py", "compare_experiments.py"))
    paths.update(path for path in (project / PROTOCOL).glob("*") if path.suffix in {".csv", ".json"})
    paths.update(project / MULTI / name for name in ("train_multisession.csv", "multisession_provenance.json"))
    paths.update(project / BASELINES / name for name in ("B0_ce_epochs.csv", "B0_ce_summary.json"))
    payloads = {}
    for path in sorted(paths):
        name = _safe_member(path.relative_to(project).as_posix())
        if path.is_symlink() or not path.resolve().is_relative_to(project):
            raise ValueError(f"Runtime source escapes project or is a symlink: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Required runtime source is missing: {path}")
        payloads[name] = path.read_bytes()
    missing = REQUIRED_MEMBERS - payloads.keys()
    if missing:
        raise FileNotFoundError(f"Required runtime dependencies are missing: {', '.join(sorted(missing))}")
    return payloads


def _validate_sources(project: Path, payloads: dict[str, bytes]) -> tuple[dict, str]:
    inventory_path = project / "artifacts/week1/cloud/bundle_inventory.json"
    cloud_inventory = json.loads(inventory_path.read_text(encoding="utf-8-sig"))
    summary_hash = _digest(payloads[f"{PROTOCOL}/summary.json"])
    if cloud_inventory.get("protocol_summary_sha256") != summary_hash:
        raise ValueError("Cloud inventory and current protocol summary SHA-256 differ")
    summary = json.loads(payloads[f"{PROTOCOL}/summary.json"])
    for name, expected in summary["manifest_sha256"].items():
        member = f"{PROTOCOL}/{_basename(name, 'protocol manifest name')}"
        if member not in payloads:
            raise FileNotFoundError(f"Protocol summary references a missing runtime manifest: {member}")
        if _digest(payloads[member]) != expected:
            raise ValueError(f"Protocol manifest SHA-256 differs from its summary: {name}")
    catalog = json.loads(payloads[CATALOG])
    entries = catalog.get("experiments")
    if (not isinstance(entries, list) or len(entries) != len(EXPERIMENT_IDS)
            or {entry.get("experiment_id") for entry in entries} != EXPERIMENT_IDS):
        raise ValueError("Runtime catalog must contain exactly the six planned experiment IDs")
    config_names = set()
    for entry in entries:
        name = _basename(entry.get("config", ""), "experiment config name")
        if not name.endswith(".json") or name in config_names:
            raise ValueError(f"Invalid or duplicated experiment config name: {name}")
        config_names.add(name)
        member = f"training/configs/experiments/{name}"
        if member not in payloads:
            raise FileNotFoundError(f"Experiment config is missing: {member}")
        if _digest(payloads[member]) != entry.get("config_sha256"):
            raise ValueError(f"Experiment catalog/config SHA-256 mismatch: {name}")
    provenance = json.loads(payloads[f"{MULTI}/multisession_provenance.json"])
    if provenance["source"]["sha256_before"] != _digest(payloads[f"{PROTOCOL}/train.csv"]):
        raise ValueError("MULTI173 provenance refers to a different source training manifest")
    if provenance["output_sha256"]["train_multisession.csv"] != _digest(payloads[f"{MULTI}/train_multisession.csv"]):
        raise ValueError("MULTI173 manifest SHA-256 differs from its provenance")
    data = cloud_inventory.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("shards"), list):
        raise ValueError("Cloud inventory requires a data shard list; data ZIPs are never read by this builder")
    for shard in data["shards"]:
        _safe_member(shard["path"])
        for key in ("sha256", "bytes", "files"):
            if key not in shard:
                raise ValueError(f"Data shard inventory lacks {key}: {shard['path']}")
    return cloud_inventory, summary_hash


def build_runtime_bundle(project: str | Path | None = None) -> dict:
    """Return synchronized runtime bytes/base64, file hashes and data inventory.

    Optional project selects a source tree for isolated tests. This function has
    no filesystem/network writes and emits no output, including the payload.
    """
    project = Path(project).resolve() if project is not None else PROJECT
    payloads = _collect(project)
    cloud_inventory, summary_hash = _validate_sources(project, payloads)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for name in sorted(payloads):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, payloads[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    archive = output.getvalue()
    archive_hash = _digest(archive)
    files = [{"path": name, "sha256": _digest(payloads[name]), "bytes": len(payloads[name])}
             for name in sorted(payloads)]
    inventory = {"version": cloud_inventory.get("version", 1),
                 "data_is_raw": cloud_inventory.get("data_is_raw", True),
                 "protocol_summary_sha256": summary_hash,
                 "data": copy.deepcopy(cloud_inventory["data"]),
                 "code": {"path": "faceid_experiments_runtime.zip", "sha256": archive_hash,
                          "bytes": len(archive), "files": len(files)}}
    return {"version": 1, "payload_b64": base64.b64encode(archive).decode("ascii"), "sha256": archive_hash,
            "bytes": len(archive), "inventory": inventory, "files": files}
