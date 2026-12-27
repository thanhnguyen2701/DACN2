"""Stage only manifest-selected NPY inputs from the original Drive ZIPs.

The archive files stay on Drive. Their central directories supply sizes/CRCs;
the protocol supplies each selected input's SHA-256. No extra packages, archive
repacking, or extraction of meshes/images/checkpoints is required.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

DATASET_DIR = "Photometric_DB_Full"
ARCHIVE_PATTERN = re.compile(r"(Photometric_DB_Full-\d{8}T\d{6}Z-\d+)-(\d{3})\.zip\Z")
CHUNK_BYTES = 8 * 1024 * 1024


def _safe_relative(name: str, *, directory: bool = False) -> PurePosixPath:
    value = name[:-1] if directory and name.endswith("/") else name
    if not value or "\\" in value or ":" in value or "\x00" in value:
        raise ValueError(f"Unsafe path: {name!r}")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError(f"Unsafe path: {name!r}")
    path = PurePosixPath(value)
    if path.is_absolute():
        raise ValueError(f"Unsafe path: {name!r}")
    return path


def _required_inputs(manifests: Iterable[str | Path]) -> dict[str, str]:
    required: dict[str, str] = {}
    manifest_paths = list(manifests)
    if not manifest_paths:
        raise ValueError("At least one protocol manifest is required")
    fields = {f"{kind}_{suffix}" for kind in ("normal", "albedo") for suffix in ("path", "sha256")}
    for manifest in manifest_paths:
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not fields.issubset(reader.fieldnames or []):
                raise ValueError(f"Manifest lacks path/SHA-256 columns: {manifest}")
            count = 0
            for row in reader:
                count += 1
                for kind in ("normal", "albedo"):
                    relative = _safe_relative((row[f"{kind}_path"] or "").strip())
                    if relative.parts[0] == DATASET_DIR or relative.suffix != ".npy":
                        raise ValueError(f"Manifest requires a dataset-relative NPY path: {relative}")
                    digest = (row[f"{kind}_sha256"] or "").strip().lower()
                    if not re.fullmatch(r"[0-9a-f]{64}", digest):
                        raise ValueError(f"Invalid input SHA-256 in {manifest}: {relative}")
                    name = f"{DATASET_DIR}/{relative.as_posix()}"
                    if name in required and required[name] != digest:
                        raise ValueError(f"Conflicting manifest SHA-256 for {name}")
                    required[name] = digest
            if not count:
                raise ValueError(f"Empty protocol manifest: {manifest}")
    return required


def _archive_paths(root: Path, expected_count: int | None) -> list[Path]:
    if expected_count is not None and expected_count < 1:
        raise ValueError("expected_archive_count must be positive")
    if not root.is_dir():
        raise FileNotFoundError(f"Original ZIP folder does not exist: {root}")
    paths = sorted(root.glob(f"{DATASET_DIR}-*.zip"))
    matched = [(path, ARCHIVE_PATTERN.fullmatch(path.name)) for path in paths]
    if not paths or (expected_count is not None and len(paths) != expected_count) or any(match is None for _, match in matched):
        count_description = str(expected_count) if expected_count is not None else "one or more"
        raise ValueError(f"Expected {count_description} original ZIPs with timestamp/part names in {root}; found {len(paths)}")
    prefixes = {match.group(1) for _, match in matched}
    parts = {int(match.group(2)) for _, match in matched}
    if len(prefixes) != 1 or len(parts) != len(paths) or not parts.issubset(range(1, 43)):
        raise ValueError("Original ZIPs must share one prefix and have unique part indices in 001..042")
    return paths


def _guard_target(root: Path, name: str) -> Path:
    relative = _safe_relative(name)
    target = root.joinpath(*relative.parts)
    current = root
    for component in relative.parts:
        current = current / component
        if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
            raise ValueError(f"Symlink/junction in dataset destination: {current}")
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"Destination escapes staging root: {target}")
    return target


def _checksum(stream) -> tuple[int, int, str]:
    size, crc = 0, 0
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
        size += len(block)
        crc = zlib.crc32(block, crc)
        digest.update(block)
    return size, crc & 0xFFFFFFFF, digest.hexdigest()


def _verify_existing(target: Path, info: zipfile.ZipInfo, digest: str) -> bool:
    if not target.exists():
        return False
    if not target.is_file() or target.stat().st_size != info.file_size:
        raise ValueError(f"Existing input has different type/size; preserved without overwrite: {target}")
    with target.open("rb") as stream:
        actual_size, actual_crc, actual_digest = _checksum(stream)
    if (actual_size, actual_crc, actual_digest) != (info.file_size, info.CRC, digest):
        raise ValueError(f"Existing input CRC/SHA-256 differs; preserved without overwrite: {target}")
    return True


def _write_member(bundle: zipfile.ZipFile, info: zipfile.ZipInfo, root: Path, digest: str) -> bool:
    target = _guard_target(root, info.filename)
    if _verify_existing(target, info, digest):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    target = _guard_target(root, info.filename)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{target.name}.", suffix=".partial",
                                         dir=target.parent, delete=False) as output:
            temporary = Path(output.name)
            size, crc = 0, 0
            actual_digest = hashlib.sha256()
            with bundle.open(info, "r") as source:
                for block in iter(lambda: source.read(CHUNK_BYTES), b""):
                    output.write(block)
                    size += len(block)
                    crc = zlib.crc32(block, crc)
                    actual_digest.update(block)
            output.flush()
            os.fsync(output.fileno())
        if (size, crc & 0xFFFFFFFF, actual_digest.hexdigest()) != (info.file_size, info.CRC, digest):
            raise ValueError(f"ZIP input CRC/size or manifest SHA-256 mismatch: {info.filename}")
        target = _guard_target(root, info.filename)
        if target.exists():
            # A file appeared during the stream: verify it, never replace it.
            _verify_existing(target, info, digest)
            return False
        os.replace(temporary, target)
        temporary = None
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def stage_protocol_inputs(archives_root: str | Path, destination_root: str | Path,
                          manifests: Iterable[str | Path], *, reserve_bytes: int = 5 * 1024**3,
                          expected_archive_count: int | None = None, expected_file_count: int | None = None,
                          verify_only: bool = False,
                          progress: Callable[[dict], None] | None = None) -> dict:
    """Verify/resume selected inputs, reading original ZIPs directly from Drive.

    destination_root is the parent of Photometric_DB_Full, e.g. /content/project/
    datasets. Required members are the union of both modalities in the five
    primary protocol manifests. All 42 parts or only the original parts containing
    every required input are accepted. Existing files always undergo SHA-256 and CRC
    verification. Any mismatch stops staging without replacing that file.
    verify_only=True guarantees no dataset writes and fails if any input is absent.
    """
    if reserve_bytes < 0:
        raise ValueError("reserve_bytes must be nonnegative")
    notify = progress or (lambda event: print(json.dumps(event, ensure_ascii=False), flush=True))
    required = _required_inputs(manifests)
    if expected_file_count is not None and len(required) != expected_file_count:
        raise ValueError(f"Expected {expected_file_count} selected NPY inputs; manifests select {len(required)}")
    archives = _archive_paths(Path(archives_root).resolve(), expected_archive_count)
    root = Path(destination_root).absolute()
    if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        raise ValueError(f"Staging destination cannot be a symlink/junction: {root}")
    root = root.resolve()
    selected: dict[str, tuple[Path, zipfile.ZipInfo]] = {}
    archive_stats = {}
    by_archive: dict[Path, list[zipfile.ZipInfo]] = {path: [] for path in archives}
    for archive_index, archive in enumerate(archives, 1):
        metadata = archive.stat()
        archive_stats[archive] = (metadata.st_size, metadata.st_mtime_ns)
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                # ZipInfo normalizes Windows separators and truncates NULs.
                # Validate its original central-directory spelling first.
                relative = _safe_relative(info.orig_filename, directory=info.is_dir())
                if relative.parts[0] != DATASET_DIR or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"Unsafe ZIP member: {archive.name}:{info.filename}")
                if info.filename not in required:
                    continue
                if info.is_dir() or info.flag_bits & 1:
                    raise ValueError(f"Selected input is a directory/encrypted member: {info.filename}")
                if info.filename in selected:
                    raise ValueError(f"Duplicate required input in original ZIPs: {info.filename}")
                selected[info.filename] = (archive, info)
                by_archive[archive].append(info)
        notify({"event": "original_archive_indexed", "archive": archive.name,
                "archive_index": archive_index, "archive_count": len(archives),
                "selected_files": len(by_archive[archive])})
    missing = required.keys() - selected.keys()
    if missing:
        examples = ", ".join(sorted(missing)[:3])
        raise FileNotFoundError(f"Original ZIPs lack {len(missing)} required inputs: {examples}")
    existing, missing_bytes, verified_bytes = 0, 0, 0
    missing_names = set()
    for checked, (name, (_, info)) in enumerate(selected.items(), 1):
        if _verify_existing(_guard_target(root, name), info, required[name]):
            existing += 1
            verified_bytes += info.file_size
        else:
            missing_bytes += info.file_size
            missing_names.add(name)
        if checked % 500 == 0 or checked == len(selected):
            notify({"event": "original_archive_existing_inputs_checked", "checked_inputs": checked,
                    "selected_file_count": len(required), "existing_verified_files": existing,
                    "existing_verified_bytes": verified_bytes, "missing_files": len(missing_names)})
    if verify_only and missing_names:
        examples = ", ".join(sorted(missing_names)[:3])
        raise FileNotFoundError(f"Read-only verification found {len(missing_names)} absent inputs; "
                                f"nothing was extracted: {examples}")
    disk_root = root
    while not disk_root.exists():
        disk_root = disk_root.parent
    available = shutil.disk_usage(disk_root).free
    needed = 0 if verify_only else missing_bytes + reserve_bytes
    notify({"event": "original_archives_disk_preflight", "selected_files": len(required),
            "existing_verified_files": existing, "missing_uncompressed_bytes": missing_bytes,
            "reserve_bytes": 0 if verify_only else reserve_bytes, "verify_only": verify_only,
            "needed_bytes": needed, "available_bytes": available,
            "needed_GiB": needed / 1024**3, "available_GiB": available / 1024**3})
    if available < needed:
        raise OSError(f"Insufficient staging disk: need {needed / 1024**3:.2f} GiB "
                      f"({missing_bytes / 1024**3:.2f} GiB missing inputs + reserve), "
                      f"available {available / 1024**3:.2f} GiB. No files were deleted.")
    if not verify_only:
        root.mkdir(parents=True, exist_ok=True)
    extracted, extracted_bytes = 0, 0
    for archive_index, archive in enumerate(archives, 1):
        needed_members = [info for info in by_archive[archive] if info.filename in missing_names]
        if not needed_members:
            continue
        metadata = archive.stat()
        if (metadata.st_size, metadata.st_mtime_ns) != archive_stats[archive]:
            raise ValueError(f"Original ZIP changed after indexing: {archive}")
        with zipfile.ZipFile(archive) as bundle:
            for info in needed_members:
                if _write_member(bundle, info, root, required[info.filename]):
                    extracted += 1
                    extracted_bytes += info.file_size
                else:
                    existing += 1
        notify({"event": "original_archive_inputs_staged", "archive": archive.name,
                "archive_index": archive_index, "archive_count": len(archives),
                "extracted_files": extracted, "extracted_bytes": extracted_bytes,
                "existing_verified_files": existing, "selected_file_count": len(required)})
    report = {"data_root": str(root / DATASET_DIR), "archive_count": len(archives),
              "required_file_count": len(required),
              "selected_uncompressed_bytes": sum(info.file_size for _, info in selected.values()),
              "existing_verified_file_count": existing, "extracted_file_count": extracted,
              "extracted_bytes": extracted_bytes, "disk_available_bytes_before": available,
              "disk_needed_bytes_before": needed, "archive_copy_bytes": 0, "verify_only": verify_only,
              "verification": "selected NPY manifest SHA-256, ZIP CRC and size; existing inputs verified every run"}
    notify({"event": "original_archive_staging_complete", **report})
    return report
