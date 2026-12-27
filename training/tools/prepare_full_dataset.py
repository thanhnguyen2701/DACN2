"""Audit existing original ZIPs and extracted files without reading payloads.

This command never compresses, extracts, copies, moves, or edits dataset files.
It indexes ZIP central directories and compares their paths and sizes with the
current extracted tree, then marks the NPY files used by the training protocol.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import time
import zipfile


PROJECT = Path(__file__).resolve().parents[2]
MANIFESTS = ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv")
DATASET_DIR = "Photometric_DB_Full"


def digest_small_file(path: Path) -> str:
    """Hash metadata evidence only, never the original ZIPs or NPY payloads."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_member(name: str, *, directory: bool = False) -> str:
    trimmed = name[:-1] if directory and name.endswith("/") else name
    path = PurePosixPath(trimmed)
    if (not trimmed or path.is_absolute() or "\\" in name or ":" in name
            or any(part in ("", ".", "..") for part in trimmed.split("/"))
            or path.parts[0] != DATASET_DIR or (len(path.parts) == 1 and not directory)):
        raise ValueError(f"Unsafe/outside dataset ZIP member: {name!r}")
    return trimmed


def required_paths(protocol: Path) -> tuple[list[str], list[dict]]:
    required = set()
    manifests = []
    for manifest_name in MANIFESTS:
        path = protocol / manifest_name
        manifests.append({"path": str(path.resolve()), "sha256": digest_small_file(path)})
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"normal_path", "albedo_path"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Protocol manifest missing paired NPY fields: {path}")
            for row in reader:
                for field in ("normal_path", "albedo_path"):
                    relative = row[field]
                    name = safe_member(DATASET_DIR + "/" + relative)
                    if not name.endswith(".npy"):
                        raise ValueError(f"Protocol input is not an NPY file: {name}")
                    required.add(name)
    return sorted(required), manifests


def source_sizes(root: Path) -> tuple[dict[str, int], list[str]]:
    result, unsafe = {}, []
    for folder, directories, filenames in os.walk(root, followlinks=False):
        folder_path = Path(folder)
        for name in list(directories):
            path = folder_path / name
            if path.is_symlink():
                unsafe.append(str(path))
                directories.remove(name)
        for name in filenames:
            path = folder_path / name
            if path.is_symlink():
                unsafe.append(str(path))
                continue
            relative = path.relative_to(root).as_posix()
            archive_path = safe_member(DATASET_DIR + "/" + relative)
            result[archive_path] = path.stat().st_size
    return result, unsafe


def audit(root: Path, archives_root: Path, protocol: Path, prior_report: Path) -> dict:
    started = time.monotonic()
    selected, manifest_metadata = required_paths(protocol)
    selected_set = set(selected)
    archives = sorted(archives_root.glob(DATASET_DIR + "-*.zip"))
    if not archives:
        raise ValueError(f"No original ZIPs found in {archives_root}")
    records, archive_metadata = {}, []
    problems = {name: [] for name in ("unsafe_members", "symlink_members", "duplicate_members",
                                     "case_collisions", "unreadable_archives", "changed_archives")}
    case_names, file_dirs, seen_dirs = {}, set(), set()
    for number, archive in enumerate(archives, 1):
        before = archive.stat()
        file_count = uncompressed_bytes = selected_count = selected_bytes = 0
        try:
            with zipfile.ZipFile(archive, "r") as bundle:
                for info in bundle.infolist():
                    is_dir = info.is_dir()
                    try:
                        name = safe_member(info.filename, directory=is_dir)
                    except ValueError:
                        problems["unsafe_members"].append({"archive": archive.name, "path": info.filename})
                        continue
                    if stat.S_ISLNK(info.external_attr >> 16):
                        problems["symlink_members"].append({"archive": archive.name, "path": name})
                        continue
                    if is_dir:
                        seen_dirs.add(name)
                        continue
                    if name in records:
                        problems["duplicate_members"].append({"archive": archive.name, "path": name,
                                                              "other_archive": records[name]["archive"]})
                        continue
                    folded = name.casefold()
                    if folded in case_names and case_names[folded] != name:
                        problems["case_collisions"].append({"path": name, "other_path": case_names[folded]})
                    case_names[folded] = name
                    records[name] = {"path": name, "archive": archive.name,
                                     "bytes": info.file_size, "crc32": f"{info.CRC:08x}"}
                    file_dirs.update(str(parent) for parent in PurePosixPath(name).parents)
                    file_count += 1
                    uncompressed_bytes += info.file_size
                    if name in selected_set:
                        selected_count += 1
                        selected_bytes += info.file_size
        except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile) as error:
            problems["unreadable_archives"].append({"archive": archive.name, "error": str(error)})
        after = archive.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            problems["changed_archives"].append(archive.name)
        archive_metadata.append({"name": archive.name, "bytes": after.st_size,
                                 "modified_ns": after.st_mtime_ns, "file_count": file_count,
                                 "uncompressed_bytes": uncompressed_bytes,
                                 "required_file_count": selected_count,
                                 "required_uncompressed_bytes": selected_bytes})
        print(json.dumps({"event": "indexed_archive", "archive": archive.name,
                          "completed": number, "total": len(archives), "files": file_count,
                          "required_npy": selected_count}), flush=True)
    overlaps = sorted(set(records) & (file_dirs | seen_dirs))
    problems["file_directory_overlaps"] = overlaps
    extracted, unsafe_source = source_sizes(root)
    missing = sorted(set(records) - set(extracted))
    extra = sorted(set(extracted) - set(records))
    size_mismatches = [{"path": name, "archive_bytes": records[name]["bytes"],
                        "source_bytes": extracted[name]}
                       for name in sorted(set(records) & set(extracted))
                       if records[name]["bytes"] != extracted[name]]
    required_missing = sorted(selected_set - set(records))
    problems.update({"missing_source_files": missing, "extra_source_files": extra,
                     "source_size_mismatches": size_mismatches,
                     "missing_required_npy": required_missing, "unsafe_source_paths": unsafe_source})
    check_counts = {name: len(items) for name, items in problems.items()}
    passed = not any(check_counts.values())
    required_records = [records[name] for name in selected if name in records]
    prior = json.loads(prior_report.read_text(encoding="utf-8")) if prior_report.is_file() else None
    prior_checks = ("missing_file_count", "size_mismatch_count", "crc_mismatch_count", "extra_file_count",
                    "duplicate_path_count", "unsafe_path_count", "unreadable_archive_count")
    prior_passed = prior is not None and all(prior.get(name) == 0 for name in prior_checks)
    return {
        "version": 1, "dataset_dir": DATASET_DIR,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root), "archive_root": str(archives_root),
        "archive_count": len(archives), "file_count": len(records),
        "uncompressed_bytes": sum(record["bytes"] for record in records.values()),
        "compressed_bytes": sum(record["bytes"] for record in archive_metadata),
        "source_file_count": len(extracted), "source_bytes": sum(extracted.values()),
        "required_file_count": len(selected),
        "required_uncompressed_bytes": sum(record["bytes"] for record in required_records),
        "required_archives": [record["name"] for record in archive_metadata if record["required_file_count"]],
        "manifests": manifest_metadata,
        "archives": archive_metadata, "files": [records[name] for name in sorted(records)],
        "required_files": required_records,
        "verification": {
            "current_header_and_source_sizes": passed,
            "archive_payload_sha256_read": False, "fresh_source_payload_crc32_read": False,
            "prior_crc_report": {"path": str(prior_report),
                                 "sha256": digest_small_file(prior_report) if prior is not None else None,
                                 "all_integrity_checks_passed": prior_passed,
                                 "checked_files": prior.get("checked_files") if prior else None,
                                 "checked_bytes": prior.get("checked_bytes") if prior else None,
                                 "crc_mismatch_count": prior.get("crc_mismatch_count") if prior else None},
            "limitations": [
                "Current audit reads ZIP central directories and source file sizes, not archive/source payload bytes.",
                "CRC32 values in this inventory are ZIP headers. Fresh source CRC32 and archive SHA256 were not computed.",
                "Prior integrity report records a full CRC check. Equal current sizes alone cannot detect same-size byte changes.",
            ],
        },
        "checks": {"passed": passed, "counts": check_counts,
                   "samples": {name: items[:20] for name, items in problems.items()}},
        "wall_seconds": round(time.monotonic() - started, 3),
    }


def write_outputs(inventory: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    inventory_path = output / "archive_inventory.json"
    temporary = output / "archive_inventory.json.partial"
    temporary.write_text(json.dumps(inventory, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(inventory_path)
    compressed, raw = inventory["compressed_bytes"], inventory["uncompressed_bytes"]
    required = inventory["required_uncompressed_bytes"]
    needed_archives = [record for record in inventory["archives"] if record["required_file_count"]]
    needed_compressed = sum(record["bytes"] for record in needed_archives)
    status = "PASS" if inventory["checks"]["passed"] else "FAIL — inspect mismatch samples in inventory"
    lines = ["# Audit original full-dataset archives", "", f"Status: **{status}**.", "",
             f"- Original archives: {inventory['archive_count']} ZIPs; {compressed:,} bytes "
             f"({compressed / 10**9:.2f} GB / {compressed / 1024**3:.2f} GiB).",
             f"- Full dataset: {inventory['file_count']:,} files; {raw:,} uncompressed bytes "
             f"({raw / 10**9:.2f} GB / {raw / 1024**3:.2f} GiB).",
             f"- Current extracted tree: {inventory['source_file_count']:,} files; {inventory['source_bytes']:,} bytes.",
             f"- Protocol union: {inventory['required_file_count']:,} NPY files; {required:,} bytes "
             f"({required / 10**9:.2f} GB / {required / 1024**3:.2f} GiB); "
             f"present across {len(inventory['required_archives'])} original ZIPs.", "",
             "The ZIPs were left in place. No dataset files were copied, moved, deleted, compressed, or extracted.", "",
             "## Verification scope", "",
             "Current checks cover all central-directory member paths, unsafe paths, symbolic links, duplicate/colliding "
             "file paths, archive metadata stability during indexing, and exact source file path/count/size equality. "
             "The selected NPY union includes train, validation gallery/probe, and test gallery/probe.", "",
             "Current ZIP payload SHA256 and fresh source CRC32 were not read. CRC values in the inventory come "
             "from ZIP headers. The prior full integrity report is linked and SHA256-hashed as metadata evidence; "
             "equal current sizes do not prove unchanged payload contents.", "",
             f"Prior report: `{inventory['verification']['prior_crc_report']['path']}`.",
             f"Prior report SHA256: `{inventory['verification']['prior_crc_report']['sha256']}`.",
             f"Prior integrity checks all passed: `{inventory['verification']['prior_crc_report']['all_integrity_checks_passed']}`.",
             "", "## Current check counts", ""]
    lines.extend(f"- {name}: {count}" for name, count in inventory["checks"]["counts"].items())
    lines.extend(["", "## Reuse on Colab", "",
                  "Upload the original ZIPs unchanged. The notebook scans their headers itself and stages only "
                  "the protocol's paired NPY files on Colab; full extraction is unnecessary for these experiments. "
                  "This local audit does not extract them.", "",
                  f"For this locked protocol, only {len(needed_archives)} original archives are needed "
                  f"({needed_compressed / 10**9:.2f} GB compressed); the others account for "
                  f"{(compressed - needed_compressed) / 10**9:.2f} GB and contain no required input.", "",
                  "`upload_files.txt` lists all original archives plus the two small code bundle files. "
                  "`upload_protocol_files.txt` lists only archives containing the required inputs plus those code files. "
                  "The 15 MB archive index and local audit reports do not need to be uploaded.", ""])
    audit_path = output / "archive_audit.md"
    audit_path.write_text("\n".join(lines), encoding="utf-8")
    upload_paths = [Path(inventory["archive_root"]) / record["name"] for record in inventory["archives"]]
    code_files = [PROJECT / "artifacts/week1/cloud" / name
                  for name in ("faceid_october_code.zip", "bundle_inventory.json")]
    upload_paths.extend(path for path in code_files if path.is_file())
    (output / "upload_files.txt").write_text("\n".join(str(path.resolve()) for path in upload_paths) + "\n", encoding="utf-8")
    protocol_upload_paths = [Path(inventory["archive_root"]) / record["name"] for record in needed_archives]
    protocol_upload_paths.extend(path for path in code_files if path.is_file())
    (output / "upload_protocol_files.txt").write_text(
        "\n".join(str(path.resolve()) for path in protocol_upload_paths) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT / "datasets" / DATASET_DIR)
    parser.add_argument("--archives-root", type=Path, default=PROJECT / "datasets")
    parser.add_argument("--protocol", type=Path, default=PROJECT / "artifacts/week1/protocol")
    parser.add_argument("--prior-report", type=Path, default=PROJECT / "datasets/dataset_verification_report.json")
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/full_dataset_colab")
    args = parser.parse_args()
    root, output = args.data_root.resolve(), args.output.resolve()
    if not root.is_dir():
        parser.error(f"Extracted source root is missing: {root}")
    if output.is_relative_to(root):
        parser.error("Output must be outside the dataset source tree")
    inventory = audit(root, args.archives_root.resolve(), args.protocol.resolve(), args.prior_report.resolve())
    write_outputs(inventory, output)
    print(json.dumps({"event": "audit_complete", "output": str(output),
                      "passed": inventory["checks"]["passed"], "archives": inventory["archive_count"],
                      "files": inventory["file_count"], "required_npy": inventory["required_file_count"],
                      "required_bytes": inventory["required_uncompressed_bytes"],
                      "checks": inventory["checks"]["counts"], "seconds": inventory["wall_seconds"]}), flush=True)
    if not inventory["checks"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
