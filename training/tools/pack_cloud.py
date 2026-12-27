"""Build code and optional raw paired-NPY shards for Colab, locally only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath

PROJECT = Path(__file__).resolve().parents[2]
MANIFESTS = ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def input_paths(root, protocol):
    names = set()
    for name in MANIFESTS:
        with (protocol / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                for field in ("normal_path", "albedo_path"):
                    name = row[field]
                    path = PurePosixPath(name)
                    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                        raise ValueError(f"Unsafe manifest path: {name}")
                    resolved = (root / name).resolve()
                    if not resolved.is_relative_to(root) or not resolved.is_file():
                        raise ValueError(f"Missing/outside input: {name}")
                    names.add(name)
    return sorted(names)


def pack_code(output, protocol):
    paths = set()
    for subdir in ("faceid", "configs", "tests", "tools", "notebooks"):
        paths.update(p for p in (PROJECT / "training" / subdir).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".json", ".ipynb", ".md"))
    paths.update(p for p in (PROJECT / "training").iterdir() if p.is_file() and p.suffix in (".md", ".txt"))
    for subdir in ("protocol", "baselines"):
        folder = PROJECT / "artifacts/experiments" / subdir
        if folder.is_dir():
            paths.update(p for p in folder.iterdir() if p.is_file() and p.suffix in (".csv", ".json"))
    for name in ("Ke_hoach_thuc_nghiem_kiem_soat.md", "Bang_theo_doi_thuc_nghiem.csv"):
        path = PROJECT / "Bao_cao_tong_hop" / name
        if path.is_file():
            paths.add(path)
    for name in ("summary.json", "qc_sessions.csv", "exact_duplicates.csv", "cross_id_exact_duplicates.csv", "near_duplicates_review.csv"):
        path = PROJECT / "artifacts/week1/qc" / name
        if path.is_file():
            paths.add(path)
    archive = output / "faceid_october_code.zip"
    temporary = output / "faceid_october_code.zip.partial"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(paths):
            bundle.write(path, path.relative_to(PROJECT).as_posix())
        protocol_files = sorted(path for path in protocol.iterdir() if path.is_file())
        for path in protocol_files:
            bundle.write(path, "artifacts/week1/protocol/" + path.name)
    temporary.replace(archive)
    return {"path": archive.name, "files": len(paths) + len(protocol_files), "bytes": archive.stat().st_size, "sha256": digest(archive)}


def pack_data(root, protocol, output, shard_gib):
    names = input_paths(root, protocol)
    target = int(shard_gib * 1024**3)
    if target <= 0:
        raise ValueError("shard-gib must be positive")
    total = sum((root / name).stat().st_size for name in names)
    free = shutil.disk_usage(output).free
    if total + 1024**3 > free:
        raise ValueError(f"Need {total + 1024**3} free bytes (uncompressed upper bound); have {free}")
    shards, bundle, shard_path, shard_bytes, shard_count = [], None, None, 0, 0
    started = time.monotonic()
    try:
        for index, name in enumerate(names):
            source = root / name
            size = source.stat().st_size
            if bundle is None or shard_bytes + size > target:
                if bundle is not None:
                    bundle.close()
                    final = shard_path.with_suffix("")
                    shard_path.replace(final)
                    shards.append({"path": final.name, "bytes": final.stat().st_size, "sha256": digest(final), "files": shard_count})
                shard_path = output / f"faceid_paired_{len(shards)+1:03d}.zip.partial"
                bundle = zipfile.ZipFile(shard_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1)
                shard_bytes, shard_count = 0, 0
            bundle.write(source, "Photometric_DB_Full/" + name)
            shard_bytes += size
            shard_count += 1
            if (index + 1) % 200 == 0:
                print(f"Packed {index+1}/{len(names)} files, {time.monotonic()-started:.1f}s", flush=True)
        if bundle is not None:
            bundle.close()
            bundle = None
            final = shard_path.with_suffix("")
            shard_path.replace(final)
            shards.append({"path": final.name, "bytes": final.stat().st_size, "sha256": digest(final), "files": shard_count})
    finally:
        if bundle is not None:
            bundle.close()
    return {"shards": shards, "source_files": len(names), "source_bytes": total, "seconds": time.monotonic()-started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT / "datasets/Photometric_DB_Full")
    parser.add_argument("--protocol", type=Path, default=PROJECT / "artifacts/week1/protocol")
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/week1/cloud")
    parser.add_argument("--include-data", action="store_true")
    parser.add_argument("--shard-gib", type=float, default=2)
    args = parser.parse_args()
    root, protocol, output = args.root.resolve(), args.protocol.resolve(), args.output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Output must be outside the dataset")
    output.mkdir(parents=True, exist_ok=True)
    previous = output / "bundle_inventory.json"
    inventory = json.loads(previous.read_text(encoding="utf-8")) if previous.exists() else {}
    protocol_digest = digest(protocol / "summary.json")
    if inventory.get("data") and inventory.get("protocol_summary_sha256") != protocol_digest:
        raise ValueError("Existing data shards use a different protocol; choose a new output folder")
    if args.include_data and any(output.glob("faceid_paired_*.zip")):
        raise ValueError("Data shards already exist; use a new output folder")
    inventory.update({"version": 1, "code": pack_code(output, protocol), "data_is_raw": True,
                      "protocol_summary_sha256": protocol_digest})
    if args.include_data:
        # A previous completed bundle is immutable to avoid mixing shards.
        inventory["data"] = pack_data(root, protocol, output, args.shard_gib)
    previous.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
