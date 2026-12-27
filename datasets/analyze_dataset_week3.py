"""Read-only, reproducible audit of Photometric_DB_Full for the week-3 report.

Writes JSON/CSV summaries only to statistics_week3 (or --output). All input data,
metadata and existing splits are left untouched. Image and NPY validation covers
headers, not full decoding, pixel quality, checksums or array numeric contents.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import statistics
import struct
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
SESSION_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
COMBOS = {
    "raw_mat_trio": ("albedo.mat", "sn.mat", "z.mat"),
    "raw_albedo_png": ("albedo.png",),
    "cropped_albedo_png": ("albedo_cropped.png",),
    "albedo_256_png": ("albedo_mesh_crop_256x256.png",),
    "albedo_normal_npy_pair": ("albedo_map_new_crop.exr.npy", "normal_map_new_crop.exr.npy"),
    "albedo_normal_depth_npy_trio": ("albedo_map_new_crop.exr.npy", "normal_map_new_crop.exr.npy", "depth_map_new_crop.exr.npy"),
    "albedo_normal_preview_pair": ("albedo_map_new_crop_preview.png", "normal_map_new_crop_preview.png"),
    "albedo_normal_depth_preview_trio": ("albedo_map_new_crop_preview.png", "normal_map_new_crop_preview.png", "depth_map_new_crop_preview.png"),
    "landmarks_and_pose": ("face_mesh_landmarks.txt", "pose_angles.txt"),
}
CSV_NAMES = ("cleaned_metadata.csv", "encoded_metadata.csv", "train_split.csv", "gallery_split.csv", "probe_split.csv")


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def describe(values: list[float | int]) -> dict:
    if not values:
        return {"count": 0}
    sorted_values = sorted(values)
    quantiles = {}
    for percentile in (10, 25, 75, 90, 95):
        rank = (len(sorted_values) - 1) * percentile / 100
        lower = int(rank)
        upper = min(lower + 1, len(sorted_values) - 1)
        quantiles[f"p{percentile}"] = round(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (rank - lower), 4)
    return {"count": len(values), "minimum": min(values), "median": statistics.median(values), "mean": round(statistics.mean(values), 4), "maximum": max(values), "quantiles_linear_interpolation": quantiles}


def image_header(path: Path) -> tuple[int, int, str, int]:
    with path.open("rb") as stream:
        head = stream.read(33)
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            if len(head) < 33 or head[12:16] != b"IHDR":
                raise ValueError("invalid PNG IHDR")
            width, height, bit_depth, color_type = struct.unpack(">IIBB", head[16:26])
            colors = {0: "grayscale", 2: "RGB", 3: "indexed", 4: "grayscale_alpha", 6: "RGBA"}
            return width, height, colors.get(color_type, f"color_type_{color_type}"), bit_depth
        if head[:2] != b"\xff\xd8":
            raise ValueError("not PNG/JPEG signature")
        stream.seek(2)
        while True:
            byte = stream.read(1)
            if not byte:
                raise ValueError("JPEG SOF not found")
            if byte != b"\xff":
                continue
            while byte == b"\xff":
                byte = stream.read(1)
            marker = byte[0]
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            length = struct.unpack(">H", stream.read(2))[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                precision, height, width, components = struct.unpack(">BHHB", stream.read(6))
                return width, height, f"JPEG_{components}_channels", precision
            stream.seek(length - 2, 1)


def npy_header(path: Path) -> tuple[tuple, str, bool, int, bool | None]:
    with path.open("rb") as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError("not NPY signature")
        major, minor = stream.read(2)
        if major == 1:
            length = struct.unpack("<H", stream.read(2))[0]
        elif major in (2, 3):
            length = struct.unpack("<I", stream.read(4))[0]
        else:
            raise ValueError(f"unsupported NPY version {major}.{minor}")
        header = ast.literal_eval(stream.read(length).decode("utf-8" if major == 3 else "latin-1"))
        shape = tuple(header["shape"])
        dtype = str(header["descr"])
        count = 1
        for dimension in shape:
            count *= dimension
        scalar_match = re.fullmatch(r"[<>=|]([biufcSUVmMO])(\d+)", dtype)
        payload_matches = None
        if scalar_match and scalar_match.group(1) != "O":
            itemsize = int(scalar_match.group(2)) * (4 if scalar_match.group(1) == "U" else 1)
            payload_matches = path.stat().st_size - stream.tell() == count * itemsize
        return shape, dtype, bool(header["fortran_order"]), stream.tell(), payload_matches


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "Photometric_DB_Full")
    parser.add_argument("--output", type=Path, default=HERE / "statistics_week3")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Statistics output must be outside the input dataset")
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    numeric_ids = sorted(path.name for path in root.iterdir() if path.is_dir() and path.name.isdecimal())
    sessions: dict[str, dict] = {}
    for identity in numeric_ids:
        for path in (root / identity).iterdir():
            if path.is_dir() and SESSION_RE.fullmatch(path.name):
                sessions[f"{identity}/{path.name}"] = {"id": identity, "session": path.name, "files": {}, "bytes": 0}
    category_counts, category_bytes = Counter(), Counter()
    extension_counts, extension_bytes = Counter(), Counter()
    family_counts, family_bytes = Counter(), Counter()
    family_sessions: dict[str, set] = defaultdict(set)
    png_groups, npy_groups = Counter(), Counter()
    zero_files, header_errors, npy_payload_mismatches, named_copy_files = [], [], [], []
    total_bytes = total_files = png_checked = npy_checked = 0
    for directory, _, filenames in os.walk(root):
        for filename in filenames:
            path = Path(directory) / filename
            relative = path.relative_to(root).as_posix()
            parts = relative.split("/")
            size = path.stat().st_size
            session_key = "/".join(parts[:2]) if len(parts) >= 3 else ""
            if session_key in sessions:
                category = "numeric_subject_sessions"
                record = sessions[session_key]
                family = "/".join(parts[2:])
                record["files"][family] = size
                record["bytes"] += size
                family_counts[family] += 1
                family_bytes[family] += size
                family_sessions[family].add(session_key)
                extension_counts[path.suffix.lower() or "<none>"] += 1
                extension_bytes[path.suffix.lower() or "<none>"] += size
                if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    png_checked += 1
                    try:
                        width, height, mode, bits = image_header(path)
                        png_groups[(family, width, height, mode, bits)] += 1
                    except (OSError, ValueError, struct.error, IndexError) as exc:
                        header_errors.append({"path": relative, "kind": "image", "error": str(exc)})
                elif path.suffix.lower() == ".npy":
                    npy_checked += 1
                    try:
                        shape, dtype, fortran, _, payload_matches = npy_header(path)
                        npy_groups[(family, str(shape), dtype, fortran)] += 1
                        if payload_matches is False:
                            npy_payload_mismatches.append(relative)
                    except (OSError, ValueError, SyntaxError, struct.error, IndexError, KeyError) as exc:
                        header_errors.append({"path": relative, "kind": "npy", "error": str(exc)})
            elif len(parts) == 1:
                category = "root_metadata_and_logs"
            else:
                category = "auxiliary_" + parts[0]
            category_counts[category] += 1
            category_bytes[category] += size
            total_files += 1
            total_bytes += size
            if size == 0:
                zero_files.append(relative)
            if "bản sao" in filename.casefold() or "copy" in filename.casefold():
                named_copy_files.append(relative)
    print(f"Inventory: {total_files:,} files, {len(numeric_ids)} IDs, {len(sessions):,} sessions; inspected {png_checked:,} image and {npy_checked:,} NPY headers.", flush=True)

    combo_summaries = {}
    for combo, required in COMBOS.items():
        missing = []
        patterns = Counter()
        for key, record in sessions.items():
            absent = [name for name in required if name not in record["files"] or record["files"][name] == 0]
            if absent:
                missing.append({"id": record["id"], "session": record["session"], "combo": combo, "missing_or_empty_files": " | ".join(absent)})
                patterns[" | ".join(absent)] += 1
        write_csv(output / f"missing_{combo}.csv", missing, ["id", "session", "combo", "missing_or_empty_files"])
        combo_summaries[combo] = {"required_files": list(required), "complete_sessions": len(sessions) - len(missing), "incomplete_sessions": len(missing), "missing_patterns": dict(patterns)}
    id_rows = []
    session_rows = []
    for identity in numeric_ids:
        records = [record for record in sessions.values() if record["id"] == identity]
        dates = sorted({r["session"][:10] for r in records})
        id_rows.append({"id": identity, "sessions": len(records), "unique_capture_dates": len(dates), "first_capture_date": dates[0] if dates else "", "last_capture_date": dates[-1] if dates else "", "files": sum(len(r["files"]) for r in records), "bytes": sum(r["bytes"] for r in records), **{combo + "_complete": sum(all(r["files"].get(name, 0) > 0 for name in required) for r in records) for combo, required in COMBOS.items()}})
    for key, record in sorted(sessions.items()):
        session_rows.append({"id": record["id"], "session": record["session"], "files": len(record["files"]), "bytes": record["bytes"], **{combo + "_complete": int(all(record["files"].get(name, 0) > 0 for name in required)) for combo, required in COMBOS.items()}, "missing_common_files": " | ".join(name for name, count in family_counts.items() if count >= len(sessions) * 0.9 and name not in record["files"])})
    write_csv(output / "subject_statistics.csv", id_rows)
    write_csv(output / "session_statistics.csv", session_rows)
    write_csv(output / "file_family_statistics.csv", [{"family": family, "files": family_counts[family], "sessions": len(family_sessions[family]), "bytes": family_bytes[family]} for family in sorted(family_counts)])
    write_csv(output / "image_header_statistics.csv", [{"family": k[0], "width": k[1], "height": k[2], "color_mode": k[3], "bit_depth": k[4], "files": value} for k, value in sorted(png_groups.items())])
    write_csv(output / "npy_header_statistics.csv", [{"family": k[0], "shape": k[1], "dtype": k[2], "fortran_order": k[3], "files": value} for k, value in sorted(npy_groups.items())])
    image_family_summaries = {}
    for family in sorted({key[0] for key in png_groups}):
        groups = {key[1:]: value for key, value in png_groups.items() if key[0] == family}
        image_family_summaries[family] = {"files": sum(groups.values()), "distinct_header_groups": len(groups), "width_range": [min(k[0] for k in groups), max(k[0] for k in groups)], "height_range": [min(k[1] for k in groups), max(k[1] for k in groups)], "color_modes": dict(Counter({mode: sum(v for k, v in groups.items() if k[2] == mode) for mode in {k[2] for k in groups}})), "top_5_groups": [{"width": k[0], "height": k[1], "color_mode": k[2], "bit_depth": k[3], "files": value} for k, value in sorted(groups.items(), key=lambda item: (-item[1], item[0]))[:5]]}

    csv_summaries, csv_keys, csv_ids, csv_records = {}, {}, {}, {}
    for name in CSV_NAMES:
        path = root / name
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            rows = list(reader)
        keys = [(row.get("id", "").strip(), row.get("session", "").strip()) for row in rows]
        key_counts = Counter(keys)
        key_set = {f"{identity}/{session}" for identity, session in keys}
        row_counts = Counter(tuple(row.get(col, "") for col in columns) for row in rows)
        ids = {identity for identity, _ in keys}
        missing_keys = sorted(key_set - sessions.keys())
        modality_missing = {}
        for combo, required in COMBOS.items():
            modality_missing[combo] = sum(any(sessions.get(key, {}).get("files", {}).get(file, 0) <= 0 for file in required) for key in key_set)
        csv_summaries[name] = {
            "rows": len(rows), "unique_ids": len(ids), "unique_sessions": len(key_set), "columns": columns,
            "exact_duplicate_rows": sum(c - 1 for c in row_counts.values()),
            "duplicate_session_rows": sum(c - 1 for c in key_counts.values()),
            "missing_session_paths": len(missing_keys), "missing_session_path_list": missing_keys,
            "ids_not_on_disk": sorted(ids - set(numeric_ids)),
            "filesystem_sessions_not_in_csv": len(sessions.keys() - key_set),
            "incomplete_combo_sessions": modality_missing,
            "rows_per_id": describe(list(Counter(identity for identity, _ in keys).values())),
            "attribute_distribution": {column: dict(Counter(row.get(column, "") or "<empty>" for row in rows)) for column in columns if column not in ("id", "session")},
            "capture_year_distribution": dict(sorted(Counter(session[:4] for _, session in keys).items())),
            "capture_date_count": len({session[:10] for _, session in keys}),
        }
        csv_keys[name], csv_ids[name], csv_records[name] = key_set, ids, {f"{identity}/{session}": row for (identity, session), row in zip(keys, rows)}
        write_csv(output / (path.stem + "_duplicate_sessions.csv"), [{"id": k[0], "session": k[1], "row_count": c} for k, c in sorted(key_counts.items()) if c > 1], ["id", "session", "row_count"])
    comparisons = {}
    for first, second in combinations(CSV_NAMES, 2):
        comparisons[f"{first} vs {second}"] = {"shared_ids": len(csv_ids[first] & csv_ids[second]), "shared_sessions": len(csv_keys[first] & csv_keys[second]), "only_first_sessions": len(csv_keys[first] - csv_keys[second]), "only_second_sessions": len(csv_keys[second] - csv_keys[first])}
    split_names = ("train_split.csv", "gallery_split.csv", "probe_split.csv")
    split_ids = set.union(*(csv_ids[name] for name in split_names))
    split_keys = set.union(*(csv_keys[name] for name in split_names))
    uncovered_ids = sorted(set(numeric_ids) - split_ids)
    uncovered_sessions = sorted(sessions.keys() - split_keys)
    write_csv(output / "sessions_not_in_any_split.csv", [{"id": key.split("/")[0], "session": key.split("/")[1]} for key in uncovered_sessions], ["id", "session"])
    write_csv(output / "ids_not_in_any_split.csv", [row for row in id_rows if row["id"] in uncovered_ids], list(id_rows[0]))
    split_attribute_conflicts = {}
    for name in split_names:
        conflicts = []
        for key in csv_keys[name] & csv_keys["encoded_metadata.csv"]:
            row, metadata = csv_records[name][key], csv_records["encoded_metadata.csv"][key]
            changed = [column for column in row if column in metadata and row[column] != metadata[column]]
            if changed:
                conflicts.append({"session_key": key, "columns": changed})
        split_attribute_conflicts[name] = conflicts
    encodings = {}
    for column in csv_summaries["encoded_metadata.csv"]["columns"]:
        if column in ("id", "session") or column not in csv_summaries["cleaned_metadata.csv"]["columns"]:
            continue
        pairs = Counter((csv_records["cleaned_metadata.csv"][key][column] or "<empty>", csv_records["encoded_metadata.csv"][key][column] or "<empty>") for key in csv_keys["cleaned_metadata.csv"] & csv_keys["encoded_metadata.csv"])
        encodings[column] = [{"source_label": pair[0], "encoded_label": pair[1], "rows": count} for pair, count in sorted(pairs.items())]

    dropped_cleaned_keys = sorted(csv_keys["cleaned_metadata.csv"] - csv_keys["encoded_metadata.csv"])
    dropped_cleaned_rows = [csv_records["cleaned_metadata.csv"][key] for key in dropped_cleaned_keys]
    cleaned_to_encoded = {
        "dropped_session_count": len(dropped_cleaned_keys),
        "dropped_ids_no_longer_in_encoded": sorted(csv_ids["cleaned_metadata.csv"] - csv_ids["encoded_metadata.csv"]),
        "dropped_row_attributes": {column: dict(Counter(row.get(column, "") or "<empty>" for row in dropped_cleaned_rows)) for column in csv_summaries["cleaned_metadata.csv"]["columns"] if column not in ("id", "session")},
        "note": "Observed differences and joined label pairs describe these files only; the original filtering/encoding code and intent were not established by this audit.",
    }
    write_csv(output / "cleaned_sessions_not_in_encoded.csv", dropped_cleaned_rows, csv_summaries["cleaned_metadata.csv"]["columns"])
    gallery_by_id = defaultdict(set)
    for key in csv_keys["gallery_split.csv"]:
        identity, session = key.split("/", 1)
        gallery_by_id[identity].add(session[:10])
    probe_date_rows = []
    for key in sorted(csv_keys["probe_split.csv"]):
        identity, session = key.split("/", 1)
        gallery_dates = gallery_by_id.get(identity, set())
        probe_date_rows.append({"id": identity, "probe_session": session, "probe_date": session[:10], "gallery_dates": " | ".join(sorted(gallery_dates)), "same_date_as_any_gallery": int(session[:10] in gallery_dates), "has_any_other_gallery_date": int(bool(gallery_dates - {session[:10]})), "has_gallery": int(bool(gallery_dates))})
    write_csv(output / "gallery_probe_capture_date_audit.csv", probe_date_rows)
    gallery_probe_dates = {
        "probe_sessions": len(probe_date_rows),
        "same_date_as_any_gallery": sum(r["same_date_as_any_gallery"] for r in probe_date_rows),
        "different_date_from_all_gallery": sum(r["has_gallery"] and not r["same_date_as_any_gallery"] for r in probe_date_rows),
        "has_at_least_one_gallery_on_other_date": sum(r["has_any_other_gallery_date"] for r in probe_date_rows),
        "without_gallery": sum(not r["has_gallery"] for r in probe_date_rows),
        "note": "Date is parsed from directory/CSV session name; it is not independently checked against acquisition records.",
    }

    # Parse text quality indicators separately; these derived estimates are not
    # ground-truth pose labels and do not prove the images are usable/unusable.
    quality = {}
    for filename, fields in {"pose_angles.txt": {"roll_deg": r"Roll \(deg\):\s*([-+\d.]+)", "pitch_deg": r"Pitch \(deg\):\s*([-+\d.]+)", "yaw_deg": r"Yaw \(deg\):\s*([-+\d.]+)", "reprojection_error_px": r"ReprojErr \(px\):\s*([-+\d.]+)"}, "face_detection_info.txt": {"confidence": r"Confidence:\s*([-+\d.]+)"}}.items():
        values = defaultdict(list)
        warnings = errors = 0
        for key, record in sessions.items():
            if filename not in record["files"]:
                continue
            content = (root / key / filename).read_text(encoding="utf-8", errors="replace")
            warnings += int("WARNING" in content)
            for field, pattern in fields.items():
                match = re.search(pattern, content)
                if match:
                    try:
                        values[field].append(float(match.group(1)))
                    except ValueError:
                        errors += 1
                else:
                    errors += 1
        quality[filename] = {"files": family_counts[filename], "files_with_warning": warnings, "missing_or_unparseable_fields": errors, "metrics": {field: describe(value) for field, value in values.items()}}
        if filename == "pose_angles.txt":
            quality[filename]["absolute_yaw_over_30_deg"] = sum(abs(v) > 30 for v in values["yaw_deg"])
            quality[filename]["reprojection_error_over_10_px"] = sum(v > 10 for v in values["reprojection_error_px"])

    integrity_path = HERE / "dataset_verification_report.json"
    old_integrity = json.loads(integrity_path.read_text(encoding="utf-8")) if integrity_path.is_file() else {}
    archive_rows = [{"archive": p.name, "bytes": p.stat().st_size} for p in sorted(HERE.glob("Photometric_DB_Full-*.zip"))]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": str(root), "script": str(Path(__file__).resolve()),
        "scope": {"subject_rule": "numeric immediate child directories only", "session_rule": "timestamp immediate child directories inside numeric subject directories", "file_inventory": "all files recursively; input metadata and artifacts counted separately", "image_header_scope": "all PNG/JPEG files under valid subject sessions, no full decode", "npy_header_scope": "all NPY files under valid subject sessions, scalar dtype payload-length check, no array content scans", "content_hashes": "not recomputed; previous CRC report is referenced only", "duplicates": "row and session duplicates checked; filenames containing copy are flagged, binary content duplicates not checked"},
        "inventory": {"all_files": total_files, "all_bytes": total_bytes, "all_GiB": round(total_bytes / 1024 ** 3, 6), "data_files": category_counts["numeric_subject_sessions"], "data_bytes": category_bytes["numeric_subject_sessions"], "data_GiB": round(category_bytes["numeric_subject_sessions"] / 1024 ** 3, 6), "numeric_subjects": len(numeric_ids), "real_sessions": len(sessions), "files_by_category": dict(category_counts), "bytes_by_category": dict(category_bytes), "data_extension_counts": dict(extension_counts), "data_extension_bytes": dict(extension_bytes), "zero_byte_files": zero_files, "named_copy_files": named_copy_files, "archive_count": len(archive_rows), "archive_total_bytes": sum(row["bytes"] for row in archive_rows)},
        "distribution": {"sessions_per_subject": describe([r["sessions"] for r in id_rows]), "session_count_histogram": dict(sorted(Counter(r["sessions"] for r in id_rows).items())), "subjects_with_10_or_more_sessions": sum(r["sessions"] >= 10 for r in id_rows), "files_per_session": describe([r["files"] for r in session_rows]), "subjects_with_one_session": [r["id"] for r in id_rows if r["sessions"] == 1], "capture_year_distribution": dict(sorted(Counter(r["session"][:4] for r in session_rows).items())), "capture_hour_distribution": dict(sorted(Counter(r["session"][11:13] for r in session_rows).items())), "capture_date_count": len({r["session"][:10] for r in session_rows}), "capture_dates_per_subject": describe([r["unique_capture_dates"] for r in id_rows]), "subjects_with_one_capture_date": sum(r["unique_capture_dates"] == 1 for r in id_rows), "subjects_with_at_least_two_capture_dates": sum(r["unique_capture_dates"] >= 2 for r in id_rows), "top_subjects_by_sessions": sorted(id_rows, key=lambda r: (-r["sessions"], r["id"]))[:10]},
        "file_families": [{"family": family, "files": family_counts[family], "bytes": family_bytes[family]} for family in sorted(family_counts)],
        "modality_completeness": combo_summaries,
        "headers": {"images_checked": png_checked, "npy_checked": npy_checked, "header_errors": header_errors, "npy_payload_length_mismatches": npy_payload_mismatches, "image_family_summary": image_family_summaries, "image_groups": [{"family": k[0], "width": k[1], "height": k[2], "color_mode": k[3], "bit_depth": k[4], "files": value} for k, value in sorted(png_groups.items())], "npy_groups": [{"family": k[0], "shape": k[1], "dtype": k[2], "fortran_order": k[3], "files": value} for k, value in sorted(npy_groups.items())]},
        "metadata_and_splits": csv_summaries,
        "csv_pair_comparisons": comparisons,
        "split_coverage": {"unique_ids": len(split_ids), "unique_sessions": len(split_keys), "ids_not_in_any_split": uncovered_ids, "sessions_not_in_any_split": len(uncovered_sessions), "gallery_ids_without_probe": sorted(csv_ids["gallery_split.csv"] - csv_ids["probe_split.csv"]), "probe_ids_without_gallery": sorted(csv_ids["probe_split.csv"] - csv_ids["gallery_split.csv"]), "split_attribute_conflicts_against_encoded_metadata": split_attribute_conflicts},
        "observed_attribute_encodings": encodings,
        "cleaned_to_encoded_differences": cleaned_to_encoded,
        "gallery_probe_capture_dates": gallery_probe_dates,
        "derived_quality_text": quality,
        "prior_integrity_report": {"path": str(integrity_path), "previous_expected_files": old_integrity.get("expected_files"), "previous_actual_files": old_integrity.get("actual_files"), "previous_bytes": old_integrity.get("checked_bytes"), "previous_subject_count_including_artifacts": old_integrity.get("subject_count"), "previous_session_count_including_artifacts": old_integrity.get("session_count"), "current_file_count_matches_previous": total_files == old_integrity.get("actual_files"), "current_byte_total_matches_previous": total_bytes == old_integrity.get("checked_bytes"), "previous_errors": {key: old_integrity.get(key) for key in ("missing_file_count", "size_mismatch_count", "crc_mismatch_count", "extra_file_count", "unreadable_archive_count")}, "explanation": "Previous script counted any archive directory at subject/session depth, including experiments and checkpoints. Numeric subject/session-only statistics exclude those artifacts and root CSV/log files. Matching counts/bytes does not independently reverify historical CRC."},
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    (output / "dataset_statistics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(output / "archive_statistics.csv", archive_rows)
    print(json.dumps({"inventory": report["inventory"], "distribution": {k: v for k, v in report["distribution"].items() if k != "top_subjects_by_sessions"}, "complete_modality_sessions": {k: v["complete_sessions"] for k, v in combo_summaries.items()}, "csv_rows_ids_sessions": {k: [v["rows"], v["unique_ids"], v["unique_sessions"], v["missing_session_paths"], v["duplicate_session_rows"]] for k, v in csv_summaries.items()}, "split_coverage": report["split_coverage"], "elapsed_seconds": report["elapsed_seconds"], "output": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
