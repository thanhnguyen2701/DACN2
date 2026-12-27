"""Read-only, full-content quality audit of the cropped Photometric dataset.

Run from ``training``::

    python -m faceid.qc --root ../datasets/Photometric_DB_Full \
        --output ../artifacts/week1/qc

Numerical validity does not establish a foreground mask, calibrated normals,
the coordinate convention, or suitability for real-world face recognition.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image


SESSION_RE = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\Z")
CROP_RE = re.compile(r"Crop box:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)")
LANDMARK_RE = re.compile(r"Landmark\s+\d+:\s*(-?\d+)\s*,\s*(-?\d+)")
NORMAL_NAME = "normal_map_new_crop.exr.npy"
ALBEDO_NAME = "albedo_map_new_crop.exr.npy"
LABEL_FIELDS = ("Gender", "Spectacles", "Facial_Hair", "Pose", "Emotion")
RANGE_TOLERANCE = 1e-5
NORM_TOLERANCE = 0.02
DEGENERATE_NORM = 1e-6
NEAR_RMS_THRESHOLD = 0.005
NEAR_DHASH_DISTANCE = 2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float_resize(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    channels = [np.asarray(Image.fromarray(values[..., c].astype(np.float32)).resize(
        size, Image.Resampling.BILINEAR), dtype=np.float32) for c in range(3)]
    return np.stack(channels, axis=-1)


def fingerprint(values: np.ndarray, modality: str) -> tuple[int, np.ndarray]:
    # The monotone albedo display transform retains >1 without clipping. Its
    # thumbnails are exclusively comparison fingerprints, never model inputs.
    thumb = _float_resize(values, (16, 16))
    if modality == "albedo":
        thumb = thumb / (1.0 + np.abs(thumb))
    small = _float_resize(thumb, (9, 8)).mean(axis=-1)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    value = sum(int(bit) << index for index, bit in enumerate(bits))
    return value, thumb.ravel()


def inspect_array(path: Path, modality: str) -> tuple[dict, list[str], tuple | None]:
    result = {"path": path, "valid": False, "sha256": "", "height": "", "width": "",
              "channels": "", "dtype": "", "min": "", "max": "", "mean": "",
              "nonfinite_values": "", "below_zero_values": "", "above_one_values": ""}
    if modality == "normal":
        result.update({"decoded_norm_min": "", "decoded_norm_max": "",
                       "decoded_norm_mean": "", "nonunit_pixels": "", "degenerate_pixels": ""})
    errors = []
    if not path.is_file():
        return result, [f"{modality}:missing_file"], None
    try:
        result["sha256"] = sha256(path)
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        return result, [f"{modality}:load_error:{type(error).__name__}"], None
    result["dtype"] = str(array.dtype)
    if array.ndim != 3 or array.shape[-1] != 3 or min(array.shape[:2], default=0) <= 0:
        return result, [f"{modality}:expected_nonempty_HWC3:{array.shape}"], None
    result.update(height=int(array.shape[0]), width=int(array.shape[1]), channels=int(array.shape[2]))
    if not np.issubdtype(array.dtype, np.floating):
        return result, [f"{modality}:expected_float_dtype"], None
    finite = np.isfinite(array)
    result["nonfinite_values"] = int(array.size - np.count_nonzero(finite))
    if result["nonfinite_values"]:
        errors.append(f"{modality}:NaN_or_Inf")
    if finite.any():
        # Float64 statistics avoid overflow from float16/float32 accumulation.
        finite_values = array[finite]
        result.update(min=float(finite_values.min()), max=float(finite_values.max()),
                      mean=float(finite_values.mean(dtype=np.float64)),
                      below_zero_values=int(np.count_nonzero(finite_values < 0)),
                      above_one_values=int(np.count_nonzero(finite_values > 1)))
    if modality == "normal":
        if finite.any() and (result["min"] < -RANGE_TOLERANCE or result["max"] > 1 + RANGE_TOLERANCE):
            errors.append("normal:encoded_values_outside_0_1")
        # Every pixel is checked; no unverified foreground-mask assumption.
        decoded = array.astype(np.float64) * 2 - 1
        with np.errstate(invalid="ignore", over="ignore"):
            norms = np.linalg.norm(decoded, axis=-1)
        finite_norms = norms[np.isfinite(norms)]
        if finite_norms.size:
            result.update(decoded_norm_min=float(finite_norms.min()),
                          decoded_norm_max=float(finite_norms.max()),
                          decoded_norm_mean=float(finite_norms.mean()),
                          nonunit_pixels=int(np.count_nonzero(np.abs(finite_norms - 1) > NORM_TOLERANCE)),
                          degenerate_pixels=int(np.count_nonzero(finite_norms <= DEGENERATE_NORM)))
            if result["nonunit_pixels"]:
                errors.append("normal:nonunit_decoded_vectors")
            if result["degenerate_pixels"]:
                errors.append("normal:degenerate_decoded_vectors")
        else:
            errors.append("normal:no_finite_decoded_vectors")
    # Finite albedo above 1 (and below 0) is recorded, not clipped or rejected:
    # the radiometric calibration/units have not yet been established.
    result["valid"] = not errors
    fp = fingerprint(array, modality) if result["valid"] else None
    return result, errors, fp


def inspect_crop(session: Path, normal: dict, albedo: dict) -> tuple[dict, list[str], list[str]]:
    result = {"valid": False, "x1": "", "y1": "", "x2": "", "y2": "", "width": "",
              "height": "", "landmark_count": 0, "landmarks_outside_crop": 0}
    path = session / "face_mesh_landmarks_crop.txt"
    if not path.is_file():
        return result, ["crop:missing_landmark_file"], []
    try:
        contents = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return result, ["crop:landmark_file_read_error"], []
    match = CROP_RE.search(contents)
    if not match:
        return result, ["crop:missing_or_invalid_crop_box"], []
    x1, y1, x2, y2 = map(int, match.groups())
    result.update(x1=x1, y1=y1, x2=x2, y2=y2, width=x2-x1, height=y2-y1)
    errors = []
    warnings = []
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        errors.append("crop:nonpositive_or_negative_box")
    for name, array in (("normal", normal), ("albedo", albedo)):
        if array["height"] != result["height"] or array["width"] != result["width"]:
            errors.append(f"crop:{name}_dimensions_do_not_match_box")
    points = [tuple(map(int, match.groups())) for match in LANDMARK_RE.finditer(contents)]
    result["landmark_count"] = len(points)
    result["landmarks_outside_crop"] = sum(not (0 <= x < result["width"] and 0 <= y < result["height"])
                                            for x, y in points)
    if not points:
        errors.append("crop:no_landmarks")
    if result["landmarks_outside_crop"]:
        warnings.append("crop:landmarks_outside_crop_review_visibility")
    result["valid"] = not errors
    return result, errors, warnings


def read_metadata(root: Path) -> tuple[dict, dict]:
    entries = defaultdict(list)
    sources = {}
    for name in ("train_split.csv", "gallery_split.csv", "probe_split.csv"):
        path = root / name
        if not path.is_file():
            sources[name] = {"missing": True, "rows": 0, "ids": [], "sessions": []}
            continue
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"id", "session", *LABEL_FIELDS}.issubset(reader.fieldnames or []):
                raise ValueError(f"Metadata header is incomplete: {path}")
            rows = list(reader)
        invalid = []
        for number, row in enumerate(rows, start=2):
            key = (row["id"].strip(), row["session"].strip())
            labels = {field: row[field].strip() for field in LABEL_FIELDS}
            if not key[0].isdigit() or not SESSION_RE.fullmatch(key[1]) or any(value not in {"0", "1"} for value in labels.values()):
                invalid.append(number)
            entries[key].append({"source": name, "labels": labels, "row": number})
        counts = Counter((row["id"].strip(), row["session"].strip()) for row in rows)
        sources[name] = {"missing": False, "rows": len(rows), "ids": sorted({key[0] for key in counts}),
                         "sessions": sorted(counts), "duplicate_keys": [list(key) for key, count in counts.items() if count > 1],
                         "invalid_label_or_key_row_numbers": invalid}
    return entries, sources


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def exact_duplicates(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    hashes = defaultdict(list)
    for row in rows:
        for modality in ("normal", "albedo"):
            digest = row[f"{modality}_sha256"]
            if digest:
                hashes[(modality, digest)].append(row)
    duplicate_rows = []
    groups = []
    for (modality, digest), members in sorted(hashes.items()):
        if len(members) < 2:
            continue
        group_id = f"{modality}-{digest[:16]}"
        cross_id = len({row["id"] for row in members}) > 1
        groups.append({"group_id": group_id, "modality": modality, "sha256": digest,
                       "size": len(members), "ids": sorted({row["id"] for row in members}), "cross_id": cross_id})
        for row in members:
            row["exact_duplicate_groups"] = ";".join(filter(None, (row["exact_duplicate_groups"], group_id)))
            row["cross_id_exact_duplicate"] |= cross_id
            duplicate_rows.append({"group_id": group_id, "modality": modality, "sha256": digest,
                                   "cross_id": cross_id, "id": row["id"], "session": row["session"],
                                   "path": row[f"{modality}_path"]})
    return duplicate_rows, groups


def near_duplicates(rows: list[dict], fingerprints: dict, progress_seconds: float) -> list[dict]:
    results = []
    last_log = time.monotonic()
    for modality in ("normal", "albedo"):
        candidates = [(index, value) for (index, name), value in fingerprints.items() if name == modality]
        print(f"Near-duplicate review: {modality}, {len(candidates)} fingerprints", flush=True)
        for first_position, (first_index, (first_hash, first_thumb)) in enumerate(candidates):
            first = rows[first_index]
            for second_index, (second_hash, second_thumb) in candidates[first_position + 1:]:
                second = rows[second_index]
                if first[f"{modality}_sha256"] == second[f"{modality}_sha256"]:
                    continue
                distance = (first_hash ^ second_hash).bit_count()
                if distance > NEAR_DHASH_DISTANCE:
                    continue
                rms = float(np.sqrt(np.mean((first_thumb - second_thumb) ** 2, dtype=np.float64)))
                if rms <= NEAR_RMS_THRESHOLD:
                    results.append({"modality": modality, "id_a": first["id"], "session_a": first["session"],
                                    "path_a": first[f"{modality}_path"], "id_b": second["id"],
                                    "session_b": second["session"], "path_b": second[f"{modality}_path"],
                                    "cross_id": first["id"] != second["id"], "dhash_distance": distance,
                                    "thumbnail_rms": rms, "status": "review_required"})
            if time.monotonic() - last_log >= progress_seconds:
                print(f"Near-duplicate {modality}: {first_position + 1}/{len(candidates)} anchors; {len(results)} flags", flush=True)
                last_log = time.monotonic()
    return results


def audit(root: Path, output: Path, progress_seconds: float = 15.0) -> dict:
    started = time.monotonic()
    root = root.resolve(strict=True)
    output = output.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset root is not a directory: {root}")
    if output == root or root in output.parents:
        raise ValueError("Audit output must be outside the original dataset root")
    output.mkdir(parents=True, exist_ok=True)
    metadata, sources = read_metadata(root)
    ignored = [entry.name for entry in root.iterdir() if entry.is_dir() and not entry.name.isdigit()]
    sessions = []
    ignored_sessions = []
    for identity in sorted(root.iterdir(), key=lambda item: item.name):
        if not identity.is_dir() or not identity.name.isdigit():
            continue
        for session in sorted(identity.iterdir(), key=lambda item: item.name):
            if session.is_dir() and SESSION_RE.fullmatch(session.name):
                # Refuse symlink escapes even though paths remain relative in CSV.
                if root not in session.resolve().parents:
                    raise ValueError(f"Session escapes dataset root: {session}")
                sessions.append(session)
            elif session.is_dir():
                ignored_sessions.append(session.relative_to(root).as_posix())
    print(f"Full-content QC: {len(sessions)} sessions, {len({s.parent.name for s in sessions})} IDs", flush=True)
    rows = []
    fingerprints = {}
    last_log = time.monotonic()
    for index, session in enumerate(sessions):
        key = (session.parent.name, session.name)
        row = {"id": key[0], "session": key[1], "reasons": "", "warnings": "",
               "exact_duplicate_groups": "", "cross_id_exact_duplicate": False}
        errors = []
        modality_results = {}
        for modality, filename in (("normal", NORMAL_NAME), ("albedo", ALBEDO_NAME)):
            path = session / filename
            if path.exists() and root not in path.resolve().parents:
                raise ValueError(f"Array escapes dataset root: {path}")
            result, modality_errors, fp = inspect_array(path, modality)
            modality_results[modality] = result
            errors.extend(modality_errors)
            for field, value in result.items():
                row[f"{modality}_{field}"] = path.relative_to(root).as_posix() if field == "path" else value
            if fp is not None:
                fingerprints[(index, modality)] = fp
        normal, albedo = modality_results["normal"], modality_results["albedo"]
        crop, crop_errors, warnings = inspect_crop(session, normal, albedo)
        errors.extend(crop_errors)
        for field, value in crop.items():
            row[f"crop_{field}"] = value
        row["shape_match"] = (normal["height"] != "" and normal["height"] == albedo["height"] and
                              normal["width"] == albedo["width"])
        if not row["shape_match"]:
            errors.append("pair:normal_albedo_shape_mismatch")
        labels = metadata.get(key, [])
        row["metadata_sources"] = ";".join(sorted({entry["source"] for entry in labels}))
        row["metadata_conflict"] = any(len({entry["labels"][field] for entry in labels}) > 1 for field in LABEL_FIELDS)
        row["metadata_valid"] = bool(labels) and not row["metadata_conflict"] and all(
            value in {"0", "1"} for entry in labels for value in entry["labels"].values())
        if row["metadata_conflict"]:
            errors.append("metadata:conflicting_labels_for_same_session")
        elif not labels:
            warnings.append("metadata:session_absent_from_provided_splits")
        elif not row["metadata_valid"]:
            errors.append("metadata:invalid_binary_label")
        for field in LABEL_FIELDS:
            values = sorted({entry["labels"][field] for entry in labels})
            row[field] = "|".join(values)
        row["pair_valid"] = bool(normal["valid"] and albedo["valid"] and crop["valid"] and row["shape_match"] and
                                 not row["metadata_conflict"] and (not labels or row["metadata_valid"]))
        row["reasons"] = ";".join(errors)
        row["warnings"] = ";".join(warnings)
        rows.append(row)
        if time.monotonic() - last_log >= progress_seconds or index + 1 == len(sessions):
            elapsed = time.monotonic() - started
            print(f"QC {index + 1}/{len(sessions)} ({elapsed:.1f}s), numerical/crop pair pass {sum(r['pair_valid'] for r in rows)}", flush=True)
            last_log = time.monotonic()
    duplicate_rows, duplicate_groups = exact_duplicates(rows)
    near_rows = near_duplicates(rows, fingerprints, progress_seconds)
    near_keys = {(row[f"id_{suffix}"], row[f"session_{suffix}"]) for row in near_rows for suffix in ("a", "b")}
    for row in rows:
        row["near_duplicate_review"] = (row["id"], row["session"]) in near_keys
    primary = ["id", "session", "normal_path", "albedo_path", "normal_valid", "albedo_valid", "pair_valid", "reasons",
               "normal_sha256", "albedo_sha256", "crop_valid", "shape_match", "metadata_valid", "metadata_sources",
               "metadata_conflict", "exact_duplicate_groups", "cross_id_exact_duplicate", "near_duplicate_review", "warnings"]
    fields = primary + sorted({field for row in rows for field in row} - set(primary))
    write_csv(output / "qc_sessions.csv", rows, fields)
    duplicate_fields = ["group_id", "modality", "sha256", "cross_id", "id", "session", "path"]
    write_csv(output / "exact_duplicates.csv", duplicate_rows, duplicate_fields)
    write_csv(output / "cross_id_exact_duplicates.csv", [row for row in duplicate_rows if row["cross_id"]], duplicate_fields)
    write_csv(output / "near_duplicates_review.csv", near_rows,
              ["modality", "id_a", "session_a", "path_a", "id_b", "session_b", "path_b", "cross_id", "dhash_distance", "thumbnail_rms", "status"])
    actual_keys = {(row["id"], row["session"]) for row in rows}
    source_summary = {}
    for source, info in sources.items():
        source_summary[source] = {key: value for key, value in info.items() if key not in {"ids", "sessions"}}
        source_summary[source].update(id_count=len(info["ids"]), session_count=len(info["sessions"]),
                                      missing_dataset_sessions=[list(key) for key in info["sessions"] if tuple(key) not in actual_keys])
    intersections = {}
    source_names = list(sources)
    for position, first in enumerate(source_names):
        for second in source_names[position + 1:]:
            intersections[f"{first}__{second}"] = {"ids": sorted(set(sources[first]["ids"]) & set(sources[second]["ids"])),
                "sessions": [list(key) for key in sorted(set(map(tuple, sources[first]["sessions"])) & set(map(tuple, sources[second]["sessions"])))]}
    summary = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "dataset_root": str(root),
        "sessions": len(rows), "ids": len({row["id"] for row in rows}),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "pass_fail": {name: {"pass": sum(bool(row[f"{name}_valid"]) for row in rows),
                             "fail": sum(not row[f"{name}_valid"] for row in rows)} for name in ("normal", "albedo", "crop", "pair", "metadata")},
        "valid_pair_ids": len({row["id"] for row in rows if row["pair_valid"]}),
        "valid_normal_ids": len({row["id"] for row in rows if row["normal_valid"]}),
        "reason_counts": dict(Counter(reason for row in rows for reason in row["reasons"].split(";") if reason)),
        "warning_counts": dict(Counter(reason for row in rows for reason in row["warnings"].split(";") if reason)),
        "normal_decoded_norm_range": [min((row["normal_decoded_norm_min"] for row in rows if row["normal_decoded_norm_min"] != ""), default=None),
                                      max((row["normal_decoded_norm_max"] for row in rows if row["normal_decoded_norm_max"] != ""), default=None)],
        "albedo_sessions_above_one": sum(bool(row["albedo_above_one_values"]) for row in rows),
        "albedo_sessions_below_zero": sum(bool(row["albedo_below_zero_values"]) for row in rows),
        "ignored_nonnumeric_directories": sorted(ignored), "ignored_nontimestamp_session_directories": ignored_sessions,
        "metadata": {"sources": source_summary, "intersections": intersections,
                     "sessions_without_metadata": sum(not row["metadata_sources"] for row in rows),
                     "conflicting_sessions": [[row["id"], row["session"]] for row in rows if row["metadata_conflict"]]},
        "exact_duplicates": {"groups": duplicate_groups, "group_count": len(duplicate_groups),
                             "cross_id_group_count": sum(group["cross_id"] for group in duplicate_groups),
                             "flagged_sessions": sum(bool(row["exact_duplicate_groups"]) for row in rows),
                             "cross_id_flagged_sessions": sum(row["cross_id_exact_duplicate"] for row in rows)},
        "near_duplicates": {"review_pairs": len(near_rows), "review_sessions": len(near_keys),
                            "cross_id_review_pairs": sum(row["cross_id"] for row in near_rows)},
        "rules": {"arrays": "All files are SHA256-hashed and loaded with np.load(allow_pickle=False); every value is checked.",
                  "normal": {"layout": "nonempty floating HWC3", "encoding": "decoded = 2 * encoded - 1",
                             "encoded_range": [0, 1], "range_tolerance": RANGE_TOLERANCE,
                             "unit_norm_absolute_tolerance": NORM_TOLERANCE, "degenerate_norm_threshold": DEGENERATE_NORM,
                             "reject": "any NaN/Inf, out-of-range value, nonunit pixel, or degenerate pixel"},
                  "albedo": "Nonempty floating HWC3 and finite values. Values above 1 or below 0 are counted but neither clipped nor rejected without calibration evidence.",
                  "crop": "Crop box endpoints are interpreted as exclusive x2/y2; positive nonnegative box and dimensions must match both arrays; landmarks must exist. Out-of-box landmarks require review, not automatic rejection.",
                  "pair_valid": "Both numerical modality checks, crop check, equal spatial dimensions, no conflicting or invalid metadata labels. Absence from supplied split metadata is a warning, not rejection.",
                  "exact_duplicates": "SHA256 of complete .npy file bytes, grouped by modality; cross-ID flags must be reviewed/blocked by split construction. Duplicates do not automatically change numerical validity.",
                  "near_duplicates": {"thumbnail": "RGB 16x16 bilinear float thumbnail; albedo maps x/(1+abs(x)) before comparison", "dhash": "64-bit horizontal grayscale differences on 9x8 thumbnail", "maximum_dhash_distance": NEAR_DHASH_DISTANCE, "maximum_thumbnail_rms": NEAR_RMS_THRESHOLD,
                                      "action": "review_required; no automatic rejection and no assertion that unflagged samples are duplicate-free"}},
        "limitations": ["Numerical normal checks do not establish face foreground masks, normal orientation, coordinate convention, or physical calibration.",
                        "Crop dimensions do not verify landmark semantic accuracy, face quality, visibility, or original-image bounds.",
                        "Exact duplicates use file bytes; equal arrays with different .npy headers may evade SHA256 grouping.",
                        "Conservative thumbnail flags are neither face-identity judgments nor exhaustive near-duplicate detection.",
                        "Provided CSV metadata is internally compared but not verified against independently annotated identity labels.",
                        "These checks do not establish suitability for real-world October/November capture or recognition accuracy."]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Audit complete: {summary['sessions']} sessions, pair pass={summary['pass_fail']['pair']['pass']}; "
          f"exact groups={len(duplicate_groups)}, near review pairs={len(near_rows)}. Output: {output}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-seconds", type=float, default=15.0)
    args = parser.parse_args()
    if args.progress_seconds <= 0 or args.progress_seconds > 60:
        parser.error("--progress-seconds must be in (0, 60]")
    audit(args.root, args.output, args.progress_seconds)


if __name__ == "__main__":
    main()
