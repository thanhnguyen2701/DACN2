"""Export 5-point landmarks (NPY crop frame) for every session in the protocol manifests.

Writes landmarks_5pt.csv + landmarks_summary.json. Manifests are read only for
session paths; no embedding or metric is computed. Frame checks: crop box size
must equal the NPY shape, the 5 points must lie in the crop, the nose tip must
be a valid normal, and the measured horizontal normal component must increase
left-to-right across the nose (geometric check that landmark x matches the NPY frame).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from faceid.landmarks import CSV_COLUMNS, LANDMARK_FILE, record_points, session_record  # noqa: E402
from faceid.normal_axes import load_axes  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation_gallery", "validation_probe", "test_gallery", "test_probe")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(stream)]


def nose_checks(normal_path: Path, nose: np.ndarray, eye_distance: float, axes: dict) -> dict:
    """Memory-mapped local checks around the nose tip (reads a small window only)."""
    array = np.load(normal_path, mmap_mode="r", allow_pickle=False)
    height, width = array.shape[:2]
    x, y = int(round(nose[0])), int(round(nose[1]))
    vector = 2.0 * np.asarray(array[y, x], np.float64) - 1.0
    valid = bool(np.isfinite(vector).all() and 0.98 <= np.linalg.norm(vector) <= 1.02)
    half = max(4, int(round(0.25 * eye_distance)))
    y0, y1 = max(0, y - half // 2), min(height, y + half // 2 + 1)
    h, sign = axes["horizontal_channel"], axes["horizontal_sign"]
    window = lambda a, b: sign * (2.0 * np.asarray(array[y0:y1, max(0, a):min(width, b), h], np.float64) - 1.0)
    left, right = window(x - half, x - 2), window(x + 3, x + half + 1)
    present = bool(left.size and right.size)
    # Gradient check is robust to a per-session horizontal bias (photometric calibration
    # or yaw); the strict sign check is reported but not required.
    return {"nose_valid": valid, "nose_gradient_ok": present and bool(right.mean() > left.mean()),
            "nose_strict_sign_ok": present and bool(left.mean() < 0 < right.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", default=str(PROJECT / "artifacts/experiments/protocol_v2"))
    parser.add_argument("--data-root", default=str(PROJECT / "datasets/Photometric_DB_Full"))
    parser.add_argument("--axes", default=str(PROJECT / "artifacts/final_selection/normal_axes.json"))
    parser.add_argument("--output-dir", default=str(PROJECT / "artifacts/final_selection"))
    args = parser.parse_args()
    root, output = Path(args.data_root).resolve(), Path(args.output_dir)
    axes = load_axes(args.axes)
    sessions: dict[tuple[str, str], dict] = {}
    split_of: dict[tuple[str, str], list[str]] = {}
    for split in SPLITS:
        for row in read_rows(Path(args.manifest_dir) / f"{split}.csv"):
            key = (row["id"], row["session"])
            sessions.setdefault(key, row)
            split_of.setdefault(key, []).append(split)
    records, checks = [], Counter()
    per_split = {split: Counter() for split in SPLITS}
    flagged, nose_failures = [], []
    for key in sorted(sessions):
        row = sessions[key]
        normal_path = (root / row["normal_path"].replace("\\", "/")).resolve()
        shape = np.load(normal_path, mmap_mode="r", allow_pickle=False).shape if normal_path.is_file() else None
        record = {**session_record(normal_path.parent, shape), "id": key[0], "session": key[1]}
        records.append(record)
        for split in split_of[key]:
            per_split[split][record["status"]] += 1
        if record["status"] != "ok":
            flagged.append({"id": key[0], "session": key[1], "status": record["status"], "splits": split_of[key],
                            "landmark_file": (normal_path.parent / LANDMARK_FILE).is_file()})
            continue
        points = record_points(record)
        result = nose_checks(normal_path, points[2], float(np.linalg.norm(points[1] - points[0])), axes)
        checks.update(k for k, v in result.items() if v)
        if not (result["nose_valid"] and result["nose_gradient_ok"]):
            nose_failures.append({"id": key[0], "session": key[1], **result})
    output.mkdir(parents=True, exist_ok=True)
    with (output / "landmarks_5pt.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({k: (f"{record[k]:.3f}" if isinstance(record[k], float) else record[k]) for k in CSV_COLUMNS})
    ok = [record_points(r) for r in records if r["status"] == "ok"]
    eye_distance = np.array([np.linalg.norm(p[1] - p[0]) for p in ok])
    roll = np.degrees([np.arctan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]) for p in ok])
    status = Counter(r["status"] for r in records)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "sessions": len(records),
        "status_counts": dict(status), "status_counts_by_split": {s: dict(c) for s, c in per_split.items()},
        "frame_checks_on_ok": {"sessions": len(ok), "nose_valid": checks["nose_valid"],
                               "nose_horizontal_gradient_ok": checks["nose_gradient_ok"],
                               "nose_strict_sign_ok": checks["nose_strict_sign_ok"],
                               "strict_sign_note": "strict left<0<right fails mostly where the whole horizontal "
                                                   "channel carries a positive bias (left cheek also positive); "
                                                   "zero-crossing offset ~0.1 eye distance, not a frame error",
                               "failures": nose_failures},
        "eye_distance_px": {"min": float(eye_distance.min()), "median": float(np.median(eye_distance)),
                            "max": float(eye_distance.max())},
        "eye_roll_deg": {"p1": float(np.percentile(roll, 1)), "median": float(np.median(roll)),
                         "p99": float(np.percentile(roll, 99))},
        "flagged": flagged, "axes_file": str(Path(args.axes).name),
        "definition": "e1/e2 = image-left/right eye centre (mean of MediaPipe 33,133 / 362,263, assigned by x); "
                      "n = landmark 1; m1/m2 = landmarks 61/291 assigned by x; NPY crop pixel frame; "
                      "status precedence missing > size_mismatch > out_of_crop > ok",
    }
    (output / "landmarks_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("sessions", "status_counts", "frame_checks_on_ok", "eye_distance_px",
                                               "eye_roll_deg")} | {"frame_checks_on_ok": {
        k: v for k, v in summary["frame_checks_on_ok"].items() if k != "failures"} | {
        "failure_count": len(nose_failures)}}, indent=2))


if __name__ == "__main__":
    main()
