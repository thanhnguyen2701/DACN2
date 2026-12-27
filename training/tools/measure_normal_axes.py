"""Measure the stored normal-channel image-plane convention on training sessions.

Writes the axis report consumed by flip/rotation augmentation, flip-TTA and
landmark alignment. Only the train manifest is read (no evaluation split).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from faceid.normal_axes import measure_axes, save_axes  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(PROJECT / "artifacts/experiments/protocol_v2/train.csv"))
    parser.add_argument("--data-root", default=str(PROJECT / "datasets/Photometric_DB_Full"))
    parser.add_argument("--max-sessions", type=int, default=80)
    parser.add_argument("--min-agreement", type=float, default=0.9)
    parser.add_argument("--output", default=str(PROJECT / "artifacts/final_selection/normal_axes.json"))
    args = parser.parse_args()
    if Path(args.manifest).name.startswith("test"):
        parser.error("Axis measurement must not read test manifests")
    with Path(args.manifest).open(encoding="utf-8-sig", newline="") as stream:
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(stream)]
    report = measure_axes(rows, args.data_root, args.max_sessions)
    report.update(manifest=Path(args.manifest).name, created_utc=datetime.now(timezone.utc).isoformat())
    if report["sessions_measured"] < min(60, args.max_sessions):
        raise SystemExit(f"Only {report['sessions_measured']} sessions measured; need >= 60")
    save_axes(report, args.output)
    keys = ("horizontal_channel", "horizontal_sign", "vertical_channel", "vertical_sign", "depth_channel",
            "sessions_measured", "identities_measured", "agreement")
    evidence = report["evidence"]
    print(json.dumps({**{k: report[k] for k in keys}, "votes": evidence["votes"],
                      "median_corr_right": evidence["median_corr_right"], "median_corr_up": evidence["median_corr_up"],
                      "output": args.output}, indent=2))
    if report["agreement"] < args.min_agreement:
        raise SystemExit(f"Axis agreement {report['agreement']:.3f} below {args.min_agreement}")


if __name__ == "__main__":
    main()
