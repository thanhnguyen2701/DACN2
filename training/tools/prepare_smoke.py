"""Select a small REAL-data protocol; its metrics are pipeline checks only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-test", action="store_true", help="Include a disjoint test subset for monitoring checks")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == args.protocol.resolve():
        raise ValueError("Smoke output must differ from the full protocol")
    output.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for row in read_csv(args.protocol / "train.csv"):
        grouped[row["id"]].append(row)
    # Include few-shot IDs, with enough sessions to check fitting.
    train_ids = sorted(i for i, rows in grouped.items() if len(rows) >= 4)[:3]
    if len(train_ids) < 3:
        raise ValueError("Need three training identities with four valid sessions")
    train_rows = []
    for label, identity in enumerate(train_ids):
        for row in sorted(grouped[identity], key=lambda r: r["session"])[:4]:
            train_rows.append({**row, "label": label})
    gallery = read_csv(args.protocol / "validation_gallery.csv")
    probes = read_csv(args.protocol / "validation_probe.csv")
    probe_groups = defaultdict(list)
    for row in probes:
        probe_groups[row["id"]].append(row)
    validation_ids = sorted(i for i in {r["id"] for r in gallery} if len(probe_groups[i]) >= 2)[:3]
    if len(validation_ids) < 3:
        raise ValueError("Need three validation identities with two probes")
    manifests = {
        "train.csv": train_rows,
        "validation_gallery.csv": [r for r in gallery if r["id"] in validation_ids],
        "validation_probe.csv": [r for i in validation_ids for r in sorted(probe_groups[i], key=lambda r: r["session"])[:2]],
    }
    if set(train_ids) & set(validation_ids):
        raise ValueError("Train/validation identity leakage")
    test_ids = []
    if args.include_test:
        test_gallery = read_csv(args.protocol / "test_gallery.csv")
        test_groups = defaultdict(list)
        for row in read_csv(args.protocol / "test_probe.csv"):
            test_groups[row["id"]].append(row)
        test_ids = sorted(i for i in {r["id"] for r in test_gallery} if len(test_groups[i]) >= 2)[:3]
        if len(test_ids) < 3:
            raise ValueError("Need three test identities with two probes")
        if set(test_ids) & (set(train_ids) | set(validation_ids)):
            raise ValueError("Test identities overlap training or validation")
        manifests["test_gallery.csv"] = [r for r in test_gallery if r["id"] in test_ids]
        manifests["test_probe.csv"] = [r for i in test_ids for r in sorted(test_groups[i], key=lambda r: r["session"])[:2]]
    hashes = {}
    for name, rows in manifests.items():
        path = output / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = {
        "purpose": "CPU pipeline/overfit check, NOT model-quality evidence",
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "test_ids": test_ids,
        "rows": {name: len(rows) for name, rows in manifests.items()},
        "manifest_sha256": hashes,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
