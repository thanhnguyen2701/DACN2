"""Protocol v5 (2026-12-09): train/test split of a reference thesis on the same dataset, reproduced exactly.

Advisor direction: use the reference split (``data_chuan_lan_cuoi.ipynb``, see REFERENCE) so results can be set beside
it, and score the pretrained InsightFace model on the same test as an upper bound.

The rule, re-derived from that notebook and checked here against the metadata:
- an identity goes to the evaluation set when it has 4..7 sessions in the 2,978-row ``encoded_metadata.csv`` (its
  session count; 68 identities, 356 sessions); every other identity (1, 2, 3 or >= 8 sessions) is training
  (352 identities, 2,622 sessions in the reference);
- the gallery of an evaluation identity is the first session after a stable sort by (Pose, Emotion) of
  ``encoded_metadata.csv`` in file order; the other 288 sessions are probes;
- there is no validation split (epochs were picked on these test probes).

That evaluation set is exactly the protocol v2 test (68 identities, 68 gallery + 288 probes), so the v5 test manifests
are byte copies of the v2 ones, and v5 training is v2 train + v2 validation (317 + 35 = 352 identities). One session
(2173/2007-12-05_09-41-38) has no normal map in this dataset: it is training data either way (2173 has 8 sessions
in the metadata), so v5 training has 2,621 sessions instead of 2,622.

No image, embedding or model score is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from faceid.balanced_protocol import _by_id, _cross_day, _key, _stat, _write_csv, _write_json, digest, read_rows
from faceid.test100_protocol import ENCODED_FIELDS, minh_gallery_order as reference_gallery_order

VERSION = "identity-protocol-v5-reference-split"
# Source of the split (credited once here and in provenance.json).
REFERENCE = "Tran Ngoc Minh, FR_Photometric_Stereo@convnext-v2-dev, data_chuan_lan_cuoi.ipynb"
TEST_MANIFESTS = ("test_gallery.csv", "test_probe.csv", "test_probe_cross_day.csv")
# The training code monitors and selects on "validation_*" manifests. v5 has no validation, so these are byte copies of
# the test manifests: every epoch is scored on the test. Report the pre-fixed last epoch.
VALIDATION_ALIASES = {"validation_gallery.csv": "test_gallery.csv", "validation_probe.csv": "test_probe.csv",
                      "validation_probe_cross_day.csv": "test_probe_cross_day.csv"}
OUTPUT_MANIFESTS = ("train.csv", *TEST_MANIFESTS, *VALIDATION_ALIASES)
EVALUATION_SESSIONS = (4, 7)
# Binary encoding of encoded_metadata.csv; the multi-task heads learn these columns.
ATTRIBUTE_COLUMNS = ("Gender", "Spectacles", "Facial_Hair", "Pose", "Emotion")
REFERENCE_COUNTS = {"train": {"identities": 352, "sessions": 2622}, "test_gallery": {"identities": 68, "sessions": 68},
                    "test_probe": {"identities": 68, "sessions": 288}}


def evaluation_ids(encoded_rows, low=EVALUATION_SESSIONS[0], high=EVALUATION_SESSIONS[1]) -> list[str]:
    """IDs with low..high sessions counted in the reference metadata (not in this dataset's usable sessions)."""
    counts = Counter(row["id"] for row in encoded_rows)
    return sorted(identity for identity, count in counts.items() if low <= count <= high)


def build_v5_protocol(source, encoded, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("Output must be separate from the source protocol")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing protocol directory")
    locked = json.loads((source / "summary.json").read_text(encoding="utf-8-sig"))
    encoded_rows, encoded_fields = read_rows(encoded)
    if not set(("id", "session", *ATTRIBUTE_COLUMNS)) <= set(encoded_fields):
        raise ValueError(f"encoded metadata lacks {ATTRIBUTE_COLUMNS}")
    encoded_order = {_key(r): (float(r["Pose"]), float(r["Emotion"]), n) for n, r in enumerate(encoded_rows)}

    original, fields = {}, None
    for name in ("train.csv", "validation_gallery.csv", "validation_probe.csv", *TEST_MANIFESTS):
        if digest(source / name) != locked["manifest_sha256"][name]:
            raise ValueError(f"Source manifest SHA256 mismatch: {name}")
        original[name], columns = read_rows(source / name)
        fields = fields or columns
        if columns != fields:
            raise ValueError("Source manifest column sets differ")

    # Guard 1: the reference rule gives exactly the v2 test identities and galleries.
    test_rows = original["test_gallery.csv"] + original["test_probe.csv"]
    test_ids = sorted({r["id"] for r in test_rows})
    reference_ids = evaluation_ids(encoded_rows)
    if reference_ids != test_ids:
        raise ValueError(f"Reference rule gives {len(reference_ids)} evaluation IDs, v2 test has {len(test_ids)}")
    by_id = _by_id(test_rows)
    gallery_keys = {_key(r) for r in original["test_gallery.csv"]}
    for identity in test_ids:
        if _key(reference_gallery_order(by_id[identity], encoded_order)[0]) not in gallery_keys:
            raise ValueError(f"Reference gallery rule does not reproduce the gallery of {identity}")
    if any(_key(r) not in encoded_order for r in test_rows):
        raise ValueError("A test session is missing from the reference metadata")
    if len({_key(r) for r in test_rows}) != sum(1 for r in encoded_rows if r["id"] in set(test_ids)):
        raise ValueError("The reference has test sessions that this dataset lacks")

    # Training: every other identity, labels 0..N-1 in sorted ID order (as in every protocol here).
    pool = original["train.csv"] + original["validation_gallery.csv"] + original["validation_probe.csv"]
    train_by_id = _by_id(pool)
    train_ids = sorted(train_by_id)
    if set(train_ids) & set(test_ids):
        raise ValueError("Identity overlap")
    label_map = {identity: index for index, identity in enumerate(train_ids)}
    train = sorted((dict(r, label=label_map[r["id"]]) for r in pool), key=_key)
    reference_train_keys = {_key(r) for r in encoded_rows if r["id"] not in set(test_ids)}
    missing_here = sorted("/".join(k) for k in reference_train_keys - {_key(r) for r in train})
    extra_here = sorted("/".join(k) for k in {_key(r) for r in train} - reference_train_keys)
    if extra_here:
        raise ValueError(f"Training sessions absent from the reference metadata: {extra_here}")

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "train.csv", train, fields)
    for name in TEST_MANIFESTS:
        (output / name).write_bytes((source / name).read_bytes())
    for alias, name in VALIDATION_ALIASES.items():
        (output / alias).write_bytes((source / name).read_bytes())
    (output / "required_assets.csv").write_bytes((source / "required_assets.csv").read_bytes())
    multi_ids = sorted(i for i in train_ids if len(train_by_id[i]) >= 2)
    multi_labels = {identity: index for index, identity in enumerate(multi_ids)}
    multi_rows = [dict(r, label=multi_labels[r["id"]]) for r in train if r["id"] in multi_labels]
    _write_csv(output / "train_multisession.csv", multi_rows, fields)
    # Attribute labels for every usable session (training heads read train rows; test rows only score them).
    used = {_key(r) for r in train + test_rows}
    labels = [{"id": r["id"], "session": r["session"], **{a: r[a] for a in ATTRIBUTE_COLUMNS}}
              for r in encoded_rows if _key(r) in used]
    if any(r[a] not in {"0", "1"} for r in labels for a in ATTRIBUTE_COLUMNS):
        raise ValueError("Reference attributes must be binary 0/1")
    _write_csv(output / "attribute_labels.csv", labels, ["id", "session", *ATTRIBUTE_COLUMNS])

    counts = {"train.csv": _stat(train), **{name: _stat(original[name]) for name in TEST_MANIFESTS}}
    attribute_counts = {split: {a: {"1": sum(r[a] == "1" for r in labels if (r["id"], r["session"]) in keys),
                                    "sessions": len(keys)} for a in ATTRIBUTE_COLUMNS}
                        for split, keys in (("train", {_key(r) for r in train}), ("test", {_key(r) for r in test_rows}))}
    provenance = {"version": 5, "protocol_version": VERSION,
                  "builder": {"path": "training/faceid/v5_protocol.py", "sha256": digest(__file__)},
                  "source_protocol": {"path": "artifacts/experiments/protocol_v2", "protocol_sha256": locked["protocol_sha256"]},
                  "encoded_metadata_sha256": digest(encoded),
                  "reference": REFERENCE,
                  "rule": {"evaluation_ids": f"{EVALUATION_SESSIONS[0]}..{EVALUATION_SESSIONS[1]} sessions in encoded_metadata.csv",
                           "gallery": "stable sort of an ID's sessions by (Pose, Emotion) of encoded_metadata.csv in file "
                                      "order; first = gallery, rest = probes",
                           "validation": None,
                           "reference_epoch_choice": "epochs picked on these test probes"},
                  "reference_counts": REFERENCE_COUNTS,
                  "sessions_missing_here": missing_here,
                  "test_policy": "Test = protocol v2 test, opened on advisor direction (2026-12-09) to compare on the "
                                 "reference split. Without a validation split, report the pre-fixed last epoch; the "
                                 "best epoch on test is reported only as an optimistic number.",
                  "model_or_performance_metrics_used": False, "images_read": False}
    _write_json(output / "provenance.json", provenance)
    summary = {"protocol_version": VERSION, "counts": counts,
               "reference_counts": REFERENCE_COUNTS, "sessions_missing_here": missing_here,
               "partition_counts": {"train": _stat(train), "test": _stat(test_rows)},
               "multisession_counts": _stat(multi_rows), "attribute_counts": attribute_counts,
               "identity_partition": {"train": train_ids, "test": test_ids}, "train_label_map": label_map,
               "train_from_v2": {"train": len({r["id"] for r in original["train.csv"]}),
                                 "validation": len({r["id"] for r in original["validation_gallery.csv"]})},
               "test_manifests_identical_to_v2": True,
               "cross_day_rule": locked.get("cross_day_rule"), "evaluation_label": -1,
               "validation": None,
               "validation_aliases": {**VALIDATION_ALIASES, "meaning": "byte copies of the test manifests for the "
                                      "training code's per-epoch monitor; NOT an independent validation split"},
               "guards": {"identity_disjoint": True, "reference_rule_reproduces_test_ids": True,
                          "reference_rule_reproduces_test_galleries": True,
                          "training_sessions_subset_of_reference": True},
               "manifest_sha256": {name: digest(output / name) for name in
                                   (*OUTPUT_MANIFESTS, "train_multisession.csv", "attribute_labels.csv")},
               "status": "prepared_protocol; v2-trained models saw the 35 v2 validation IDs only as validation, "
                         "and never the test IDs, but must be retrained on v5 train for a v5 result"}
    summary["protocol_sha256"] = hashlib.sha256(json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    _write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=project / "artifacts/experiments/protocol_v2")
    parser.add_argument("--encoded", type=Path, default=project / "datasets/Photometric_DB_Full/encoded_metadata.csv")
    parser.add_argument("--output", type=Path, default=project / "artifacts/experiments/protocol_v5")
    args = parser.parse_args(argv)
    summary = build_v5_protocol(args.source, args.encoded, args.output)
    print(json.dumps({"output": str(args.output), "protocol_sha256": summary["protocol_sha256"],
                      "counts": summary["counts"], "sessions_missing_here": summary["sessions_missing_here"],
                      "attribute_counts": summary["attribute_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
