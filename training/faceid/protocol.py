"""Build a fixed identity-disjoint, paired-modality face recognition protocol.

The original gallery/probe identities remain held out. QC decides whether a
session is usable; this module additionally checks paths and actual file bytes.
It never imports unassigned sessions into train and never replaces a test person
with a person from train. Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable


VERSION = "paired-identity-protocol-v1"
SOURCE_NAMES = ("train_split.csv", "gallery_split.csv", "probe_split.csv")
MANIFEST_NAMES = (
    "train.csv",
    "validation_gallery.csv",
    "validation_probe.csv",
    "test_gallery.csv",
    "test_probe.csv",
    "validation_probe_cross_day.csv",
    "test_probe_cross_day.csv",
)
FIELDS = (
    "id", "session", "normal_path", "albedo_path", "label", "capture_date",
    "source_split", "normal_sha256", "albedo_sha256",
)
QC_FIELDS = {
    "id", "session", "normal_path", "albedo_path", "normal_valid",
    "albedo_valid", "pair_valid", "reasons", "normal_sha256", "albedo_sha256",
}
EXCLUSION_FIELDS = (
    "id", "session", "source_split", "reason", "detail", "normal_path",
    "albedo_path",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        result = []
        for line_number, row in enumerate(reader, 2):
            if None in row:
                raise ValueError(f"{path.name}:{line_number}: extra CSV fields")
            cleaned = {key: (value or "").strip() for key, value in row.items()}
            if not cleaned["id"] or not cleaned["session"]:
                raise ValueError(f"{path.name}:{line_number}: empty id/session")
            result.append(cleaned)
        return result


def _truth(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def _key(row: dict[str, Any]) -> tuple[str, str]:
    return row["id"], row["session"]


def _order(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["id"], row["session"], row["source_split"]


def _safe_path(root: Path, value: str) -> tuple[Path, str]:
    """Reject foreign, absolute, parent-traversing, and symlink-escaping paths."""
    windows = PureWindowsPath(value)
    relative = PurePosixPath(value.replace("\\", "/"))
    if (
        not value or windows.drive or windows.is_absolute()
        or relative.is_absolute() or ".." in relative.parts
        or ":" in value or "\x00" in value
    ):
        raise ValueError(f"unsafe relative path: {value!r}")
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"path leaves dataset root: {value!r}")
    if not path.is_file():
        raise ValueError(f"asset does not exist: {value!r}")
    return path, relative.as_posix()


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: Iterable[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _statistics(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {"sessions": len(rows), "identities": len({row["id"] for row in rows})}


def _session_bin(count: int) -> str:
    return "2" if count == 2 else "3-5" if count <= 5 else "6+"


def _gender(rows: list[dict[str, Any]]) -> str:
    values = {row.get("Gender", "") for row in rows} - {""}
    return next(iter(values)) if len(values) == 1 else "mixed" if values else "unknown"


def _stratified_ids(
    people: list[str], count: int, strata: dict[str, tuple[str, str]], rng: random.Random,
) -> list[str]:
    """Hamilton quotas preserve gender/session bins within each priority tier."""
    if count <= 0:
        return []
    shuffled = sorted(people)
    rng.shuffle(shuffled)
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for identity in shuffled:
        groups[strata[identity]].append(identity)
    total = len(people)
    quotas = {key: count * len(group) // total for key, group in groups.items()}
    remaining = count - sum(quotas.values())
    ranked = sorted(groups, key=lambda key: (-(count * len(groups[key]) % total), key))
    for key in ranked[:remaining]:
        quotas[key] += 1
    return sorted(identity for key in sorted(groups) for identity in groups[key][:quotas[key]])


def _select_validation(
    by_id: dict[str, list[dict[str, Any]]], count: int, seed: int,
) -> tuple[list[str], dict[str, Any]]:
    eligible = sorted(identity for identity, rows in by_id.items() if len(rows) >= 2)
    multi_day = [identity for identity in eligible if len({r["capture_date"] for r in by_id[identity]}) >= 2]
    multi_set = set(multi_day)
    single_day = [identity for identity in eligible if identity not in multi_set]
    strata = {identity: (_gender(by_id[identity]), _session_bin(len(by_id[identity]))) for identity in eligible}
    rng = random.Random(seed)
    first_count = min(count, len(multi_day))
    selected = _stratified_ids(multi_day, first_count, strata, rng)
    second_count = min(max(0, count - first_count), len(single_day))
    selected += _stratified_ids(single_day, second_count, strata, rng)
    selected.sort()
    distribution = lambda ids: dict(sorted(Counter("gender=" + strata[i][0] + ";sessions=" + strata[i][1] for i in ids).items()))
    return selected, {
        "requested_identities": count,
        "selected_identities": len(selected),
        "shortfall": max(0, count - len(selected)),
        "eligible_identities": len(eligible),
        "eligible_multi_day_identities": len(multi_day),
        "eligible_single_day_identities": len(single_day),
        "eligible_strata": distribution(eligible),
        "selected_strata": distribution(selected),
        "selected_ids": selected,
        "rule": (
            "Require at least two usable distinct sessions; select multi-day IDs first. "
            "Within each priority tier use proportional Hamilton quotas by source Gender "
            "and usable session-count bins 2/3-5/6+, with lexicographic quota ties. "
            "Shuffle sorted IDs using random.Random(seed); take each stratum's quota. "
            "All sessions of a selected ID go to validation; earliest session is gallery."
        ),
    }


def _cross_day(
    gallery: list[dict[str, Any]], probes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dates: dict[str, set[str]] = defaultdict(set)
    for row in gallery:
        dates[row["id"]].add(row["capture_date"])
    return [row for row in probes if row["capture_date"] not in dates[row["id"]]]


def _guard(manifests: dict[str, list[dict[str, Any]]]) -> None:
    """Check actual hashes across primary roles; subsets intentionally repeat probes."""
    train_ids = {r["id"] for r in manifests["train.csv"]}
    validation_ids = {r["id"] for r in manifests["validation_gallery.csv"] + manifests["validation_probe.csv"]}
    test_ids = {r["id"] for r in manifests["test_gallery.csv"] + manifests["test_probe.csv"]}
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise ValueError("protocol identity overlap between train, validation and test")
    for prefix in ("validation", "test"):
        gallery = manifests[f"{prefix}_gallery.csv"]
        probes = manifests[f"{prefix}_probe.csv"]
        if {r["id"] for r in gallery} != {r["id"] for r in probes}:
            raise ValueError(f"{prefix}: every identity needs gallery and probe")
        if {_key(r) for r in gallery} & {_key(r) for r in probes}:
            raise ValueError(f"{prefix}: gallery/probe contain the same session")
    hashes: dict[str, str] = {}
    paths: dict[str, str] = {}
    for name in MANIFEST_NAMES[:5]:
        for row in manifests[name]:
            for modality in ("normal", "albedo"):
                digest = row[f"_{modality}_sha256"]
                path = row[f"{modality}_path"]
                if digest in hashes and hashes[digest] != name:
                    raise ValueError(f"actual duplicate bytes across {hashes[digest]} and {name}")
                if path in paths and paths[path] != name:
                    raise ValueError(f"same source path across {paths[path]} and {name}")
                hashes[digest] = name
                paths[path] = name
    labels = {int(row["label"]) for row in manifests["train.csv"]}
    if labels != set(range(len(train_ids))):
        raise ValueError("train labels must be contiguous and one per identity")


def build_protocol(
    root: Path | str,
    qc_path: Path | str,
    output: Path | str,
    seed: int = 20261005,
    validation_ids: int = 35,
) -> dict[str, Any]:
    """Write manifests and provenance; return the same object as summary.json.

    Invalid original sessions are recorded in excluded.csv. Test IDs lacking a
    usable original gallery or probe are excluded in full and reported. A request
    larger than the eligible validation pool selects the available pool and
    reports a shortfall; it does not invent new identities or reuse test IDs.
    """
    if validation_ids < 0:
        raise ValueError("validation_ids must be non-negative")
    root = Path(root).resolve()
    qc_path = Path(qc_path).resolve()
    output = Path(output).resolve()
    sources = {name: _read_csv(root / name, ("id", "session")) for name in SOURCE_NAMES}
    qc_rows = _read_csv(qc_path, QC_FIELDS)
    source_keys: dict[str, set[tuple[str, str]]] = {}
    for name, rows in sources.items():
        keys = [_key(row) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{name}: duplicate id/session records")
        source_keys[name] = set(keys)
    train_original_ids = {r["id"] for r in sources["train_split.csv"]}
    test_original_ids = {r["id"] for name in SOURCE_NAMES[1:] for r in sources[name]}
    overlap = sorted(train_original_ids & test_original_ids)
    if overlap:
        raise ValueError(f"original train/test identity overlap: {overlap}")
    qc = {_key(row): row for row in qc_rows}
    if len(qc) != len(qc_rows):
        raise ValueError("QC contains duplicate id/session records")
    all_source_keys = set().union(*source_keys.values())
    excluded: list[dict[str, Any]] = []

    def exclude(row: dict[str, Any], reason: str, detail: str = "") -> None:
        excluded.append({
            "id": row["id"], "session": row["session"],
            "source_split": row.get("source_split", "outside_original_splits"),
            "reason": reason, "detail": detail,
            "normal_path": row.get("normal_path", ""),
            "albedo_path": row.get("albedo_path", ""),
        })

    for row in qc_rows:
        if _key(row) not in all_source_keys:
            exclude(row, "outside_original_splits", "Quarantined; never added to train or held-out data.")

    candidates: list[dict[str, Any]] = []
    asset_hashes: dict[Path, str] = {}
    priority = {"gallery_split.csv": 0, "probe_split.csv": 1, "train_split.csv": 2}
    for source in sorted(SOURCE_NAMES, key=lambda name: priority[name]):
        for original in sorted(sources[source], key=lambda row: _key(row)):
            record = dict(original, source_split=source, label=-1)
            check = qc.get(_key(original))
            if check is None:
                exclude(record, "qc_missing")
                continue
            record.update({field: check[field] for field in ("normal_path", "albedo_path")})
            if not all(_truth(check[field]) for field in ("normal_valid", "albedo_valid", "pair_valid")):
                exclude(record, "qc_failed", check["reasons"])
                continue
            if _truth(check.get("metadata_conflict", "False")):
                exclude(record, "metadata_conflict", check["reasons"])
                continue
            if _truth(check.get("cross_id_exact_duplicate", "False")):
                exclude(record, "qc_cross_id_exact_duplicate", check.get("exact_duplicate_groups", ""))
                continue
            if "metadata_valid" in check and not _truth(check["metadata_valid"]):
                exclude(record, "metadata_invalid", check["reasons"])
                continue
            try:
                record["capture_date"] = date.fromisoformat(record["session"][:10]).isoformat()
            except ValueError:
                exclude(record, "invalid_capture_date", "Session must start with an ISO YYYY-MM-DD date.")
                continue
            failure = None
            for modality in ("normal", "albedo"):
                try:
                    asset, relative = _safe_path(root, record[f"{modality}_path"])
                    digest = asset_hashes.get(asset)
                    if digest is None:
                        digest = _sha256(asset)
                        asset_hashes[asset] = digest
                    expected = check[f"{modality}_sha256"].lower()
                    if not expected or digest != expected:
                        failure = ("asset_hash_mismatch", f"{modality}: missing/stale QC SHA256")
                        break
                    record[f"{modality}_path"] = relative
                    record[f"_{modality}_sha256"] = digest
                    record[f"{modality}_sha256"] = digest
                except (OSError, ValueError) as error:
                    failure = ("invalid_asset_path", f"{modality}: {error}")
                    break
            if failure:
                exclude(record, *failure)
                continue
            candidates.append(record)

    # Ambiguous duplicate bytes with different identity labels are all rejected.
    # For one identity, retain the original gallery before probes, then train;
    # remove repeated sessions even within a role so they cannot later straddle
    # validation gallery/probe. A duplicate in either modality excludes the pair.
    hash_ids: dict[str, set[str]] = defaultdict(set)
    for row in candidates:
        for modality in ("normal", "albedo"):
            hash_ids[row[f"_{modality}_sha256"]].add(row["id"])
    ambiguous = {digest for digest, identities in hash_ids.items() if len(identities) > 1}
    owners: dict[str, dict[str, Any]] = {}
    usable: list[dict[str, Any]] = []
    for row in sorted(candidates, key=lambda r: (priority[r["source_split"]], _order(r))):
        digests = {row["_normal_sha256"], row["_albedo_sha256"]}
        if digests & ambiguous:
            exclude(row, "actual_cross_id_exact_duplicate", "Ambiguous identical asset bytes under different IDs.")
            continue
        duplicate_owners = [owners[digest] for digest in sorted(digests) if digest in owners]
        if duplicate_owners:
            kept = duplicate_owners[0]
            exclude(row, "exact_duplicate_source", f"Kept {kept['source_split']}:{kept['id']}/{kept['session']}")
            continue
        usable.append(row)
        for digest in digests:
            owners[digest] = row

    gallery_ids = {r["id"] for r in usable if r["source_split"] == "gallery_split.csv"}
    probe_ids = {r["id"] for r in usable if r["source_split"] == "probe_split.csv"}
    test_ids = gallery_ids & probe_ids
    dropped_test_ids = sorted(test_original_ids - test_ids)
    dropped_test = [{
        "id": identity,
        "missing_roles_after_filter": [
            role for role, present in (("gallery", gallery_ids), ("probe", probe_ids))
            if identity not in present
        ],
    } for identity in dropped_test_ids]
    retained = []
    for row in usable:
        if row["source_split"] != "train_split.csv" and row["id"] not in test_ids:
            exclude(row, "test_identity_missing_role", "Entire held-out identity removed; no replacement from train.")
        else:
            retained.append(row)
    by_train_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in retained:
        if row["source_split"] == "train_split.csv":
            by_train_id[row["id"]].append(row)
    validation, selection_summary = _select_validation(by_train_id, validation_ids, seed)
    validation_set = set(validation)
    train_ids = sorted(set(by_train_id) - validation_set)
    labels = {identity: label for label, identity in enumerate(train_ids)}
    manifests: dict[str, list[dict[str, Any]]] = {name: [] for name in MANIFEST_NAMES}
    for row in retained:
        source = row["source_split"]
        if source == "gallery_split.csv":
            manifests["test_gallery.csv"].append(row)
        elif source == "probe_split.csv":
            manifests["test_probe.csv"].append(row)
        elif row["id"] not in validation_set:
            row["label"] = labels[row["id"]]
            manifests["train.csv"].append(row)
    for identity in validation:
        rows = sorted(by_train_id[identity], key=_order)
        manifests["validation_gallery.csv"].append(rows[0])
        manifests["validation_probe.csv"].extend(rows[1:])
    for name in MANIFEST_NAMES[:5]:
        manifests[name].sort(key=_order)
    for prefix in ("validation", "test"):
        manifests[f"{prefix}_probe_cross_day.csv"] = _cross_day(
            manifests[f"{prefix}_gallery.csv"], manifests[f"{prefix}_probe.csv"],
        )
    _guard(manifests)

    output.mkdir(parents=True, exist_ok=True)
    for name in MANIFEST_NAMES:
        _write_csv(output / name, manifests[name], FIELDS)
    excluded.sort(key=lambda r: (_order(r), r["reason"], r["detail"]))
    _write_csv(output / "excluded.csv", excluded, EXCLUSION_FIELDS)
    input_hashes = {name: _sha256(root / name) for name in SOURCE_NAMES}
    input_hashes["qc_sessions.csv"] = _sha256(qc_path)
    metadata_hashes = {
        name: _sha256(root / name)
        for name in ("cleaned_metadata.csv", "encoded_metadata.csv")
        if (root / name).is_file()
    }
    output_hashes = {name: _sha256(output / name) for name in (*MANIFEST_NAMES, "excluded.csv")}
    fingerprint_payload = {
        "protocol_version": VERSION, "seed": seed, "validation_ids": validation_ids,
        "source_sha256": input_hashes, "metadata_sha256": metadata_hashes,
        "manifest_sha256": output_hashes,
    }
    fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    summary = {
        **fingerprint_payload,
        "protocol_sha256": fingerprint,
        "comparison_modalities": ["albedo", "normal"],
        "original_splits": {name: _statistics(rows) for name, rows in sources.items()},
        "counts": {name: _statistics(rows) for name, rows in manifests.items()},
        "partition_counts": {
            "train": _statistics(manifests["train.csv"]),
            "validation": _statistics(manifests["validation_gallery.csv"] + manifests["validation_probe.csv"]),
            "test": _statistics(manifests["test_gallery.csv"] + manifests["test_probe.csv"]),
        },
        "identity_partition": {"train": train_ids, "validation": validation, "test": sorted(test_ids)},
        "train_label_map": labels,
        "validation_selection": selection_summary,
        "held_out_test": {
            "original_ids": sorted(test_original_ids),
            "retained_ids": sorted(test_ids),
            "excluded_ids": dropped_test,
            "roles": "Original gallery/probe roles retained; no additions from train.",
        },
        "cross_day_rule": "Probe capture_date differs from every gallery date for its ID; full probes retain same-day sessions.",
        "qc": {
            "sessions": len(qc_rows),
            "outside_original_splits": len(set(qc) - all_source_keys),
            "original_sessions_without_qc": len(all_source_keys - set(qc)),
            "exclusion_entries": len(excluded),
            "unique_excluded_sessions": len({_key(row) for row in excluded}),
            "exclusions_by_reason": dict(sorted(Counter(row["reason"] for row in excluded).items())),
        },
        "duplicate_rule": (
            "Rehash actual normal/albedo bytes and require QC hashes to match. "
            "Reject all cross-ID duplicate assets; within an ID retain the first "
            "session by original gallery > original probe > train, then sorted ID/session. "
            "A duplicate of either modality removes the whole paired session."
        ),
        "guards": {"identity_disjoint": True, "different_gallery_probe_sessions": True, "no_exact_duplicate_bytes_across_primary_roles": True, "paths_inside_dataset_root": True},
        "evaluation_label": -1,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Dataset root containing the three original split CSVs")
    parser.add_argument("--qc", type=Path, required=True, help="qc_sessions.csv from the dataset QC command")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--validation-ids", type=int, default=35)
    args = parser.parse_args(argv)
    try:
        summary = build_protocol(args.root, args.qc, args.output, args.seed, args.validation_ids)
    except (OSError, ValueError) as error:
        parser.exit(2, f"protocol error: {error}\n")
    print(json.dumps({"output": str(args.output), "protocol_sha256": summary["protocol_sha256"], "counts": summary["counts"], "validation_shortfall": summary["validation_selection"]["shortfall"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
