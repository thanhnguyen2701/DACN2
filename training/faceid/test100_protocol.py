"""Protocol v4: enlarge the held-out test to 100 identities; validation unchanged.

Derived from the locked protocol v2 using metadata only:
- the 68 original test IDs keep their sessions and gallery/probe roles (their CSV rows are copied unchanged);
- validation (35 IDs) is copied byte for byte, so validation results stay comparable;
- ``count`` new test IDs are taken from training. Candidates have 2..``max_sessions`` sessions on at least two
  capture dates (so each yields a cross-day probe); rich IDs and singletons stay in training. The chosen set
  minimizes the metadata distance between the whole 100-ID test and all usable sessions (seeded annealing swaps);
- the gallery of each new ID follows the rule of the reference split (Tran Ngoc Minh, ``data_chuan_lan_cuoi.ipynb``):
  stable sort of the ID's sessions by (Pose, Emotion) in ``encoded_metadata.csv`` order, first session = gallery,
  the rest = probes. That rule reproduces all 68 original test galleries, which is checked here.

No image, embedding or model score is read. Test stays sealed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from faceid.balanced_protocol import (
    ATTRIBUTES, MANIFESTS, PRIMARY, _by_id, _cross_day, _distribution_distance, _features, _key, _stat, _value,
    _write_csv, _write_json, digest, distributions, read_rows,
)

VERSION = "test100-identity-protocol-v4"
ENCODED_FIELDS = ("Pose", "Emotion")


def minh_gallery_order(rows, encoded_order):
    """Stable (Pose, Emotion) sort in encoded-metadata row order; element 0 is the gallery."""
    def key(row):
        pose, emotion, position = encoded_order[_key(row)]
        return pose, emotion, position
    return sorted(rows, key=key)


def _single_attribute_supports(rows):
    supports = defaultdict(set)
    for row in rows:
        for attribute in ATTRIBUTES:
            supports[(attribute, _value(row, attribute))].add(row["id"])
    return supports


def select_new_test(rows, count=32, seed=20261130, max_sessions=7, min_train_ids_per_value=2,
                    restarts=8, proposals=6000, fixed_partition="test", pool_partitions=("train",), min_sessions=2):
    """Pick ``count`` IDs of the pool (default: training) to join the fixed held-out set; metadata only.

    The IDs left in the pool after the move form the new training set, which must keep every attribute value.
    """
    by_id = _by_id(rows)
    partition = {identity: items[0]["_partition"] for identity, items in by_id.items()}
    candidates = sorted(i for i, items in by_id.items() if partition[i] in pool_partitions
                        and min_sessions <= len(items) <= max_sessions and len({r["capture_date"] for r in items}) >= 2)
    if count <= 0 or count > len(candidates):
        raise ValueError(f"Need {count} new test IDs but only {len(candidates)} candidates fit the rule")
    fixed_rows = [r for r in rows if r["_partition"] == fixed_partition]
    fixed_ids = {r["id"] for r in fixed_rows}
    candidate_rows = [r for i in candidates for r in by_id[i]]
    vectors, targets, weights = _features(rows, candidate_rows)
    fixed_vector = _features(rows, fixed_rows)[0]
    size = len(targets)
    base = [sum(fixed_vector[i][k] for i in fixed_ids) for k in range(size)]
    base_sessions = len(fixed_rows)
    total_ids = len(fixed_ids) + count
    # Training must keep every attribute value it had (at least ``min_train_ids_per_value`` IDs).
    train_supports = {key: ids for key, ids in _single_attribute_supports(
        [r for r in rows if r["_partition"] in pool_partitions]).items()}

    def violations(selected):
        bad = 0
        for ids in train_supports.values():
            if len(ids) >= min_train_ids_per_value and len(ids - selected) < min_train_ids_per_value:
                bad += 1
        return bad

    def objective(aggregate, sessions):
        value = 0.0
        for k in range(0, size, 2):
            value += weights[k] * (aggregate[k] / sessions - targets[k]) ** 2
            value += weights[k + 1] * (aggregate[k + 1] / total_ids - targets[k + 1]) ** 2
        return value

    def evaluate(selected):
        aggregate = [base[k] + sum(vectors[i][k] for i in selected) for k in range(size)]
        sessions = base_sessions + sum(len(by_id[i]) for i in selected)
        return objective(aggregate, sessions) + 1000 * violations(set(selected)), aggregate, sessions

    best = None
    rng = random.Random(seed)
    for _ in range(restarts):
        pool = list(candidates)
        rng.shuffle(pool)
        chosen, remaining = pool[:count], pool[count:]
        score, aggregate, sessions = evaluate(chosen)
        if not remaining:
            best = min(best or (score, sorted(chosen)), (score, sorted(chosen)))
            break
        for step in range(proposals):
            out_pos, in_pos = rng.randrange(count), rng.randrange(len(remaining))
            outgoing, incoming = chosen[out_pos], remaining[in_pos]
            new_aggregate = [v - a + b for v, a, b in zip(aggregate, vectors[outgoing], vectors[incoming])]
            new_sessions = sessions - len(by_id[outgoing]) + len(by_id[incoming])
            proposed = set(chosen) - {outgoing} | {incoming}
            new_score = objective(new_aggregate, new_sessions) + 1000 * violations(proposed)
            temperature = 0.01 * (1 - step / proposals) ** 3 + 1e-6
            delta = new_score - score
            if delta < 0 or (delta < 1 and rng.random() < math.exp(-delta / temperature)):
                chosen[out_pos], remaining[in_pos] = incoming, outgoing
                aggregate, sessions, score = new_aggregate, new_sessions, new_score
                if violations(set(chosen)) == 0 and (best is None or (score, sorted(chosen)) < best):
                    best = (score, sorted(chosen))
        if violations(set(chosen)) == 0 and (best is None or (score, sorted(chosen)) < best):
            best = (score, sorted(chosen))
    if best is None or violations(set(best[1])):
        raise ValueError("No assignment keeps every attribute value in training")
    selected = best[1]
    return selected, {
        "selected_ids": selected, "count": count, "candidates": candidates, "candidate_count": len(candidates),
        "candidate_rule": f"{'/'.join(pool_partitions)} IDs with {min_sessions}..{max_sessions} usable sessions on >=2 capture dates",
        "objective": best[0],
        "objective_definition": "weighted squared session/identity attribute and common-pair deviations of the whole test (fixed + new) from all usable sessions (balanced_protocol._features weights)",
        "hard_constraint": f"every attribute value with >={min_train_ids_per_value} training IDs keeps >={min_train_ids_per_value} after the move",
        "search": {"method": "seeded multi-start annealing swaps", "seed": seed, "restarts": restarts, "proposals_per_restart": proposals},
    }


def build_test100_protocol(source, metadata, encoded, output, count=32, seed=20261130, max_sessions=7,
                           restarts=8, proposals=6000):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("Output must be separate from the source protocol")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing protocol directory")
    locked = json.loads((source / "summary.json").read_text(encoding="utf-8-sig"))
    if digest(metadata) != locked["metadata_sha256"]["cleaned_metadata.csv"]:
        raise ValueError("cleaned metadata differs from the source protocol SHA256")
    metadata_rows, _ = read_rows(metadata)
    lookup = {_key(r): r for r in metadata_rows}
    encoded_rows, encoded_fields = read_rows(encoded)
    if not set(("id", "session", *ENCODED_FIELDS)) <= set(encoded_fields):
        raise ValueError("encoded metadata lacks Pose/Emotion")
    encoded_order = {_key(r): (float(r["Pose"]), float(r["Emotion"]), n) for n, r in enumerate(encoded_rows)}

    original, all_rows, fields = {}, [], None
    for name in MANIFESTS:
        if digest(source / name) != locked["manifest_sha256"][name]:
            raise ValueError(f"Source manifest SHA256 mismatch: {name}")
        items, columns = read_rows(source / name)
        original[name] = items
        fields = fields or columns
        if columns != fields:
            raise ValueError("Source manifest column sets differ")
        if name not in PRIMARY:
            continue
        for row in items:
            joined = {**row, **{a: lookup[_key(row)][a] for a in ATTRIBUTES}}
            joined["_partition"] = name.split("_")[0].replace(".csv", "")
            all_rows.append(joined)
    by_id = _by_id(all_rows)
    if any(len({r["_partition"] for r in items}) != 1 for items in by_id.values()):
        raise ValueError("Source protocol has identity overlap")

    # The reference gallery rule must reproduce every original test gallery before it is applied to new IDs.
    original_gallery = {_key(r) for r in original["test_gallery.csv"]}
    for identity in {r["id"] for r in original["test_gallery.csv"]}:
        if _key(minh_gallery_order(by_id[identity], encoded_order)[0]) not in original_gallery:
            raise ValueError(f"Reference gallery rule does not reproduce the original gallery of {identity}")

    new_ids, selection = select_new_test(all_rows, count, seed, max_sessions, restarts=restarts, proposals=proposals)
    fixed_ids = sorted({r["id"] for r in all_rows if r["_partition"] == "test"})
    validation_ids = sorted({r["id"] for r in all_rows if r["_partition"] == "validation"})
    train_ids = sorted(i for i in by_id if by_id[i][0]["_partition"] == "train" and i not in set(new_ids))
    label_map = {identity: index for index, identity in enumerate(train_ids)}

    manifests = {name: [] for name in MANIFESTS}
    for identity in train_ids:
        manifests["train.csv"].extend(dict(r, label=label_map[identity]) for r in by_id[identity])
    manifests["train.csv"].sort(key=_key)
    new_gallery, new_probe = [], []
    for identity in new_ids:
        ordered = minh_gallery_order(by_id[identity], encoded_order)
        new_gallery.append(dict(ordered[0], label=-1, source_split="test100_gallery"))
        new_probe.extend(dict(r, label=-1, source_split="test100_probe") for r in ordered[1:])
    manifests["test_gallery.csv"] = sorted(original["test_gallery.csv"] + new_gallery, key=_key)
    manifests["test_probe.csv"] = sorted(original["test_probe.csv"] + new_probe, key=_key)
    manifests["test_probe_cross_day.csv"] = _cross_day(manifests["test_gallery.csv"], manifests["test_probe.csv"])
    for name in ("validation_gallery.csv", "validation_probe.csv", "validation_probe_cross_day.csv"):
        manifests[name] = original[name]

    # Guards: original test rows unchanged, roles intact, disjoint IDs, every session kept once.
    original_cross = {_key(r) for r in original["test_probe_cross_day.csv"]}
    fixed_cross = {_key(r) for r in manifests["test_probe_cross_day.csv"] if r["id"] in set(fixed_ids)}
    if fixed_cross != original_cross:
        raise ValueError("Original test cross-day roles changed")
    for name in ("test_gallery.csv", "test_probe.csv"):
        kept = [r for r in manifests[name] if r["id"] in set(fixed_ids)]
        if sorted(kept, key=_key) != sorted(original[name], key=_key):
            raise ValueError(f"Original rows of {name} changed")
    if any(not any(r["capture_date"] != g["capture_date"] for r in new_probe if r["id"] == g["id"]) for g in new_gallery):
        raise ValueError("A new test ID has no cross-day probe")
    keys = [_key(r) for name in PRIMARY for r in manifests[name]]
    if len(keys) != len(set(keys)) or set(keys) != {_key(r) for r in all_rows}:
        raise ValueError("Sessions lost or duplicated")
    test_ids = sorted(set(fixed_ids) | set(new_ids))
    if set(test_ids) & set(train_ids) or set(test_ids) & set(validation_ids) or set(train_ids) & set(validation_ids):
        raise ValueError("Identity overlap")

    output.mkdir(parents=True, exist_ok=True)
    for name, items in manifests.items():
        if name.startswith("validation"):
            (output / name).write_bytes((source / name).read_bytes())
        else:
            _write_csv(output / name, items, fields)
    (output / "required_assets.csv").write_bytes((source / "required_assets.csv").read_bytes())
    multi_ids = sorted(i for i in train_ids if len(by_id[i]) >= 2)
    multi_labels = {identity: index for index, identity in enumerate(multi_ids)}
    multi_rows = [dict(r, label=multi_labels[r["id"]]) for r in manifests["train.csv"] if r["id"] in multi_labels]
    _write_csv(output / "train_multisession.csv", multi_rows, fields)

    after = {"train": train_ids, "validation": validation_ids, "test": test_ids}
    enriched = {_key(r): r for r in all_rows}
    everything = distributions(all_rows)
    test_before = distributions([r for r in all_rows if r["_partition"] == "test"])
    test_after = distributions([r for r in all_rows if r["id"] in set(test_ids)])
    cross_rows = [enriched[_key(r)] for r in manifests["test_probe_cross_day.csv"]]
    comparison = {"reference": "all usable sessions; no model metrics",
                  "test_session_total_variation_before": _distribution_distance(test_before, everything),
                  "test_session_total_variation_after": _distribution_distance(test_after, everything),
                  "all_usable": everything, "test_before": test_before, "test_after": test_after,
                  "test_cross_day_after": distributions(cross_rows)}
    _write_json(output / "metadata_distribution_before_after.json", comparison)
    new_detail = [{"id": i, "sessions": len(by_id[i]), "capture_dates": len({r["capture_date"] for r in by_id[i]}),
                   "gallery": next(g["session"] for g in new_gallery if g["id"] == i),
                   "cross_day_probes": sum(r["id"] == i for r in manifests["test_probe_cross_day.csv"])}
                  for i in new_ids]
    selection["new_ids_detail"] = new_detail
    provenance = {"version": 4, "protocol_version": VERSION, "seed": seed,
                  "builder": {"path": "training/faceid/test100_protocol.py", "sha256": digest(__file__)},
                  "source_protocol": {"path": "artifacts/experiments/protocol_v2", "protocol_sha256": locked["protocol_sha256"],
                                      "summary_sha256": digest(source / "summary.json")},
                  "metadata_sha256": {"cleaned_metadata.csv": digest(metadata), "encoded_metadata.csv": digest(encoded)},
                  "gallery_rule": {"reference": "Tran Ngoc Minh, FR_Photometric_Stereo@convnext-v2-dev, data_chuan_lan_cuoi.ipynb",
                                   "rule": "stable sort of an ID's sessions by (Pose, Emotion) of encoded_metadata.csv in file order; first = gallery, rest = probes",
                                   "reproduces_original_68_test_galleries": True},
                  "test_policy": "Original 68 test IDs keep identical rows and roles; validation CSVs byte-identical to v2; test stays sealed.",
                  "model_or_performance_metrics_used": False, "images_read": False}
    _write_json(output / "provenance.json", provenance)
    summary = {"protocol_version": VERSION, "seed": seed, "test_ids": len(test_ids), "new_test_ids": count,
               "metadata_sha256": provenance["metadata_sha256"], "source_protocol_sha256": locked["protocol_sha256"],
               "comparison_modalities": ["albedo", "normal"],
               "data_required_paths_manifest": {"path": "required_assets.csv", "sha256": digest(output / "required_assets.csv")},
               "manifest_sha256": {name: digest(output / name) for name in MANIFESTS},
               "counts": {name: _stat(items) for name, items in manifests.items()},
               "partition_counts": {"train": _stat(manifests["train.csv"]),
                                    "validation": _stat(manifests["validation_gallery.csv"] + manifests["validation_probe.csv"]),
                                    "test": _stat(manifests["test_gallery.csv"] + manifests["test_probe.csv"])},
               "identity_partition": after, "train_label_map": label_map, "test_selection": selection,
               "multisession_counts": _stat(multi_rows), "cross_day_rule": locked.get("cross_day_rule"),
               "evaluation_label": -1,
               "guards": {"identity_disjoint": True, "all_sessions_preserved": True, "validation_bytes_unchanged": True,
                          "original_test_rows_and_roles_unchanged": True, "every_new_test_id_has_cross_day_probe": True,
                          "singletons_remain_train": True},
               "metadata_distance": {"before": comparison["test_session_total_variation_before"],
                                     "after": comparison["test_session_total_variation_after"]},
               "status": "prepared_protocol; models trained on v2 saw the new test IDs and must be retrained on v4 train"}
    summary["protocol_sha256"] = hashlib.sha256(json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    _write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=project / "artifacts/experiments/protocol_v2")
    parser.add_argument("--metadata", type=Path, default=project / "datasets/Photometric_DB_Full/cleaned_metadata.csv")
    parser.add_argument("--encoded", type=Path, default=project / "datasets/Photometric_DB_Full/encoded_metadata.csv")
    parser.add_argument("--output", type=Path, default=project / "artifacts/experiments/protocol_v4_test100")
    parser.add_argument("--new-test-ids", type=int, default=32)
    parser.add_argument("--max-sessions", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    summary = build_test100_protocol(args.source, args.metadata, args.encoded, args.output, args.new_test_ids,
                                     args.seed, args.max_sessions)
    print(json.dumps({"output": str(args.output), "protocol_sha256": summary["protocol_sha256"],
                      "partition_counts": summary["partition_counts"], "counts": summary["counts"],
                      "metadata_distance": summary["metadata_distance"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
