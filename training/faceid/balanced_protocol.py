"""Metadata-only, identity-grouped revision of a locked recognition protocol.

The original held-out test CSVs are copied unchanged.  Only whole non-test
identities move between training and validation; model scores are never inputs.
Input asset hashes are inherited from the SHA-locked, QC-verified v1 manifests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "paired-identity-multivariate-protocol-v2"
ATTRIBUTES = ("Gender", "Spectacles", "Facial_Hair", "Pose", "Quality", "Occlusion", "Emotion")
PAIRS = (("Gender", "Spectacles"), ("Spectacles", "Facial_Hair"), ("Pose", "Quality"))
PRIMARY = ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv")
MANIFESTS = PRIMARY + ("validation_probe_cross_day.csv", "test_probe_cross_day.csv")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        if None in (reader.fieldnames or ()) or any(None in row for row in rows):
            raise ValueError(f"Malformed CSV: {path}")
        return rows, reader.fieldnames


def _key(row):
    return row["id"], row["session"]


def _value(row, attribute):
    return row[attribute].strip() or "none"


def _stat(rows):
    return {"sessions": len(rows), "identities": len({r["id"] for r in rows})}


def _by_id(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["id"]].append(row)
    return dict(result)


def _cross_day(gallery, probes):
    dates = defaultdict(set)
    for row in gallery:
        dates[row["id"]].add(row["capture_date"])
    return [r for r in probes if r["capture_date"] not in dates[r["id"]]]


def _write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def distributions(rows):
    """Both session frequencies and distinct-ID support, including empty/none."""
    result = {}
    groups = [((a,), a) for a in ATTRIBUTES] + [(pair, " × ".join(pair)) for pair in PAIRS]
    for attributes, name in groups:
        grouped = defaultdict(list)
        for row in rows:
            grouped[" | ".join(_value(row, a) for a in attributes)].append(row)
        result[name] = {value: {**_stat(items), "session_fraction": len(items) / len(rows) if rows else 0.0,
                                "identity_fraction": len({r['id'] for r in items}) / len({r['id'] for r in rows}) if rows else 0.0}
                        for value, items in sorted(grouped.items())}
    return result


def coverage_feasibility(rows, candidate_ids):
    """Necessary support conditions, not a claim that all constraints fit jointly."""
    output = []
    for attributes in [(a,) for a in ATTRIBUTES] + list(PAIRS) + [ATTRIBUTES]:
        grouped = defaultdict(list)
        for row in rows:
            grouped[tuple(_value(row, a) for a in attributes)].append(row)
        for values, items in sorted(grouped.items()):
            support = {r["id"] for r in items}
            non_test = {r["id"] for r in items if r["_partition"] != "test"}
            test = support - non_test
            eligible = non_test & set(candidate_ids)
            reasons = []
            if len(support) < 3:
                reasons.append("fewer_than_three_distinct_identities")
            if not test:
                reasons.append("absent_from_fixed_test")
            if len(non_test) < 2:
                reasons.append("fewer_than_two_non_test_identities")
            if not eligible:
                reasons.append("no_eligible_validation_identity")
            output.append({"attributes": list(attributes), "values": list(values), "sessions": len(items),
                           "identities": len(support), "non_test_identities": len(non_test),
                           "test_identities": len(test), "eligible_validation_ids": sorted(eligible),
                           "necessary_conditions_for_three_way_coverage": not reasons,
                           "limitations": reasons})
    return output


def _features(all_rows, non_test, reference_rows=None):
    """Session counts and equal-identity presence prevent a rich ID dominating."""
    vectors, target, weights = {}, [], []
    groups = [((a,), 1.0 / len(ATTRIBUTES)) for a in ATTRIBUTES]
    groups += [(pair, 0.15 / len(PAIRS)) for pair in PAIRS]
    reference_rows = all_rows if reference_rows is None else reference_rows
    population = _by_id(reference_rows)
    grouped_non_test = _by_id(non_test)
    specs = []
    for attributes, weight in groups:
        values = sorted({tuple(_value(r, a) for a in attributes) for r in all_rows})
        for value in values:
            match = lambda r: tuple(_value(r, a) for a in attributes) == value
            session_fraction = sum(match(r) for r in reference_rows) / len(reference_rows)
            id_fraction = sum(any(match(r) for r in items) for items in population.values()) / len(population)
            specs.append((attributes, value))
            target.extend((session_fraction, id_fraction))
            weights.extend((weight / max(session_fraction, 0.02), 0.7 * weight / max(id_fraction, 0.05)))
    for identity, items in grouped_non_test.items():
        vector = []
        for attributes, value in specs:
            count = sum(tuple(_value(r, a) for a in attributes) == value for r in items)
            vector.extend((count, int(count > 0)))
        vectors[identity] = vector
    return vectors, target, weights


def select_validation(rows, count=35, seed=20261005, min_multi_day=27, restarts=8, proposals=12000,
                      max_identity_fraction=0.10):
    """Select whole IDs with deterministic constrained metadata-only swaps.

    The declared rich-ID policy retains IDs above 10% of the target validation
    probe budget in training. It does not discard any session from evaluation.
    Feasible single-attribute coverage and the cross-day quota are hard checks;
    marginal/pair distribution distances and session volume are soft objectives.
    """
    non_test = [r for r in rows if r["_partition"] != "test"]
    by_id = _by_id(non_test)
    if count <= 0 or count >= len(by_id):
        raise ValueError("validation count must leave nonempty training and validation")
    target_sessions = len(non_test) * count / len(by_id)
    session_cap = max(2, math.ceil((target_sessions - count) * max_identity_fraction + 1))
    candidates = sorted(i for i, items in by_id.items() if 2 <= len(items) <= session_cap)
    if len(candidates) < count:
        raise ValueError("Not enough validation identities under the declared session contribution cap")
    multi_day = {i for i in candidates if len({r["capture_date"] for r in by_id[i]}) >= 2}
    if min_multi_day > min(count, len(multi_day)):
        raise ValueError("Requested multi-day quota is infeasible")
    feasibility = coverage_feasibility(rows, candidates)
    # Single attributes are hard coverage; pairs remain soft to avoid pretending
    # that necessary support counts prove simultaneous combinatorial feasibility.
    required = [item for item in feasibility if len(item["attributes"]) == 1
                and item["necessary_conditions_for_three_way_coverage"]]
    supports = [set(item["eligible_validation_ids"]) for item in required]
    all_non_test_supports = []
    for item in required:
        attribute, value = item["attributes"][0], item["values"][0]
        all_non_test_supports.append({r["id"] for r in non_test if _value(r, attribute) == value})
    vectors, targets, weights = _features(rows, non_test)
    size = len(targets)
    # Test metadata determines the cross-day target cohort. Original test gallery
    # roles remain fixed; non-test galleries follow the declared earliest rule.
    test_gallery = [r for r in rows if r["_partition"] == "test" and r["source_split"] == "gallery_split.csv"]
    test_probe = [r for r in rows if r["_partition"] == "test" and r["source_split"] == "probe_split.csv"]
    test_cross_day = _cross_day(test_gallery, test_probe)
    if not test_cross_day:
        raise ValueError("Fixed test must contain cross-day probes for cross-day balancing")
    cross_by_id = {identity: [r for r in items if r["capture_date"] != min(items, key=_key)["capture_date"]]
                   for identity, items in by_id.items()}
    cross_non_test = [r for items in cross_by_id.values() for r in items]
    cross_vectors, cross_targets, cross_weights = _features(rows, cross_non_test, test_cross_day)
    cross_vectors = {identity: cross_vectors.get(identity, [0] * size) for identity in by_id}
    cross_counts = {identity: len(items) for identity, items in cross_by_id.items()}

    def sums(selected, collection):
        return [sum(collection[i][k] for i in selected) for k in range(size)]

    def objective(aggregate, sessions, cross_aggregate, cross_sessions, cross_ids):
        if cross_sessions <= 0 or cross_ids <= 0:
            return 1000.0
        value = 0.25 * ((sessions - target_sessions) / target_sessions) ** 2
        for k in range(0, size, 2):
            value += weights[k] * (aggregate[k] / sessions - targets[k]) ** 2
            value += weights[k + 1] * (aggregate[k + 1] / count - targets[k + 1]) ** 2
            value += 1.5 * cross_weights[k] * (cross_aggregate[k] / cross_sessions - cross_targets[k]) ** 2
            value += 1.5 * cross_weights[k + 1] * (cross_aggregate[k + 1] / cross_ids - cross_targets[k + 1]) ** 2
        return value

    def violations(selected, sessions):
        missing = sum(not (selected & support) for support in supports)
        missing += sum(support <= selected for support in all_non_test_supports)
        missing += max(0, min_multi_day - len(selected & multi_day))
        # Final share is checked against actual, rather than target, val volume.
        if max(len(by_id[i]) - 1 for i in selected) > max_identity_fraction * (sessions - count) + 1e-9:
            missing += 1
        cross_total = sum(cross_counts[i] for i in selected)
        if cross_total <= 0 or max(cross_counts[i] for i in selected) > max_identity_fraction * cross_total + 1e-9:
            missing += 1
        return missing

    best = None
    rng = random.Random(seed)
    for restart in range(restarts):
        selected = set()
        # Rare feasible categories first; ties favor multi-day candidates.
        for support in sorted(supports, key=lambda s: (len(s), sorted(s))):
            if selected & support:
                continue
            options = sorted(support - selected)
            rng.shuffle(options)
            options.sort(key=lambda i: (-(sum(i in s and not selected & s for s in supports)),
                                        i not in multi_day, len(by_id[i])))
            selected.add(options[0])
        if len(selected) > count:
            raise ValueError("Validation size cannot satisfy the requested category coverage")
        options = [i for i in candidates if i not in selected]
        rng.shuffle(options)
        while len(selected & multi_day) < min_multi_day:
            identity = next((i for i in options if i in multi_day), None)
            if identity is None or len(selected) >= count:
                raise ValueError("Coverage and cross-day constraints do not fit the validation identity budget")
            selected.add(identity)
            options.remove(identity)
        selected.update(options[:count - len(selected)])
        aggregate = sums(selected, vectors)
        cross_aggregate = sums(selected, cross_vectors)
        sessions = sum(len(by_id[i]) for i in selected)
        cross_sessions = sum(cross_counts[i] for i in selected)
        cross_ids = sum(cross_counts[i] > 0 for i in selected)
        score = objective(aggregate, sessions, cross_aggregate, cross_sessions, cross_ids) + 1000 * violations(selected, sessions)
        chosen = sorted(selected)
        remaining = [i for i in candidates if i not in selected]
        for step in range(proposals):
            out_pos, in_pos = rng.randrange(count), rng.randrange(len(remaining))
            outgoing, incoming = chosen[out_pos], remaining[in_pos]
            proposed = selected - {outgoing} | {incoming}
            new_sessions = sessions - len(by_id[outgoing]) + len(by_id[incoming])
            new_aggregate = [v - a + b for v, a, b in zip(aggregate, vectors[outgoing], vectors[incoming])]
            new_cross_aggregate = [v - a + b for v, a, b in zip(cross_aggregate, cross_vectors[outgoing], cross_vectors[incoming])]
            new_cross_sessions = cross_sessions - cross_counts[outgoing] + cross_counts[incoming]
            new_cross_ids = cross_ids - int(cross_counts[outgoing] > 0) + int(cross_counts[incoming] > 0)
            penalty = violations(proposed, new_sessions)
            new_score = objective(new_aggregate, new_sessions, new_cross_aggregate, new_cross_sessions, new_cross_ids) + 1000 * penalty
            temperature = 0.015 * (1 - step / proposals) ** 3 + 0.000001
            delta = new_score - score
            if delta < 0 or (delta < 1 and rng.random() < math.exp(-delta / temperature)):
                selected, aggregate, sessions, score = proposed, new_aggregate, new_sessions, new_score
                cross_aggregate, cross_sessions, cross_ids = new_cross_aggregate, new_cross_sessions, new_cross_ids
                chosen[out_pos], remaining[in_pos] = incoming, outgoing
            if violations(selected, sessions) == 0:
                key = (objective(aggregate, sessions, cross_aggregate, cross_sessions, cross_ids), tuple(sorted(selected)))
                if best is None or key < best[0]:
                    best = (key, set(selected), sessions)
    if best is None:
        raise ValueError("No feasible validation assignment found; constraints must be reviewed explicitly")
    selected = sorted(best[1])
    selection = {"selected_ids": selected, "selected_identities": count, "eligible_identities": len(candidates),
                 "minimum_multi_day_identities": min_multi_day, "selected_multi_day_identities": len(set(selected) & multi_day),
                 "target_validation_sessions": target_sessions, "selected_validation_sessions": best[2],
                 "maximum_validation_identity_session_fraction": max(len(by_id[i]) for i in selected) / best[2],
                 "maximum_validation_identity_probe_fraction": max(len(by_id[i]) - 1 for i in selected) / (best[2] - count),
                 "maximum_validation_identity_cross_day_probe_fraction": max(cross_counts[i] for i in selected) / sum(cross_counts[i] for i in selected),
                 "selected_cross_day_probes": sum(cross_counts[i] for i in selected),
                 "candidate_identity_session_cap": session_cap, "maximum_identity_fraction": max_identity_fraction,
                 "session_budget_target_basis": "non-test population mean sessions per ID times validation ID budget; weak 0.25 penalty permits metadata/cross-day coverage tradeoffs",
                 "fixed_test_sessions_per_validation_id_equivalent": sum(r["_partition"] == "test" for r in rows) / len({r['id'] for r in rows if r['_partition'] == 'test'}) * count,
                 "large_identities_retained_for_training": sorted(i for i in by_id if len(by_id[i]) > session_cap),
                 "singletons_retained_for_training": sorted(i for i in by_id if len(by_id[i]) == 1),
                 "objective": best[0][0], "objective_definition": "weighted squared session/identity attribute and common-pair deviations: full validation targets all locked usable metadata; validation cross-day targets fixed test cross-day metadata with weight 1.5; weak squared session-budget deviation",
                 "cross_day_target": {"metadata_source": "fixed test gallery/probe cross-day cohort; no model scores", "probes": len(test_cross_day), "identities": len({r['id'] for r in test_cross_day}), "weight": 1.5},
                 "search": {"method": "seeded multi-start constrained simulated-annealing swaps", "restarts": restarts, "proposals_per_restart": proposals},
                 "hard_coverage": [{"attribute": item["attributes"][0], "value": item["values"][0]} for item in required],
                 "rule": "All sessions of a validation ID move together; original test fixed; singleton and declared rich IDs stay in training; metadata only, no model metrics."}
    return selected, selection, feasibility


def _partition_distributions(rows, assignments):
    return {split: distributions([r for r in rows if r["id"] in set(ids)]) for split, ids in assignments.items()}


def _distribution_distance(distribution, reference):
    result = {}
    for attribute in ATTRIBUTES:
        values = set(distribution[attribute]) | set(reference[attribute])
        result[attribute] = 0.5 * sum(abs(distribution[attribute].get(v, {}).get("session_fraction", 0)
                                        - reference[attribute].get(v, {}).get("session_fraction", 0)) for v in values)
    return result


def build_balanced_protocol(source, metadata, output, seed=20261005, validation_ids=35, min_multi_day=27,
                            restarts=8, proposals=12000, max_identity_fraction=0.10):
    source, metadata, output = Path(source).resolve(), Path(metadata).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("v2 output must be separate from the locked v1 directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing protocol directory")
    locked = json.loads((source / "summary.json").read_text(encoding="utf-8-sig"))
    if digest(metadata) != locked.get("metadata_sha256", {}).get("cleaned_metadata.csv"):
        raise ValueError("cleaned metadata differs from the locked v1 SHA256")
    metadata_rows, metadata_fields = read_rows(metadata)
    if not set(("id", "session", *ATTRIBUTES)) <= set(metadata_fields):
        raise ValueError("Cleaned metadata lacks required attributes")
    lookup = {_key(r): r for r in metadata_rows}
    if len(lookup) != len(metadata_rows):
        raise ValueError("Duplicate metadata id/session")
    original, all_rows, fields = {}, [], None
    for name in MANIFESTS:
        if digest(source / name) != locked["manifest_sha256"][name]:
            raise ValueError(f"Locked v1 manifest SHA256 mismatch: {name}")
        items, columns = read_rows(source / name)
        original[name] = items
        if fields is None:
            fields = columns
        if columns != fields:
            raise ValueError("v1 manifest column sets differ")
        if name not in PRIMARY:
            continue
        for row in items:
            if _key(row) not in lookup:
                raise ValueError(f"Missing metadata for {_key(row)}")
            joined = {**row, **{a: lookup[_key(row)][a] for a in ATTRIBUTES}}
            joined["_partition"] = "test" if name.startswith("test") else "validation" if name.startswith("validation") else "train"
            all_rows.append(joined)
    if len({_key(r) for r in all_rows}) != len(all_rows):
        raise ValueError("Repeated primary session in locked protocol")
    # A locked source is still checked structurally before trusting its hashes.
    roles = defaultdict(set)
    hashes = defaultdict(set)
    for row in all_rows:
        roles[row["id"]].add(row["_partition"])
        for modality in ("normal", "albedo"):
            hashes[row[f"{modality}_sha256"]].add(row["id"])
    if any(len(value) > 1 for value in roles.values()) or any(len(value) > 1 for value in hashes.values()):
        raise ValueError("Locked protocol contains identity overlap or cross-ID duplicate hashes")
    validation, selection, feasibility = select_validation(all_rows, validation_ids, seed, min_multi_day,
                                                           restarts, proposals, max_identity_fraction)
    selected = set(validation)
    test_ids = {r["id"] for r in all_rows if r["_partition"] == "test"}
    by_id = _by_id(all_rows)
    train_ids = sorted(set(by_id) - selected - test_ids)
    label_map = {identity: index for index, identity in enumerate(train_ids)}
    manifests = {name: [] for name in MANIFESTS}
    manifests["test_gallery.csv"], manifests["test_probe.csv"] = original["test_gallery.csv"], original["test_probe.csv"]
    for identity in train_ids:
        for row in by_id[identity]:
            manifests["train.csv"].append(dict(row, label=label_map[identity]))
    for identity in validation:
        items = sorted(by_id[identity], key=_key)
        manifests["validation_gallery.csv"].append(dict(items[0], label=-1))
        manifests["validation_probe.csv"].extend(dict(row, label=-1) for row in items[1:])
    for name in PRIMARY[:3]:
        manifests[name].sort(key=_key)
    for prefix in ("validation", "test"):
        manifests[f"{prefix}_probe_cross_day.csv"] = _cross_day(manifests[f"{prefix}_gallery.csv"], manifests[f"{prefix}_probe.csv"])
    if manifests["test_probe_cross_day.csv"] != original["test_probe_cross_day.csv"]:
        raise ValueError("Locked test cross-day roles changed")
    after = {"train": train_ids, "validation": validation, "test": sorted(test_ids)}
    before = locked["identity_partition"]
    global_distribution = distributions(all_rows)
    before_distribution = _partition_distributions(all_rows, before)
    after_distribution = _partition_distributions(all_rows, after)
    enriched = {_key(r): r for r in all_rows}
    test_cross_rows = [enriched[_key(r)] for r in original["test_probe_cross_day.csv"]]
    previous_cross_rows = [enriched[_key(r)] for r in original["validation_probe_cross_day.csv"]]
    next_cross_rows = [enriched[_key(r)] for r in manifests["validation_probe_cross_day.csv"]]
    cross_reference = distributions(test_cross_rows)
    previous_cross_distribution, next_cross_distribution = distributions(previous_cross_rows), distributions(next_cross_rows)
    comparison = {"reference": "all 2977 locked usable sessions (or fixture population); no model metrics",
                  "all_usable": global_distribution, "before": before_distribution, "after": after_distribution,
                  "validation_session_total_variation_before": _distribution_distance(before_distribution["validation"], global_distribution),
                  "validation_session_total_variation_after": _distribution_distance(after_distribution["validation"], global_distribution),
                  "cross_day": {"reference": "fixed test cross-day metadata; no model performance used",
                                "test_counts": _stat(test_cross_rows), "validation_before_counts": _stat(previous_cross_rows),
                                "validation_after_counts": _stat(next_cross_rows),
                                "test": cross_reference, "validation_before": previous_cross_distribution,
                                "validation_after": next_cross_distribution,
                                "session_total_variation_before": _distribution_distance(previous_cross_distribution, cross_reference),
                                "session_total_variation_after": _distribution_distance(next_cross_distribution, cross_reference)}}
    output.mkdir(parents=True, exist_ok=True)
    for name, items in manifests.items():
        if name.startswith("test"):
            (output / name).write_bytes((source / name).read_bytes())
        else:
            _write_csv(output / name, items, fields)
    assets = [{"path": row[f"{modality}_path"], "sha256": row[f"{modality}_sha256"],
               "id": row["id"], "session": row["session"], "modality": modality}
              for row in all_rows for modality in ("normal", "albedo")]
    assets.sort(key=lambda row: row["path"])
    _write_csv(output / "required_assets.csv", assets, ("path", "sha256", "id", "session", "modality"))
    # Derived metric-learning pool uses the same >=2 distinct-session rule.
    multi_ids = sorted(identity for identity in train_ids if len(by_id[identity]) >= 2)
    multi_labels = {identity: index for index, identity in enumerate(multi_ids)}
    multi_rows = [dict(row, label=multi_labels[row["id"]]) for row in manifests["train.csv"] if row["id"] in multi_labels]
    _write_csv(output / "train_multisession.csv", multi_rows, fields)
    _write_json(output / "metadata_distribution_before_after.json", comparison)
    _write_json(output / "coverage_feasibility.json", feasibility)
    multi_distribution = distributions(multi_rows)
    multi_limitations = []
    for attribute in ATTRIBUTES:
        for value in global_distribution[attribute]:
            if value not in multi_distribution[attribute]:
                multi_limitations.append({"attribute": attribute, "value": value,
                                          "reason": "absent after whole-ID validation assignment and >=2-session training filter"})
    multisession = {"version": 2, "protocol_version": VERSION,
                    "source": {"path": "train.csv", "sha256_before": digest(output / "train.csv")},
                    "rule": "Keep training IDs with at least two usable distinct sessions; no sampling, duplication or cross-split transfer; relabel contiguously.",
                    "source_counts": _stat(manifests["train.csv"]), "output_counts": _stat(multi_rows),
                    "included_ids": multi_ids, "excluded_singleton_ids": sorted(set(train_ids) - set(multi_ids)),
                    "output_sha256": {"train_multisession.csv": digest(output / "train_multisession.csv")},
                    "attribute_coverage_limitations": multi_limitations}
    _write_json(output / "multisession_provenance.json", multisession)
    provenance = {"version": 2, "protocol_version": VERSION, "seed": seed,
                  "builder": {"path": "training/faceid/balanced_protocol.py", "sha256": digest(__file__)},
                  "source_protocol_sha256": locked["protocol_sha256"], "source_summary_sha256": digest(source / "summary.json"),
                  "source_manifest_sha256": {name: digest(source / name) for name in MANIFESTS},
                  "metadata_sha256": {"cleaned_metadata.csv": digest(metadata)},
                  "asset_verification": "Inherited SHA-locked v1 QC actual-byte hashes; this metadata-only staging command does not re-read image assets.",
                  "test_policy": "Original test IDs, sessions, gallery/probe roles and all three test CSV bytes unchanged.",
                  "model_or_performance_metrics_used": False,
                  "fixed_test_metadata_used_for_stratification": True,
                  "test_metadata_note": "Test identity membership and roles are fixed; its cross-day attribute metadata informs validation design. Test images/model predictions are not inspected by this optimizer.",
                  "required_assets": {"path": "required_assets.csv", "files": len(assets),
                                      "sha256": digest(output / "required_assets.csv")},
                  "all_sessions_preserved": len(all_rows), "no_session_sampling_or_augmentation": True}
    _write_json(output / "provenance.json", provenance)
    summary = {"protocol_version": VERSION, "seed": seed, "validation_ids": validation_ids,
               "source_sha256": locked.get("source_sha256", {}), "metadata_sha256": provenance["metadata_sha256"],
               "source_protocol_sha256": locked["protocol_sha256"], "comparison_modalities": ["albedo", "normal"],
               "data_required_paths_manifest": provenance["required_assets"],
               "manifest_sha256": {name: digest(output / name) for name in MANIFESTS},
               "counts": {name: _stat(items) for name, items in manifests.items()},
               "partition_counts": {"train": _stat(manifests["train.csv"]),
                                    "validation": _stat(manifests["validation_gallery.csv"] + manifests["validation_probe.csv"]),
                                    "test": _stat(manifests["test_gallery.csv"] + manifests["test_probe.csv"])},
               "identity_partition": after, "train_label_map": label_map, "validation_selection": selection,
               "held_out_test": locked.get("held_out_test", {}), "qc": locked.get("qc", {}),
               "cross_day_rule": locked.get("cross_day_rule"), "evaluation_label": -1,
               "guards": {"identity_disjoint": True, "all_locked_sessions_preserved": True,
                          "test_manifest_bytes_unchanged": True, "singletons_remain_train": True,
                          "all_validation_identity_sessions_retained": True},
               "metadata_distance": {"before": comparison["validation_session_total_variation_before"],
                                     "after": comparison["validation_session_total_variation_after"]},
               "cross_day_metadata_distance": {"before": comparison["cross_day"]["session_total_variation_before"],
                                               "after": comparison["cross_day"]["session_total_variation_after"]},
               "multisession_counts": _stat(multi_rows), "multisession_attribute_limitations": multi_limitations,
               "status": "prepared_protocol; existing v1 experiment checkpoints are not v2 results"}
    summary["protocol_sha256"] = hashlib.sha256(json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    _write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--validation-ids", type=int, default=35)
    parser.add_argument("--min-multi-day", type=int, default=27)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--proposals", type=int, default=12000)
    args = parser.parse_args(argv)
    summary = build_balanced_protocol(args.source, args.metadata, args.output, args.seed,
                                      args.validation_ids, args.min_multi_day, args.restarts, args.proposals)
    print(json.dumps({"output": str(args.output), "protocol_sha256": summary["protocol_sha256"],
                      "partition_counts": summary["partition_counts"], "metadata_distance": summary["metadata_distance"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
