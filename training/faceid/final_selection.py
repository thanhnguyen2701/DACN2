"""Final-selection workflow shared by the notebooks in notebooks/final (validation only).

Checkpoint registry and SHA checks, validation tables with k/n and score
margins, train leave-one-session-out cross-day Rank-1 for zero-shot sources,
the preregistered candidate rule and the sealed test call. Test splits are
scored only inside ``evaluate_locked_test_once`` (after fusion.evaluate_test_once
has accepted the selection lock); every other function refuses them.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import fusion
from .data import sha256_file
from .embedding_bank import SPLITS, bank_source_sha, load_bank

M_RUNS = {"M0": "metric_improvements/M0_small_arcface_pairs_b4", "M1": "metric_improvements/M1_small_arcface_triplet_b4",
          "M2": "metric_improvements/M2_small_arcface_supcon_b4", "M3": "metric_improvements/M3_small_arcface_pairs_b8",
          "M4": "metric_improvements/M4_small_arcface_triplet_b8", "M5": "metric_improvements/M5_small_arcface_supcon_b8"}
OPTIONAL_RUNS = {"B1": "experiments/B1_small_arcface_full"}
CLOSED_SET_TARGET, CROSS_DAY_TARGET = (205, 215), (170, 178)
PREREGISTRATION_FORMAT = "faceid_final_preregistration_v1"
SELECTION_RULE = (
    "0. candidates marked reference_only (e.g. zero-shot FR under SELECTION_POOL='trained_only') are scored "
    "and reported but never selected",
    "1. maximize validation.cross_day_closed_set rank1_correct (micro, 178 probes)",
    "2. tie: highest train leave-one-session-out cross-day Rank-1 of the candidate's zero-shot sources "
    "(undefined for candidates without zero-shot sources; undefined sorts last)",
    "3. tie: larger minimum standardized validation margin (genuine minus best impostor identity score, "
    "divided by the pooled std of impostor identity scores of that candidate)",
    "4. tie: fewer sources, then preregistered candidate order",
    "closed_set >= 205/215 and cross_day >= 170/178 are reported as G3 target flags, not filters",
)
TRAINED_OPTION_ORDER = ({"flip_tta": False, "center": False, "normalization": "none"},
                        {"flip_tta": False, "center": False, "normalization": "tnorm"},
                        {"flip_tta": False, "center": True, "normalization": "none"},
                        {"flip_tta": True, "center": False, "normalization": "none"},
                        {"flip_tta": False, "center": True, "normalization": "tnorm"},
                        {"flip_tta": True, "center": False, "normalization": "tnorm"},
                        {"flip_tta": True, "center": True, "normalization": "none"},
                        {"flip_tta": True, "center": True, "normalization": "tnorm"})


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def write_json(path: str | Path, value) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def _validation_only(prefix: str):
    if prefix != "validation":
        raise PermissionError("Final-selection helpers score validation only; test is sealed")


# ------------------------------------------------------------ checkpoints / banks
def reference_checkpoint(run_dir: str | Path, checkpoint_name: str = "best.pt") -> dict:
    """Expected SHA/epoch for best.pt from the validation_metrics.json written next to it."""
    run_dir = Path(run_dir)
    if checkpoint_name != "best.pt":
        return {"sha256": None, "epoch": None, "reference": None}
    metrics = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    return {"sha256": metrics["checkpoint_sha256"], "epoch": metrics.get("checkpoint_epoch"),
            "reference": str(run_dir / "validation_metrics.json")}


def verify_checkpoint(path: str | Path, expected_sha256: str | None) -> str:
    actual = sha256_file(path)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"{path}: sha256 {actual[:12]} differs from its metrics reference {expected_sha256[:12]}")
    return actual


def bank_status(path: str | Path, source_sha256: str | None = None, splits=SPLITS,
                need_flip: bool = False) -> tuple[bool, str]:
    """(reusable, reason): an existing bank is reused only for the same model and complete splits."""
    path = Path(path)
    if not path.is_file():
        return False, "missing"
    try:
        bank = load_bank(path)
    except Exception as error:  # corrupt or partial file: re-extract
        return False, f"unreadable: {error!r}"
    if source_sha256 and bank_source_sha(bank) != source_sha256:
        return False, "different model sha256"
    missing = [split for split in splits if split not in bank["splits"]]
    if missing:
        return False, f"missing splits {missing}"
    if need_flip and any(bank["splits"][split]["emb_flip"] is None for split in splits):
        return False, "missing flip embeddings"
    return True, "complete"


def update_registry(path: str | Path, name: str, entry: dict) -> dict:
    """Merge one source entry (model path, sha256, bank) into DATN/final/banks/sources.json."""
    path = Path(path)
    registry = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"sources": {}}
    registry["sources"][name] = {**entry, "updated_utc": datetime.now(timezone.utc).isoformat()}
    write_json(path, registry)
    return registry


# ------------------------------------------------------------- validation tables
def kn(block: dict) -> dict:
    correct, total = int(block["rank1_correct"]), int(block["probe_count"])
    return {"correct": correct, "n": total, "text": f"{correct}/{total}", "rank1": block["rank1"],
            "macro_rank1": block["macro_rank1"], "ci95_wilson": fusion.wilson_interval(correct, total)}


def margin_stats(scores: np.ndarray, identities: list[str], probe_ids: list[str],
                 crossday: np.ndarray | None = None) -> dict:
    """Genuine identity score minus best impostor identity score (raw and impostor-std units)."""
    scores = np.asarray(scores, dtype=np.float64)
    columns = {identity: column for column, identity in enumerate(identities)}
    rows, own = np.arange(len(probe_ids)), np.array([columns[identity] for identity in probe_ids])
    genuine = scores[rows, own]
    masked = scores.copy()
    masked[rows, own] = -np.inf
    impostor = masked.max(axis=1)
    pooled = masked[np.isfinite(masked)]
    scale = float(pooled.std()) if pooled.size > 1 else 1.0
    margin = genuine - impostor

    def block(mask):
        if not mask.any():
            return None
        values = margin[mask]
        return {"n": int(mask.sum()), "min": float(values.min()), "median": float(np.median(values)),
                "min_standardized": float(values.min() / max(scale, 1e-12)),
                "median_standardized": float(np.median(values) / max(scale, 1e-12)),
                "negative_count": int((values < 0).sum())}

    result = {"all": block(np.ones(len(probe_ids), bool)), "impostor_score_std": scale,
              "genuine_min": float(genuine.min()), "genuine_median": float(np.median(genuine)),
              "best_impostor_max": float(impostor.max()), "best_impostor_median": float(np.median(impostor))}
    if crossday is not None:
        result["cross_day"] = block(np.asarray(crossday, bool))
    return result


def score_spec(banks: dict, spec: dict, prefix: str = "validation") -> dict:
    """Validation metrics (k/n, macro, CMC) and margins for one fusion spec."""
    _validation_only(prefix)
    spec = fusion.validate_spec(spec)
    scored = fusion.score_sources(banks, spec["sources"], f"{prefix}_gallery", f"{prefix}_probe")
    fused = fusion.fuse_scores([scored["per_source"][s["name"]] for s in spec["sources"]], spec["weights"])
    report = fusion.evaluate_scores(fused, scored["identities"], scored["probe_ids"], scored["probe_dates"],
                                    scored["gallery_dates"], False, scored["gallery_template_count"])
    crossday = fusion.cross_day_mask(scored["probe_ids"], scored["probe_dates"], scored["gallery_dates"])
    return {"closed_set": kn(report["closed_set"]), "cross_day_closed_set": kn(report["cross_day_closed_set"]),
            "cmc_cross_day": {k: report["cross_day_closed_set"]["cmc"][k] for k in ("1", "2", "3", "4", "5")
                              if k in report["cross_day_closed_set"]["cmc"]},
            "margins": margin_stats(fused, scored["identities"], scored["probe_ids"], crossday),
            "targets": target_flags(report), "spec": {"sources": spec["sources"], "weights": spec["weights"]}}


def target_flags(report: dict) -> dict:
    closed, cross = report["closed_set"], report["cross_day_closed_set"]
    return {"closed_set_ge_205_of_215": bool(closed["rank1_correct"] >= CLOSED_SET_TARGET[0]
                                              and closed["probe_count"] == CLOSED_SET_TARGET[1]),
            "cross_day_ge_170_of_178": bool(cross["rank1_correct"] >= CROSS_DAY_TARGET[0]
                                             and cross["probe_count"] == CROSS_DAY_TARGET[1])}


def source_option_rows(banks: dict, name: str) -> list[dict]:
    """Single source: plain / flip-TTA / train-mean centered / T-norm (T-norm keeps a single ranking)."""
    bank = banks[name]
    has_flip = all(bank["splits"][s]["emb_flip"] is not None for s in ("validation_gallery", "validation_probe"))
    has_train = "train" in bank["splits"]
    variants = [("plain", {})]
    if has_flip:
        variants.append(("flip_tta", {"flip_tta": True}))
    if has_train:
        variants += [("center", {"center": True}), ("tnorm", {"normalization": "tnorm"})]
    rows = []
    for label, options in variants:
        result = score_spec(banks, {"sources": [{"name": name, **options}], "weights": [1.0]})
        rows.append({"source": name, "variant": label, **result})
    return rows


def ensemble_option_rows(banks: dict, names: list[str], label: str) -> list[dict]:
    """Equal-weight ensemble under every TRAINED_OPTION_ORDER option the banks support."""
    rows = []
    for options in TRAINED_OPTION_ORDER:
        if options["flip_tta"] and any(banks[n]["splits"]["validation_probe"]["emb_flip"] is None for n in names):
            continue
        if (options["center"] or options["normalization"] != "none") and any("train" not in banks[n]["splits"]
                                                                             for n in names):
            continue
        spec = {"sources": [{"name": n, **options} for n in names], "weights": [1.0 / len(names)] * len(names)}
        rows.append({"ensemble": label, "members": list(names), "options": options, **score_spec(banks, spec)})
    return rows


def recommend_options(rows: list[dict]) -> dict:
    """Fixed rule: most cross-day correct, then closed-set correct, then the simpler option (order list)."""
    order = [canonical_sha(o) for o in TRAINED_OPTION_ORDER]
    best = min(rows, key=lambda r: (-r["cross_day_closed_set"]["correct"], -r["closed_set"]["correct"],
                                    order.index(canonical_sha(r["options"]))))
    return {"options": best["options"], "members": best["members"],
            "cross_day": best["cross_day_closed_set"]["text"], "closed_set": best["closed_set"]["text"],
            "rule": "max cross-day correct, then closed-set correct, then simpler option (TRAINED_OPTION_ORDER)"}


def table_lines(rows: list[dict], key: str) -> list[str]:
    width = max([34] + [len(str(row[key])) for row in rows])
    lines = [f"{'name':{width}s} {'cross-day':>10s} {'macro':>6s} {'closed':>8s} {'macro':>6s} {'min margin(std)':>15s}"]
    for row in rows:
        cross, closed = row["cross_day_closed_set"], row["closed_set"]
        margin = (row["margins"]["all"] or {}).get("min_standardized")
        lines.append(f"{str(row[key]):{width}s} {cross['text']:>10s} {cross['macro_rank1']:6.3f} {closed['text']:>8s} "
                     f"{closed['macro_rank1']:6.3f} {margin:15.3f}")
    return lines


# --------------------------------------------------------------- train LOO (zero-shot)
def train_loo_cross_day(banks: dict, spec: dict) -> dict:
    """Leave-one-session-out on train: probe vs all other train sessions minus same-ID same-day ones.

    Only zero-shot sources (bank kind fr_onnx) take part: trained checkpoints saw
    these identities, so their train scores are not evidence. Weights are
    renormalized over the zero-shot sources; normalization is ignored (cohort = train).
    """
    spec = fusion.validate_spec(spec)
    chosen = [(source, weight) for source, weight in zip(spec["sources"], spec["weights"])
              if weight > 0 and banks[source["name"]]["meta"].get("kind") == "fr_onnx"]
    excluded = [s["name"] for s in spec["sources"] if s["name"] not in {c[0]["name"] for c in chosen}]
    if not chosen:
        return {"defined": False, "reason": "no zero-shot (fr_onnx) source", "excluded_sources": excluded}
    total = sum(weight for _, weight in chosen)
    reference = banks[chosen[0][0]["name"]]["splits"]["train"]
    order = list(zip(reference["ids"], reference["sessions"]))
    ids, dates = np.asarray(reference["ids"]), np.asarray(reference["dates"])
    identities = sorted(set(reference["ids"]))
    blocked = (ids[:, None] == ids[None, :]) & (dates[:, None] == dates[None, :])  # includes the diagonal
    fused = None
    for source, weight in chosen:
        train = fusion._split(banks[source["name"]], "train", order)
        vectors = fusion.transform_embeddings(train["emb"], train.get("emb_flip"), source["flip_tta"], None)
        if source["center"]:
            vectors = fusion._unit(vectors - vectors.mean(axis=0, keepdims=True))
        scores = np.where(blocked, -np.inf, vectors @ vectors.T)
        matrix = np.column_stack([scores[:, ids == identity].max(axis=1) for identity in identities])
        fused = matrix * (weight / total) if fused is None else fused + matrix * (weight / total)
    columns = {identity: column for column, identity in enumerate(identities)}
    own = np.array([columns[i] for i in ids])
    eligible = np.isfinite(fused[np.arange(len(ids)), own])
    metric = fusion.identification_from_scores(fused[eligible], identities, ids[eligible].tolist())
    return {"defined": True, "rank1": metric["rank1"], "rank1_correct": metric["rank1_correct"],
            "probe_count": metric["probe_count"], "identity_count": metric["identity_count"],
            "gallery_identities": len(identities), "sources": [s["name"] for s, _ in chosen],
            "excluded_sources": excluded,
            "protocol": "train split; each session vs all other train sessions except same-ID same-day; "
                        "probes need >=1 same-ID other-day session"}


# ------------------------------------------------------------ candidates / selection
def resolve_candidate(banks: dict, candidate: dict, step: float = 0.05) -> dict:
    """Turn a preregistered candidate definition into a concrete fusion spec (grids on validation only)."""
    procedure = candidate["procedure"]
    if procedure == "fixed":
        spec = {"sources": candidate["sources"], "weights": candidate.get("weights")
                or [1.0 / len(candidate["sources"])] * len(candidate["sources"])}
        return {**fusion.validate_spec(spec), "procedure": procedure}
    if procedure != "grid_first_vs_mean_rest":
        raise ValueError(f"Unknown candidate procedure {procedure}")
    first, rest = candidate["sources"][0], candidate["sources"][1:]
    if not rest:
        raise ValueError("grid_first_vs_mean_rest needs at least two sources")
    scored = fusion.score_sources(banks, candidate["sources"], "validation_gallery", "validation_probe")
    mean_rest = np.mean([scored["per_source"][s["name"]] for s in rest], axis=0)
    grid = fusion.grid_search_weights([scored["per_source"][first["name"]], mean_rest], scored["identities"],
                                      scored["probe_ids"], scored["probe_dates"], scored["gallery_dates"], step,
                                      names=[first["name"], "mean(" + ",".join(s["name"] for s in rest) + ")"])
    w = float(grid["weights"][0])
    weights = [w] + [(1.0 - w) / len(rest)] * len(rest)
    weights[-1] = 1.0 - sum(weights[:-1])  # exact simplex for validate_spec
    grid.pop("best_report", None)
    return {**fusion.validate_spec({"sources": candidate["sources"], "weights": weights}),
            "procedure": procedure, "grid": grid}


def evaluate_candidates(banks: dict, candidates: list[dict], step: float = 0.05) -> list[dict]:
    results = []
    for position, candidate in enumerate(candidates):
        spec = resolve_candidate(banks, candidate, step)
        result = score_spec(banks, spec)
        results.append({"name": candidate["name"], "position": position, "description": candidate.get("description"),
                        "spec": spec, "validation": result, "train_loo": train_loo_cross_day(banks, spec),
                        "source_count": len(spec["sources"]), "reference_only": bool(candidate.get("reference_only"))})
    return results


def selection_key(result: dict):
    loo = result["train_loo"]
    margin = (result["validation"]["margins"]["all"] or {}).get("min_standardized", -np.inf)
    return (-result["validation"]["cross_day_closed_set"]["correct"],
            -(loo["rank1"] if loo.get("defined") else -1.0), -margin, result["source_count"], result["position"])


def select_candidate(results: list[dict]) -> dict:
    ranked = sorted(results, key=selection_key)
    eligible = [r for r in ranked if not r.get("reference_only")]
    if not eligible:
        raise ValueError("Every candidate is reference_only; nothing can be selected")
    return {"selected": eligible[0]["name"], "ranking": [r["name"] for r in eligible],
            "reference_only": [r["name"] for r in ranked if r.get("reference_only")], "rule": list(SELECTION_RULE),
            "keys": {r["name"]: [float(k) for k in selection_key(r)] for r in ranked}}


def preregister(path: str | Path, candidates: list[dict], context: dict) -> dict:
    """Write the candidate list and rule before any comparison; an existing file must match exactly."""
    path = Path(path)
    body = {"candidates": candidates, "rule": list(SELECTION_RULE),
            "targets": {"closed_set": list(CLOSED_SET_TARGET), "cross_day": list(CROSS_DAY_TARGET)}}
    digest = canonical_sha(body)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("body_sha256") != digest or canonical_sha(existing["body"]) != digest:
            raise ValueError(f"{path} records different candidates/rule; keep it, or start a new FINAL_ROOT")
        return existing
    document = {"format": PREREGISTRATION_FORMAT, "created_utc": datetime.now(timezone.utc).isoformat(),
                "body": body, "body_sha256": digest, "context": context,
                "note": "Written before candidates were compared in notebook 05; validation only."}
    write_json(path, document)
    return document


# ------------------------------------------------------------------- sealed test
def _test_block(block: dict) -> dict:
    result = {"correct": int(block["rank1_correct"]), "n": int(block["probe_count"]), "rank1": block["rank1"],
              "macro_rank1": block["macro_rank1"],
              "ci95_wilson": fusion.wilson_interval(int(block["rank1_correct"]), int(block["probe_count"]))}
    result["cmc"] = {}
    for rank in ("1", "2", "3", "4", "5"):
        if rank in block.get("cmc", {}):
            correct = int(round(block["cmc"][rank] * block["probe_count"]))
            result["cmc"][rank] = {"correct": correct, "n": int(block["probe_count"]), "rate": block["cmc"][rank],
                                   "ci95_wilson": fusion.wilson_interval(correct, int(block["probe_count"]))}
    return result


def headline(report: dict) -> dict:
    """The four advisor numbers with k/n and Wilson 95% CI."""
    cross, closed = _test_block(report["cross_day_closed_set"]), _test_block(report["closed_set"])
    return {"cross_day_micro_rank1": {k: cross[k] for k in ("correct", "n", "rank1", "ci95_wilson")},
            "cross_day_macro_rank1": cross["macro_rank1"],
            "closed_set_micro_rank1": {k: closed[k] for k in ("correct", "n", "rank1", "ci95_wilson")},
            "cmc_cross_day": cross["cmc"], "cmc_closed_set": closed["cmc"]}


def evaluate_locked_test_once(lock_path: str | Path, report_path: str | Path, bank_paths: dict,
                              force_retest: bool = False, retest_reason: str | None = None) -> dict:
    """fusion.evaluate_test_once (lock + run-once) plus locked candidate ablations in the same sealed call."""
    lock = fusion.read_selection_lock(lock_path)
    banks = {name: load_bank(path) for name, path in bank_paths.items()}
    candidates = lock["spec"].get("ablation_candidates") or {}
    for name, candidate in candidates.items():  # check before the one-time call consumes the seal
        for source in candidate["sources"]:
            if source["name"] not in banks or bank_source_sha(banks[source["name"]]) != source["sha256"]:
                raise ValueError(f"Ablation {name}: bank {source['name']} missing or from another model")
    report = fusion.evaluate_test_once(lock_path, report_path, banks, force_retest, retest_reason,
                                       include_ablation=True)
    ablation = {}
    for name, candidate in candidates.items():
        single = fusion.evaluate_spec(banks, {"sources": candidate["sources"], "weights": candidate["weights"]},
                                      "test", _allow_test=True)
        ablation[name] = {"closed_set": _test_block(single["closed_set"]),
                          "cross_day_closed_set": _test_block(single["cross_day_closed_set"])}
    report["candidate_ablation"] = ablation
    report["headline"] = headline(report)
    report["headline_candidate"] = lock["spec"].get("candidate_name")
    write_json(report_path, report)
    return report
