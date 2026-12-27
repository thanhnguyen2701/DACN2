"""Score-level fusion, cohort normalization, open-set calibration and test sealing.

Scoring path (shared by validation selection, the one-time test and the release
pipeline): embeddings -> optional flip-TTA mean -> optional train-mean centering
-> probe x template cosine -> optional cohort normalization (T/Z/S-norm against
train embeddings, never against other probes) -> max over each identity's
templates -> weighted sum over sources -> stable ranking as in evaluate.py.

Per-probe T-norm is monotone within a probe row, so it never changes a single
source's ranking; it only rescales sources before fusion. Z-norm (per gallery
template) can change rankings.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

from .evaluate import _unit, verification_metrics

NORMALIZATIONS = ("none", "tnorm", "znorm", "snorm")
DEFAULT_OBJECTIVE = "validation.cross_day_closed_set.rank1"
LOCK_FORMAT = "faceid_selection_lock_v1"
TEST_REPORT_FORMAT = "faceid_sealed_test_report_v1"


# ---------------------------------------------------------------- ranking metrics
def identity_scores(template_scores: np.ndarray, gallery_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    """Maximum template score per identity; columns are sorted identity IDs."""
    identities = sorted(set(gallery_ids))
    gallery_ids = np.asarray(gallery_ids)
    if template_scores.shape[1] != len(gallery_ids):
        raise ValueError("Template score columns differ from gallery ID count")
    return np.column_stack([template_scores[:, gallery_ids == identity].max(axis=1)
                            for identity in identities]), identities


def identification_from_scores(scores: np.ndarray, identities: list[str], probe_ids: list[str],
                               gallery_template_count: int | None = None) -> dict:
    """Same ranking statistics as evaluate.identification_metrics on an identity score matrix."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape != (len(probe_ids), len(identities)):
        raise ValueError("Score matrix must be probe x identity")
    if np.isnan(scores).any():
        raise ValueError("Score matrix contains NaN")
    columns = {identity: column for column, identity in enumerate(identities)}
    eligible = np.array([identity in columns and np.isfinite(scores[i, columns[identity]])
                         for i, identity in enumerate(probe_ids)], dtype=bool)
    if not eligible.any():
        return {"probe_count": 0, "identity_count": 0, "excluded_probe_count": len(probe_ids),
                "macro_rank1": None, "macro_rank5": None, "reason": "No genuine eligible pairs"}
    ranked = np.argsort(-scores[eligible], axis=1, kind="stable")
    true_columns = np.array([columns[identity] for identity, keep in zip(probe_ids, eligible) if keep])
    ranks = np.argmax(ranked == true_columns[:, None], axis=1) + 1
    effective_rank5 = min(5, len(identities))
    eligible_ids = np.asarray(probe_ids)[eligible]
    probe_identities = sorted(set(eligible_ids))
    macro_rank1 = float(np.mean([np.mean(ranks[eligible_ids == identity] == 1) for identity in probe_identities]))
    macro_rank5 = float(np.mean([np.mean(ranks[eligible_ids == identity] <= effective_rank5)
                                 for identity in probe_identities]))
    cmc = {str(rank): float(np.mean(ranks <= rank)) for rank in range(1, min(20, len(identities)) + 1)}
    top_scores = scores[eligible].max(axis=1)
    top_ties = ((scores[eligible] == top_scores[:, None]).sum(axis=1) > 1).sum()
    return {"probe_count": int(eligible.sum()), "identity_count": len(probe_identities),
            "excluded_probe_count": int((~eligible).sum()),
            "gallery_identity_count": len(identities),
            "gallery_template_count": int(gallery_template_count or len(identities)),
            "rank1": float(np.mean(ranks == 1)), "rank5": float(np.mean(ranks <= effective_rank5)),
            "rank1_correct": int((ranks == 1).sum()),
            "macro_rank1": macro_rank1, "macro_rank5": macro_rank5,
            "macro_averaging": "mean per-identity accuracy over identities with eligible probes; each identity has equal weight",
            "rank5_effective_k": effective_rank5, "cmc": cmc,
            "mean_correct_identity_rank": float(ranks.mean()), "top_score_tie_count": int(top_ties),
            "matching": "fused identity score matrix; stable ID tie order", "threshold_used": False}


def gallery_date_map(gallery_ids: list[str], gallery_dates: list[str]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for identity, day in zip(gallery_ids, gallery_dates, strict=True):
        result.setdefault(identity, set()).add(day)
    return result


def cross_day_mask(probe_ids: list[str], probe_dates: list[str], gallery_dates: dict) -> np.ndarray:
    """Probe capture date differs from every same-ID gallery date (evaluate.py rule)."""
    return np.array([day not in gallery_dates[identity] for identity, day in zip(probe_ids, probe_dates, strict=True)],
                    dtype=bool)


def evaluate_scores(score_matrix: np.ndarray, identities: list[str], probe_ids: list[str],
                    probe_dates: list[str], gallery_dates: dict, include_verification: bool = False,
                    gallery_template_count: int | None = None) -> dict:
    """closed_set + cross_day_closed_set on a probe x identity matrix (full gallery kept)."""
    if not set(probe_ids) <= set(identities):
        raise ValueError("Closed-set probes require every identity in gallery")
    crossday = cross_day_mask(probe_ids, probe_dates, gallery_dates)
    score_matrix = np.asarray(score_matrix, dtype=np.float64)
    result = {"closed_set": identification_from_scores(score_matrix, identities, probe_ids, gallery_template_count)}
    metric = identification_from_scores(score_matrix[crossday], identities,
                                         [i for i, keep in zip(probe_ids, crossday) if keep], gallery_template_count)
    metric["excluded_probe_count"] = int((~crossday).sum())
    metric["probe_selection"] = "capture date differs from all same-ID gallery dates; full gallery retained"
    result["cross_day_closed_set"] = metric
    if include_verification:
        genuine = np.asarray(probe_ids)[:, None] == np.asarray(identities)[None, :]
        result["verification"] = verification_metrics(score_matrix, genuine)
        result["cross_day_verification"] = verification_metrics(score_matrix[crossday], genuine[crossday])
        result["verification_unit"] = "probe x identity fused score (max over templates)"
    return result


def metric_value(report: dict, objective: str = DEFAULT_OBJECTIVE) -> float:
    parts = objective.split(".")
    if parts[0] in {"validation", "test"}:
        parts = parts[1:]
    value = report
    for part in parts:
        value = value[part]
    if value is None or not math.isfinite(value):
        raise ValueError(f"Objective {objective} is undefined")
    return float(value)


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total <= 0:
        return None
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [max(0.0, centre - half), min(1.0, centre + half)]


# ------------------------------------------------------------ per-source scoring
def _assert_split_allowed(split: str, allow_test: bool):
    if split.startswith("test") and not allow_test:
        raise PermissionError("Test splits are sealed; only evaluate_test_once may score them")


def transform_embeddings(emb: np.ndarray, emb_flip: np.ndarray | None, flip_tta: bool,
                         mean: np.ndarray | None) -> np.ndarray:
    """Flip-TTA mean then train-mean centering; returns float64 unit rows."""
    vectors = _unit(emb)
    if flip_tta:
        if emb_flip is None:
            raise ValueError("flip_tta requested but the bank has no flip embeddings")
        vectors = _unit(vectors + _unit(emb_flip))
    if mean is not None:
        vectors = _unit(vectors - np.asarray(mean, dtype=np.float64)[None])
    return vectors


def cohort_stats(embeddings: np.ndarray, cohort: np.ndarray, top_k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std of each row's cosine to the impostor cohort (optionally its top-k)."""
    scores = _unit(embeddings) @ _unit(cohort).T
    if top_k:
        k = min(int(top_k), scores.shape[1])
        scores = -np.sort(-scores, axis=1)[:, :k]
    return scores.mean(axis=1), np.maximum(scores.std(axis=1), 1e-6)


def normalize_scores(scores: np.ndarray, mode: str, probe_stats=None, gallery_stats=None) -> np.ndarray:
    """T-norm: per probe; Z-norm: per gallery template; S-norm: their average."""
    if mode not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
    if mode == "none":
        return scores
    t = z = None
    if mode in {"tnorm", "snorm"}:
        t = (scores - probe_stats[0][:, None]) / probe_stats[1][:, None]
    if mode in {"znorm", "snorm"}:
        z = (scores - gallery_stats[0][None]) / gallery_stats[1][None]
    return t if mode == "tnorm" else z if mode == "znorm" else 0.5 * (t + z)


def validate_source_spec(source: dict) -> dict:
    source = {"flip_tta": False, "center": False, "normalization": "none", "cohort_top_k": None, **source}
    if not source.get("name"):
        raise ValueError("Each fusion source needs a name")
    for key in ("flip_tta", "center"):
        if not isinstance(source[key], bool):
            raise ValueError(f"{key} must be a JSON boolean")
    if source["normalization"] not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
    top_k = source["cohort_top_k"]
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise ValueError("cohort_top_k must be null or a positive integer")
    return source


def source_state(bank: dict, source: dict) -> dict:
    """Fit centering mean and cohort from the bank's train split (train IDs only)."""
    source = validate_source_spec(source)
    needs_train = source["center"] or source["normalization"] != "none"
    state = {**source, "mean": None, "cohort": None}
    if not needs_train:
        return state
    if "train" not in bank["splits"]:
        raise ValueError(f"{source['name']}: centering/cohort normalization needs the bank's train split")
    train = bank["splits"]["train"]
    raw = transform_embeddings(train["emb"], train.get("emb_flip"), source["flip_tta"], None)
    if source["center"]:
        state["mean"] = raw.mean(axis=0)
    if source["normalization"] != "none":
        state["cohort"] = transform_embeddings(train["emb"], train.get("emb_flip"), source["flip_tta"], state["mean"])
    return state


def state_identity_scores(probe: np.ndarray, gallery: np.ndarray, gallery_ids: list[str],
                          state: dict) -> tuple[np.ndarray, list[str]]:
    """Normalized template cosine on transformed embeddings, then max per identity."""
    scores = probe @ gallery.T
    probe_stats = gallery_stats = None
    if state["normalization"] in {"tnorm", "snorm"}:
        probe_stats = cohort_stats(probe, state["cohort"], state["cohort_top_k"])
    if state["normalization"] in {"znorm", "snorm"}:
        gallery_stats = cohort_stats(gallery, state["cohort"], state["cohort_top_k"])
    return identity_scores(normalize_scores(scores, state["normalization"], probe_stats, gallery_stats), gallery_ids)


def _split(bank: dict, split: str, order: list[tuple[str, str]] | None = None) -> dict:
    record = bank["splits"][split]
    keys = list(zip(record["ids"], record["sessions"]))
    if order is None or order == keys:
        return record
    index = {key: position for position, key in enumerate(keys)}
    if set(index) != set(order):
        raise ValueError(f"Banks disagree on the {split} identity/session rows")
    take = np.array([index[key] for key in order])
    return {"emb": record["emb"][take], "emb_flip": None if record.get("emb_flip") is None else record["emb_flip"][take],
            "ids": [record["ids"][i] for i in take], "sessions": [record["sessions"][i] for i in take],
            "dates": [record["dates"][i] for i in take]}


def score_sources(banks: dict[str, dict], sources: list[dict], gallery_split: str, probe_split: str,
                  _allow_test: bool = False) -> dict:
    """Per-source identity score matrices on aligned rows of two splits."""
    _assert_split_allowed(gallery_split, _allow_test)
    _assert_split_allowed(probe_split, _allow_test)
    if not sources:
        raise ValueError("At least one fusion source is required")
    first = banks[sources[0]["name"]]
    gallery0, probe0 = first["splits"][gallery_split], first["splits"][probe_split]
    gallery_order = list(zip(gallery0["ids"], gallery0["sessions"]))
    probe_order = list(zip(probe0["ids"], probe0["sessions"]))
    if set(gallery_order) & set(probe_order):
        raise ValueError("Gallery and probe contain the same identity/session")
    per_source, identities = {}, None
    for source in sources:
        bank = banks[source["name"]]
        state = source_state(bank, source)
        gallery, probe = _split(bank, gallery_split, gallery_order), _split(bank, probe_split, probe_order)
        g = transform_embeddings(gallery["emb"], gallery.get("emb_flip"), state["flip_tta"], state["mean"])
        p = transform_embeddings(probe["emb"], probe.get("emb_flip"), state["flip_tta"], state["mean"])
        matrix, names = state_identity_scores(p, g, gallery["ids"], state)
        if identities is not None and names != identities:
            raise ValueError("Sources disagree on gallery identities")
        identities, per_source[source["name"]] = names, matrix
    return {"per_source": per_source, "identities": identities,
            "probe_ids": probe0["ids"], "probe_dates": probe0["dates"], "probe_sessions": probe0["sessions"],
            "gallery_dates": gallery_date_map(gallery0["ids"], gallery0["dates"]),
            "gallery_template_count": len(gallery_order)}


def fuse_scores(matrices: list[np.ndarray], weights: list[float]) -> np.ndarray:
    if len(matrices) != len(weights) or not matrices:
        raise ValueError("One weight per score matrix is required")
    if any(w < 0 or not math.isfinite(w) for w in weights) or abs(sum(weights) - 1) > 1e-9:
        raise ValueError("Fusion weights must be finite, nonnegative and sum to 1")
    shapes = {matrix.shape for matrix in matrices}
    if len(shapes) != 1:
        raise ValueError("Fused score matrices must share a shape")
    if len(matrices) == 1:
        return np.asarray(matrices[0], dtype=np.float64)
    return sum(float(w) * np.asarray(m, dtype=np.float64) for w, m in zip(weights, matrices))


def validate_spec(spec: dict) -> dict:
    sources = [validate_source_spec(source) for source in spec.get("sources", [])]
    if not sources or len({s["name"] for s in sources}) != len(sources):
        raise ValueError("Fusion spec needs uniquely named sources")
    weights = [float(w) for w in spec.get("weights", [1.0 / len(sources)] * len(sources))]
    fuse_scores([np.zeros((1, 1))] * len(weights), weights)  # validates weights
    if len(weights) != len(sources):
        raise ValueError("Fusion spec needs one weight per source")
    return {**spec, "sources": sources, "weights": weights}


def evaluate_spec(banks: dict[str, dict], spec: dict, split_prefix: str = "validation",
                  include_verification: bool = False, _allow_test: bool = False) -> dict:
    """Fused metrics for ``<prefix>_gallery`` vs ``<prefix>_probe`` under one spec."""
    spec = validate_spec(spec)
    scored = score_sources(banks, spec["sources"], f"{split_prefix}_gallery", f"{split_prefix}_probe", _allow_test)
    fused = fuse_scores([scored["per_source"][s["name"]] for s in spec["sources"]], spec["weights"])
    report = evaluate_scores(fused, scored["identities"], scored["probe_ids"], scored["probe_dates"],
                             scored["gallery_dates"], include_verification, scored["gallery_template_count"])
    return {**report, "split": split_prefix, "fusion": {"sources": spec["sources"], "weights": spec["weights"]}}


# ------------------------------------------------------------------ weight search
def _simplex(units: int, parts: int):
    """All nonnegative integer vectors of length ``parts`` summing to ``units``."""
    for bars in combinations(range(units + parts - 1), parts - 1):
        edges = (-1, *bars, units + parts - 1)
        yield tuple(edges[i + 1] - edges[i] - 1 for i in range(parts))


def grid_search_weights(matrices: list[np.ndarray], identities: list[str], probe_ids: list[str],
                        probe_dates: list[str], gallery_dates: dict, step: float = 0.05,
                        objective: str = DEFAULT_OBJECTIVE, names: list[str] | None = None,
                        top: int = 10) -> dict:
    """Exhaustive simplex grid; ties go to the weights closest (L2) to equal weighting."""
    units = round(1 / step)
    if units < 1 or abs(units * step - 1) > 1e-9:
        raise ValueError("step must divide 1 exactly (e.g. 0.05)")
    parts = len(matrices)
    if parts < 1:
        raise ValueError("At least one score matrix is required")
    results = []
    for point in _simplex(units, parts):
        weights = [u / units for u in point]
        report = evaluate_scores(fuse_scores(matrices, weights), identities, probe_ids, probe_dates, gallery_dates)
        # Integer distance to the equal-weight point avoids float tie noise.
        distance = sum((u * parts - units) ** 2 for u in point)
        results.append((metric_value(report, objective), distance, point, weights, report))
    results.sort(key=lambda item: (-item[0], item[1], [-u for u in item[2]]))
    best_value = results[0][0]
    tied = [item for item in results if item[0] == best_value]
    best = results[0]
    return {"weights": best[3], "names": names, "objective": objective, "value": best_value,
            "step": step, "candidates_evaluated": len(results), "tied_at_best": len(tied),
            "tie_break": "closest L2 distance to equal weights, then larger earlier weights",
            "best_report": best[4],
            "top": [{"weights": item[3], "value": item[0],
                     "closed_set_rank1": item[4]["closed_set"]["rank1"]} for item in results[:top]]}


# -------------------------------------------------------------- open-set (val only)
def leave_one_identity_out_open_set(score_matrix: np.ndarray, identities: list[str], probe_ids: list[str],
                                    probe_dates: list[str] | None = None, gallery_dates: dict | None = None,
                                    fpir_targets=(0.01, 0.02, 0.05, 0.1)) -> dict:
    """Simulate unknown persons: each probe is a non-mated search with its own ID removed.

    Mated searches use the full gallery (success = correct top-1 at or above the
    threshold). Thresholds are chosen on these validation scores only.
    """
    scores = np.asarray(score_matrix, dtype=np.float64)
    columns = {identity: column for column, identity in enumerate(identities)}
    own = np.array([columns[identity] for identity in probe_ids])
    rows = np.arange(len(probe_ids))
    top = scores.argmax(axis=1)
    mated_score, mated_correct = scores[rows, top], top == own
    masked = scores.copy()
    masked[rows, own] = -np.inf
    nonmated = masked.max(axis=1)
    crossday = (cross_day_mask(probe_ids, probe_dates, gallery_dates)
                if probe_dates is not None and gallery_dates is not None else None)
    total = len(nonmated)
    ordered = np.sort(nonmated)[::-1]

    def point(threshold: float) -> dict:
        accepted = mated_correct & (mated_score >= threshold)
        result = {"threshold": float(threshold), "fpir": float(np.mean(nonmated >= threshold)),
                  "false_positive_searches": int((nonmated >= threshold).sum()),
                  "fnir": float(1 - accepted.mean())}
        if crossday is not None and crossday.any():
            result["cross_day_fnir"] = float(1 - accepted[crossday].mean())
        return result

    operating = {}
    for target in fpir_targets:
        allowed = int(math.floor(target * total + 1e-9))
        threshold = float(np.nextafter(ordered[allowed], np.inf)) if allowed < total else float(ordered[-1])
        operating[str(target)] = {**point(threshold), "target_fpir": target,
                                  "fpir_resolution": 1 / total, "target_resolved": bool(target >= 1 / total)}
    candidates = np.unique(np.r_[nonmated, mated_score])
    curve = [point(t) for t in candidates[:: max(1, len(candidates) // 200)]]
    return {"mated_searches": int(total), "nonmated_searches": int(total),
            "closed_set_rank1": float(mated_correct.mean()), "operating_points": operating,
            "curve": curve, "protocol": "leave-one-identity-out: non-mated = probe vs gallery without its "
                                         "own identity; mated = full gallery; scores = fused identity scores",
            "calibrated_on": "validation"}


def verification_from_scores(score_matrix: np.ndarray, identities: list[str], probe_ids: list[str]) -> dict:
    genuine = np.asarray(probe_ids)[:, None] == np.asarray(identities)[None, :]
    return verification_metrics(score_matrix, genuine)


# ------------------------------------------------------------------ sealing / lock
def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def write_selection_lock(path: str | Path, spec: dict) -> dict:
    """Freeze the validation-selected fusion spec; existing locks are immutable."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Selection lock {path} already exists; locks are immutable")
    spec = validate_spec(spec)
    for source in spec["sources"]:
        if not source.get("sha256"):
            raise ValueError(f"Locked source {source['name']} needs the checkpoint/ONNX sha256")
    lock = {"lock_format": LOCK_FORMAT, "created_utc": datetime.now(timezone.utc).isoformat(),
            "spec": spec, "spec_sha256": hashlib.sha256(_canonical(spec).encode()).hexdigest(),
            "test_policy": "test evaluated once by evaluate_test_once after this lock"}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(lock, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    return lock


def read_selection_lock(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise PermissionError(f"No selection lock at {path}; test evaluation is sealed")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("lock_format") != LOCK_FORMAT:
        raise ValueError("Unsupported selection lock format")
    if hashlib.sha256(_canonical(lock["spec"]).encode()).hexdigest() != lock["spec_sha256"]:
        raise ValueError("Selection lock spec was modified after locking")
    return lock


def _append_jsonl(path: Path, event: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")


def evaluate_test_once(lock_path: str | Path, report_path: str | Path, banks: dict[str, dict | str | Path],
                       force_retest: bool = False, retest_reason: str | None = None,
                       include_ablation: bool = True) -> dict:
    """The only code path that scores test splits: requires a lock, runs once."""
    from .embedding_bank import bank_source_sha, load_bank
    lock = read_selection_lock(lock_path)
    report_path = Path(report_path)
    audit = report_path.with_name("test_access_log.jsonl")
    now = datetime.now(timezone.utc).isoformat()
    if report_path.exists():
        if not force_retest:
            raise FileExistsError(f"Test report {report_path} exists; the sealed test runs only once")
        if not (retest_reason or "").strip():
            raise ValueError("FORCE_RETEST requires a logged reason")
        superseded = report_path.with_name(f"{report_path.stem}.superseded-{now.replace(':', '')}{report_path.suffix}")
        shutil.move(str(report_path), superseded)
        _append_jsonl(audit, {"event": "forced_retest", "utc": now, "reason": retest_reason.strip(),
                              "superseded": str(superseded)})
    spec = lock["spec"]
    loaded = {name: load_bank(value) if isinstance(value, (str, Path)) else value for name, value in banks.items()}
    for source in spec["sources"]:
        bank = loaded.get(source["name"])
        if bank is None:
            raise ValueError(f"Missing bank for locked source {source['name']}")
        if bank_source_sha(bank) != source["sha256"]:
            raise ValueError(f"Bank for {source['name']} was produced by a different model than locked")
        if not {"test_gallery", "test_probe"} <= set(bank["splits"]):
            raise ValueError(f"Bank for {source['name']} lacks test splits")
    _append_jsonl(audit, {"event": "test_evaluation", "utc": now, "lock": str(lock_path),
                          "lock_spec_sha256": lock["spec_sha256"]})
    report = evaluate_spec(loaded, spec, "test", include_verification=True, _allow_test=True)
    for key in ("closed_set", "cross_day_closed_set"):
        block = report[key]
        if block.get("probe_count"):
            block["rank1_ci95_wilson"] = wilson_interval(block["rank1_correct"], block["probe_count"])
    if include_ablation and len(spec["sources"]) > 1:
        report["ablation"] = {}
        for source in spec["sources"]:
            single = evaluate_spec(loaded, {"sources": [source], "weights": [1.0]}, "test", _allow_test=True)
            report["ablation"][source["name"]] = {key: {k: single[key][k] for k in
                                                        ("rank1", "rank1_correct", "probe_count", "macro_rank1", "rank5")}
                                                  for key in ("closed_set", "cross_day_closed_set")}
    report.update({"report_format": TEST_REPORT_FORMAT, "created_utc": now, "lock_path": str(lock_path),
                   "lock_spec_sha256": lock["spec_sha256"], "forced_retest": bool(force_retest),
                   "retest_reason": retest_reason if force_retest else None,
                   "bank_meta": {name: loaded[name]["meta"] for name in (s["name"] for s in spec["sources"])}})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(report_path)
    return report
