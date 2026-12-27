"""Scoring on the protocol v5 test: Rank-1/Rank-5, CMC and ROC AUC (as on the reference split) plus ours.

The reference split is scored by Rank-1/Rank-5 (CMC) over all 288 probes against the 68 one-shot galleries and a cosine ROC
AUC. This thesis also reports the 157 cross-day probes, EER and TAR@FAR. Everything comes from
``faceid.evaluate.evaluate_embeddings``; this module only adds intervals, the McNemar test and a flat summary.
"""
from __future__ import annotations

import math

import numpy as np

from faceid.evaluate import evaluate_embeddings

SUMMARY_FIELDS = ("rank1_all", "rank5_all", "correct_all", "probes_all", "rank1_cross_day", "rank5_cross_day",
                  "correct_cross_day", "probes_cross_day", "auc", "eer", "tar_far_1e-2", "tar_far_1e-3")


def wilson_interval(correct: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    if total <= 0:
        return float("nan"), float("nan")
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial McNemar p-value on the discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def rank1_hits(gallery, gallery_rows, probe, probe_rows) -> np.ndarray:
    """Per-probe Rank-1 correctness (identity score = max cosine over the identity's gallery templates)."""
    g = gallery / np.linalg.norm(gallery, axis=1, keepdims=True)
    p = probe / np.linalg.norm(probe, axis=1, keepdims=True)
    gid = np.array([r["id"] for r in gallery_rows])
    identities = sorted(set(gid))
    scores = p @ g.T
    per_identity = np.column_stack([scores[:, gid == i].max(axis=1) for i in identities])
    predicted = np.array(identities)[per_identity.argmax(axis=1)]
    return predicted == np.array([r["id"] for r in probe_rows])


def score_v5(gallery, gallery_rows, probe, probe_rows) -> dict:
    """Full report (CMC, ROC without the curve points) and a flat summary for tables."""
    result = evaluate_embeddings(np.asarray(gallery, np.float64), gallery_rows, np.asarray(probe, np.float64),
                                 probe_rows, include_verification=True)
    roc = result["verification"].pop("roc")
    result["cross_day_verification"].pop("roc", None)
    closed, cross = result["closed_set"], result["cross_day_closed_set"]
    correct_all = round(closed["rank1"] * closed["probe_count"])
    correct_cross = round(cross["rank1"] * cross["probe_count"])
    far = result["verification"]["tar_at_far"]
    summary = {"rank1_all": closed["rank1"], "rank5_all": closed["rank5"], "correct_all": correct_all,
               "probes_all": closed["probe_count"], "rank1_all_ci95": wilson_interval(correct_all, closed["probe_count"]),
               "rank1_cross_day": cross["rank1"], "rank5_cross_day": cross["rank5"], "correct_cross_day": correct_cross,
               "probes_cross_day": cross["probe_count"],
               "rank1_cross_day_ci95": wilson_interval(correct_cross, cross["probe_count"]),
               "auc": result["verification"]["auc"], "eer": result["verification"]["eer_interpolated"],
               "tar_far_1e-2": far["0.01"]["tar"], "tar_far_1e-3": far["0.001"]["tar"],
               "cmc_all": closed["cmc"], "cmc_cross_day": cross["cmc"]}
    # A coarse ROC (<= 200 points) for plotting; the full curve has one point per distinct score.
    step = max(1, len(roc["far"]) // 200)
    result["roc_coarse"] = {"far": roc["far"][::step] + [roc["far"][-1]], "tar": roc["tar"][::step] + [roc["tar"][-1]]}
    return {"summary": summary, "report": result,
            "hits_all": rank1_hits(gallery, gallery_rows, probe, probe_rows).tolist()}


def compare_hits(hits_a, hits_b) -> dict:
    a, b = np.asarray(hits_a, bool), np.asarray(hits_b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return {"only_a": only_a, "only_b": only_b, "both": int((a & b).sum()), "neither": int((~a & ~b).sum()),
            "mcnemar_exact_p": mcnemar_exact(only_a, only_b)}


def balanced_accuracy(predicted, labels) -> float:
    predicted, labels = np.asarray(predicted), np.asarray(labels)
    recalls = [float(np.mean(predicted[labels == value] == value)) for value in np.unique(labels)]
    return float(np.mean(recalls))
