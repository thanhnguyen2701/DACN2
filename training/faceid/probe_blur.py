"""Probe blur robustness: Gaussian-blur the raw maps of a probe session, keep the gallery clean.

The blur is applied to the stored NPY maps (before any model-specific preprocessing), so every
model sees the same degraded session through its own unchanged pipeline:

* albedo  : masked Gaussian (normalized convolution over pixels with a valid normal), so the
            zero background does not darken the face border;
* normals : decode n = 2x - 1, masked Gaussian on the vectors, renormalize to unit length,
            encode back to (n + 1) / 2. Invalid pixels keep their original (invalid) values, so
            the validity mask - and therefore the alignment - is unchanged.

sigma is given relative to the inter-ocular distance (IOD) of the session's landmarks, so the
same level means the same blur on the face whatever the crop size of the NPY
(IOD ~ 130 px raw, ~35 px in the ArcFace 112 frame, 67.2 px in the C1 224 frame).

Scoring takes a blurred-probe x clean-gallery cosine matrix S[p, x] = cos(blur(p), clean(x)).
Only validation sessions are used; nothing here reads test manifests.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import NORMAL_MAX_NORM, NORMAL_MIN_NORM

LEVELS = (0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.24)  # sigma / IOD
CONDITIONS = ("both", "albedo", "normal")  # which raw map of the probe is blurred


def inter_ocular(record: dict) -> float:
    """Eye-centre distance in NPY pixels from a faceid.landmarks record."""
    points = record.get("points") if record else None
    if points is None or record.get("status") != "ok":
        raise ValueError("Blur level is relative to the IOD and needs landmark points")
    points = np.asarray(points, np.float64)
    return float(np.linalg.norm(points[1] - points[0]))


def _kernel(sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(4.0 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).float()


def gaussian(values: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian of a C x H x W tensor, zero padding (used with a blurred mask)."""
    k = _kernel(sigma)
    r = (len(k) - 1) // 2
    c = values.shape[0]
    x = values[None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0)), k.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous(), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r)), k.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous(), groups=c)
    return x[0]


def masked_gaussian(values: torch.Tensor, mask: torch.Tensor, sigma: float) -> torch.Tensor:
    """Normalized convolution: sum_w(v * m) / sum_w(m) on valid pixels; others returned unchanged."""
    m = mask.float()[None]
    num = gaussian(torch.where(mask[None], values, 0.0), sigma)
    den = gaussian(m, sigma).clamp_min(1e-6)
    return torch.where(mask[None], num / den, values)


def blur_maps(normal: np.ndarray, albedo: np.ndarray, sigma_px: float,
              condition: str = "both") -> tuple[np.ndarray, np.ndarray]:
    """Blurred copies of the raw H x W x 3 normal (encoded (n+1)/2) and albedo maps."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if sigma_px <= 0:
        return normal, albedo
    enc = torch.from_numpy(np.array(normal, np.float32)).permute(2, 0, 1)
    vec = 2.0 * enc - 1.0
    length = torch.linalg.vector_norm(vec, dim=0)
    mask = (torch.isfinite(vec).all(0) & (enc >= -1e-5).all(0) & (enc <= 1 + 1e-5).all(0)
            & (length >= NORMAL_MIN_NORM) & (length <= NORMAL_MAX_NORM))
    out_normal, out_albedo = normal, albedo
    if condition in ("both", "normal"):
        unit = torch.where(mask[None], torch.nan_to_num(vec) / length.clamp_min(1e-8), 0.0)
        smooth = masked_gaussian(unit, mask, sigma_px)
        smooth = smooth / torch.linalg.vector_norm(smooth, dim=0, keepdim=True).clamp_min(1e-8)
        out = torch.where(mask[None], (smooth + 1.0) / 2.0, enc)
        out_normal = out.permute(1, 2, 0).numpy().astype(np.asarray(normal).dtype)
    if condition in ("both", "albedo"):
        col = torch.from_numpy(np.array(albedo, np.float32)).permute(2, 0, 1)
        col_mask = mask & torch.isfinite(col).all(0)
        out = masked_gaussian(torch.nan_to_num(col), col_mask, sigma_px)
        out = torch.where(col_mask[None], out, col)
        out_albedo = out.permute(1, 2, 0).numpy().astype(np.asarray(albedo).dtype)
    return out_normal, out_albedo


# ---------------------------------------------------------------- scoring (blurred probe vs clean gallery)

def fixed_gallery(S: np.ndarray, sessions: list, gallery: list[dict], probes: list[dict]) -> dict:
    """Protocol v2/v3: one clean gallery image per person, every probe (blurred) against all of them."""
    index = {k: i for i, k in enumerate(sessions)}
    g = np.array([index[(r["id"], r["session"])] for r in gallery])
    gids = np.array([r["id"] for r in gallery])
    gdate = {r["id"]: r["capture_date"] for r in gallery}
    res = {"cross_day": [0, 0], "all": [0, 0], "errors": []}
    for r in probes:
        scores = S[index[(r["id"], r["session"])], g]
        top = int(np.argmax(scores))
        ok = bool(gids[top] == r["id"])
        cross = r["capture_date"] != gdate[r["id"]]
        res["all"][0] += ok
        res["all"][1] += 1
        if cross:
            res["cross_day"][0] += ok
            res["cross_day"][1] += 1
        if not ok:
            res["errors"].append({"id": r["id"], "session": r["session"], "cross_day": bool(cross),
                                  "predicted": str(gids[top])})
    return res


def validation2(S: np.ndarray, ids: np.ndarray, dates: np.ndarray) -> dict:
    """Validation set 2 (every gallery assignment) with S[p, x] = cos(blurred probe p, clean session x).

    strict  : S[p, g] beats every session of every other identity (correct in all gallery configurations);
    expected: exact mean Rank-1 over gallery configurations (closed form, as tools.allpairs_validation).
    Also the mean genuine cosine and the mean best-impostor cosine over cross-day trials.
    """
    people = sorted(set(ids))
    members = {p: np.flatnonzero(ids == p) for p in people}
    strict, expected, weight, cross, genuine, impostor = [], [], [], [], [], []
    for i in people:
        others = {j: members[j] for j in people if j != i}
        for p in members[i]:
            row = S[p]
            worst = max(row[ix].max() for ix in others.values())
            for g in members[i]:
                if g == p:
                    continue
                s = row[g]
                frac = 1.0
                for ix in others.values():
                    frac *= (row[ix] < s).sum() / len(ix)
                strict.append(s > worst)
                expected.append(frac)
                weight.append(1.0 / len(members[i]))
                cross.append(dates[g] != dates[p])
                genuine.append(s)
                impostor.append(worst)
    strict, expected, weight, cross = map(np.asarray, (strict, expected, weight, cross))
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    return {"strict_cross_day": int(strict[cross].sum()), "cross_day_trials": int(cross.sum()),
            "strict_all": int(strict.sum()), "all_trials": int(len(strict)),
            "exact_mean_cross_day": float((weight * expected * cross).sum() / (weight * cross).sum()),
            "mean_genuine_cos_cross_day": float(genuine[cross].mean()),
            "mean_best_impostor_cos_cross_day": float(impostor[cross].mean())}


def score_all(S: np.ndarray, sessions: list, ids: np.ndarray, dates: np.ndarray, protocols: dict) -> dict:
    """{'v2': ..., 'v3': ..., 'validation2': ...} for one model / condition / level."""
    out = {name: fixed_gallery(S, sessions, p["validation_gallery"], p["validation_probe"])
           for name, p in protocols.items()}
    out["validation2"] = validation2(S, ids, dates)
    return out
