"""Angular-margin logits for identity classification on training identities."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def validate_arcface_parameters(scale: float, margin: float) -> tuple[float, float]:
    scale, margin = float(scale), float(margin)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("arcface_scale must be finite and positive")
    if not math.isfinite(margin) or not 0 <= margin < math.pi / 2:
        raise ValueError("arcface_margin must be finite and in [0, pi/2) radians")
    return scale, margin


def arcface_logits(cosine: torch.Tensor, targets: torch.Tensor,
                   scale: float = 64.0, margin: float = 0.5) -> torch.Tensor:
    """Apply the additive angular margin to each row's true training class.

    Below cos(pi - margin), the usual linear fallback keeps the target score
    decreasing as its angle grows. Non-target scores remain scaled cosines.
    Compute in float32, even inside AMP, and protect sqrt's endpoint gradient.
    """
    scale, margin = validate_arcface_parameters(scale, margin)
    if cosine.ndim != 2 or not cosine.is_floating_point() or cosine.shape[1] < 1:
        raise ValueError("cosine must be a floating N x C matrix")
    if targets.ndim != 1 or len(targets) != len(cosine) or targets.dtype != torch.long:
        raise ValueError("targets must be a long vector with one training label per row")
    if targets.device != cosine.device:
        raise ValueError("targets and cosine must be on the same device")
    if bool(((targets < 0) | (targets >= cosine.shape[1])).any()):
        raise ValueError("targets must index training classes in [0, C)")
    with torch.amp.autocast(device_type=cosine.device.type, enabled=False):
        cosine = cosine.float().clamp(-1.0, 1.0)
        if margin == 0:
            return cosine * scale
        indices = targets[:, None]
        target_cosine = cosine.gather(1, indices)
        sine = (1.0 - target_cosine.square()).clamp_min(torch.finfo(torch.float32).eps).sqrt()
        phi = target_cosine * math.cos(margin) - sine * math.sin(margin)
        threshold = math.cos(math.pi - margin)
        fallback = target_cosine - math.sin(math.pi - margin) * margin
        phi = torch.where(target_cosine > threshold, phi, fallback)
        return cosine.scatter(1, indices, phi) * scale


def _metric_inputs(embeddings: torch.Tensor, labels: torch.Tensor,
                   positive_mask=None, allow_empty=False):
    if embeddings.ndim != 2 or not embeddings.is_floating_point() or len(embeddings) < 2:
        raise ValueError("embeddings must be a floating N x D matrix with N >= 2")
    if labels.ndim != 1 or len(labels) != len(embeddings) or labels.dtype != torch.long:
        raise ValueError("labels must be a long vector with one label per embedding")
    if labels.device != embeddings.device or bool((labels < 0).any()):
        raise ValueError("labels must be nonnegative and on the embedding device")
    if not bool(torch.isfinite(embeddings).all()) or bool((embeddings.float().norm(dim=1) < 1e-8).any()):
        raise ValueError("embeddings must be finite and have nonzero norm")
    unit = F.normalize(embeddings.float(), dim=1, eps=1e-8)
    same = labels[:, None] == labels[None, :]
    positive = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    if positive_mask is not None:
        if (positive_mask.shape != positive.shape or positive_mask.dtype != torch.bool
                or positive_mask.device != labels.device):
            raise ValueError("positive_mask must be a same-device Boolean N x N matrix")
        positive = positive & positive_mask
    negative = ~same
    valid = positive.any(1) & negative.any(1)
    if not bool(valid.any()) and not allow_empty:
        raise ValueError("Metric loss needs an anchor with a distinct positive and a negative")
    return unit, positive, negative, valid


def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor,
                            margin: float = 0.2, *, positive_mask=None,
                            allow_empty=False) -> tuple[torch.Tensor, dict]:
    """Batch-hard triplets on unit vectors, using squared Euclidean distance.

    Average over all valid anchors, including already satisfied triplets.
    No self positives; incomplete anchors are excluded and counted explicitly.
    """
    if isinstance(margin, bool) or not math.isfinite(float(margin)) or margin <= 0:
        raise ValueError("triplet_margin must be finite and positive")
    with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
        unit, positive, negative, valid = _metric_inputs(embeddings, labels, positive_mask, allow_empty)
        if not bool(valid.any()):
            return unit.sum() * 0, {"valid_anchor_count": 0, "excluded_anchor_count": len(labels),
                "nonzero_triplet_count": 0, "mean_positive_distance": 0., "mean_negative_distance": 0.}
        distances = (2.0 - 2.0 * (unit @ unit.T)).clamp(0.0, 4.0)
        hardest_positive = distances.masked_fill(~positive, -torch.inf).max(1).values[valid]
        hardest_negative = distances.masked_fill(~negative, torch.inf).min(1).values[valid]
        per_anchor = F.relu(hardest_positive - hardest_negative + float(margin))
        loss = per_anchor.mean()
    stats = {"valid_anchor_count": int(valid.sum()), "excluded_anchor_count": int((~valid).sum()),
             "nonzero_triplet_count": int((per_anchor.detach() > 0).sum()),
             "mean_positive_distance": float(hardest_positive.detach().mean()),
             "mean_negative_distance": float(hardest_negative.detach().mean())}
    return loss, stats


def supervised_contrastive_loss(embeddings: torch.Tensor, labels: torch.Tensor,
                                temperature: float = 0.07, *, positive_mask=None,
                                allow_empty=False) -> tuple[torch.Tensor, dict]:
    """SupCon on distinct samples: mean log probability of all same-ID positives.

    This variant uses the existing retrieval embedding and original sessions;
    it does not add augmented views, a projection head, or a memory queue.
    """
    if isinstance(temperature, bool) or not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("supcon_temperature must be finite and positive")
    with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
        unit, positive, negative, valid = _metric_inputs(embeddings, labels, positive_mask, allow_empty)
        if not bool(valid.any()):
            return unit.sum() * 0, {"valid_anchor_count": 0, "excluded_anchor_count": len(labels),
                "positive_pair_count": 0, "negative_pair_count": 0,
                "mean_positive_count": 0., "mean_negative_count": 0.}
        scores = (unit @ unit.T) / float(temperature)
        # Same-ID samples excluded by the date mask are neutral, never negatives.
        denominator = torch.logsumexp(scores.masked_fill(~(positive | negative), -torch.inf), dim=1)
        denominator = torch.where(valid, denominator, torch.zeros_like(denominator))
        log_probability = scores - denominator[:, None]
        positive_count = positive.sum(1)
        positive_log_probability = torch.where(positive, log_probability, 0.0).sum(1)
        loss = -(positive_log_probability[valid] / positive_count[valid]).mean()
    stats = {"valid_anchor_count": int(valid.sum()), "excluded_anchor_count": int((~valid).sum()),
             "positive_pair_count": int(positive[valid].sum()),
             "negative_pair_count": int(negative[valid].sum()),
             "mean_positive_count": float(positive_count[valid].float().mean()),
             "mean_negative_count": float(negative.sum(1)[valid].float().mean())}
    return loss, stats


def hybrid_identity_loss(embeddings, labels, logits, *, metric_type, weight,
                         margin=.2, temperature=.07, positive_mask=None):
    """ArcFace classification on every row plus metric loss on valid anchors.

    Incomplete anchors (including single-session identities) still receive the
    classification objective and may serve as different-ID negatives. A zero
    weight is an exact classification control. No augmented views or queue.
    """
    if metric_type not in {"triplet", "supcon"}:
        raise ValueError("metric_type must be triplet or supcon")
    if isinstance(weight, bool) or not math.isfinite(float(weight)) or weight < 0:
        raise ValueError("metric loss weight must be finite and nonnegative")
    with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
        classification = F.cross_entropy(logits.float(), labels)
        if weight == 0:
            metric, stats = embeddings.float().sum() * 0, {"metric_skipped_batches": 1}
        elif metric_type == "triplet":
            metric, stats = batch_hard_triplet_loss(embeddings, labels, margin,
                positive_mask=positive_mask, allow_empty=True)
        else:
            metric, stats = supervised_contrastive_loss(embeddings, labels, temperature,
                positive_mask=positive_mask, allow_empty=True)
        total = classification if weight == 0 else classification + float(weight) * metric
    stats.update(mean_classification_loss=float(classification.detach()),
                 mean_metric_loss=float(metric.detach()),
                 mean_weighted_metric_loss=float(weight * metric.detach()),
                 mean_metric_weight=float(weight))
    return total, stats
