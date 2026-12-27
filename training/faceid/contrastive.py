"""Contrastive identity learning: P x K two-view batches, triplet + SupCon, XBM, FR guidance.

Every training identity participates, including single-session identities whose
K slots repeat one session; repeated slots receive different augmentation seeds
(faceid.augment.SeededBatchSampler), so they act as SimCLR-style positive views.
With negative_only_slots > 0 single-session identities instead appear once per
batch and never anchor: they serve only as negatives for the other identities.
A frozen face-recognition teacher (embeddings precomputed per train session) is
optional: it ranks hard negative identities for the sampler and supplies a
relational distillation target. The retrieval embedding stays the student's own.
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Sampler

CONTRASTIVE_DEFAULTS = {
    "pk_identities": 8, "pk_slots": 4, "negative_only_slots": 0, "prefer_cross_day": True,
    "triplet_weight": 1.0, "triplet_margin": 0.2,
    "supcon_weight": 1.0, "supcon_temperature": 0.1,
    "pairwise_weight": 0.0, "pairwise_margin": 0.5,
    "memory_size": 0, "memory_start_epoch": 0,
    "hard_identity_fraction": 0.0, "teacher_neighbors": 10, "expression_spread_p": 0.0,
    "distill_weight": 0.0, "distill_temperature": 0.1, "embedding_distill_weight": 0.0,
    # Capture periods (C1V4R2, 2026-12-03): sessions dated on/after the boundary form the second period.
    # prefer_cross_period alternates an identity's K slots between periods (when it has both), and
    # cross_period_repeat puts such identities that many times into each anchor cycle.
    "cross_period_boundary": None, "prefer_cross_period": False, "cross_period_repeat": 1,
}


def resolve_contrastive(value: dict | None, has_teacher: bool = False) -> dict:
    params = dict(CONTRASTIVE_DEFAULTS)
    unknown = set(value or {}) - set(params)
    if unknown:
        raise ValueError(f"Unknown contrastive keys: {sorted(unknown)}")
    params.update(value or {})
    for key in ("pk_identities", "pk_slots", "negative_only_slots", "memory_size", "memory_start_epoch", "teacher_neighbors"):
        if isinstance(params[key], bool) or not isinstance(params[key], int) or params[key] < 0:
            raise ValueError(f"contrastive.{key} must be a nonnegative integer")
    if params["pk_identities"] < 2 or params["pk_slots"] < 2:
        raise ValueError("contrastive needs pk_identities >= 2 and pk_slots >= 2")
    for key in ("triplet_weight", "supcon_weight", "pairwise_weight", "distill_weight", "embedding_distill_weight",
                "hard_identity_fraction", "expression_spread_p"):
        value = float(params[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"contrastive.{key} must be finite and nonnegative")
        params[key] = value
    for key in ("triplet_margin", "supcon_temperature", "pairwise_margin", "distill_temperature"):
        value = float(params[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"contrastive.{key} must be finite and positive")
        params[key] = value
    if params["hard_identity_fraction"] > 1 or params["expression_spread_p"] > 1:
        raise ValueError("contrastive.hard_identity_fraction and expression_spread_p must be <= 1")
    if params["triplet_weight"] + params["supcon_weight"] + params["pairwise_weight"] + params["distill_weight"] + params["embedding_distill_weight"] == 0:
        raise ValueError("At least one contrastive loss weight must be positive")
    if params["negative_only_slots"] > 0 and params["hard_identity_fraction"] > 0:
        raise ValueError("contrastive.negative_only_slots does not support FR-guided hard identities")
    needs_teacher = params["hard_identity_fraction"] > 0 or uses_teacher_targets(params)
    if needs_teacher and not has_teacher:
        raise ValueError("FR-guided mining or distillation requires contrastive_teacher_path")
    if not isinstance(params["prefer_cross_day"], bool):
        raise ValueError("contrastive.prefer_cross_day must be a boolean")
    if not isinstance(params["prefer_cross_period"], bool):
        raise ValueError("contrastive.prefer_cross_period must be a boolean")
    repeat = params["cross_period_repeat"]
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError("contrastive.cross_period_repeat must be an integer >= 1")
    boundary = params["cross_period_boundary"]
    if boundary is not None:
        if not isinstance(boundary, str):
            raise ValueError("contrastive.cross_period_boundary must be null or an ISO date string")
        date.fromisoformat(boundary)
    elif params["prefer_cross_period"] or repeat > 1:
        raise ValueError("prefer_cross_period and cross_period_repeat need contrastive.cross_period_boundary")
    return params


def uses_teacher_targets(params: dict) -> bool:
    return params["distill_weight"] > 0 or params["embedding_distill_weight"] > 0


def load_teacher(path, rows) -> torch.Tensor:
    """Unit teacher embeddings aligned to manifest rows by (id, session)."""
    with np.load(path, allow_pickle=False) as bank:
        ids, sessions = bank["train_ids"].astype(str), bank["train_sessions"].astype(str)
        vectors = bank["train_emb"].astype(np.float32)
    lookup = {(i, s): position for position, (i, s) in enumerate(zip(ids, sessions))}
    missing = [(row["id"], row["session"]) for row in rows if (row["id"], row["session"]) not in lookup]
    if missing:
        raise ValueError(f"{len(missing)} train sessions lack teacher embeddings, e.g. {missing[0]}")
    order = np.array([lookup[(row["id"], row["session"])] for row in rows])
    teacher = torch.from_numpy(vectors[order])
    if not torch.isfinite(teacher).all():
        raise ValueError("Teacher embeddings must be finite")
    return F.normalize(teacher, dim=1, eps=1e-8)


EXPRESSION_SPREAD_MIN = 0.5  # identities whose sessions differ less than this in expression keep the date order


def load_expression_scores(path) -> dict[tuple[str, str], float]:
    """Per-session expression score (0 neutral, 1 = train p90 mouth opening / p95 mouth width)."""
    import csv
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return {(row["id"], row["session"]): float(row["expression"]) for row in csv.DictReader(stream)}


def teacher_neighbors(teacher: torch.Tensor, rows, k: int) -> dict[str, list[str]]:
    """For each identity, the k other identities whose teacher centroids are most similar."""
    identities = sorted({row["id"] for row in rows})
    position = {identity: column for column, identity in enumerate(identities)}
    columns = torch.tensor([position[row["id"]] for row in rows])
    centroids = torch.zeros(len(identities), teacher.shape[1]).index_add_(0, columns, teacher)
    centroids = F.normalize(centroids, dim=1, eps=1e-8)
    similarity = centroids @ centroids.T
    similarity.fill_diagonal_(-math.inf)
    k = min(k, len(identities) - 1)
    nearest = similarity.topk(k, dim=1).indices.tolist()
    return {identity: [identities[j] for j in nearest[i]] for i, identity in enumerate(identities)}


class ContrastivePKSampler(Sampler):
    """P identities x K slots per batch; every identity, every session reachable.

    Anchor identities follow a shuffled cycle, so each epoch visits all identities
    evenly. With teacher neighbours, a fraction of the P identities are FR-nearest
    neighbours of anchors already in the batch (hard negatives). Within an identity,
    K slots take distinct sessions round-robin across capture dates (cross-day
    positives first) and repeat sessions only when the identity has fewer than K.
    With expression scores, an identity whose sessions span neutral and expressive
    faces gets, with probability expression_spread_p, one of its two most neutral and
    one of its two most expressive sessions in the first slots (expression positives).
    With negative_only_slots, the P x K identities are those with at least two sessions
    and every batch adds that many distinct single-session identities, one image each.
    """

    def __init__(self, rows, identities_per_batch: int, slots_per_identity: int,
                 batches_per_epoch: int, seed: int, *, prefer_cross_day: bool = True,
                 neighbors: dict[str, list[str]] | None = None, hard_fraction: float = 0.0,
                 expression: dict[tuple[str, str], float] | None = None, expression_spread_p: float = 0.0,
                 negative_only_slots: int = 0, cross_period_boundary: str | None = None,
                 prefer_cross_period: bool = False, cross_period_repeat: int = 1):
        rows = list(rows)
        groups = {}
        for index, row in enumerate(rows):
            groups.setdefault(row["id"], []).append(index)
        self.negative_only_slots, self.single_rows = negative_only_slots, []
        if negative_only_slots > 0:
            self.single_rows = sorted(indices[0] for indices in groups.values() if len(indices) == 1)
            groups = {identity: indices for identity, indices in groups.items() if len(indices) > 1}
            if len(self.single_rows) < negative_only_slots:
                raise ValueError("Contrastive sampler needs at least negative_only_slots single-session identities")
        if len(groups) < identities_per_batch:
            raise ValueError("Contrastive sampler needs at least P training identities")
        if batches_per_epoch < 1:
            raise ValueError("batches_per_epoch must be >= 1")
        self.identities = sorted(groups)
        self.groups = groups
        self.dates = {identity: [rows[i].get("capture_date") or rows[i]["session"][:10] for i in groups[identity]]
                      for identity in self.identities}
        if prefer_cross_day:
            for values in self.dates.values():
                for value in values:
                    date.fromisoformat(value)
        self.p, self.k = identities_per_batch, slots_per_identity
        self.batches_per_epoch, self.seed, self.epoch = batches_per_epoch, int(seed), 0
        self.prefer_cross_day, self.neighbors = prefer_cross_day, neighbors
        self.hard_count = int(round(hard_fraction * identities_per_batch)) if neighbors else 0
        if (prefer_cross_period or cross_period_repeat > 1) and cross_period_boundary is None:
            raise ValueError("prefer_cross_period and cross_period_repeat need cross_period_boundary")
        self.prefer_cross_period, self.cross_period_repeat = bool(prefer_cross_period), int(cross_period_repeat)
        self.periods, self.multi_period = {}, []
        if cross_period_boundary is not None:
            boundary = date.fromisoformat(cross_period_boundary)
            self.periods = {identity: [int(date.fromisoformat(value) >= boundary) for value in self.dates[identity]]
                            for identity in self.identities}
            self.multi_period = [identity for identity in self.identities if len(set(self.periods[identity])) == 2]
        self.expression_spread_p, self.expression = float(expression_spread_p), {}
        if self.expression_spread_p > 0:
            if expression is None:
                raise ValueError("expression_spread_p needs expression scores")
            missing = [(r["id"], r["session"]) for r in rows if (r["id"], r["session"]) not in expression]
            if missing:
                raise ValueError(f"{len(missing)} train sessions lack expression scores, e.g. {missing[0]}")
            for identity in self.identities:
                scores = [expression[(rows[i]["id"], rows[i]["session"])] for i in groups[identity]]
                if max(scores) - min(scores) >= EXPRESSION_SPREAD_MIN:
                    self.expression[identity] = scores

    def set_epoch(self, epoch: int):
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __len__(self):
        return self.batches_per_epoch

    def _slots(self, identity: str, generator: torch.Generator) -> list[int]:
        indices = self.groups[identity]
        order = torch.randperm(len(indices), generator=generator).tolist()
        if self.prefer_cross_day:
            by_date = {}
            for position in order:
                by_date.setdefault(self.dates[identity][position], []).append(indices[position])
            buckets = [by_date[key] for key in sorted(by_date, key=lambda _: int(torch.randint(1 << 30, (1,), generator=generator)))]
            ranked = [bucket[level] for level in range(max(map(len, buckets))) for bucket in buckets if level < len(bucket)]
        else:
            ranked = [indices[position] for position in order]
        if self.prefer_cross_period and identity in self.periods and len(set(self.periods[identity])) == 2:
            # Alternate periods (keeping the cross-day order inside each), starting with the first-ranked
            # session's period: with K >= 2 every such identity contributes cross-period positive pairs.
            period_of = dict(zip(indices, self.periods[identity]))
            first = period_of[ranked[0]]
            lists = [[i for i in ranked if period_of[i] == first], [i for i in ranked if period_of[i] != first]]
            ranked = [lists[side][level] for level in range(max(map(len, lists))) for side in (0, 1)
                      if level < len(lists[side])]
        scores = self.expression.get(identity)
        # Drawn only for identities with an expression spread, so runs without it keep their batches.
        if scores is not None and float(torch.rand(1, generator=generator)) < self.expression_spread_p:
            by_score = [indices[i] for i in sorted(range(len(indices)), key=lambda i: scores[i])]
            pair = [by_score[int(torch.randint(2, (1,), generator=generator))],
                    by_score[-1 - int(torch.randint(2, (1,), generator=generator))]]
            ranked = pair + [index for index in ranked if index not in pair]
        return [ranked[slot % len(ranked)] for slot in range(self.k)]

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * 1000003 + self.epoch)
        cycle, single_cycle = [], []
        # Identities with both capture periods appear cross_period_repeat times per anchor cycle.
        pool = self.identities + self.multi_period * (self.cross_period_repeat - 1)
        for _ in range(len(self)):
            chosen = []
            while len(chosen) < self.p - self.hard_count:
                if not cycle:
                    cycle = [pool[i] for i in torch.randperm(len(pool), generator=generator).tolist()]
                identity = cycle.pop()
                if identity not in chosen:
                    chosen.append(identity)
            anchors = list(chosen)
            while len(chosen) < self.p:
                source = anchors[int(torch.randint(len(anchors), (1,), generator=generator))]
                options = [n for n in self.neighbors[source] if n not in chosen]
                if not options:
                    options = [n for n in self.identities if n not in chosen]
                chosen.append(options[int(torch.randint(min(len(options), 3), (1,), generator=generator))])
            batch = [index for identity in chosen for index in self._slots(identity, generator)]
            singles = []
            while len(singles) < self.negative_only_slots:
                if not single_cycle:
                    single_cycle = [self.single_rows[i] for i in torch.randperm(len(self.single_rows), generator=generator).tolist()]
                index = single_cycle.pop()
                if index not in singles:
                    singles.append(index)
            batch += singles
            yield [batch[i] for i in torch.randperm(len(batch), generator=generator).tolist()]


class CrossBatchMemory:
    """Ring buffer of detached student embeddings and labels (XBM, Wang et al. 2020)."""

    def __init__(self, size: int, dim: int, device):
        self.size = size
        self.embeddings = torch.zeros(size, dim, device=device)
        self.labels = torch.full((size,), -1, dtype=torch.long, device=device)
        self.pointer, self.filled = 0, 0

    def enqueue(self, embeddings: torch.Tensor, labels: torch.Tensor):
        if self.size == 0:
            return
        embeddings, labels = embeddings.detach().float()[-self.size:], labels.detach()[-self.size:]
        positions = (self.pointer + torch.arange(len(labels), device=labels.device)) % self.size
        self.embeddings[positions] = F.normalize(embeddings, dim=1, eps=1e-8)
        self.labels[positions] = labels
        self.pointer = int((self.pointer + len(labels)) % self.size)
        self.filled = min(self.size, self.filled + len(labels))

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        valid = self.labels[: self.size] >= 0
        return self.embeddings[valid], self.labels[valid]

    def state_dict(self) -> dict:
        return {"embeddings": self.embeddings.cpu(), "labels": self.labels.cpu(),
                "pointer": self.pointer, "filled": self.filled}

    def load_state_dict(self, state: dict):
        self.embeddings.copy_(state["embeddings"].to(self.embeddings.device))
        self.labels.copy_(state["labels"].to(self.labels.device))
        self.pointer, self.filled = int(state["pointer"]), int(state["filled"])


def contrastive_loss(embeddings: torch.Tensor, labels: torch.Tensor, params: dict, *,
                     memory: tuple[torch.Tensor, torch.Tensor] | None = None,
                     teacher: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """Weighted batch-hard triplet + SupCon + pairwise contrastive over batch (and memory keys) + relational KD.

    Anchors are batch rows. Keys are the batch plus optional memory. Positives are
    same-ID keys other than the anchor itself (repeated sessions are augmented
    views, hence valid positives). The teacher term matches the student's in-batch
    similarity distribution to the frozen teacher's (row-wise KL, no diagonal).
    """
    with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
        unit = F.normalize(embeddings.float(), dim=1, eps=1e-8)
        n = len(unit)
        keys, key_labels = unit, labels
        if memory is not None and len(memory[1]):
            keys = torch.cat([unit, memory[0].to(unit.device)])
            key_labels = torch.cat([labels, memory[1].to(labels.device)])
        cosine = unit @ keys.T
        self_mask = torch.zeros_like(cosine, dtype=torch.bool)
        self_mask[:, :n] = torch.eye(n, dtype=torch.bool, device=unit.device)
        same = labels[:, None] == key_labels[None, :]
        positive, negative = same & ~self_mask, ~same
        if params["negative_only_slots"] > 0:
            # A label seen once in the batch is a single-session identity: it never anchors, even
            # when the memory still holds an older embedding of the same image.
            positive[(labels[:, None] == labels[None, :]).sum(1) == 1] = False
        valid = positive.any(1) & negative.any(1)
        total = unit.sum() * 0
        stats = {"valid_anchor_count": int(valid.sum()), "memory_keys": int(len(keys) - n)}
        if params["triplet_weight"] > 0 and bool(valid.any()):
            distance = (2.0 - 2.0 * cosine).clamp(0.0, 4.0)
            hardest_positive = distance.masked_fill(~positive, -math.inf).max(1).values[valid]
            hardest_negative = distance.masked_fill(~negative, math.inf).min(1).values[valid]
            per_anchor = F.relu(hardest_positive - hardest_negative + params["triplet_margin"])
            triplet = per_anchor.mean()
            total = total + params["triplet_weight"] * triplet
            stats.update(triplet_loss=float(triplet.detach()),
                         active_triplet_fraction=float((per_anchor.detach() > 0).float().mean()),
                         mean_positive_distance=float(hardest_positive.detach().mean()),
                         mean_negative_distance=float(hardest_negative.detach().mean()))
        if params["supcon_weight"] > 0 and bool(valid.any()):
            logits = (cosine / params["supcon_temperature"]).masked_fill(self_mask, -math.inf)
            log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            mean_positive = torch.where(positive, log_probability, 0.0).sum(1) / positive.sum(1).clamp_min(1)
            supcon = -mean_positive[valid].mean()
            total = total + params["supcon_weight"] * supcon
            stats["supcon_loss"] = float(supcon.detach())
        if params["pairwise_weight"] > 0 and bool(valid.any()):
            # Contrastive loss on cosine similarity (form used by XBM, Wang et al. 2020): positives are pulled to 1,
            # negatives above the margin are pushed down. Averaging over active negatives keeps the push term from
            # being diluted by the easy memory keys.
            pull = torch.where(positive, 1.0 - cosine, 0.0).sum(1) / positive.sum(1).clamp_min(1)
            hinge = F.relu(cosine - params["pairwise_margin"]).masked_fill(~negative, 0.0)
            active = hinge.detach() > 0
            push = hinge.sum(1) / active.sum(1).clamp_min(1)
            pairwise = (pull + push)[valid].mean()
            total = total + params["pairwise_weight"] * pairwise
            stats.update(pairwise_loss=float(pairwise.detach()),
                         active_pairwise_negative_fraction=float((active.sum(1)[valid] > 0).float().mean()))
        if params["distill_weight"] > 0:
            if teacher is None or teacher.shape[0] != n:
                raise ValueError("Relational distillation needs one teacher embedding per batch row")
            target_unit = F.normalize(teacher.float().to(unit.device), dim=1, eps=1e-8)
            diagonal = torch.eye(n, dtype=torch.bool, device=unit.device)
            student = (unit @ unit.T / params["distill_temperature"]).masked_fill(diagonal, -math.inf)
            target = (target_unit @ target_unit.T / params["distill_temperature"]).masked_fill(diagonal, -math.inf)
            target_probability = target.softmax(dim=1)
            distill = (target_probability * (target.log_softmax(dim=1) - student.log_softmax(dim=1))
                       ).masked_fill(diagonal, 0.0).sum(1).mean()
            total = total + params["distill_weight"] * distill
            stats["distill_loss"] = float(distill.detach())
        if params["embedding_distill_weight"] > 0:
            # Direct feature distillation: the student's own retrieval embedding is pulled onto the
            # teacher embedding of the same (augmented) session; requires equal embedding widths.
            if teacher is None or teacher.shape != unit.shape:
                raise ValueError("Embedding distillation needs teacher embeddings with the student's shape")
            target_unit = F.normalize(teacher.float().to(unit.device), dim=1, eps=1e-8)
            embedding_distill = (1.0 - (unit * target_unit).sum(1)).mean()
            total = total + params["embedding_distill_weight"] * embedding_distill
            stats["embedding_distill_loss"] = float(embedding_distill.detach())
    return total, stats
