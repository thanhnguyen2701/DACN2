"""Reproducible identity-balanced batches and optional capture-date sampling."""
from __future__ import annotations

from datetime import date

import torch
from torch.utils.data import Sampler


def _capture_dates(rows):
    """Validate dates only when a date-aware policy explicitly requests them."""
    result = []
    for index, row in enumerate(rows):
        value = row.get("capture_date")
        if not isinstance(value, str):
            raise ValueError(f"Date-aware sampling needs an ISO capture_date for row {index}")
        try:
            parsed = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"Date-aware sampling needs an ISO capture_date for row {index}") from error
        if parsed.isoformat() != value:
            raise ValueError(f"Date-aware sampling needs YYYY-MM-DD capture_date for row {index}")
        result.append(value)
    return result


class IdentityBalancedBatchSampler(Sampler):
    """Sample identities uniformly without discarding single-session identities.

    When the batch fits the identity pool, every selected identity is distinct.
    Each selected identity contributes one uniformly sampled original session.
    Optional date balancing first draws a date uniformly, then a session on that
    date; it changes sampling weights and is therefore an explicit run setting.

    Small identity pools can require several rounds within a batch. Original
    sessions are not repeated until every available session has been used in
    that batch. Epoch length is a fixed number of full batches, so callers can
    preserve a chosen sample-presentation budget independently of class counts.
    """

    def __init__(self, rows, batch_size: int, batches_per_epoch: int, seed: int,
                 *, balance_capture_dates: bool = False):
        for name, value in (("batch_size", batch_size), ("batches_per_epoch", batches_per_epoch)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if not isinstance(balance_capture_dates, bool):
            raise ValueError("balance_capture_dates must be a boolean")
        rows = list(rows)
        groups, sessions = {}, set()
        for index, row in enumerate(rows):
            key = (row["id"], row["session"])
            if key in sessions:
                raise ValueError(f"Duplicate original session: {key}")
            sessions.add(key)
            groups.setdefault(row["id"], []).append(index)
        if not groups:
            raise ValueError("Identity-balanced sampling needs at least one training identity")
        self.groups = [groups[identity] for identity in sorted(groups)]
        self.capture_dates = _capture_dates(rows) if balance_capture_dates else None
        self.batch_size, self.batches_per_epoch = batch_size, batches_per_epoch
        self.seed, self.epoch = int(seed), 0

    def set_epoch(self, epoch: int):
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        for _ in range(len(self)):
            batch, available = [], {}
            while len(batch) < self.batch_size:
                eligible = [identity for identity in range(len(self.groups))
                            if identity not in available or available[identity]]
                if not eligible:
                    # Repetition is unavoidable only after exhausting all rows.
                    available.clear()
                    eligible = list(range(len(self.groups)))
                for position in torch.randperm(len(eligible), generator=generator).tolist():
                    identity = eligible[position]
                    indices = available.setdefault(identity, list(self.groups[identity]))
                    if self.capture_dates is None:
                        selected = int(torch.randint(len(indices), (1,), generator=generator))
                    else:
                        dates = sorted({self.capture_dates[index] for index in indices})
                        chosen_date = dates[int(torch.randint(len(dates), (1,), generator=generator))]
                        candidates = [position for position, index in enumerate(indices)
                                      if self.capture_dates[index] == chosen_date]
                        selected = candidates[int(torch.randint(len(candidates), (1,), generator=generator))]
                    batch.append(indices.pop(selected))
                    if len(batch) == self.batch_size:
                        break
            yield [batch[position] for position in torch.randperm(len(batch), generator=generator).tolist()]


class PKBatchSampler(Sampler):
    def __init__(self, rows, identities_per_batch: int, sessions_per_identity: int,
                 batches_per_epoch: int, seed: int, *, prefer_cross_day: bool = False):
        if not isinstance(prefer_cross_day, bool):
            raise ValueError("prefer_cross_day must be a boolean")
        rows = list(rows)
        for name, value, minimum in (("P", identities_per_batch, 2),
                                     ("K", sessions_per_identity, 2),
                                     ("batches_per_epoch", batches_per_epoch, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        groups, sessions = {}, set()
        for index, row in enumerate(rows):
            key = (row["id"], row["session"])
            if key in sessions:
                raise ValueError(f"Duplicate original session: {key}")
            sessions.add(key)
            groups.setdefault(row["id"], []).append(index)
        if len(groups) < identities_per_batch:
            raise ValueError("PK sampler needs at least P training identities")
        if any(len(indices) < sessions_per_identity for indices in groups.values()):
            raise ValueError("Every PK identity needs at least K distinct original sessions; use the multi-session manifest")
        self.groups = [groups[identity] for identity in sorted(groups)]
        self.date_groups = None
        if prefer_cross_day:
            capture_dates = _capture_dates(rows)
            self.date_groups = []
            for indices in self.groups:
                by_date = {}
                for index in indices:
                    by_date.setdefault(capture_dates[index], []).append(index)
                self.date_groups.append([by_date[value] for value in sorted(by_date)])
        self.p, self.k = identities_per_batch, sessions_per_identity
        self.batches_per_epoch, self.seed, self.epoch = batches_per_epoch, int(seed), 0

    def set_epoch(self, epoch: int):
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = int(epoch)

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        for _ in range(len(self)):
            batch = []
            for identity in torch.randperm(len(self.groups), generator=generator)[:self.p].tolist():
                indices = self.groups[identity]
                if self.date_groups is None:
                    # Keep the exact legacy RNG path when date awareness is off.
                    batch.extend(indices[position] for position in
                                 torch.randperm(len(indices), generator=generator)[:self.k].tolist())
                else:
                    dates = self.date_groups[identity]
                    selected = []
                    for position in torch.randperm(len(dates), generator=generator)[:self.k].tolist():
                        sessions = dates[position]
                        selected.append(sessions[int(torch.randint(len(sessions), (1,), generator=generator))])
                    if len(selected) < self.k:
                        chosen = set(selected)
                        remaining = [index for index in indices if index not in chosen]
                        selected.extend(remaining[position] for position in
                                        torch.randperm(len(remaining), generator=generator)[:self.k - len(selected)].tolist())
                    batch.extend(selected)
            yield [batch[position] for position in torch.randperm(len(batch), generator=generator).tolist()]


class CoveragePairBatchSampler(Sampler):
    """Visit every original session and append distinct-identity metric pairs.

    Batches are ordered: ``coverage_batch_size`` coverage rows followed by two
    rows for each of ``pair_identities`` identities. The coverage stream visits
    every original row once per epoch; only its final batch is padded, using
    already visited rows. Metric identities are disjoint from coverage identities
    and from one another. Original sessions never repeat within a batch.

    With ``prefer_cross_day=True``, multi-date identities take priority among
    the identities left after coverage exclusion. Their pairs always contain
    two dates. Remaining pair slots use distinct same-date sessions only when
    the available multi-date identity pool is too small. The public pool counts
    let callers report that possibility, and batch order permits exact auditing.

    The conservative capacity check requires C + P eligible identities, so any
    possible coverage shuffle has P disjoint pair identities. Changing the epoch
    length would break coverage and is rejected. All RNGs are local; coverage
    permutations and padding are independent of pair selection and date policy.
    """

    def __init__(self, rows, coverage_batch_size: int, pair_identities: int,
                 batches_per_epoch: int | None, seed: int,
                 *, prefer_cross_day: bool = True):
        for name, value in (("coverage_batch_size", coverage_batch_size),
                            ("pair_identities", pair_identities)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if not isinstance(prefer_cross_day, bool):
            raise ValueError("prefer_cross_day must be a boolean")
        rows = list(rows)
        groups, sessions = {}, set()
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or "id" not in row or "session" not in row:
                raise ValueError(f"Coverage-pair sampling needs id and session for row {index}")
            identity, session = row["id"], row["session"]
            if not isinstance(identity, str) or not identity.strip() or not isinstance(session, str) or not session.strip():
                raise ValueError(f"Coverage-pair sampling needs nonempty string id and session for row {index}")
            key = (identity, session)
            if key in sessions:
                raise ValueError(f"Duplicate original session: {key}")
            sessions.add(key)
            groups.setdefault(identity, []).append(index)
        if not rows:
            raise ValueError("Coverage-pair sampling needs at least one training session")
        if coverage_batch_size > len(rows):
            raise ValueError("coverage_batch_size cannot exceed the number of original sessions")
        expected_batches = (len(rows) + coverage_batch_size - 1) // coverage_batch_size
        if batches_per_epoch is not None:
            if isinstance(batches_per_epoch, bool) or not isinstance(batches_per_epoch, int) or batches_per_epoch != expected_batches:
                raise ValueError(f"batches_per_epoch must equal ceil(N / coverage_batch_size) = {expected_batches} to preserve full coverage")
        self.identities = sorted(groups)
        self.groups = [groups[identity] for identity in self.identities]
        self.row_identities = [row["id"] for row in rows]
        self.eligible_identities = [position for position, indices in enumerate(self.groups) if len(indices) >= 2]
        self.eligible_identity_count = len(self.eligible_identities)
        if self.eligible_identity_count < coverage_batch_size + pair_identities:
            raise ValueError("Coverage-pair sampling needs at least coverage_batch_size + pair_identities "
                             "identities with >= 2 distinct original sessions, to guarantee disjoint pairs for every coverage batch")
        self.capture_dates = _capture_dates(rows) if prefer_cross_day else None
        self.date_groups = None
        self.multiday_identities = []
        if prefer_cross_day:
            self.date_groups = []
            for position, indices in enumerate(self.groups):
                by_date = {}
                for index in indices:
                    by_date.setdefault(self.capture_dates[index], []).append(index)
                self.date_groups.append([by_date[value] for value in sorted(by_date)])
                if len(by_date) >= 2:
                    self.multiday_identities.append(position)
        self.multiday_identity_count = len(self.multiday_identities)
        self.coverage_batch_size, self.pair_identities = coverage_batch_size, pair_identities
        self.batch_size = coverage_batch_size + 2 * pair_identities
        self.batches_per_epoch = expected_batches
        self.seed, self.epoch, self.prefer_cross_day = seed, 0, prefer_cross_day

    def set_epoch(self, epoch: int):
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        coverage_generator = torch.Generator().manual_seed((self.seed + self.epoch) % 2**63)
        pair_generator = torch.Generator().manual_seed((self.seed + self.epoch + 1_000_003) % 2**63)
        coverage_order = torch.randperm(len(self.row_identities), generator=coverage_generator).tolist()
        multiday = set(self.multiday_identities)
        for start in range(0, len(coverage_order), self.coverage_batch_size):
            coverage = coverage_order[start:start + self.coverage_batch_size]
            if len(coverage) < self.coverage_batch_size:
                # Earlier coverage rows only: no unread row is duplicated or lost.
                visited = coverage_order[:start]
                needed = self.coverage_batch_size - len(coverage)
                coverage.extend(visited[position] for position in
                                torch.randperm(len(visited), generator=coverage_generator)[:needed].tolist())
            excluded = {self.row_identities[index] for index in coverage}
            available = [position for position in self.eligible_identities
                         if self.identities[position] not in excluded]
            preferred = [position for position in available if position in multiday]
            selected = []
            if self.prefer_cross_day:
                selected.extend(preferred[position] for position in
                                torch.randperm(len(preferred), generator=pair_generator)[:self.pair_identities].tolist())
            if len(selected) < self.pair_identities:
                used = set(selected)
                remaining = [position for position in available if position not in used]
                needed = self.pair_identities - len(selected)
                selected.extend(remaining[position] for position in
                                torch.randperm(len(remaining), generator=pair_generator)[:needed].tolist())
            batch = list(coverage)
            for identity in selected:
                indices = self.groups[identity]
                if self.prefer_cross_day and identity in multiday:
                    days = self.date_groups[identity]
                    for position in torch.randperm(len(days), generator=pair_generator)[:2].tolist():
                        sessions = days[position]
                        batch.append(sessions[int(torch.randint(len(sessions), (1,), generator=pair_generator))])
                else:
                    batch.extend(indices[position] for position in
                                 torch.randperm(len(indices), generator=pair_generator)[:2].tolist())
            yield batch
