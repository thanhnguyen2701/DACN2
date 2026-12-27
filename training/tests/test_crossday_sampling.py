"""Sampling policies preserve legacy batches and make class/date weights explicit."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import unittest

import torch

from faceid.sampling import IdentityBalancedBatchSampler, PKBatchSampler


def rows_for(identity, counts):
    return [{"id": identity, "session": f"{day}_{session}", "capture_date": day}
            for day, count in counts for session in range(count)]


class IdentityBalancedSamplingTests(unittest.TestCase):
    def setUp(self):
        self.rows = (rows_for("singleton", [("2020-01-01", 1)])
                     + rows_for("many", [("2020-01-01", 20), ("2020-01-02", 1)])
                     + rows_for("third", [("2020-01-01", 2)]))

    def test_identities_balanced_despite_unequal_session_counts(self):
        sampler = IdentityBalancedBatchSampler(self.rows, 2, 1500, 19)
        batches = list(sampler)
        counts = Counter(self.rows[index]["id"] for batch in batches for index in batch)
        self.assertEqual(sum(counts.values()), 3000)
        self.assertTrue(all(900 < count < 1100 for count in counts.values()), counts)
        self.assertTrue(all(len({self.rows[index]["id"] for index in batch}) == 2 for batch in batches))

    def test_date_balancing_is_optional_and_not_session_count_weighted(self):
        rows = rows_for("one", [("2020-01-01", 30), ("2020-01-02", 1)])
        plain = IdentityBalancedBatchSampler(rows, 1, 1200, 4)
        balanced = IdentityBalancedBatchSampler(rows, 1, 1200, 4, balance_capture_dates=True)
        rare_date_count = lambda sampler: sum(rows[batch[0]]["capture_date"] == "2020-01-02"
                                              for batch in sampler)
        self.assertLess(rare_date_count(plain), 100)
        self.assertTrue(500 < rare_date_count(balanced) < 700)

    def test_small_identity_pool_exhausts_unique_sessions_before_repetition(self):
        rows = rows_for("single", [("2020-01-01", 1)]) + rows_for("multiple", [("2020-01-01", 5)])
        sampler = IdentityBalancedBatchSampler(rows, 6, 12, 9)
        self.assertTrue(all(len(set(batch)) == 6 for batch in sampler))
        repeated = IdentityBalancedBatchSampler(rows, 8, 2, 9)
        self.assertTrue(all(len(batch) == 8 and set(batch) == set(range(6)) for batch in repeated))

    def test_epoch_resume_reproducible_and_global_rng_unchanged(self):
        for policy in (False, True):
            sampler = IdentityBalancedBatchSampler(self.rows, 2, 8, 11, balance_capture_dates=policy)
            state = torch.get_rng_state().clone()
            epoch0 = list(sampler)
            self.assertEqual(epoch0, list(sampler))
            sampler.set_epoch(7)
            epoch7 = list(sampler)
            self.assertNotEqual(epoch0, epoch7)
            restored = IdentityBalancedBatchSampler(self.rows, 2, 8, 11, balance_capture_dates=policy)
            restored.set_epoch(7)
            self.assertEqual(epoch7, list(restored))
            torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)

    def test_invalid_pools_and_options_fail_early(self):
        for rows, kwargs in (([], {}), (self.rows + [self.rows[0]], {}),
                             ([{"id": "x", "session": "s"}], {"balance_capture_dates": True}),
                             (self.rows, {"balance_capture_dates": 1})):
            with self.subTest(rows=rows, kwargs=kwargs), self.assertRaises(ValueError):
                IdentityBalancedBatchSampler(rows, 2, 3, 1, **kwargs)
        for batch_size, batches in ((0, 1), (1, 0), (True, 1), (1, 1.5)):
            with self.assertRaises(ValueError):
                IdentityBalancedBatchSampler(self.rows, batch_size, batches, 1)


class CrossDayPKSamplingTests(unittest.TestCase):
    def setUp(self):
        self.rows = (rows_for("a", [("2020-01-01", 5), ("2020-01-02", 1)])
                     + rows_for("b", [("2020-02-01", 3), ("2020-02-02", 1), ("2020-02-03", 1)])
                     + rows_for("c", [("2020-03-01", 4)]))

    def test_cross_day_pairs_when_available_and_distinct_session_fallback(self):
        sampler = PKBatchSampler(self.rows, 3, 2, 30, 31, prefer_cross_day=True)
        for batch in sampler:
            self.assertEqual(len(set(batch)), 6)
            for identity in ("a", "b", "c"):
                chosen = [self.rows[index] for index in batch if self.rows[index]["id"] == identity]
                self.assertEqual(len(chosen), 2)
                self.assertEqual(len({row["capture_date"] for row in chosen}), 1 if identity == "c" else 2)

    def test_k_larger_than_dates_covers_dates_then_distinct_sessions(self):
        sampler = PKBatchSampler(self.rows, 3, 4, 10, 12, prefer_cross_day=True)
        for batch in sampler:
            self.assertEqual(len(set(batch)), 12)
            for identity, expected_dates in (("a", 2), ("b", 3), ("c", 1)):
                chosen = [self.rows[index] for index in batch if self.rows[index]["id"] == identity]
                self.assertEqual(len(chosen), 4)
                self.assertEqual(len({row["capture_date"] for row in chosen}), expected_dates)

    def test_legacy_batches_have_fixed_digest_without_capture_dates(self):
        rows = [{"id": str(identity), "session": str(session)}
                for identity in range(4) for session in range(3)]
        sampler = PKBatchSampler(rows, 3, 2, 5, 37)
        digest = hashlib.sha256()
        for batch in sampler:
            digest.update((json.dumps(batch, separators=(",", ":")) + "\n").encode())
        self.assertEqual(digest.hexdigest(), "d7f6e19c2ffe677838edb665a39069df6724f6be246c34879b6b4113bdc4a5a9")
        self.assertEqual(list(sampler), list(PKBatchSampler(rows, 3, 2, 5, 37, prefer_cross_day=False)))

    def test_cross_day_epoch_resume_and_global_rng_isolation(self):
        sampler = PKBatchSampler(self.rows, 2, 2, 8, 33, prefer_cross_day=True)
        state = torch.get_rng_state().clone()
        epoch0 = list(sampler)
        sampler.set_epoch(6)
        epoch6 = list(sampler)
        restored = PKBatchSampler(self.rows, 2, 2, 8, 33, prefer_cross_day=True)
        restored.set_epoch(6)
        self.assertNotEqual(epoch0, epoch6)
        self.assertEqual(epoch6, list(sampler))
        self.assertEqual(epoch6, list(restored))
        torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)

    def test_missing_or_invalid_dates_rejected_only_when_enabled(self):
        for value in (None, "", "2020-02-30", "20200101", "2020-01-01 12:00"):
            rows = [dict(row) for row in self.rows]
            rows[0]["capture_date"] = value
            self.assertEqual(len(list(PKBatchSampler(rows, 2, 2, 1, 2))), 1)
            with self.assertRaisesRegex(ValueError, "capture_date"):
                PKBatchSampler(rows, 2, 2, 1, 2, prefer_cross_day=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            PKBatchSampler(self.rows, 2, 2, 1, 2, prefer_cross_day=1)


if __name__ == "__main__":
    unittest.main()
