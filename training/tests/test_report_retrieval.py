"""report_retrieval: validation-only reading, manifest guard, retrieval/leakage bookkeeping."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import report_retrieval as rr


def _bank(path: Path, test: bool = True):
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 8))
    arrays = {"meta": np.array("{}")}
    layout = {"train": [("t1", "s1"), ("t1", "s2"), ("t2", "s3"), ("t2", "s4")],
              "validation_gallery": [("a", "g1"), ("b", "g2"), ("c", "g3")],
              "validation_probe": [("a", "p1"), ("b", "p2"), ("c", "p3"), ("a", "p4")]}
    if test:
        layout["test_probe"] = [("z", "x1")]
    for split, rows in layout.items():
        index = {"a": 0, "b": 1, "c": 2}
        emb = np.stack([centers[index.get(i, 0)] + 0.1 * rng.normal(size=8) for i, _ in rows])
        if split == "validation_probe":
            emb[1] = centers[2]  # probe of b looks like c: one Rank-1 error
        arrays.update({f"{split}_emb": emb, f"{split}_emb_flip": emb,
                       f"{split}_ids": np.array([i for i, _ in rows]),
                       f"{split}_sessions": np.array([s for _, s in rows]),
                       f"{split}_dates": np.array(["d0" if s in ("g1", "g2", "g3", "p4") else "d1" for _, s in rows])})
    np.savez(path, **arrays)


class ReportRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.bank = self.tmp / "bank.npz"
        _bank(self.bank)

    def test_never_reads_test(self):
        with self.assertRaises(ValueError):
            rr.load_split(self.bank, "test_probe")

    def test_scores_cross_day_and_errors(self):
        gallery = rr.load_split(self.bank, "validation_gallery")
        probe = rr.load_split(self.bank, "validation_probe")
        scored = rr.score_model(gallery, probe, top_k=3)
        self.assertEqual(scored["closed_set"]["probe_count"], 4)
        self.assertEqual(scored["cross_day"]["probe_count"], 3)  # p4 shares the gallery date
        self.assertAlmostEqual(scored["cross_day"]["rank1"], 2 / 3)
        wrong = [r for r in scored["retrieval"] if r["top"][0]["id"] != r["id"]]
        self.assertEqual([(r["id"], r["top"][0]["id"]) for r in wrong], [("b", "c")])
        self.assertEqual(scored["verification"]["genuine_pairs"], 4)

    def test_manifest_guard(self):
        probe = rr.load_split(self.bank, "validation_probe")
        rows = [{"id": i, "session": s} for i, s in zip(probe["ids"], probe["sessions"])]
        rr.check_against_manifest(probe, rows, "ok")
        with self.assertRaises(ValueError):
            rr.check_against_manifest(probe, rows[:-1], "missing")

    def test_balanced_logistic_separable(self):
        rng = np.random.default_rng(1)
        x = np.r_[rng.normal(-2, 1, (40, 4)), rng.normal(2, 1, (10, 4))]
        y = np.r_[np.zeros(40, int), np.ones(10, int)]
        self.assertGreater(rr.balanced_logistic(x, y, x, y), 0.9)


if __name__ == "__main__":
    unittest.main()
