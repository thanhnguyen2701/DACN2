"""Final-selection helpers: validation-only scoring, margins, train LOO, preregistered rule, sealed test."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from faceid import final_selection as fs
from faceid import fusion
from faceid.embedding_bank import bank_source_sha, save_bank


def synthetic_bank(name: str, kind: str, seed: int, noise: float = .6, dim: int = 12, flip: bool = True) -> dict:
    """Train/validation/test splits; identity centers shared across sources (same seed for centers)."""
    centers = np.random.default_rng(1234).normal(size=(40, dim))
    rng = np.random.default_rng(seed)
    layout = {"train": (range(0, 20), 4, 0), "validation_gallery": (range(20, 30), 1, 0),
              "validation_probe": (range(20, 30), 3, 1), "test_gallery": (range(30, 40), 1, 0),
              "test_probe": (range(30, 40), 3, 1)}
    splits = {}
    for split, (identities, per_id, offset) in layout.items():
        emb, ids, sessions, dates = [], [], [], []
        for identity in identities:
            for k in range(per_id):
                emb.append(centers[identity] + noise * rng.normal(size=dim))
                ids.append(f"{identity:03d}")
                sessions.append(f"{split[:1]}{offset}{k}")
                dates.append(f"2020-01-{1 + (k + offset) % 3:02d}")
        emb = np.asarray(emb)
        splits[split] = {"emb": fusion._unit(emb).astype(np.float32), "ids": ids, "sessions": sessions,
                         "dates": dates, "emb_flip": fusion._unit(emb + .1 * rng.normal(size=emb.shape)).astype(
                             np.float32) if flip else None}
    sha_key = "onnx_sha256" if kind == "fr_onnx" else "checkpoint_sha256"
    return {"meta": {"source_name": name, "kind": kind, sha_key: (name * 64)[:64]}, "splits": splits}


def banks() -> dict:
    return {"fr": synthetic_bank("fr", "fr_onnx", 1, .5), "m0": synthetic_bank("m0", "checkpoint", 2, .9),
            "m1": synthetic_bank("m1", "checkpoint", 3, .9)}


class FinalSelectionTests(unittest.TestCase):
    def test_validation_only_and_kn(self):
        data = banks()
        with self.assertRaises(PermissionError):
            fs.score_spec(data, {"sources": [{"name": "fr"}]}, prefix="test")
        result = fs.score_spec(data, {"sources": [{"name": "fr"}]})
        self.assertEqual(result["closed_set"]["n"], 30)
        self.assertEqual(result["closed_set"]["text"], f"{result['closed_set']['correct']}/30")
        self.assertEqual(result["cross_day_closed_set"]["n"], 20)  # offset dates: 2 of 3 probes differ from gallery

    def test_margin_stats(self):
        scores = np.array([[.9, .2, .1], [.3, .4, .35], [.1, .8, .2]])
        stats = fs.margin_stats(scores, ["a", "b", "c"], ["a", "b", "c"], np.array([True, False, True]))
        self.assertAlmostEqual(stats["all"]["min"], -.6)
        self.assertEqual(stats["all"]["negative_count"], 1)
        self.assertAlmostEqual(stats["cross_day"]["min"], -.6)
        self.assertAlmostEqual(stats["genuine_min"], .2)
        self.assertAlmostEqual(stats["best_impostor_max"], .8)
        pooled = np.array([.2, .1, .3, .35, .1, .8])
        self.assertAlmostEqual(stats["impostor_score_std"], pooled.std())

    def test_train_loo_matches_bruteforce_and_ignores_trained_sources(self):
        data = banks()
        self.assertFalse(fs.train_loo_cross_day(data, {"sources": [{"name": "m0"}]})["defined"])
        result = fs.train_loo_cross_day(data, {"sources": [{"name": "fr"}, {"name": "m0"}], "weights": [.3, .7]})
        self.assertEqual(result["sources"], ["fr"])
        self.assertEqual(result["excluded_sources"], ["m0"])
        train = data["fr"]["splits"]["train"]
        emb, ids, dates = fusion._unit(train["emb"]), train["ids"], train["dates"]
        identities, correct, total = sorted(set(ids)), 0, 0
        for i in range(len(ids)):
            best = {}
            for j in range(len(ids)):
                if j == i or (ids[j] == ids[i] and dates[j] == dates[i]):
                    continue
                best[ids[j]] = max(best.get(ids[j], -9), float(emb[i] @ emb[j]))
            if ids[i] not in best:
                continue
            total += 1
            correct += max(identities, key=lambda k: (best.get(k, -9), -identities.index(k))) == ids[i]
        self.assertEqual((result["rank1_correct"], result["probe_count"]), (correct, total))

    def test_grid_candidate_flat_weights_reproduce_two_level_fusion(self):
        data = banks()
        candidate = {"name": "fused", "procedure": "grid_first_vs_mean_rest",
                     "sources": [{"name": n, "normalization": "tnorm"} for n in ("fr", "m0", "m1")]}
        spec = fs.resolve_candidate(data, candidate)
        w = spec["grid"]["weights"][0]
        self.assertAlmostEqual(sum(spec["weights"]), 1.0, places=12)
        self.assertAlmostEqual(spec["weights"][1], (1 - w) / 2)
        scored = fusion.score_sources(data, spec["sources"], "validation_gallery", "validation_probe")
        two_level = w * scored["per_source"]["fr"] + (1 - w) * (scored["per_source"]["m0"] + scored["per_source"]["m1"]) / 2
        flat = fusion.fuse_scores([scored["per_source"][n] for n in ("fr", "m0", "m1")], spec["weights"])
        np.testing.assert_allclose(flat, two_level, atol=1e-12)
        self.assertEqual(fs.score_spec(data, spec)["cross_day_closed_set"]["correct"],
                         round(spec["grid"]["value"] * 20))

    def test_selection_rule_order(self):
        def result(name, cross, loo, margin, count, position):
            return {"name": name, "position": position, "source_count": count,
                    "validation": {"cross_day_closed_set": {"correct": cross},
                                   "margins": {"all": {"min_standardized": margin}}},
                    "train_loo": {"defined": loo is not None, "rank1": loo}}
        rows = [result("trained", 178, None, 9.0, 6, 0), result("fused", 178, .99, 2.0, 7, 1),
                result("fr", 178, .99, 2.0, 1, 2), result("worse", 177, 1.0, 9.0, 1, 3)]
        self.assertEqual(fs.select_candidate(rows)["ranking"], ["fr", "fused", "trained", "worse"])
        rows[1]["validation"]["margins"]["all"]["min_standardized"] = 3.0
        self.assertEqual(fs.select_candidate(rows)["selected"], "fused")

    def test_recommend_options_prefers_simpler_on_ties(self):
        rows = fs.ensemble_option_rows(banks(), ["m0", "m1"], "M")
        self.assertEqual(len(rows), 8)
        for row in rows:  # force a full tie
            row["cross_day_closed_set"]["correct"], row["closed_set"]["correct"] = 10, 20
        self.assertEqual(fs.recommend_options(rows)["options"], fs.TRAINED_OPTION_ORDER[0])

    def test_preregistration_is_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preregistration.json"
            candidates = [{"name": "fr", "procedure": "fixed", "sources": [{"name": "fr"}]}]
            first = fs.preregister(path, candidates, {"runtime": "x"})
            self.assertEqual(fs.preregister(path, candidates, {"runtime": "y"})["body_sha256"], first["body_sha256"])
            with self.assertRaises(ValueError):
                fs.preregister(path, candidates + [{"name": "m0", "procedure": "fixed", "sources": [{"name": "m0"}]}], {})

    def test_bank_status_registry_and_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank = synthetic_bank("fr", "fr_onnx", 1)
            path = save_bank(root / "fr.npz", bank["splits"], bank["meta"])
            self.assertEqual(fs.bank_status(path, bank["meta"]["onnx_sha256"], need_flip=True), (True, "complete"))
            self.assertFalse(fs.bank_status(path, "0" * 64)[0])
            self.assertEqual(fs.bank_status(root / "none.npz")[1], "missing")
            fs.update_registry(root / "sources.json", "fr", {"sha256": "a"})
            registry = fs.update_registry(root / "sources.json", "m0", {"sha256": "b"})
            self.assertEqual(sorted(registry["sources"]), ["fr", "m0"])
            (root / "validation_metrics.json").write_text(json.dumps({"checkpoint_sha256": "abc", "checkpoint_epoch": 3}))
            self.assertEqual(fs.reference_checkpoint(root)["sha256"], "abc")
            self.assertIsNone(fs.reference_checkpoint(root, "last.pt")["sha256"])
            (root / "x.pt").write_bytes(b"x")
            with self.assertRaises(ValueError):
                fs.verify_checkpoint(root / "x.pt", "0" * 64)

    def test_sealed_test_once_with_candidate_ablation(self):
        data = banks()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {name: save_bank(root / f"{name}.npz", bank["splits"], bank["meta"]) for name, bank in data.items()}
            sha = {name: bank_source_sha(bank) for name, bank in data.items()}
            lock, report = root / "selection_lock.json", root / "test_report.json"
            with self.assertRaises(PermissionError):
                fs.evaluate_locked_test_once(lock, report, paths)
            sources = [{"name": n, "sha256": sha[n], "normalization": "tnorm"} for n in ("fr", "m0")]
            trained = {"sources": [{"name": n, "sha256": sha[n]} for n in ("m0", "m1")], "weights": [.5, .5]}
            fusion.write_selection_lock(lock, {"sources": sources, "weights": [.6, .4], "candidate_name": "fused",
                                               "ablation_candidates": {"trained": trained}})
            bad = dict(paths, m1=paths["m0"])
            with self.assertRaises(ValueError):
                fs.evaluate_locked_test_once(lock, report, bad)
            self.assertFalse(report.exists())  # seal not consumed by the failed pre-check
            result = fs.evaluate_locked_test_once(lock, report, paths)
            expected = fusion.evaluate_spec(data, trained, "test", _allow_test=True)
            self.assertEqual(result["candidate_ablation"]["trained"]["cross_day_closed_set"]["correct"],
                             expected["cross_day_closed_set"]["rank1_correct"])
            head = result["headline"]["cross_day_micro_rank1"]
            self.assertEqual(head["n"], result["cross_day_closed_set"]["probe_count"])
            self.assertEqual(len(head["ci95_wilson"]), 2)
            self.assertEqual(sorted(result["headline"]["cmc_cross_day"]), ["1", "2", "3", "4", "5"])
            self.assertEqual(json.loads(report.read_text())["headline_candidate"], "fused")
            with self.assertRaises(FileExistsError):
                fs.evaluate_locked_test_once(lock, report, paths)


if __name__ == "__main__":
    unittest.main()
