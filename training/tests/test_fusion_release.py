"""Embedding banks, score fusion, open-set calibration, test sealing and release packaging."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

from faceid import fusion
from faceid.data import FaceDataset, PREPROCESS_VERSION
from faceid.embedding_bank import bank_rows, extract_checkpoint_bank, load_bank, save_bank, write_bank
from faceid.evaluate import evaluate_embeddings, extract_embeddings, load_checkpoint
from faceid.models import ARCHITECTURE_VERSION, build_model
from faceid.pipeline import FusionPipeline, package_release, sample_five_points, strip_checkpoint

COMPARED = ("probe_count", "identity_count", "excluded_probe_count", "gallery_identity_count",
            "gallery_template_count", "rank1", "rank5", "macro_rank1", "macro_rank5", "rank5_effective_k",
            "cmc", "mean_correct_identity_rank", "top_score_tie_count")
AXES = {"horizontal_channel": 2, "horizontal_sign": 1, "vertical_channel": 1, "vertical_sign": 1,
        "depth_channel": 0, "sessions_measured": 0, "agreement": 1.0, "evidence": {"synthetic": True}}


def ensure_normal_axes_module():
    """Use E1's module when installed; otherwise a test-only mirror stub with the same interface."""
    try:
        import faceid.normal_axes  # noqa: F401
    except ImportError:
        stub = types.ModuleType("faceid.normal_axes")

        def hflip_input(x, axes):
            flipped = torch.flip(x, dims=(-1,)).clone()
            flipped[..., axes["horizontal_channel"], :, :] *= -1
            return flipped
        stub.hflip_input = hflip_input
        sys.modules["faceid.normal_axes"] = stub


def synthetic_rows(identities: int, rng: np.random.Generator, dim: int = 16, noise: float = .8):
    """Identity centers plus noise; gallery dates overlap some probe dates."""
    centers = rng.normal(size=(identities, dim))
    gallery, gallery_rows, probe, probe_rows = [], [], [], []
    for identity in range(identities):
        templates = 1 + identity % 2
        for t in range(templates):
            gallery.append(centers[identity] + noise * rng.normal(size=dim))
            gallery_rows.append({"id": f"{identity:03d}", "session": f"g{t}", "capture_date": f"2020-01-0{t + 1}"})
        for p in range(1 + identity % 4):
            probe.append(centers[identity] + noise * rng.normal(size=dim))
            probe_rows.append({"id": f"{identity:03d}", "session": f"p{p}", "capture_date": f"2020-01-0{p + 1}"})
    return np.array(gallery), gallery_rows, np.array(probe), probe_rows


def memory_bank(name: str, splits: dict, flip: bool = False, sha: str | None = None) -> dict:
    records = {}
    for split, (emb, rows) in splits.items():
        records[split] = {"emb": fusion._unit(emb).astype(np.float32), "ids": [r["id"] for r in rows],
                          "sessions": [r["session"] for r in rows], "dates": [r["capture_date"] for r in rows],
                          "emb_flip": fusion._unit(emb[:, ::-1]).astype(np.float32) if flip else None}
    return {"meta": {"source_name": name, "kind": "checkpoint", "checkpoint_sha256": sha or name * 4},
            "splits": records}


class ScoreFusionTests(unittest.TestCase):
    def test_evaluate_scores_reproduces_evaluate_embeddings_exactly(self):
        for seed in range(4):
            rng = np.random.default_rng(seed)
            gallery, grows, probe, prows = synthetic_rows(17, rng, noise=1.2)
            expected = evaluate_embeddings(gallery, grows, probe, prows, include_verification=False)
            scores, identities = fusion.identity_scores(fusion._unit(probe) @ fusion._unit(gallery).T,
                                                        [r["id"] for r in grows])
            actual = fusion.evaluate_scores(scores, identities, [r["id"] for r in prows],
                                            [r["capture_date"] for r in prows],
                                            fusion.gallery_date_map([r["id"] for r in grows],
                                                                    [r["capture_date"] for r in grows]),
                                            gallery_template_count=len(grows))
            for key in ("closed_set", "cross_day_closed_set"):
                for field in COMPARED:
                    self.assertEqual(actual[key][field], expected[key][field], (seed, key, field))
            self.assertLess(expected["cross_day_closed_set"]["probe_count"], len(prows))
            self.assertLess(expected["closed_set"]["rank1"], 1.0)
            bank = memory_bank("A", {"validation_gallery": (gallery, grows), "validation_probe": (probe, prows)})
            via_spec = fusion.evaluate_spec({"A": bank}, {"sources": [{"name": "A"}], "weights": [1.0]})
            for key in ("closed_set", "cross_day_closed_set"):
                for field in COMPARED:
                    self.assertEqual(via_spec[key][field], expected[key][field])

    def test_verification_matches_single_template_gallery(self):
        rng = np.random.default_rng(9)
        gallery, grows, probe, prows = synthetic_rows(10, rng)
        keep = [i for i, row in enumerate(grows) if row["session"] == "g0"]
        gallery, grows = gallery[keep], [grows[i] for i in keep]
        expected = evaluate_embeddings(gallery, grows, probe, prows, include_verification=True)
        scores, identities = fusion.identity_scores(fusion._unit(probe) @ fusion._unit(gallery).T, [r["id"] for r in grows])
        actual = fusion.evaluate_scores(scores, identities, [r["id"] for r in prows], [r["capture_date"] for r in prows],
                                        fusion.gallery_date_map([r["id"] for r in grows], [r["capture_date"] for r in grows]),
                                        include_verification=True)
        self.assertEqual(actual["verification"]["eer_interpolated"], expected["verification"]["eer_interpolated"])
        self.assertEqual(actual["cross_day_verification"]["tar_at_far"], expected["cross_day_verification"]["tar_at_far"])

    def test_centering_and_cohort_normalization_math(self):
        rng = np.random.default_rng(3)
        train = rng.normal(size=(40, 6)) + 2.0
        probe, gallery = rng.normal(size=(5, 6)) + 2.0, rng.normal(size=(4, 6)) + 2.0
        mean = fusion._unit(train).mean(axis=0)
        centered = fusion.transform_embeddings(probe, None, False, mean)
        np.testing.assert_allclose(centered, fusion._unit(fusion._unit(probe) - mean))
        np.testing.assert_allclose(np.linalg.norm(centered, axis=1), 1.0)
        cohort = fusion._unit(train)
        p, g = fusion._unit(probe), fusion._unit(gallery)
        raw = p @ g.T
        mu_p, sd_p = (p @ cohort.T).mean(axis=1), (p @ cohort.T).std(axis=1)
        mu_g, sd_g = (g @ cohort.T).mean(axis=1), (g @ cohort.T).std(axis=1)
        stats_p, stats_g = fusion.cohort_stats(p, cohort), fusion.cohort_stats(g, cohort)
        np.testing.assert_allclose(fusion.normalize_scores(raw, "tnorm", stats_p), (raw - mu_p[:, None]) / sd_p[:, None])
        np.testing.assert_allclose(fusion.normalize_scores(raw, "znorm", None, stats_g), (raw - mu_g[None]) / sd_g[None])
        np.testing.assert_allclose(fusion.normalize_scores(raw, "snorm", stats_p, stats_g),
                                   .5 * ((raw - mu_p[:, None]) / sd_p[:, None] + (raw - mu_g[None]) / sd_g[None]))
        top3 = -np.sort(-(p @ cohort.T), axis=1)[:, :3]
        np.testing.assert_allclose(fusion.cohort_stats(p, cohort, 3)[0], top3.mean(axis=1))
        # Per-probe T-norm never changes one source's ranking.
        tnormed = fusion.normalize_scores(raw, "tnorm", stats_p)
        np.testing.assert_array_equal(np.argsort(-raw, axis=1), np.argsort(-tnormed, axis=1))

    def test_bank_centering_uses_train_split_and_requires_it(self):
        rng = np.random.default_rng(5)
        gallery, grows, probe, prows = synthetic_rows(8, rng)
        train_rows = [{"id": f"t{i}", "session": "s", "capture_date": "2019-01-01"} for i in range(30)]
        train = rng.normal(size=(30, 16)) + 1.0
        bank = memory_bank("A", {"train": (train, train_rows), "validation_gallery": (gallery, grows),
                                 "validation_probe": (probe, prows)}, flip=True)
        state = fusion.source_state(bank, {"name": "A", "center": True, "flip_tta": True, "normalization": "tnorm"})
        flipped_train = fusion._unit(fusion._unit(train) + fusion._unit(train[:, ::-1]))
        np.testing.assert_allclose(state["mean"], flipped_train.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(state["cohort"], axis=1), 1.0)
        del bank["splits"]["train"]
        with self.assertRaisesRegex(ValueError, "train split"):
            fusion.source_state(bank, {"name": "A", "center": True})
        with self.assertRaisesRegex(ValueError, "flip"):
            fusion.transform_embeddings(gallery, None, True, None)

    def test_grid_search_prefers_equal_weights_on_ties_and_finds_best(self):
        rng = np.random.default_rng(1)
        gallery, grows, probe, prows = synthetic_rows(12, rng)
        scores, identities = fusion.identity_scores(fusion._unit(probe) @ fusion._unit(gallery).T, [r["id"] for r in grows])
        args = (identities, [r["id"] for r in prows], [r["capture_date"] for r in prows],
                fusion.gallery_date_map([r["id"] for r in grows], [r["capture_date"] for r in grows]))
        result = fusion.grid_search_weights([scores, scores.copy()], *args, step=0.05)
        self.assertEqual(result["weights"], [0.5, 0.5])
        self.assertEqual(result["candidates_evaluated"], 21)
        self.assertEqual(result["tied_at_best"], 21)
        three = fusion.grid_search_weights([scores] * 3, *args, step=0.05)
        self.assertEqual(three["candidates_evaluated"], 231)
        self.assertEqual(sorted(three["weights"]), [0.3, 0.35, 0.35])
        self.assertEqual(three["weights"], [0.35, 0.35, 0.3])
        perfect = np.asarray(args[1])[:, None] == np.asarray(identities)[None, :]
        best = fusion.grid_search_weights([scores, perfect.astype(float) * 10 + scores], *args, step=0.25)
        self.assertEqual(best["value"], 1.0)
        self.assertGreater(best["weights"][1], 0)
        with self.assertRaises(ValueError):
            fusion.grid_search_weights([scores], *args, step=0.3)
        with self.assertRaises(ValueError):
            fusion.fuse_scores([scores, scores], [0.7, 0.7])

    def test_open_set_leave_one_identity_out_sanity(self):
        identities = [f"{i}" for i in range(6)]
        probe_ids = [f"{i % 6}" for i in range(30)]
        rng = np.random.default_rng(2)
        scores = rng.uniform(0.0, 0.5, size=(30, 6))
        for row, identity in enumerate(probe_ids):
            scores[row, int(identity)] = 0.9 if row != 0 else 0.45
        dates = ["d1" if i % 2 else "d2" for i in range(30)]
        result = fusion.leave_one_identity_out_open_set(scores, identities, probe_ids, dates,
                                                        {i: {"d1"} for i in identities}, fpir_targets=(0.0, 0.1, 1.0))
        masked = scores.copy()
        masked[np.arange(30), [int(i) for i in probe_ids]] = -np.inf
        self.assertEqual(result["nonmated_searches"], 30)
        zero = result["operating_points"]["0.0"]
        self.assertEqual(zero["false_positive_searches"], 0)
        self.assertGreater(zero["threshold"], masked.max())
        self.assertAlmostEqual(zero["fnir"], 1 / 30)  # the one weak genuine score
        ten = result["operating_points"]["0.1"]
        self.assertLessEqual(ten["fpir"], 0.1)
        self.assertEqual(ten["false_positive_searches"], 3)
        self.assertEqual(result["operating_points"]["1.0"]["fpir"], 1.0)
        fpirs = [p["fpir"] for p in result["curve"]]
        self.assertEqual(fpirs, sorted(fpirs, reverse=True))
        self.assertIn("cross_day_fnir", zero)

    def test_bank_round_trip_and_validation(self):
        rng = np.random.default_rng(4)
        gallery, grows, probe, prows = synthetic_rows(5, rng)
        bank = memory_bank("A", {"validation_gallery": (gallery, grows), "test_probe": (probe, prows)}, flip=True)
        with tempfile.TemporaryDirectory() as folder:
            path = write_bank(bank, Path(folder) / "a.npz")
            loaded = load_bank(path)
            self.assertEqual(loaded["meta"]["splits"], ["test_probe", "validation_gallery"])
            np.testing.assert_array_equal(loaded["splits"]["test_probe"]["emb_flip"], bank["splits"]["test_probe"]["emb_flip"])
            self.assertEqual(bank_rows(loaded, "validation_gallery"), [{k: r[k] for k in ("id", "session", "capture_date")} for r in grows])
            with self.assertRaisesRegex(ValueError, "Unknown"):
                save_bank(Path(folder) / "b.npz", {"holdout": bank["splits"]["test_probe"]}, {})
            # Flat layout written by fr_albedo.build_fr_bank, with per-row extras.
            record = bank["splits"]["validation_gallery"]
            flat = {"validation_gallery_emb": record["emb"], "validation_gallery_emb_flip": record["emb_flip"],
                    "validation_gallery_ids": np.array(record["ids"]), "validation_gallery_sessions": np.array(record["sessions"]),
                    "validation_gallery_dates": np.array(record["dates"]),
                    "validation_gallery_aligned": np.arange(len(record["ids"])) % 2 == 0}
            save_bank(Path(folder) / "flat.npz", flat, {"source_name": "fr", "kind": "fr_onnx", "onnx_sha256": "f" * 64})
            flat_loaded = load_bank(Path(folder) / "flat.npz")
            np.testing.assert_array_equal(flat_loaded["splits"]["validation_gallery"]["emb"], record["emb"])
            np.testing.assert_array_equal(flat_loaded["splits"]["validation_gallery"]["extra"]["aligned"], flat["validation_gallery_aligned"])
            self.assertEqual(flat_loaded["splits"]["validation_gallery"]["ids"], record["ids"])
            duplicate = dict(bank["splits"]["validation_gallery"])
            duplicate["sessions"] = ["same"] * len(duplicate["sessions"])
            duplicate["ids"] = ["x"] * len(duplicate["ids"])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                save_bank(Path(folder) / "c.npz", {"validation_gallery": duplicate}, {})


class SealingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        rng = np.random.default_rng(7)
        vg, vgr, vp, vpr = synthetic_rows(6, rng)
        tg, tgr, tp, tpr = synthetic_rows(7, rng)
        tgr = [{**r, "id": "T" + r["id"]} for r in tgr]
        tpr = [{**r, "id": "T" + r["id"]} for r in tpr]
        self.banks = {name: memory_bank(name, {"validation_gallery": (vg, vgr), "validation_probe": (vp, vpr),
                                               "test_gallery": (tg + i, tgr), "test_probe": (tp, tpr)})
                      for i, name in enumerate(("A", "B"))}
        self.spec = {"sources": [{"name": "A", "sha256": "A" * 4}, {"name": "B", "sha256": "B" * 4}],
                     "weights": [0.5, 0.5]}

    def tearDown(self):
        self.temporary.cleanup()

    def test_test_scoring_is_sealed_until_lock_and_runs_once(self):
        lock, report = self.root / "lock.json", self.root / "test_report.json"
        with self.assertRaises(PermissionError):
            fusion.evaluate_spec(self.banks, self.spec, "test")
        with self.assertRaises(PermissionError):
            fusion.score_sources(self.banks, self.spec["sources"], "validation_gallery", "test_probe")
        with self.assertRaises(PermissionError):
            fusion.evaluate_test_once(lock, report, self.banks)
        self.assertFalse(report.exists())
        with self.assertRaisesRegex(ValueError, "sha256"):
            fusion.write_selection_lock(lock, {"sources": [{"name": "A"}], "weights": [1.0]})
        fusion.write_selection_lock(lock, self.spec)
        with self.assertRaises(FileExistsError):
            fusion.write_selection_lock(lock, self.spec)
        wrong = {**self.banks, "B": {**self.banks["B"], "meta": {**self.banks["B"]["meta"], "checkpoint_sha256": "other"}}}
        with self.assertRaisesRegex(ValueError, "different model"):
            fusion.evaluate_test_once(lock, report, wrong)
        first = fusion.evaluate_test_once(lock, report, self.banks)
        self.assertTrue(report.exists())
        self.assertEqual(set(first["ablation"]), {"A", "B"})
        self.assertEqual(len(first["cross_day_closed_set"]["rank1_ci95_wilson"]), 2)
        with self.assertRaises(FileExistsError):
            fusion.evaluate_test_once(lock, report, self.banks)
        with self.assertRaisesRegex(ValueError, "reason"):
            fusion.evaluate_test_once(lock, report, self.banks, force_retest=True, retest_reason=" ")
        again = fusion.evaluate_test_once(lock, report, self.banks, force_retest=True, retest_reason="bank rebuilt")
        self.assertEqual(again["closed_set"]["rank1"], first["closed_set"]["rank1"])
        events = [json.loads(line)["event"] for line in (self.root / "test_access_log.jsonl").read_text().splitlines()]
        self.assertEqual(events, ["test_evaluation", "forced_retest", "test_evaluation"])
        self.assertEqual(len(list(self.root.glob("test_report.superseded-*.json"))), 1)

    def test_tampered_lock_is_rejected(self):
        lock = self.root / "lock.json"
        fusion.write_selection_lock(lock, self.spec)
        data = json.loads(lock.read_text())
        data["spec"]["weights"] = [0.9, 0.1]
        lock.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "modified"):
            fusion.evaluate_test_once(lock, self.root / "r.json", self.banks)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        ensure_normal_axes_module()
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        rng = np.random.default_rng(11)
        roles = {name: [] for name in ("train", "validation_gallery", "validation_probe", "test_gallery", "test_probe")}
        for identity in range(14):
            direction = rng.normal(size=3)
            for session in range(3):
                vectors = rng.normal(size=(12, 16, 3)) * .3 + direction + np.array([0, 0, 3.0])
                vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
                normal = ((vectors + 1) / 2).astype(np.float32)
                albedo = np.repeat((rng.uniform(.2, .9, size=(12, 16, 1)) * (1 + identity / 10)), 3, axis=2).astype(np.float32)
                stem = f"{identity}_{session}"
                np.save(self.root / f"n{stem}.npy", normal)
                np.save(self.root / f"a{stem}.npy", albedo)
                day = f"2020-01-0{1 + (session > 0) * (1 + identity % 2)}"
                row = {"id": f"{identity:02d}", "session": f"{day}_0{session}-00-00", "normal_path": f"n{stem}.npy",
                       "albedo_path": f"a{stem}.npy", "label": identity if identity < 4 else -1, "capture_date": day}
                split = "train" if identity < 4 else "validation" if identity < 10 else "test"
                roles[split if split == "train" else f"{split}_{'gallery' if session == 0 else 'probe'}"].append(row)
        self.manifests = {}
        for name, rows in roles.items():
            path = self.root / f"{name}.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            self.manifests[name] = path
        self.checkpoints = {name: self.make_checkpoint(self.root / f"{name}.pt", seed)
                            for name, seed in (("A", 1), ("B", 2))}

    def tearDown(self):
        self.temporary.cleanup()

    def make_checkpoint(self, path: Path, seed: int) -> Path:
        config = {"model": "tiny_conv", "modality": "normal_albedo", "image_size": 16, "embedding_dim": 8,
                  "pretrained": False, "loss_type": "arcface", "arcface_scale": 16.0, "arcface_margin": .3,
                  "batch_size": 2, "seed": seed}
        torch.manual_seed(seed)
        model = build_model(config, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.rand(2, 6, 16, 16), torch.tensor([0, 1])).sum().backward()
        optimizer.step()
        checkpoint = {"format_version": 1, "architecture_version": ARCHITECTURE_VERSION,
                      "preprocess_version": PREPROCESS_VERSION, "config": config,
                      "class_map": {f"{i:02d}": i for i in range(4)}, "manifest_sha256": {},
                      "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                      "scaler_state": torch.amp.GradScaler("cpu", enabled=False).state_dict(),
                      "rng_state": {"torch": torch.get_rng_state()}, "epoch": 0, "best_rank1": 0.5, "history": []}
        torch.save(checkpoint, path)
        return path

    def test_strip_checkpoint_keeps_loadable_identical_model(self):
        stripped = self.root / "stripped.pt"
        info = strip_checkpoint(self.checkpoints["A"], stripped)
        self.assertIn("optimizer_state", info["dropped"])
        raw = torch.load(stripped, map_location="cpu", weights_only=True)
        self.assertNotIn("optimizer_state", raw)
        self.assertTrue(raw["inference_only"])
        self.assertLess(stripped.stat().st_size, self.checkpoints["A"].stat().st_size)
        dataset = FaceDataset(self.manifests["validation_probe"], self.root, 16, "normal_albedo")
        _, original = load_checkpoint(self.checkpoints["A"])
        _, reloaded = load_checkpoint(stripped)
        np.testing.assert_array_equal(extract_embeddings(original, dataset, "cpu"),
                                      extract_embeddings(reloaded, dataset, "cpu"))

    def test_bank_package_and_pipeline_reproduce_validation_scores(self):
        banks, bank_files = {}, {}
        for name, path in self.checkpoints.items():
            with contextlib.redirect_stdout(io.StringIO()):
                bank = extract_checkpoint_bank(path, self.manifests, self.root, batch_size=16, axes=AXES, source_name=name)
            bank_files[name] = write_bank(bank, self.root / f"bank_{name}.npz")
            banks[name] = load_bank(bank_files[name])
        # Bank embeddings equal evaluate.extract_embeddings bit for bit.
        _, model = load_checkpoint(self.checkpoints["A"])
        dataset = FaceDataset(self.manifests["validation_probe"], self.root, 16, "normal_albedo")
        np.testing.assert_array_equal(banks["A"]["splits"]["validation_probe"]["emb"], extract_embeddings(model, dataset, "cpu"))
        expected = evaluate_embeddings(banks["A"]["splits"]["validation_gallery"]["emb"], bank_rows(banks["A"], "validation_gallery"),
                                       banks["A"]["splits"]["validation_probe"]["emb"], bank_rows(banks["A"], "validation_probe"),
                                       include_verification=False)
        single = fusion.evaluate_spec(banks, {"sources": [{"name": "A"}], "weights": [1.0]})
        self.assertEqual(single["cross_day_closed_set"]["rank1"], expected["cross_day_closed_set"]["rank1"])
        spec = {"sources": [{"name": "A", "sha256": banks["A"]["meta"]["checkpoint_sha256"], "flip_tta": True,
                             "center": True, "normalization": "tnorm", "cohort_top_k": 5},
                            {"name": "B", "sha256": banks["B"]["meta"]["checkpoint_sha256"], "normalization": "snorm"}],
                "weights": [0.6, 0.4]}
        scored = fusion.score_sources(banks, spec["sources"], "validation_gallery", "validation_probe")
        fused = fusion.fuse_scores([scored["per_source"]["A"], scored["per_source"]["B"]], spec["weights"])
        open_set = fusion.leave_one_identity_out_open_set(fused, scored["identities"], scored["probe_ids"])
        lock = self.root / "lock.json"
        fusion.write_selection_lock(lock, spec)
        release = self.root / "release" / "v1.0"
        with self.assertRaisesRegex(ValueError, "disagree"):
            package_release(lock, release, {"A": self.checkpoints["B"], "B": self.checkpoints["B"]}, bank_files)
        config = package_release(lock, release, self.checkpoints, bank_files, open_set, 0.1, version="v1.0", overwrite=True)
        for name in ("fusion.json", "MODEL_CARD.md", "checksums.json", "models/A.pt", "models/B.pt", "stats/A.npz", "stats/B.npz"):
            self.assertTrue((release / name).is_file(), name)
        self.assertEqual(config["axes"], AXES)
        self.assertIn("Thẻ mô hình", (release / "MODEL_CARD.md").read_text(encoding="utf-8"))
        pipeline = FusionPipeline.load(release)
        rows = {split: FaceDataset(self.manifests[split], self.root, 16, "normal_albedo").rows
                for split in ("validation_gallery", "validation_probe")}
        # Exact path: bank embeddings through the packaged stats reproduce validation fusion.
        states = {s["name"]: fusion.source_state(banks[s["name"]], s) for s in spec["sources"]}
        transformed = {split: {name: fusion.transform_embeddings(banks[name]["splits"][split]["emb"],
                                                                 banks[name]["splits"][split]["emb_flip"],
                                                                 states[name]["flip_tta"], states[name]["mean"])
                               for name in states} for split in ("validation_gallery", "validation_probe")}
        exact = FusionPipeline.load(release)
        for index, identity in enumerate(banks["A"]["splits"]["validation_gallery"]["ids"]):
            exact.enroll(identity, [{name: values[index] for name, values in transformed["validation_gallery"].items()}])
        for index in range(len(fused)):
            values, identities, _ = exact.scores({name: v[index] for name, v in transformed["validation_probe"].items()})
            np.testing.assert_allclose(values, fused[index], rtol=0, atol=1e-12)
        # File path: single-sample inference differs from batched extraction only by float noise.
        for row in rows["validation_gallery"]:
            pipeline.enroll(row["id"], [{"normal": self.root / row["normal_path"], "albedo": self.root / row["albedo_path"]}])
        for index, row in enumerate(rows["validation_probe"]):
            sample = {"normal": self.root / row["normal_path"], "albedo": self.root / row["albedo_path"]}
            values, identities, _ = pipeline.scores(sample)
            self.assertEqual(identities, scored["identities"])
            np.testing.assert_allclose(values, fused[index], rtol=0, atol=1e-4)
            result = pipeline.identify(sample, top_k=3)
            self.assertEqual(result["top1"], identities[int(np.argmax(values))])
            self.assertEqual(result["accepted"], bool(values.max() >= config["threshold"]["value"]))
            self.assertEqual(len(result["ranked"]), 3)
        gallery = self.root / "gallery.npz"
        pipeline.save_gallery(gallery)
        fresh = FusionPipeline.load(release)
        fresh.load_gallery(gallery)
        self.assertEqual(fresh.gallery_ids, pipeline.gallery_ids)
        # CLI round trip: batch enroll from a manifest, then identify one probe.
        from tools.enroll_identify import main as cli
        probe = rows["validation_probe"][0]
        with contextlib.redirect_stdout(io.StringIO()):
            cli(["enroll", "--release", str(release), "--gallery", str(self.root / "cli.npz"),
                 "--manifest", str(self.manifests["validation_gallery"]), "--data-root", str(self.root)])
            answer = cli(["identify", "--release", str(release), "--gallery", str(self.root / "cli.npz"),
                          "--normal", str(self.root / probe["normal_path"]), "--albedo", str(self.root / probe["albedo_path"])])
        self.assertEqual(answer["top1"], identities[int(np.argmax(fused[0]))])
        (release / "stats" / "A.npz").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "changed"):
            FusionPipeline.load(release)

    def test_fr_source_bank_package_and_pipeline_agree(self):
        from unittest import mock
        from faceid import fr_albedo
        from faceid.data import read_manifest

        class StubFR:
            """Deterministic stand-in for the ONNX recognizer (block means of the 112 image)."""
            def __init__(self, onnx_path, providers=None, swap_rb=True):
                self.path, self.swap_rb, self.providers = Path(onnx_path), swap_rb, ["StubProvider"]
                self.sha256 = fr_albedo.sha256_file(onnx_path)

            def embed(self, batch, flip_tta=False):
                pixels = np.asarray(batch, np.float64).mean(axis=3).reshape(len(batch), 8, 14, 8, 14).mean(axis=(2, 4))
                vectors = pixels.reshape(len(batch), -1) + np.linspace(1, 2, 64)
                vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
                return vectors.astype(np.float32)

            def embed_pair(self, batch):
                return self.embed(batch), self.embed(np.ascontiguousarray(np.asarray(batch)[:, :, ::-1]))

        onnx = self.root / "stub.onnx"
        onnx.write_bytes(b"stub-onnx-model")
        model = StubFR(onnx)
        rows = {split: read_manifest(path) for split, path in self.manifests.items()}
        fr_albedo.save_fr_bank(fr_albedo.build_fr_bank(rows, self.root, {}, model, batch_size=5,
                                                       source_name="FR", backend="torch"), self.root / "bank_FR.npz")
        with contextlib.redirect_stdout(io.StringIO()):
            write_bank(extract_checkpoint_bank(self.checkpoints["A"], self.manifests, self.root, source_name="A"),
                       self.root / "bank_A.npz")
        banks = {name: load_bank(self.root / f"bank_{name}.npz") for name in ("A", "FR")}
        self.assertEqual(banks["FR"]["meta"]["kind"], "fr_onnx")
        self.assertEqual(banks["FR"]["meta"]["landmark_fallback_counts"]["validation_probe"],
                         len(rows["validation_probe"]))  # no landmarks -> centre-crop fallback everywhere
        spec = {"sources": [{"name": "A", "sha256": banks["A"]["meta"]["checkpoint_sha256"]},
                            {"name": "FR", "sha256": model.sha256, "flip_tta": True, "center": True, "normalization": "tnorm"}],
                "weights": [0.3, 0.7]}
        scored = fusion.score_sources(banks, spec["sources"], "validation_gallery", "validation_probe")
        fused = fusion.fuse_scores([scored["per_source"]["A"], scored["per_source"]["FR"]], spec["weights"])
        fusion.write_selection_lock(self.root / "lock_fr.json", spec)
        release = self.root / "release_fr"
        package_release(self.root / "lock_fr.json", release, {"A": self.checkpoints["A"], "FR": onnx},
                        {name: self.root / f"bank_{name}.npz" for name in banks})
        self.assertTrue((release / "fr" / "FR.onnx").is_file())
        with mock.patch.object(fr_albedo, "FRModel", StubFR):
            pipeline = FusionPipeline.load(release)
        for row in rows["validation_gallery"]:
            pipeline.enroll(row["id"], [{"normal": self.root / row["normal_path"], "albedo": self.root / row["albedo_path"]}])
        for index, row in enumerate(rows["validation_probe"]):
            values, _, per_source = pipeline.scores({"normal": self.root / row["normal_path"],
                                                     "albedo": self.root / row["albedo_path"]})
            # FR path is batch-independent, so it matches the bank exactly.
            np.testing.assert_allclose(per_source["FR"], scored["per_source"]["FR"][index], rtol=0, atol=1e-12)
            np.testing.assert_allclose(values, fused[index], rtol=0, atol=1e-4)
        self.assertEqual(pipeline.last_flags["FR"], "center_crop_fallback")

    def test_mesh_landmarks_to_five_points(self):
        mesh = {i: (100.0 + i % 7, 50.0) for i in range(478)}
        mesh.update({33: (300, 100), 133: (280, 104), 362: (120, 100), 263: (100, 96), 1: (200, 160),
                     61: (250, 220), 291: (150, 220)})
        path = self.root / "face_mesh_landmarks_crop.txt"
        path.write_text("Crop box: 10,20,410,320\n" + "\n".join(f"Landmark {i}: {x},{y}" for i, (x, y) in mesh.items()))
        points, status = sample_five_points(path, (300, 400))
        self.assertEqual(status, "ok")
        # Image-left/right assigned by x, matching the ArcFace template order.
        np.testing.assert_allclose(points, [[110, 98], [290, 102], [200, 160], [150, 220], [250, 220]])
        self.assertEqual(sample_five_points(path, (300, 401))[1], "size_mismatch")
        self.assertEqual(sample_five_points(points, (100, 100))[1], "out_of_crop")
        self.assertEqual(sample_five_points(None, (100, 100)), (None, "missing"))
        self.assertEqual(sample_five_points(self.root / "absent.txt", (100, 100)), (None, "missing"))


if __name__ == "__main__":
    unittest.main()
