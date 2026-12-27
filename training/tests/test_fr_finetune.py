import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from faceid import fr_finetune as ff
from faceid.augment import resolve_augmentation
from faceid.contrastive import ContrastivePKSampler, resolve_contrastive

AXES = {"horizontal_channel": 2, "horizontal_sign": 1, "vertical_channel": 1, "vertical_sign": 1, "depth_channel": 0}


def tiny_onnx(folder: Path) -> Path:
    """Small graph with the ArcFace ONNX op set and layout (PRelu slope C x 1 x 1, Gemm transB, BN on features)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(0)

    def init(name, *shape, low=-0.5, high=0.5):
        return numpy_helper.from_array(rng.uniform(low, high, shape).astype(np.float32), name)

    inits = [init("c1.w", 4, 3, 3, 3), init("c1.b", 4), init("bn.w", 4, low=0.5, high=1.5), init("bn.b", 4),
             init("bn.m", 4, low=-0.2, high=0.2), init("bn.v", 4, low=0.5, high=1.5), init("pr", 4, 1, 1, low=0.1, high=0.3),
             init("c2.w", 4, 4, 3, 3), init("c2.b", 4), init("fc.weight", 6, 256), init("fc.bias", 6),
             init("f.w", 6, low=0.5, high=1.5), init("f.b", 6), init("f.m", 6, low=-0.2, high=0.2), init("f.v", 6, low=0.5, high=1.5)]
    conv = dict(kernel_shape=[3, 3], pads=[1, 1, 1, 1], dilations=[1, 1], group=1)
    nodes = [helper.make_node("Conv", ["input", "c1.w", "c1.b"], ["a"], strides=[2, 2], **conv),
             helper.make_node("BatchNormalization", ["a", "bn.w", "bn.b", "bn.m", "bn.v"], ["b"], epsilon=1e-5, momentum=0.9),
             helper.make_node("PRelu", ["b", "pr"], ["c"]),
             helper.make_node("Conv", ["c", "c2.w", "c2.b"], ["d"], strides=[1, 1], **conv),
             helper.make_node("Add", ["d", "c"], ["e"]), helper.make_node("Flatten", ["e"], ["f"], axis=1),
             helper.make_node("Gemm", ["f", "fc.weight", "fc.bias"], ["g"], alpha=1.0, beta=1.0, transB=1),
             helper.make_node("BatchNormalization", ["g", "f.w", "f.b", "f.m", "f.v"], ["out"], epsilon=1e-5, momentum=0.9)]
    graph = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, 16, 16])],
                              [helper.make_tensor_value_info("out", TensorProto.FLOAT, [None, 6])], inits)
    path = folder / "tiny.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))
    return path


def session_rows(identities: int, sessions: int) -> list[dict]:
    return [{"id": f"{i:04d}", "session": f"2008-0{1 + s}-01_00-00-00", "capture_date": f"2008-0{1 + s}-01"}
            for i in range(identities) for s in range(sessions)]


class FRFinetuneTests(unittest.TestCase):
    def test_onnx_rebuild_matches_torch_and_trains(self):
        with tempfile.TemporaryDirectory() as folder:
            path = tiny_onnx(Path(folder))
            net = ff.OnnxFaceNet(path).eval()
            x = torch.randn(5, 3, 16, 16)
            try:
                import onnxruntime as ort
            except ImportError:
                self.skipTest("onnxruntime not installed")
            reference = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
            with torch.no_grad():
                np.testing.assert_allclose(net(x).numpy(), reference, rtol=1e-4, atol=1e-4)
            net.train()  # BN statistics stay frozen by default
            before = [b.clone() for b in net.buffers()]
            net.embed(x).sum().backward()
            self.assertTrue(all(p.grad is not None for p in net.parameters()))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, net.buffers())))

    def test_prepare_pair_rotates_normals_with_the_alignment(self):
        h = w = 60
        normal = np.zeros((h, w, 3), np.float32)
        normal[..., 2] = 1.0  # every vector points image-right (horizontal channel 2, sign +1)
        normal = (normal + 1) / 2  # stored encoding: 2 * value - 1
        albedo = np.full((h, w, 3), 0.4, np.float32)
        level = np.array([[20, 25], [40, 25], [30, 35], [22, 45], [38, 45]], float)
        angle = np.deg2rad(20)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        tilted = (level - 30) @ rot.T + 30  # face rotated by +20 degrees in pixel axes
        pair, aligned = ff.prepare_pair(normal, albedo, {"status": "ok", "points": tilted}, AXES)
        self.assertTrue(aligned)
        centre = pair[:, 50:60, 50:60]
        # Undoing a +20 degree tilt (pixel axes, y down) turns right-pointing vectors 20 degrees towards image-up.
        self.assertAlmostEqual(float(torch.atan2(centre[1], centre[2]).mean()), np.deg2rad(20), delta=0.03)
        self.assertAlmostEqual(float(centre[3:].mean()), 1.0, places=4)  # albedo / p99 of valid pixels

    def test_notebook_installs_the_packages_it_imports(self):
        from tools import build_fr_finetune_notebook as builder
        self.assertIn("import onnxruntime", builder.CHECK)
        self.assertIn("'onnx', 'onnxruntime'", builder.SETUP)  # Colab ships neither package

    def test_arm_input_ranges(self):
        x = torch.rand(2, 6, 4, 4)
        self.assertTrue(torch.equal(ff.arm_input(x, "normal"), x[:, :3]))
        albedo = ff.arm_input(x, "albedo")
        self.assertGreaterEqual(float(albedo.min()), -1.0); self.assertLessEqual(float(albedo.max()), 1.0)
        with self.assertRaises(ValueError):
            ff.arm_input(x, "depth")

    def test_folds_and_first_session_protocol(self):
        rows = session_rows(10, 3)
        folds = ff.identity_folds(rows, 3, seed=1)
        flat = [i for fold in folds for i in fold]
        self.assertEqual(sorted(flat), sorted({r["id"] for r in rows}))
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(folds, ff.identity_folds(rows, 3, seed=1))
        protocol = ff.first_session_protocol(rows[:6])
        self.assertEqual(protocol["ids"], ["0000", "0001"])
        self.assertEqual([rows[i]["session"][:7] for i in protocol["gallery"]], ["2008-01", "2008-01"])
        self.assertEqual(len(protocol["probes"]), 4)
        self.assertTrue(protocol["cross_day"].all())

    def test_closed_set_metrics(self):
        protocol = {"probes": [0, 1, 2], "truth": np.array([0, 1, 1])}
        scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.6]])
        m = ff.closed_set_metrics(scores, protocol)
        self.assertEqual(m["correct"].tolist(), [True, True, False])
        np.testing.assert_allclose(m["margin"], [0.8, 0.6, -0.1])
        self.assertGreater(m["fnir_at_fpir1"], 0)

    def test_seeded_training_epoch_is_reproducible(self):
        rows = session_rows(8, 2)
        prepared = torch.rand(len(rows), 6, 16, 16).half()
        labels = torch.tensor([int(r["id"]) for r in rows])
        augment = resolve_augmentation({"enabled": True, "hflip_p": 0.5, "rotate_degrees": 10.0})
        loss = resolve_contrastive({"pk_identities": 4, "pk_slots": 2})

        def run():
            torch.manual_seed(0)
            with tempfile.TemporaryDirectory() as folder:
                net = ff.OnnxFaceNet(tiny_onnx(Path(folder)))
            sampler = ff.SeededPK(ContrastivePKSampler(rows, 4, 2, 3, seed=5), seed=5)
            loader = torch.utils.data.DataLoader(ff.PreparedPairs(prepared, labels, augment, AXES), batch_sampler=sampler)
            optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            sampler.set_epoch(0)
            info = ff.train_epoch(net, loader, optimizer, scaler, loss, "normal", "cpu")
            return info["loss"], ff.embed_inputs(net, prepared, "albedo", "cpu")

        (loss_a, emb_a), (loss_b, emb_b) = run(), run()
        self.assertTrue(np.isfinite(loss_a))
        self.assertEqual(loss_a, loss_b)
        np.testing.assert_allclose(emb_a, emb_b, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(emb_a, axis=1), 1.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
