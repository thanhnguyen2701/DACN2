"""Expression-diverse positive sampling and modality dropout."""
import unittest

import torch

from faceid.augment import augment_sample, resolve_augmentation
from faceid.contrastive import ContrastivePKSampler, resolve_contrastive

AXES = {"horizontal_channel": 2, "horizontal_sign": 1, "vertical_channel": 1, "vertical_sign": 1, "depth_channel": 0}


def face(size=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    normals = torch.randn(3, size, size, generator=g)
    normals = normals / normals.norm(dim=0, keepdim=True)
    return torch.cat([normals, (0.2 + 0.6 * torch.rand(1, size, size, generator=g)).repeat(3, 1, 1)])


def plain(**keys):
    return resolve_augmentation({"enabled": True, "crop_scale": [1.0, 1.0], "translate_px": 0.0, "hflip_p": 0.0,
                                 "rotate_degrees": 0.0, "albedo_gain": [1.0, 1.0], "albedo_gamma": [1.0, 1.0],
                                 "albedo_noise_std": 0.0, "erase_p": 0.0, **keys})


def rows():
    """Identity A: neutral sessions on 2008-01-0x plus two expressive ones; B and C neutral only."""
    out = []
    for day, score in enumerate([0.0, 0.1, 0.05, 1.6, 1.3], start=1):
        out.append({"id": "A", "session": f"2008-01-0{day}_10-00-00", "capture_date": f"2008-01-0{day}", "score": score})
    for identity in ("B", "C"):
        for day in (1, 2):
            out.append({"id": identity, "session": f"2008-02-0{day}_10-00-00", "capture_date": f"2008-02-0{day}", "score": 0.0})
    return out


class ModalityDropoutTests(unittest.TestCase):
    def test_disabled_dropout_keeps_the_generator_stream(self):
        params = resolve_augmentation({"enabled": True})
        self.assertEqual(params["modality_dropout_p"], 0.0)
        used = torch.Generator().manual_seed(3)
        augment_sample(face(), used, params, AXES)
        expected = torch.Generator().manual_seed(3)
        torch.rand(15, generator=expected, dtype=torch.float64)
        torch.randn((1, 48, 48), generator=expected)
        self.assertTrue(torch.equal(used.get_state(), expected.get_state()))

    def test_full_dropout_zeroes_exactly_one_branch(self):
        x, seen = face(), set()
        for seed in range(40):
            y = augment_sample(x, torch.Generator().manual_seed(seed), plain(modality_dropout_p=1.0), AXES)
            normal_zero, albedo_zero = bool((y[:3] == 0).all()), bool((y[3:] == 0).all())
            self.assertNotEqual(normal_zero, albedo_zero)
            self.assertTrue(torch.equal(y[3:], x[3:]) if normal_zero else torch.allclose(y[:3], x[:3]))
            seen.add("normal" if normal_zero else "albedo")
        self.assertEqual(seen, {"normal", "albedo"})


class ExpressionSamplerTests(unittest.TestCase):
    def sampler(self, p, seed=0):
        data = rows()
        scores = {(r["id"], r["session"]): r["score"] for r in data}
        return data, ContrastivePKSampler(data, 2, 2, 60, seed, prefer_cross_day=True, expression=scores, expression_spread_p=p)

    def test_full_spread_pairs_neutral_with_expressive(self):
        data, sampler = self.sampler(1.0)
        self.assertEqual(set(sampler.expression), {"A"})
        groups = 0
        for batch in sampler:
            a = [data[i]["score"] for i in batch if data[i]["id"] == "A"]
            if a:
                groups += 1
                self.assertEqual(len(a), 2)
                self.assertTrue(min(a) <= 0.05 and max(a) >= 1.3, a)
        self.assertGreater(groups, 10)

    def test_zero_spread_reproduces_the_default_sampler(self):
        data, sampler = self.sampler(0.0)
        default = ContrastivePKSampler(data, 2, 2, 60, 0, prefer_cross_day=True)
        self.assertEqual(list(sampler), list(default))

    def test_config_validation(self):
        self.assertEqual(resolve_contrastive({"expression_spread_p": 0.5})["expression_spread_p"], 0.5)
        with self.assertRaises(ValueError):
            resolve_contrastive({"expression_spread_p": 1.5})
        with self.assertRaises(ValueError):
            ContrastivePKSampler(rows(), 2, 2, 5, 0, expression_spread_p=0.5)


if __name__ == "__main__":
    unittest.main()
