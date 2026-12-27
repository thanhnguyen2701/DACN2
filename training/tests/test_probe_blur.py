import numpy as np

from faceid import probe_blur as pb


def _maps():
    rng = np.random.default_rng(0)
    normal = np.zeros((40, 40, 3), np.float32)
    normal[:] = [0.5, 0.5, 1.0]
    normal[:8] = 0.0  # invalid band
    albedo = rng.uniform(0.2, 0.8, (40, 40, 3)).astype(np.float32)
    albedo[:8] = 0.0
    return normal, albedo


def test_level_zero_is_identity():
    normal, albedo = _maps()
    n, a = pb.blur_maps(normal, albedo, 0.0)
    assert n is normal and a is albedo


def test_blur_keeps_mask_unit_normals_and_border_brightness():
    normal, albedo = _maps()
    n, a = pb.blur_maps(normal, albedo, 3.0)
    assert np.allclose(n[8:], normal[8:], atol=1e-6)      # constant field unchanged, still unit length
    assert np.array_equal(n[:8], normal[:8]) and np.array_equal(a[:8], albedo[:8])
    assert a[8:].std() < albedo[8:].std()
    assert abs(a[8:10].mean() - albedo[8:].mean()) < 0.05  # zero background does not darken the border


def test_conditions_blur_only_the_named_map():
    normal, albedo = _maps()
    normal[20:, :, 0] = 0.7
    normal[20:] /= 1.0
    n, a = pb.blur_maps(normal, albedo, 2.0, "albedo")
    assert n is normal and not np.array_equal(a, albedo)
    n, a = pb.blur_maps(normal, albedo, 2.0, "normal")
    assert a is albedo


def test_validation2_perfect_and_strict():
    ids = np.array(["a", "a", "b", "b"])
    dates = np.array(["d1", "d2", "d1", "d2"])
    S = np.array([[1, .9, .1, .1], [.9, 1, .1, .1], [.1, .1, 1, .8], [.1, .1, .8, 1]])
    r = pb.validation2(S, ids, dates)
    assert r["strict_cross_day"] == r["cross_day_trials"] == 4 and r["exact_mean_cross_day"] == 1.0
    S[0, 2] = 0.95  # blurred probe 0 now closer to b's session than to its own gallery
    r = pb.validation2(S, ids, dates)
    assert r["strict_cross_day"] == 3 and 0.0 < r["exact_mean_cross_day"] < 1.0
