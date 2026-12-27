"""Train-only augmentation of preprocessed normal+albedo tensors (6 x H x W).

Geometry (crop/translate, mirror, rotation) moves both branches identically and
keeps normals physically consistent through the measured channel convention
(faceid.normal_axes). Photometric jitter touches albedo only. Every draw comes
from an explicit per-sample generator; global RNG state is never consumed, so
model initialization and sampler streams are unchanged by enabling it.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch
from torch.nn import functional as F
from torch.utils.data import Sampler

AUGMENTATION_DEFAULTS = {
    "enabled": False,
    "crop_scale": [0.85, 1.0],      # area fraction of the random square crop, resized back
    "translate_px": 8.0,            # extra uniform shift in output pixels, each axis
    "hflip_p": 0.5,                 # mirror W and negate the measured horizontal normal channel
    "rotate_degrees": 10.0,         # uniform in [-r, r], normals rotate with the image
    "albedo_gain": [0.7, 1.4],
    "albedo_gamma": [0.8, 1.25],
    "albedo_noise_std": 0.01,       # sigma ~ U[0, value], shared across the gray channels
    "erase_p": 0.25,                # same rectangle zeroed in both branches (normals -> invalid)
    "erase_area": [0.02, 0.15],     # fraction of the image area
    "erase_aspect": [0.3, 3.3],     # log-uniform height/width ratio
    "eye_occlusion_p": 0.0,         # glasses-like occluder over both eyes (landmark_align_v1 frame only)
    "mouth_occlusion_p": 0.0,       # mouth region occluder (open mouth, smile, tongue)
    "modality_dropout_p": 0.0,      # zero the whole normal or albedo branch (degraded/missing modality)
    # Capture-shift simulation (C1V4R1, 2026-12-03): the two Photoface capture periods differ in source
    # resolution, sharpness and normal-map noise. Applied to both branches after geometry; normals are
    # renormalized to unit length, so they stay valid directions. Off by default (legacy RNG stream kept).
    "blur_p": 0.0,                  # masked Gaussian blur of both maps, same sigma
    "blur_sigma_px": [0.5, 1.5],    # sigma in output pixels
    "downscale_p": 0.0,             # area-downsample then bilinear-upsample both maps (lower source resolution)
    "downscale_factor": [0.5, 0.9],  # side-length fraction
    "normal_noise_p": 0.0,          # independent per-pixel angular noise on the normals
    "normal_noise_deg": [1.0, 3.0],  # noise scale in degrees (Gaussian tangent perturbation, renormalized)
    "normal_relief_p": 0.0,         # scale the in-plane normal components (flatter/deeper relief), renormalized
    "normal_relief_scale": [0.7, 1.4],  # log-uniform factor; period 2 faces measure ~0.71x the period 1 relief
}
# Occluder geometry in the aligned frame (fractions of H/W). Eyes follow data.ALIGN_EYE_*;
# the mouth centre is the train median of the aligned mouth corners (x 0.506, y 0.73; p5-p95 y 0.69-0.79).
EYE_X, EYE_Y = (0.35, 0.65), 0.40
EYE_BAND_X = (0.17, 0.83)
EYE_BAND_HEIGHT, LENS_WIDTH, LENS_HEIGHT = (0.10, 0.16), (0.18, 0.24), (0.10, 0.15)
MOUTH_CENTER, MOUTH_WIDTH, MOUTH_HEIGHT = (0.506, 0.73), (0.30, 0.42), (0.12, 0.20)
OCCLUSION_DRAWS = 8
DROPOUT_DRAWS = 2
CAPTURE_DRAWS = 8
RANGE_KEYS = ("crop_scale", "albedo_gain", "albedo_gamma", "erase_area", "erase_aspect",
              "blur_sigma_px", "downscale_factor", "normal_noise_deg", "normal_relief_scale")
PROBABILITY_KEYS = ("hflip_p", "erase_p", "eye_occlusion_p", "mouth_occlusion_p", "modality_dropout_p",
                    "blur_p", "downscale_p", "normal_noise_p", "normal_relief_p")
DRAWS_PER_SAMPLE = 15
VALIDITY_MIN_WEIGHT = 0.5


def _lengths(normals: torch.Tensor) -> torch.Tensor:
    """Per-pixel vector length (keepdim); several times faster on CPU than a dim-0 linalg norm."""
    return normals.square().sum(dim=0, keepdim=True).sqrt()


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"augmentation.{name} must be a finite number")
    return float(value)


def resolve_augmentation(value: dict | None) -> dict | None:
    """Merge defaults and validate; None stays None (augmentation off)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("augmentation must be null or an object")
    unknown = sorted(set(value) - set(AUGMENTATION_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown augmentation keys: {unknown}")
    params = {**copy.deepcopy(AUGMENTATION_DEFAULTS), **copy.deepcopy(value)}
    if not isinstance(params["enabled"], bool):
        raise ValueError("augmentation.enabled must be an explicit JSON boolean")
    for key in RANGE_KEYS:
        pair = params[key]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"augmentation.{key} must be [low, high]")
        low, high = _number(pair[0], key), _number(pair[1], key)
        if not 0 < low <= high:
            raise ValueError(f"augmentation.{key} requires 0 < low <= high")
        params[key] = [low, high]
    if params["crop_scale"][1] > 1 or params["erase_area"][1] >= 1:
        raise ValueError("augmentation crop_scale must be <= 1 and erase_area < 1")
    if params["downscale_factor"][1] > 1 or params["blur_sigma_px"][1] > 8 or params["normal_noise_deg"][1] > 30:
        raise ValueError("augmentation downscale_factor must be <= 1, blur_sigma_px <= 8 and normal_noise_deg <= 30")
    if not (0.25 <= params["normal_relief_scale"][0] and params["normal_relief_scale"][1] <= 4):
        raise ValueError("augmentation.normal_relief_scale must lie in [0.25, 4]")
    for key in ("translate_px", "rotate_degrees", "albedo_noise_std", *PROBABILITY_KEYS):
        params[key] = _number(params[key], key)
        if params[key] < 0:
            raise ValueError(f"augmentation.{key} must be nonnegative")
    if max(params[key] for key in PROBABILITY_KEYS) > 1:
        raise ValueError("augmentation probabilities must be in [0, 1]")
    if params["rotate_degrees"] > 45:
        raise ValueError("augmentation.rotate_degrees must be at most 45")
    return params


def occlusion_enabled(params: dict) -> bool:
    return params["eye_occlusion_p"] > 0 or params["mouth_occlusion_p"] > 0


def _zero_box(x: torch.Tensor, cy: float, cx: float, height: float, width: float) -> torch.Tensor:
    """Zero a centred box (fractions of H/W) in every channel: normals become invalid, albedo dark."""
    _, h, w = x.shape
    top, bottom = max(0, round((cy - height / 2) * h)), min(h, round((cy + height / 2) * h))
    left, right = max(0, round((cx - width / 2) * w)), min(w, round((cx + width / 2) * w))
    x[:, top:bottom, left:right] = 0
    return x


def occlude_face(x: torch.Tensor, u: list[float], params: dict) -> torch.Tensor:
    """Template-position occluders applied before geometry, so they move with the face afterwards."""
    if u[0] < params["eye_occlusion_p"]:
        x = x.clone()
        if u[1] < 0.5:  # full band across both eyes and the nose bridge
            height = _lerp(*EYE_BAND_HEIGHT, u[2])
            centre = EYE_Y + (u[3] - 0.5) * 0.04
            x = _zero_box(x, centre, sum(EYE_BAND_X) / 2, height, EYE_BAND_X[1] - EYE_BAND_X[0])
        else:  # two lenses
            width, height = _lerp(*LENS_WIDTH, u[2]), _lerp(*LENS_HEIGHT, u[3])
            for eye_x in EYE_X:
                x = _zero_box(x, EYE_Y, eye_x, height, width)
    if u[4] < params["mouth_occlusion_p"]:
        x = x if u[0] < params["eye_occlusion_p"] else x.clone()
        x = _zero_box(x, MOUTH_CENTER[1] + (u[7] - 0.5) * 0.04, MOUTH_CENTER[0],
                      _lerp(*MOUTH_HEIGHT, u[6]), _lerp(*MOUTH_WIDTH, u[5]))
    return x


def capture_shift_enabled(params: dict) -> bool:
    return (params["blur_p"] > 0 or params["downscale_p"] > 0 or params["normal_noise_p"] > 0
            or params["normal_relief_p"] > 0)


def _masked_finish(values: torch.Tensor, weight: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Divide filtered (map * valid) by filtered validity, renormalize normals, keep the original face mask."""
    values = values / weight.clamp_min(1e-6)
    lengths = _lengths(values[:3])
    values = torch.cat([values[:3] / lengths.clamp_min(1e-6), values[3:]], dim=0)
    keep = valid & (weight > 1e-6) & (lengths > 1e-6)
    return torch.where(keep, values, torch.zeros_like(values))


def masked_gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a 6 x H x W normal+albedo tensor, ignoring invalid (zero-normal) pixels."""
    valid = _lengths(x[:3]) > 0.5
    radius = max(1, int(math.ceil(3 * sigma)))
    taps = torch.arange(-radius, radius + 1, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (taps / sigma) ** 2)
    kernel = kernel / kernel.sum()
    stack = torch.cat([x * valid, valid.to(x.dtype)], dim=0)[None]  # 1 x 7 x H x W
    channels = stack.shape[1]
    stack = F.conv2d(stack, kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1), padding=(radius, 0), groups=channels)
    stack = F.conv2d(stack, kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1), padding=(0, radius), groups=channels)[0]
    return _masked_finish(stack[:6], stack[6:], valid)


def masked_downscale(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Area-downsample to factor * size and bilinear-upsample back, ignoring invalid pixels."""
    _, h, w = x.shape
    valid = _lengths(x[:3]) > 0.5
    stack = torch.cat([x * valid, valid.to(x.dtype)], dim=0)[None]
    low = F.interpolate(stack, size=(max(8, round(h * factor)), max(8, round(w * factor))), mode="area")
    stack = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)[0]
    return _masked_finish(stack[:6], stack[6:], valid)


def perturb_normals(x: torch.Tensor, noise: torch.Tensor, degrees: float) -> torch.Tensor:
    """Add isotropic Gaussian noise (scale tan(degrees)) to unit normals and renormalize; albedo untouched."""
    valid = _lengths(x[:3]) > 0.5
    normals = x[:3] + noise * math.tan(math.radians(degrees))
    normals = normals / _lengths(normals).clamp_min(1e-6)
    return torch.cat([torch.where(valid, normals, torch.zeros_like(normals)), x[3:]], dim=0)


def scale_relief(x: torch.Tensor, factor: float, depth_channel: int) -> torch.Tensor:
    """Scale the two in-plane normal components by factor (relief of a surface z * factor) and renormalize."""
    valid = _lengths(x[:3]) > 0.5
    scale = torch.full((3, 1, 1), float(factor), dtype=x.dtype)
    scale[depth_channel] = 1.0
    normals = x[:3] * scale
    normals = normals / _lengths(normals).clamp_min(1e-6)
    return torch.cat([torch.where(valid, normals, torch.zeros_like(normals)), x[3:]], dim=0)


def augmentation_needs_axes(params: dict) -> bool:
    return params["hflip_p"] > 0 or params["rotate_degrees"] > 0 or params["normal_relief_p"] > 0


def _lerp(low: float, high: float, fraction: float) -> float:
    return low + (high - low) * fraction


def scale_translate(x: torch.Tensor, scale: float, shift_x: float, shift_y: float) -> torch.Tensor:
    """Zoom about the centre by 1/scale and shift (source pixels), masked like data.masked_resize.

    Isotropic zoom and translation do not change normal directions; normals are
    only renormalized after interpolation. Pixels with < 50% valid support become zero.
    """
    _, h, w = x.shape
    theta = torch.tensor([[[scale, 0.0, 2 * shift_x / w], [0.0, scale, 2 * shift_y / h]]], dtype=x.dtype)
    valid = (_lengths(x[:3]) > 0.5).to(x.dtype)[None]
    grid = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
    numerator = F.grid_sample((x * valid[0])[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    weight = F.grid_sample(valid, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    values = numerator / weight.clamp_min(1e-6)
    lengths = _lengths(values[:3])
    keep = (weight >= VALIDITY_MIN_WEIGHT) & (lengths > 1e-6)
    values = torch.cat([values[:3] / lengths.clamp_min(1e-6), values[3:]], dim=0)
    return torch.where(keep, values, torch.zeros_like(values))


def augment_sample(x: torch.Tensor, generator: torch.Generator, params: dict, axes: dict | None) -> torch.Tensor:
    """Augment one preprocessed 6 x H x W tensor. The draw count is fixed per sample."""
    if x.ndim != 3 or x.shape[0] != 6:
        raise ValueError("Augmentation expects a 6 x H x W normal+albedo tensor")
    if not params.get("enabled", False):
        return x
    if augmentation_needs_axes(params) and axes is None:
        raise ValueError("Flip/rotation augmentation requires a measured normal axes report")
    _, h, w = x.shape
    u = torch.rand(DRAWS_PER_SAMPLE, generator=generator, dtype=torch.float64).tolist()
    noise = torch.randn((1, h, w), generator=generator, dtype=x.dtype)
    if occlusion_enabled(params):
        # Drawn after the legacy stream, so runs without occlusion keep bit-identical augmentations.
        occlusion = torch.rand(OCCLUSION_DRAWS, generator=generator, dtype=torch.float64).tolist()
        x = occlude_face(x, occlusion, params)
    dropout = (torch.rand(DROPOUT_DRAWS, generator=generator, dtype=torch.float64).tolist()
               if params["modality_dropout_p"] > 0 else None)  # also drawn only when enabled
    capture, normal_noise = None, None
    if capture_shift_enabled(params):  # drawn last and only when enabled: older runs keep their exact stream
        capture = torch.rand(CAPTURE_DRAWS, generator=generator, dtype=torch.float64).tolist()
        if params["normal_noise_p"] > 0:
            normal_noise = torch.randn((3, h, w), generator=generator, dtype=x.dtype)
    # Random resized square crop (area fraction) plus translation, identical for both branches.
    zoom = math.sqrt(_lerp(*params["crop_scale"], u[0]))
    room_x, room_y = (1 - zoom) * w / 2, (1 - zoom) * h / 2
    shift_x = (2 * u[1] - 1) * room_x + (2 * u[3] - 1) * params["translate_px"]
    shift_y = (2 * u[2] - 1) * room_y + (2 * u[4] - 1) * params["translate_px"]
    if zoom != 1 or shift_x or shift_y:
        x = scale_translate(x, zoom, shift_x, shift_y)
    if u[5] < params["hflip_p"] or params["rotate_degrees"] > 0:
        from .normal_axes import hflip_input, rotate_input
        if u[5] < params["hflip_p"]:
            x = hflip_input(x, axes)
        if params["rotate_degrees"] > 0:
            x = rotate_input(x, (2 * u[6] - 1) * params["rotate_degrees"], axes)
    if capture is not None:
        # Capture-shift simulation on both maps, before the albedo photometric jitter.
        if capture[0] < params["downscale_p"]:
            x = masked_downscale(x, _lerp(*params["downscale_factor"], capture[1]))
        if capture[2] < params["blur_p"]:
            x = masked_gaussian_blur(x, _lerp(*params["blur_sigma_px"], capture[3]))
        if capture[4] < params["normal_relief_p"]:
            low, high = (math.log(value) for value in params["normal_relief_scale"])
            x = scale_relief(x, math.exp(_lerp(low, high, capture[5])), int(axes["depth_channel"]))
        if capture[6] < params["normal_noise_p"]:
            x = perturb_normals(x, normal_noise, _lerp(*params["normal_noise_deg"], capture[7]))
    valid = _lengths(x[:3]) > 0.5
    gain, gamma = _lerp(*params["albedo_gain"], u[7]), _lerp(*params["albedo_gamma"], u[8])
    albedo = x[3:].clamp_min(0).pow(gamma) * gain + noise * (u[9] * params["albedo_noise_std"])
    x = torch.cat([x[:3], torch.where(valid, albedo, torch.zeros_like(albedo))], dim=0)
    if u[10] < params["erase_p"]:
        area = _lerp(*params["erase_area"], u[11]) * h * w
        low, high = (math.log(value) for value in params["erase_aspect"])
        aspect = math.exp(_lerp(low, high, u[12]))
        eh = min(h, max(1, round(math.sqrt(area * aspect))))
        ew = min(w, max(1, round(math.sqrt(area / aspect))))
        top, left = min(h - eh, int(u[13] * (h - eh + 1))), min(w - ew, int(u[14] * (w - ew + 1)))
        x = x.clone()
        x[:, top:top + eh, left:left + ew] = 0
    if dropout is not None and dropout[0] < params["modality_dropout_p"]:
        # Last step, so the albedo validity mask above still came from the normals.
        x = x.clone()
        if dropout[1] < 0.5:
            x[:3] = 0
        else:
            x[3:] = 0
    return x.contiguous()


def epoch_seed(seed: int, epoch: int) -> int:
    """Stable 63-bit seed per (run seed, epoch); unrelated to the sampler streams."""
    digest = hashlib.sha256(f"faceid.augment/{int(seed)}/{int(epoch)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


class SeededBatchSampler(Sampler):
    """Attach one reproducible augmentation seed to every index of an inner batch sampler.

    Seeds depend only on (seed, epoch, position within the epoch), so augmented
    inputs are identical for any DataLoader worker count and are reproduced
    exactly when training resumes at an epoch boundary. Yields [(index, seed)].
    """

    def __init__(self, batch_sampler, seed: int):
        self.batch_sampler, self.seed, self.epoch = batch_sampler, int(seed), 0

    def set_epoch(self, epoch: int):
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch
        if hasattr(self.batch_sampler, "set_epoch"):
            self.batch_sampler.set_epoch(epoch)

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        generator = torch.Generator().manual_seed(epoch_seed(self.seed, self.epoch))
        for batch in self.batch_sampler:
            seeds = torch.randint(0, 2**62, (len(batch),), generator=generator).tolist()
            yield [(int(index), int(value)) for index, value in zip(batch, seeds)]
