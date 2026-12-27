"""DigiFace-1M face pretraining of the C1 ConvNeXt backbone (step A: 2D gray images only).

DigiFace-1M (Bae et al., WACV 2023; Microsoft Research Use of Data Agreement, non-commercial research only) holds
synthetic identities rendered as 112 x 112 crops aligned to the ArcFace five-point template. Every image becomes a
C1-like albedo input:

* gray (ITU-R BT.601 luma of the RGB render), three identical channels like the Photoface albedo;
* warped by the eye-centre similarity of landmark_align_v1 (eyes at x 0.35 / 0.65, y 0.40 of the square frame),
  zero outside the source crop (Photoface pixels without a valid normal are zero as well);
* scaled so the median of the face box equals the Photoface train median (data.ALBEDO_FACE_MEDIAN_TARGET), i.e. the
  `face_median` normalization applied to an image that has lighting baked in.

Warping and augmentation run on the GPU in batches because Colab has two CPU cores. The objective is ArcFace over the
training identities. Held-out DigiFace identities and the Photoface validation albedo (zero-shot) are diagnostics only:
they never select a checkpoint, and the exported backbone is the one after the last epoch.

The export (`backbone_init.pt`) holds one backbone state dict; faceid.models.load_backbone_init copies it into the
branches a fine-tuning config names (configs C1P2D / C1P2DA).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import ALBEDO_FACE_BOX, ALBEDO_FACE_MEDIAN_TARGET, alignment_grid

EXPORT_FORMAT = "faceid_backbone_init_v1"
SOURCE_SIZE = 112
# ArcFace five-point template (insightface arcface_dst), pixel-centre coordinates of the 112 x 112 crop:
# eye centres image-left, image-right. DigiFace-1M crops are aligned to this template.
ARCFACE_EYES_112 = ((38.2946, 51.6963), (73.5318, 51.5014))
LUMA_BGR = (0.114, 0.587, 0.299)

DEFAULT_AUGMENTATION = {
    "crop_scale": [0.85, 1.0],     # area fraction of the random square crop (as C1)
    "translate_px": 8.0,           # output pixels at 224 (as C1)
    "hflip_p": 0.5,
    "rotate_degrees": 10.0,
    "gain": [0.7, 1.4],            # as C1 albedo_gain
    "gamma": [0.8, 1.25],          # as C1 albedo_gamma
    "noise_std": 0.01,             # sigma ~ U[0, value]
    "erase_p": 0.25, "erase_area": [0.02, 0.15], "erase_aspect": [0.3, 3.3],
    "blur_p": 0.3, "blur_sigma_px": [0.5, 3.0],      # not in C1: out-of-focus probes (notebook 24)
    "downscale_p": 0.2, "downscale_factor": [0.25, 0.5],
}
DEFAULTS = {
    "model": "convnext_small", "pretrained": True, "image_size": 224, "embedding_dim": 512,
    "epochs": 10, "batch_size": 128, "backbone_lr": 2e-4, "head_lr": 2e-3, "weight_decay": 0.05,
    "warmup_epochs": 1.0, "arcface_scale": 64.0, "arcface_margin": 0.5, "margin_warmup_epochs": 1.0,
    "holdout_identities": 200, "holdout_probes_per_identity": 10, "max_identities": None,
    "seed": 20261125, "amp": True, "device": "cuda", "decode_threads": 8, "log_every": 100,
    "augmentation": DEFAULT_AUGMENTATION, "photoface": None,
}


# ----------------------------------------------------------------------------------------------- data

def scan_identities(roots) -> list[tuple[str, list[Path]]]:
    """[(identity, sorted image paths)] over every numeric identity folder below the given roots."""
    found = {}
    for root in [roots] if isinstance(roots, (str, Path)) else roots:
        for folder in Path(root).rglob("*"):
            if folder.is_dir() and folder.name.isdigit():
                images = sorted((p for p in folder.glob("*.png")), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
                if images:
                    if folder.name in found:
                        raise ValueError(f"Identity {folder.name} appears twice")
                    found[folder.name] = images
    if not found:
        raise FileNotFoundError(f"No DigiFace identity folders under {roots}")
    return [(identity, found[identity]) for identity in sorted(found, key=int)]


def read_gray(path: Path) -> np.ndarray:
    # PIL, not OpenCV: cv2's import replaces its own module object, so a first `import cv2` racing in several
    # decoder threads can see a half-initialized module (Colab: "module 'cv2' has no attribute 'imread'").
    from PIL import Image
    with Image.open(path) as handle:
        image = np.asarray(handle.convert("RGB"))
    if image.shape[:2] != (SOURCE_SIZE, SOURCE_SIZE):
        raise ValueError(f"Expected a {SOURCE_SIZE}x{SOURCE_SIZE} image: {path}")
    gray = image.astype(np.float32) @ np.asarray(LUMA_BGR[::-1], np.float32)  # RGB order
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def load_images(paths: list[Path], threads: int = 8) -> torch.Tensor:
    """uint8 N x 112 x 112 gray images, decoded in threads (PIL releases the GIL while decoding)."""
    from PIL import Image  # import once in the calling thread, before the pool starts
    del Image
    out = np.empty((len(paths), SOURCE_SIZE, SOURCE_SIZE), np.uint8)

    def work(index):
        out[index] = read_gray(paths[index])
    with ThreadPoolExecutor(max(1, threads)) as pool:
        list(pool.map(work, range(len(paths)), chunksize=256))
    return torch.from_numpy(out)


def split_identities(identities: list[str], holdout: int) -> tuple[list[str], list[str]]:
    """Deterministic held-out identities: the `holdout` smallest SHA256 of the identity name."""
    if not 0 <= holdout < len(identities) - 1:
        raise ValueError("holdout_identities must leave at least two training identities")
    ranked = sorted(identities, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    held = set(ranked[:holdout])
    return [i for i in identities if i not in held], [i for i in identities if i in held]


# ------------------------------------------------------------------------------------------ geometry

def base_theta(image_size: int = 224) -> torch.Tensor:
    """2 x 3 affine (normalized coords, align_corners=False) from the C1 output frame to the 112 crop.

    Fitted to data.alignment_grid with the ArcFace template eyes, so the warp is exactly landmark_align_v1's.
    """
    grid, _ = alignment_grid(np.asarray(ARCFACE_EYES_112), (SOURCE_SIZE, SOURCE_SIZE), image_size)
    centers = (np.arange(image_size) + 0.5) / image_size * 2 - 1
    u, v = np.meshgrid(centers, centers, indexing="xy")
    design = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 1)
    target = grid[0].reshape(-1, 2).numpy().astype(np.float64)
    theta, *_ = np.linalg.lstsq(design, target, rcond=None)
    return torch.from_numpy(theta.T.astype(np.float32))


def _uniform(generator, n, low, high):
    return low + (high - low) * torch.rand(n, generator=generator)


def random_similarity(n: int, generator: torch.Generator, aug: dict, image_size: int) -> torch.Tensor:
    """n x 3 x 3 output-frame similarity (zoom = sqrt(crop area), rotation, translation, mirror)."""
    zoom = _uniform(generator, n, *aug["crop_scale"]).sqrt()
    angle = torch.deg2rad(_uniform(generator, n, -aug["rotate_degrees"], aug["rotate_degrees"]))
    shift = _uniform(generator, 2 * n, -1, 1).view(n, 2) * aug["translate_px"] * 2 / image_size
    flip = torch.where(torch.rand(n, generator=generator) < aug["hflip_p"], -1.0, 1.0)
    c, s = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    m = torch.zeros(n, 3, 3)
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = c * flip, -s, s * flip, c
    m[:, :2, 2], m[:, 2, 2] = shift, 1
    return m


# ------------------------------------------------------------------------------------- photometrics

def normalize_face_median(x: torch.Tensor) -> torch.Tensor:
    """Scale each B x 1 x H x W image so the median of its positive face-box pixels is the Photoface target."""
    h, w = x.shape[-2:]
    y0, y1, x0, x1 = ALBEDO_FACE_BOX
    box = x[:, 0, int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].flatten(1)
    box = torch.where(box > 0, box, torch.full_like(box, float("nan")))
    median = torch.nanmedian(box, dim=1).values
    scale = torch.where(torch.isfinite(median), ALBEDO_FACE_MEDIAN_TARGET / median.clamp_min(1e-4), torch.ones_like(median))
    return x * scale.view(-1, 1, 1, 1)


def gaussian_blur(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Separable Gaussian blur with one sigma (pixels) per image; zero padding like the masked Photoface maps."""
    radius = int(math.ceil(3 * float(sigma.max())))
    taps = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (taps[None] / sigma[:, None].to(x)) ** 2)
    kernel = kernel / kernel.sum(1, keepdim=True)
    b, _, h, w = x.shape
    y = F.conv2d(x.view(1, b, h, w), kernel.view(b, 1, -1, 1), padding=(radius, 0), groups=b)
    y = F.conv2d(y, kernel.view(b, 1, 1, -1), padding=(0, radius), groups=b)
    weight = F.conv2d(F.conv2d((x > 0).to(x).view(1, b, h, w), kernel.view(b, 1, -1, 1), padding=(radius, 0), groups=b),
                      kernel.view(b, 1, 1, -1), padding=(0, radius), groups=b)
    return torch.where(x.view(1, b, h, w) > 0, y / weight.clamp_min(1e-6), 0.0).view(b, 1, h, w)


def make_batch(images: torch.Tensor, image_size: int, *, train: bool, generator: torch.Generator | None = None,
               aug: dict | None = None, theta0: torch.Tensor | None = None) -> torch.Tensor:
    """uint8 B x 112 x 112 (any device) -> float B x 3 x S x S albedo-like inputs on the same device."""
    device = images.device
    n = images.shape[0]
    theta0 = (base_theta(image_size) if theta0 is None else theta0).to(device)
    theta = theta0.expand(n, 2, 3)
    if train:
        if generator is None or aug is None:
            raise ValueError("Training batches need a generator and augmentation parameters")
        m = random_similarity(n, generator, aug, image_size).to(device)
        base = torch.cat([theta0, torch.tensor([[0.0, 0.0, 1.0]], device=device)])
        theta = (base @ m)[:, :2]
    x = images.unsqueeze(1).float() / 255.0
    grid = F.affine_grid(theta, (n, 1, image_size, image_size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    valid = F.grid_sample(torch.ones_like(images.unsqueeze(1), dtype=torch.float32), grid, mode="bilinear",
                          padding_mode="zeros", align_corners=False) > 0.5
    x = torch.where(valid, x.clamp_min(1e-4), 0.0)   # valid pixels stay positive (black hair is not "invalid")
    if train:
        u = torch.rand(n, 6, generator=generator)
        blur_cpu = u[:, 0] < aug["blur_p"]
        if blur_cpu.any():
            blur = blur_cpu.to(device)
            sigma = _uniform(generator, int(blur_cpu.sum()), *aug["blur_sigma_px"])
            x[blur] = gaussian_blur(x[blur], sigma.to(device))
        small_cpu = u[:, 1] < aug["downscale_p"]
        if small_cpu.any():
            small = small_cpu.to(device)
            factor = float(_uniform(generator, 1, *aug["downscale_factor"]))
            size = max(8, round(image_size * factor))
            low = F.interpolate(x[small], size=(size, size), mode="area")
            x[small] = torch.where(valid[small], F.interpolate(low, size=(image_size, image_size), mode="bilinear",
                                                               align_corners=False).clamp_min(1e-4), 0.0)
    x = normalize_face_median(x)
    if train:
        gain = _uniform(generator, n, *aug["gain"]).to(device).view(-1, 1, 1, 1)
        gamma = _uniform(generator, n, *aug["gamma"]).to(device).view(-1, 1, 1, 1)
        noise = (_uniform(generator, n, 0.0, aug["noise_std"]).to(device).view(-1, 1, 1, 1)
                 * torch.randn(x.shape, generator=None, device=device))
        x = torch.where(valid, (gain * x.clamp_min(1e-4) ** gamma + noise).clamp_min(0.0), 0.0)
        erase = u[:, 2] < aug["erase_p"]
        for i in torch.nonzero(erase).flatten().tolist():
            area = float(_uniform(generator, 1, *aug["erase_area"])) * image_size ** 2
            log_low, log_high = math.log(aug["erase_aspect"][0]), math.log(aug["erase_aspect"][1])
            aspect = math.exp(float(_uniform(generator, 1, log_low, log_high)))
            h = min(image_size, max(1, round(math.sqrt(area * aspect))))
            w = min(image_size, max(1, round(math.sqrt(area / aspect))))
            top = int(torch.randint(0, image_size - h + 1, (1,), generator=generator))
            left = int(torch.randint(0, image_size - w + 1, (1,), generator=generator))
            x[i, :, top:top + h, left:left + w] = 0
    return x.expand(-1, 3, -1, -1).contiguous()


# ------------------------------------------------------------------------------------------- training

def resolve_config(config: dict) -> dict:
    merged = {**copy.deepcopy(DEFAULTS), **copy.deepcopy(config)}
    merged["augmentation"] = {**copy.deepcopy(DEFAULT_AUGMENTATION), **(config.get("augmentation") or {})}
    unknown = sorted(set(merged) - set(DEFAULTS) - {"digiface_roots", "output_dir"})
    if unknown:
        raise ValueError(f"Unknown pretraining keys: {unknown}")
    unknown = sorted(set(merged["augmentation"]) - set(DEFAULT_AUGMENTATION))
    if unknown:
        raise ValueError(f"Unknown augmentation keys: {unknown}")
    for key in ("digiface_roots", "output_dir"):
        if not merged.get(key):
            raise ValueError(f"Pretraining config needs {key}")
    if merged["epochs"] < 1 or merged["batch_size"] < 2:
        raise ValueError("epochs must be >= 1 and batch_size >= 2")
    return merged


def learning_rate_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.inference_mode()
def embed_batches(model, images: torch.Tensor, image_size: int, device, batch: int = 256, features: bool = False):
    theta0 = base_theta(image_size)
    out = []
    for start in range(0, len(images), batch):
        x = make_batch(images[start:start + batch].to(device), image_size, train=False, theta0=theta0)
        out.append(_embed(model, x, features).float().cpu())
    return F.normalize(torch.cat(out), dim=1)


def _embed(model, x, features):
    if features:
        return model.backbones["albedo"](x)
    return model.embed(x)


def rank1(gallery: torch.Tensor, gallery_labels, probe: torch.Tensor, probe_labels) -> float:
    best = (probe @ gallery.T).argmax(1)
    return float((np.asarray(gallery_labels)[best.numpy()] == np.asarray(probe_labels)).mean())


class PhotofaceProbe:
    """Zero-shot Photoface validation albedo (landmark_align_v1, face_median), cross-day Rank-1 of v2 (diagnostic)."""

    def __init__(self, spec: dict, image_size: int):
        from .data import FaceDataset
        from .landmarks import load_landmarks
        from .normal_axes import load_axes
        landmarks, axes = load_landmarks(spec["landmarks_csv"]), load_axes(spec["axes_path"])
        options = dict(preprocess_variant="landmark_align_v1", landmarks=landmarks, axes=axes,
                       albedo_normalization="face_median")
        gallery = FaceDataset(spec["gallery_manifest"], spec["data_root"], image_size, "albedo", **options)
        probe = FaceDataset(spec["probe_manifest"], spec["data_root"], image_size, "albedo", **options)
        self.gallery_x = torch.stack([gallery[i][0] for i in range(len(gallery))])
        self.probe_x = torch.stack([probe[i][0] for i in range(len(probe))])
        self.gallery_ids = [r["id"] for r in gallery.rows]
        dates = {r["id"]: r["capture_date"] for r in gallery.rows}
        self.probe_ids = [r["id"] for r in probe.rows]
        self.cross = np.array([r["capture_date"] != dates[r["id"]] for r in probe.rows])

    @torch.inference_mode()
    def score(self, model, device) -> dict:
        result = {}
        for name, features in (("embedding", False), ("backbone", True)):
            g = F.normalize(torch.cat([_embed(model, self.gallery_x[s:s + 64].to(device), features).float().cpu()
                                       for s in range(0, len(self.gallery_x), 64)]), dim=1)
            p = F.normalize(torch.cat([_embed(model, self.probe_x[s:s + 64].to(device), features).float().cpu()
                                       for s in range(0, len(self.probe_x), 64)]), dim=1)
            correct = np.asarray(self.gallery_ids)[(p @ g.T).argmax(1).numpy()] == np.asarray(self.probe_ids)
            result[name] = {"cross_day_correct": int(correct[self.cross].sum()), "cross_day_total": int(self.cross.sum()),
                            "all_correct": int(correct.sum()), "all_total": len(correct)}
        return result


def export_backbone(model, path: Path, meta: dict) -> str:
    state = {k: v.detach().float().cpu().clone() for k, v in model.backbones["albedo"].state_dict().items()}
    payload = {"format": EXPORT_FORMAT, "model": model.model_name, "backbone_state": state, "meta": meta}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _log(output: Path, record: dict):
    with (output / "pretrain_log.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


def pretrain(config: dict, resume: bool = True, stop_after_epochs: int | None = None) -> dict:
    from .models import FaceEncoder
    cfg = resolve_config(config)
    device = cfg["device"] if cfg["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"] % 2**32)

    identities = scan_identities(cfg["digiface_roots"])
    if cfg["max_identities"]:
        identities = identities[:cfg["max_identities"]]
    train_ids, held_ids = split_identities([i for i, _ in identities], cfg["holdout_identities"])
    by_id = dict(identities)
    train_paths = [p for i in train_ids for p in by_id[i]]
    train_labels = torch.tensor([k for k, i in enumerate(train_ids) for _ in by_id[i]])
    id_digest = hashlib.sha256("\n".join(train_ids).encode()).hexdigest()
    started = time.time()
    train_images = load_images(train_paths, cfg["decode_threads"])
    held = [(i, by_id[i][0], by_id[i][1:1 + cfg["holdout_probes_per_identity"]]) for i in held_ids]
    held_gallery = load_images([g for _, g, _ in held], cfg["decode_threads"])
    held_probe = load_images([p for _, _, ps in held for p in ps], cfg["decode_threads"])
    held_probe_ids = [i for i, _, ps in held for _ in ps]
    _log(output, {"event": "data", "train_identities": len(train_ids), "train_images": len(train_paths),
                  "held_identities": len(held_ids), "held_probes": len(held_probe_ids), "train_ids_sha256": id_digest,
                  "decode_seconds": round(time.time() - started, 1)})
    photoface = PhotofaceProbe(cfg["photoface"], cfg["image_size"]) if cfg["photoface"] else None

    model = FaceEncoder(cfg["model"], "albedo", cfg["embedding_dim"], len(train_ids), cfg["pretrained"],
                        loss_type="arcface", arcface_scale=cfg["arcface_scale"], arcface_margin=cfg["arcface_margin"])
    model = model.to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": list(model.backbones.parameters()), "lr": cfg["backbone_lr"], "base_lr": cfg["backbone_lr"]},
        {"params": list(model.projection.parameters()) + list(model.classifier.parameters()),
         "lr": cfg["head_lr"], "base_lr": cfg["head_lr"]}], weight_decay=cfg["weight_decay"])
    amp = cfg["amp"] and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps_per_epoch = len(train_paths) // cfg["batch_size"]
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup = int(cfg["warmup_epochs"] * steps_per_epoch)
    margin_warmup = max(1, int(cfg["margin_warmup_epochs"] * steps_per_epoch))
    history, start_epoch = [], 0
    last = output / "last.pt"
    if resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["train_ids_sha256"] != id_digest or state["config"] != cfg:
            raise ValueError("last.pt belongs to a different pretraining config or identity list")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"]); history, start_epoch = state["history"], state["epoch"] + 1
        _log(output, {"event": "resume", "next_epoch": start_epoch})
    elif photoface is not None:
        model.eval()
        _log(output, {"event": "photoface_zero_shot", "epoch": -1, "note": "ImageNet backbone before pretraining",
                      **photoface.score(model, device)})

    theta0 = base_theta(cfg["image_size"])
    end_epoch = cfg["epochs"] if stop_after_epochs is None else min(cfg["epochs"], start_epoch + stop_after_epochs)
    for epoch in range(start_epoch, end_epoch):
        model.train()
        generator = torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch)
        order = torch.randperm(len(train_paths), generator=generator)
        t0, running, seen, correct = time.time(), 0.0, 0, 0
        for step in range(steps_per_epoch):
            global_step = epoch * steps_per_epoch + step
            factor = learning_rate_factor(global_step, total_steps, warmup)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            model.arcface_margin = cfg["arcface_margin"] * min(1.0, (global_step + 1) / margin_warmup)
            index = order[step * cfg["batch_size"]:(step + 1) * cfg["batch_size"]]
            x = make_batch(train_images[index].to(device, non_blocking=True), cfg["image_size"], train=True,
                           generator=generator, aug=cfg["augmentation"], theta0=theta0)
            x = x.to(memory_format=torch.channels_last)
            y = train_labels[index].to(device)
            with torch.autocast(device_type="cuda" if amp else "cpu", dtype=torch.float16, enabled=amp):
                embeddings = model.embed(x)
            logits = model.classification_logits(embeddings.float(), y)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {step}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                correct += int((model.classification_logits(embeddings.float().detach()).argmax(1) == y).sum())
            running += float(loss.detach()) * len(y); seen += len(y)
            if (step + 1) % cfg["log_every"] == 0 or step + 1 == steps_per_epoch:
                _log(output, {"event": "progress", "epoch": epoch, "step": step + 1, "steps": steps_per_epoch,
                              "loss": round(running / seen, 4), "train_accuracy": round(correct / seen, 4),
                              "margin": round(model.arcface_margin, 3), "lr_factor": round(factor, 4),
                              "images_per_second": round(seen / (time.time() - t0), 1)})
        model.eval()
        record = {"event": "epoch", "epoch": epoch, "loss": running / seen, "train_accuracy": correct / seen,
                  "minutes": round((time.time() - t0) / 60, 2)}
        g = embed_batches(model, held_gallery, cfg["image_size"], device)
        p = embed_batches(model, held_probe, cfg["image_size"], device)
        record["holdout_rank1"] = rank1(g, held_ids, p, held_probe_ids)
        if photoface is not None:
            record["photoface_zero_shot"] = photoface.score(model, device)
        history.append(record)
        _log(output, record)
        tmp = last.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "history": history, "config": cfg, "train_ids_sha256": id_digest}, tmp)
        os.replace(tmp, last)
    complete = bool(history) and history[-1]["epoch"] == cfg["epochs"] - 1
    report = {"complete": complete, "epochs_completed": len(history), "history": history,
              "train_identities": len(train_ids), "train_images": len(train_paths), "train_ids_sha256": id_digest}
    if complete:
        meta = {"source": "DigiFace-1M", "license": "Microsoft Research Use of Data Agreement v1.0 (non-commercial)",
                "train_identities": len(train_ids), "train_images": len(train_paths), "train_ids_sha256": id_digest,
                "epochs": cfg["epochs"], "selected": "last epoch (no checkpoint selection)",
                "input": "gray luma, landmark_align_v1 eye frame, face_median brightness, 3 identical channels",
                "final": history[-1], "config": {k: v for k, v in cfg.items() if k not in ("digiface_roots", "output_dir", "photoface")}}
        report["backbone_init"] = str(output / "backbone_init.pt")
        report["backbone_init_sha256"] = export_backbone(model, output / "backbone_init.pt", meta)
    (output / "pretrain_report.json").write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON pretraining config")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--stop-after-epochs", type=int)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    report = pretrain(config, resume=not args.no_resume, stop_after_epochs=args.stop_after_epochs)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
