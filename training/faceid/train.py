"""Train identity embeddings with validation selection and optional test monitoring."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from .contrastive import (ContrastivePKSampler, CrossBatchMemory, contrastive_loss, load_expression_scores, load_teacher,
                          resolve_contrastive, teacher_neighbors, uses_teacher_targets)
from .augment import SeededBatchSampler, augmentation_needs_axes, occlusion_enabled, resolve_augmentation
from .data import (ALBEDO_NORMALIZATIONS, NORMAL_NORMALIZATIONS, FR_SIZE, LANDMARK_VARIANTS, FaceDataset, PREPROCESS_VARIANTS, dataset_options,
                   preprocess_version_for, sha256_file)
from .evaluate import evaluate_model, load_checkpoint
from .models import ARCHITECTURE_VERSION, FR_MODELS, build_model, load_backbone_init
from .losses import batch_hard_triplet_loss, supervised_contrastive_loss, hybrid_identity_loss
from .sampling import IdentityBalancedBatchSampler, PKBatchSampler, CoveragePairBatchSampler

PATH_KEYS = ("train_manifest", "validation_gallery_manifest", "validation_probe_manifest", "data_root", "output_dir")
TEST_PATH_KEYS = ("test_gallery_manifest", "test_probe_manifest")
RESUME_RUNTIME_KEYS = {"output_dir", "device", "workers", "num_threads", "cpu_threads", "config_path",
                       "data_root", "train_manifest", "validation_gallery_manifest", "validation_probe_manifest",
                       "test_gallery_manifest", "test_probe_manifest",
                       "progress_every_batches", "normal_axes_path", "landmarks_csv", "contrastive_teacher_path",
                       "expression_scores_path", "fr_onnx_path", "backbone_init_path", "attribute_labels_path"}
# Asset contents (not machine-specific paths) are pinned in checkpoints via SHA256.
ASSET_PATH_KEYS = ("normal_axes_path", "landmarks_csv", "contrastive_teacher_path", "expression_scores_path",
                   "fr_onnx_path", "backbone_init_path", "attribute_labels_path")
# Only attributes that change between sessions of one person may be removed from the identity embedding;
# gender, spectacles and facial hair belong to the person and stay.
ADVERSARY_ATTRIBUTES = ("Emotion", "Pose")
DEFAULT_SELECTION_METRIC = "validation.closed_set.rank1"
SELECTION_METRICS = {
    "validation.closed_set.rank1", "validation.closed_set.macro_rank1",
    "validation.cross_day_closed_set.rank1", "validation.cross_day_closed_set.macro_rank1",
}


def loss_config_defaults(config: dict) -> dict:
    """Normalize legacy CE configs without changing their objective on resume."""
    return {"loss_type": "cross_entropy", "arcface_scale": 64.0,
            "arcface_margin": 0.5, "monitor_test": False,
            "selection_metric": DEFAULT_SELECTION_METRIC,
            "sampler_type": "shuffle", "pk_identities": 4, "pk_sessions": 2,
            "identity_balance_capture_dates": False, "pk_prefer_cross_day": False,
            "batches_per_epoch": None, "triplet_margin": 0.2,
            "triplet_distance": "squared_euclidean", "triplet_mining": "batch_hard",
            "supcon_temperature": 0.07, "coverage_batch_size": 2, "pair_identities": 1,
            "mixed_prefer_cross_day": True, "metric_cross_day_only": True,
            "metric_loss_weight": .1, "augmentation": None, "normal_axes_path": None,
            "ema_decay": None, "unfreeze_warmup_epochs": 0, "preprocess_variant": "resize_pad_v1",
            "landmarks_csv": None, "contrastive": None, "contrastive_teacher_path": None,
            "expression_scores_path": None, "fr_onnx_path": None,
            "backbone_init_path": None, "backbone_init_branches": None,
            "albedo_normalization": None, "normal_normalization": None, "attribute_adversary": None, "attribute_labels_path": None,
            "attribute_heads": None, **config}


def resolve_attribute_adversary(value, labels_path, labels_used_elsewhere: bool = False) -> dict | None:
    if value is None:
        if labels_path and not labels_used_elsewhere:
            raise ValueError("attribute_labels_path is only used by attribute_adversary or attribute_heads")
        return None
    keys = {"attributes", "weight", "grl_max", "hidden"}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"attribute_adversary must be an object with exactly {sorted(keys)}")
    attributes = value["attributes"]
    if (not isinstance(attributes, list) or not attributes or len(set(attributes)) != len(attributes)
            or not set(attributes) <= set(ADVERSARY_ATTRIBUTES)):
        raise ValueError(f"attribute_adversary.attributes must be distinct session attributes from {ADVERSARY_ATTRIBUTES}")
    for key in ("weight", "grl_max"):
        number = value[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"attribute_adversary.{key} must be finite and positive")
    if isinstance(value["hidden"], bool) or not isinstance(value["hidden"], int) or value["hidden"] < 8:
        raise ValueError("attribute_adversary.hidden must be an integer >= 8")
    if not labels_path:
        raise ValueError("attribute_adversary requires attribute_labels_path")
    return {"attributes": list(attributes), "weight": float(value["weight"]), "grl_max": float(value["grl_max"]),
            "hidden": value["hidden"]}


# Multi-task heads may learn any binary attribute of encoded_metadata.csv.
HEAD_ATTRIBUTES = ("Spectacles", "Emotion", "Gender", "Facial_Hair", "Pose")
HEAD_MODES = ("shared", "disentangle")
HEAD_BALANCING = ("fixed", "uncertainty")


def resolve_attribute_heads(value, labels_path) -> dict | None:
    """Multi-task attribute heads: {"attributes", "mode", "hidden", "balancing", "weight"} and optionally
    "adversarial" (disentangle only: a gradient-reversed head per attribute on the remainder, as the reference thesis)."""
    if value is None:
        return None
    keys = {"attributes", "mode", "hidden", "balancing", "weight"}
    if not isinstance(value, dict) or not keys <= set(value) <= keys | {"adversarial"}:
        raise ValueError(f"attribute_heads must be an object with exactly {sorted(keys)} (+ optional 'adversarial')")
    adversarial = value.get("adversarial", False)
    if not isinstance(adversarial, (bool, dict)):
        raise ValueError("attribute_heads.adversarial must be true, false or an object")
    if adversarial and value["mode"] != "disentangle":
        raise ValueError("attribute_heads.adversarial needs mode 'disentangle'")
    attributes = value["attributes"]
    if (not isinstance(attributes, list) or not attributes or len(set(attributes)) != len(attributes)
            or not set(attributes) <= set(HEAD_ATTRIBUTES)):
        raise ValueError(f"attribute_heads.attributes must be distinct attributes from {HEAD_ATTRIBUTES}")
    if isinstance(adversarial, dict):  # bounded confusion adversary (see AttributeHeads)
        if set(adversarial) != {"attributes", "loss", "weight"}:
            raise ValueError("attribute_heads.adversarial object needs exactly attributes, loss, weight")
        chosen = adversarial["attributes"]
        if (not isinstance(chosen, list) or not chosen or len(set(chosen)) != len(chosen)
                or not set(chosen) <= set(attributes)):
            raise ValueError("attribute_heads.adversarial.attributes must be distinct attributes of attribute_heads")
        if adversarial["loss"] != "confusion":
            raise ValueError("attribute_heads.adversarial.loss must be 'confusion' (use true for the reversed heads)")
        w = adversarial["weight"]
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0:
            raise ValueError("attribute_heads.adversarial.weight must be finite and positive")
    if value["mode"] not in HEAD_MODES:
        raise ValueError(f"attribute_heads.mode must be one of {HEAD_MODES}")
    if value["balancing"] not in HEAD_BALANCING:
        raise ValueError(f"attribute_heads.balancing must be one of {HEAD_BALANCING}")
    weight = value["weight"]
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("attribute_heads.weight must be finite and positive")
    if isinstance(value["hidden"], bool) or not isinstance(value["hidden"], int) or value["hidden"] < 8:
        raise ValueError("attribute_heads.hidden must be an integer >= 8")
    if not labels_path:
        raise ValueError("attribute_heads requires attribute_labels_path")
    resolved = {"attributes": list(attributes), "mode": value["mode"], "hidden": value["hidden"],
                "balancing": value["balancing"], "weight": float(weight)}
    if isinstance(adversarial, dict):
        resolved["adversarial"] = {"attributes": list(adversarial["attributes"]), "loss": "confusion",
                                   "weight": float(adversarial["weight"])}
    elif adversarial:  # key only when set: configs of the earlier multi-task runs resolve exactly as before
        resolved["adversarial"] = True
    return resolved


def class_balanced_weights(labels: torch.Tensor) -> torch.Tensor:
    """A x 2 cross-entropy weights n / (2 n_c) per value of each binary attribute column."""
    positives = labels.sum(0).float()
    if ((positives == 0) | (positives == len(labels))).any():
        raise ValueError("Every attribute needs both values among the training sessions")
    return torch.stack([len(labels) / (2 * (len(labels) - positives)), len(labels) / (2 * positives)], dim=1)


def load_attribute_labels(path, rows, attributes) -> torch.Tensor:
    """N x A binary labels for the training rows, read from metadata (never from model output)."""
    import csv
    with open(path, encoding="utf-8-sig", newline="") as stream:
        table = {(row["id"], row["session"]): row for row in csv.DictReader(stream)}
    labels = []
    for row in rows:
        entry = table.get((row["id"], row["session"]))
        if entry is None:
            raise ValueError(f"attribute_labels_path has no row for {row['id']}/{row['session']}")
        values = [entry[attribute] for attribute in attributes]
        if any(value not in {"0", "1"} for value in values):
            raise ValueError(f"Attributes of {row['id']}/{row['session']} must be 0/1, got {values}")
        labels.append([int(value) for value in values])
    return torch.tensor(labels, dtype=torch.long)


def confusion_ramp(config: dict, epoch: int, batch_index: int, batches: int) -> float:
    """DANN-shaped ramp 0 -> 1 over the epochs after the backbone is unfrozen (0 while it is frozen)."""
    frozen = config["freeze_epochs"]
    span = max(1, (config["epochs"] - frozen) * batches)
    progress = min(1.0, max(0.0, ((epoch - frozen) * batches + batch_index) / span))
    return grl_coefficient(progress, 1.0)


def grl_coefficient(progress: float, maximum: float) -> float:
    """DANN schedule: 0 at the start of training, rising smoothly to `maximum`."""
    return maximum * (2 / (1 + math.exp(-10 * progress)) - 1)


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    config = loss_config_defaults(json.loads(path.read_text(encoding="utf-8-sig")))
    required = set(PATH_KEYS) | {"model", "modality", "image_size", "embedding_dim", "pretrained",
                               "freeze_epochs", "epochs", "batch_size", "backbone_lr", "head_lr",
                               "weight_decay", "seed", "workers", "device"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Missing config keys: {sorted(missing)}")
    for key in PATH_KEYS:
        config[key] = str((path.parent / config[key]).resolve())
    if not isinstance(config["monitor_test"], bool):
        raise ValueError("monitor_test must be an explicit JSON boolean")
    if config["monitor_test"] and any(not config.get(key) for key in TEST_PATH_KEYS):
        raise ValueError("Test monitoring requires test_gallery_manifest and test_probe_manifest")
    for key in TEST_PATH_KEYS:
        if config.get(key):
            config[key] = str((path.parent / config[key]).resolve())
    if config["loss_type"] not in {"cross_entropy", "arcface", "triplet", "supcon", "arcface_triplet", "arcface_supcon",
                                  "contrastive"}:
        raise ValueError("Unsupported loss_type")
    if not isinstance(config["selection_metric"], str) or config["selection_metric"] not in SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {sorted(SELECTION_METRICS)}")
    if config["sampler_type"] not in {"shuffle", "pk", "identity_balanced", "coverage_pairs", "contrastive_pk"}:
        raise ValueError("sampler_type must be shuffle, pk, identity_balanced, coverage_pairs or contrastive_pk")
    if (config["loss_type"] == "contrastive") != (config["sampler_type"] == "contrastive_pk"):
        raise ValueError("loss_type contrastive and sampler_type contrastive_pk must be used together")
    if config["loss_type"] == "contrastive":
        config["contrastive"] = resolve_contrastive(config["contrastive"], bool(config["contrastive_teacher_path"]))
        if config["batch_size"] != (config["contrastive"]["pk_identities"] * config["contrastive"]["pk_slots"]
                                    + config["contrastive"]["negative_only_slots"]):
            raise ValueError("batch_size must equal contrastive.pk_identities * contrastive.pk_slots + negative_only_slots")
        if config["batches_per_epoch"] is None:
            raise ValueError("contrastive_pk requires an explicit batches_per_epoch")
        if config["contrastive"]["expression_spread_p"] > 0 and not config["expression_scores_path"]:
            raise ValueError("contrastive.expression_spread_p requires expression_scores_path")
    elif config["contrastive"] is not None or config["contrastive_teacher_path"] is not None:
        raise ValueError("contrastive settings require loss_type contrastive")
    for key in ("identity_balance_capture_dates", "pk_prefer_cross_day", "mixed_prefer_cross_day", "metric_cross_day_only"):
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be an explicit JSON boolean")
    if config["identity_balance_capture_dates"] and config["sampler_type"] != "identity_balanced":
        raise ValueError("identity_balance_capture_dates requires the identity_balanced sampler")
    if config["pk_prefer_cross_day"] and config["sampler_type"] != "pk":
        raise ValueError("pk_prefer_cross_day requires the PK sampler")
    if config["loss_type"] in {"triplet", "supcon"} and config["sampler_type"] != "pk":
        raise ValueError("Triplet/SupCon require the distinct-session PK sampler")
    if config["loss_type"] in {"arcface_triplet", "arcface_supcon"} and config["sampler_type"] != "coverage_pairs":
        raise ValueError("Hybrid objectives require coverage_pairs to retain full training coverage")
    value = config["metric_loss_weight"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("metric_loss_weight must be finite and nonnegative")
    if config["sampler_type"] == "coverage_pairs":
        for key in ("coverage_batch_size", "pair_identities"):
            if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
                raise ValueError(f"{key} must be an integer >= 1")
        if config["batch_size"] != config["coverage_batch_size"] + 2 * config["pair_identities"]:
            raise ValueError("batch_size must equal coverage_batch_size + 2 * pair_identities")
    if config["sampler_type"] == "pk":
        for key in ("pk_identities", "pk_sessions"):
            if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 2:
                raise ValueError(f"{key} must be an integer >= 2")
        if config["batch_size"] != config["pk_identities"] * config["pk_sessions"]:
            raise ValueError("batch_size must equal pk_identities * pk_sessions")
    if config["batches_per_epoch"] is not None:
        value = config["batches_per_epoch"]
        if config["sampler_type"] not in {"pk", "identity_balanced", "coverage_pairs", "contrastive_pk"} or isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("batches_per_epoch must be a positive integer for a batch sampler")
    for key in ("triplet_margin", "supcon_temperature"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if config["triplet_distance"] != "squared_euclidean" or config["triplet_mining"] != "batch_hard":
        raise ValueError("Supported Triplet variant is batch_hard with squared_euclidean distance")
    for key in ("arcface_scale", "arcface_margin"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if config["arcface_scale"] <= 0 or not 0 <= config["arcface_margin"] < math.pi / 2:
        raise ValueError("ArcFace requires scale > 0 and 0 <= margin < pi/2 radians")
    validate_final_training_keys(config, path)
    config["attribute_heads"] = resolve_attribute_heads(config["attribute_heads"], config["attribute_labels_path"])
    config["attribute_adversary"] = resolve_attribute_adversary(config["attribute_adversary"],
                                                                config["attribute_labels_path"],
                                                                labels_used_elsewhere=config["attribute_heads"] is not None)
    config["config_path"] = str(path)
    config.setdefault("amp", False)
    if not isinstance(config["pretrained"], bool) or not isinstance(config["amp"], bool):
        raise ValueError("pretrained and amp must be explicit JSON booleans")
    for key in ("epochs", "batch_size", "image_size", "embedding_dim"):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["model"] not in {"tiny_conv", "convnext_tiny", "convnext_small", "swin_t", *FR_MODELS}:
        raise ValueError("Unsupported model")
    if (config["model"] in FR_MODELS) != (config["preprocess_variant"] == "arcface112_v1"):
        raise ValueError("FR backbones and preprocess_variant arcface112_v1 go together")
    if config["model"] in FR_MODELS and (not config["fr_onnx_path"] or config["image_size"] != FR_SIZE):
        raise ValueError(f"FR backbones need fr_onnx_path and image_size {FR_SIZE}")
    if config["model"] != "tiny_conv" and config["image_size"] < 32:
        raise ValueError("ConvNeXt/Swin image_size must be at least 32")
    if not 0 <= config["freeze_epochs"] < config["epochs"]:
        raise ValueError("freeze_epochs must be between 0 and epochs-1")
    if config["workers"] < 0 or config.get("num_threads", config.get("cpu_threads", 4)) < 1:
        raise ValueError("workers must be nonnegative; threads must be positive")
    if not isinstance(config.get("progress_every_batches", 100), int) or config.get("progress_every_batches", 100) < 1:
        raise ValueError("progress_every_batches must be a positive integer")
    if config["backbone_lr"] <= 0 or config["head_lr"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Learning rates must be positive and weight_decay nonnegative")
    branches = config["backbone_init_branches"]
    if (config["backbone_init_path"] is None) != (branches is None):
        raise ValueError("backbone_init_path and backbone_init_branches go together")
    if branches is not None:
        allowed = ["normal", "albedo"] if config["modality"] == "normal_albedo" else [config["modality"]]
        if (not isinstance(branches, list) or not branches or len(set(branches)) != len(branches)
                or not set(branches) <= set(allowed)):
            raise ValueError(f"backbone_init_branches must be a nonempty list of distinct branches from {allowed}")
        if config["model"] in FR_MODELS:
            raise ValueError("FR backbones carry their own weights; backbone_init is for ConvNeXt/Swin runs")
    return config


def validate_final_training_keys(config: dict, path: Path):
    """Augmentation/EMA/warmup/preprocess-variant keys; defaults keep legacy runs unchanged."""
    for key in ASSET_PATH_KEYS:
        if config[key] is not None:
            if not isinstance(config[key], str) or not config[key]:
                raise ValueError(f"{key} must be null or a path string")
            config[key] = str((path.parent / config[key]).resolve())
    config["augmentation"] = resolve_augmentation(config["augmentation"])
    value = config["ema_decay"]
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or not 0 < value < 1):
        raise ValueError("ema_decay must be null or a number in (0, 1)")
    value = config["unfreeze_warmup_epochs"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("unfreeze_warmup_epochs must be a nonnegative integer")
    if config["freeze_epochs"] + value > config["epochs"]:
        raise ValueError("freeze_epochs + unfreeze_warmup_epochs must not exceed epochs")
    if config["preprocess_variant"] not in PREPROCESS_VARIANTS:
        raise ValueError(f"preprocess_variant must be one of {sorted(PREPROCESS_VARIANTS)}")
    aligned = config["preprocess_variant"] in LANDMARK_VARIANTS
    if aligned and not config["landmarks_csv"]:
        raise ValueError(f"{config['preprocess_variant']} requires landmarks_csv")
    augmentation = config["augmentation"]
    # Single-modality runs augment/align the fused tensor and keep one branch (FaceDataset), so both need axes.
    if not config["normal_axes_path"] and (
            aligned or (augmentation and augmentation["enabled"] and augmentation_needs_axes(augmentation))):
        raise ValueError("Flip/rotation augmentation and landmark alignment require normal_axes_path")
    if config["albedo_normalization"] not in ALBEDO_NORMALIZATIONS:
        raise ValueError(f"albedo_normalization must be one of {ALBEDO_NORMALIZATIONS}")
    if config["normal_normalization"] not in NORMAL_NORMALIZATIONS:
        raise ValueError(f"normal_normalization must be one of {NORMAL_NORMALIZATIONS}")
    if config["normal_normalization"] and not config["normal_axes_path"]:
        raise ValueError("normal_normalization requires normal_axes_path")
    if augmentation and augmentation["enabled"] and occlusion_enabled(augmentation) and config["preprocess_variant"] != "landmark_align_v1":
        raise ValueError("Eye/mouth occlusion uses the aligned face template and requires landmark_align_v1")


def preprocess_assets(config: dict) -> dict:
    """SHA256 of the axes/landmark files a run depends on (empty for legacy runs)."""
    return {key.removesuffix("_path") + "_sha256": sha256_file(config[key])
            for key in ASSET_PATH_KEYS if config.get(key)}


class ModelEMA:
    """Exponential moving average of all floating weights (integer buffers are copied).

    The effective decay ramps as min(decay, (1 + n) / (10 + n)) over n applied
    updates so the average is not dominated by the random head initialization.
    """

    def __init__(self, model: nn.Module, decay: float, updates: int = 0):
        self.module = copy.deepcopy(model).eval()
        self.module.requires_grad_(False)
        self.decay, self.updates = float(decay), int(updates)

    def effective_decay(self) -> float:
        return min(self.decay, (1 + self.updates) / (10 + self.updates))

    @torch.no_grad()
    def update(self, model: nn.Module):
        decay = self.effective_decay()
        source = model.state_dict()
        for name, value in self.module.state_dict().items():
            current = source[name].detach()
            if value.dtype.is_floating_point:
                value.lerp_(current.to(value.dtype), 1.0 - decay)
            else:
                value.copy_(current)
        self.updates += 1

    def state(self) -> dict:
        return {"policy": "ema_ramped_v1", "decay": self.decay, "updates": self.updates}


def seed_everything(seed: int, threads: int):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id: int):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def training_batch_sampler(dataset, config, generator):
    """Configured batch sampler, or None for the legacy shuffled DataLoader."""
    if config["sampler_type"] == "coverage_pairs":
        return CoveragePairBatchSampler(dataset.rows, config["coverage_batch_size"],
            config["pair_identities"], config["batches_per_epoch"], config["seed"],
            prefer_cross_day=config["mixed_prefer_cross_day"])
    if config["sampler_type"] == "pk":
        batches = config["batches_per_epoch"] or math.ceil(len(dataset) / config["batch_size"])
        return PKBatchSampler(dataset.rows, config["pk_identities"], config["pk_sessions"],
                              batches, config["seed"], prefer_cross_day=config.get("pk_prefer_cross_day", False))
    if config["sampler_type"] == "contrastive_pk":
        params, neighbors = config["contrastive"], None
        if params["hard_identity_fraction"] > 0:
            neighbors = teacher_neighbors(load_teacher(config["contrastive_teacher_path"], dataset.rows),
                                          dataset.rows, params["teacher_neighbors"])
        return ContrastivePKSampler(dataset.rows, params["pk_identities"], params["pk_slots"],
                                    config["batches_per_epoch"], config["seed"],
                                    prefer_cross_day=params["prefer_cross_day"], neighbors=neighbors,
                                    hard_fraction=params["hard_identity_fraction"],
                                    expression=(load_expression_scores(config["expression_scores_path"])
                                                if params["expression_spread_p"] > 0 else None),
                                    expression_spread_p=params["expression_spread_p"],
                                    negative_only_slots=params["negative_only_slots"],
                                    cross_period_boundary=params["cross_period_boundary"],
                                    prefer_cross_period=params["prefer_cross_period"],
                                    cross_period_repeat=params["cross_period_repeat"])
    if config["sampler_type"] == "identity_balanced":
        batches = config["batches_per_epoch"] or math.ceil(len(dataset) / config["batch_size"])
        return IdentityBalancedBatchSampler(dataset.rows, config["batch_size"], batches, config["seed"],
                                            balance_capture_dates=config.get("identity_balance_capture_dates", False))
    return None


def make_training_loader(dataset, config, generator=None, device=None):
    """One sampler contract shared by the trainer and disposable GPU profiler.

    An augmenting dataset receives (index, sample_seed) keys from SeededBatchSampler;
    the shuffle sampler then uses the same RandomSampler stream as shuffle=True.
    """
    generator = generator if generator is not None else torch.Generator().manual_seed(config["seed"])
    options = {"num_workers": config["workers"], "generator": generator,
               "worker_init_fn": seed_worker,
               "pin_memory": str(device or config["device"]).startswith("cuda")}
    sampler = training_batch_sampler(dataset, config, generator)
    if getattr(dataset, "augmentation", None) is not None:
        if sampler is None:
            sampler = BatchSampler(RandomSampler(dataset, generator=generator), config["batch_size"], drop_last=False)
        return DataLoader(dataset, batch_sampler=SeededBatchSampler(sampler, config["seed"]), **options)
    if sampler is not None:
        return DataLoader(dataset, batch_sampler=sampler, **options)
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, **options)


def batch_capture_dates(rows, indices, device):
    """Use original capture dates, never source split or model predictions."""
    return torch.tensor([date.fromisoformat(rows[index]["capture_date"]).toordinal()
                         for index in indices], device=device, dtype=torch.long)


def training_objective(model, embeddings, targets, config, capture_dates=None):
    """Return loss, meaningful classifier predictions (or None), and diagnostics."""
    objective = config["loss_type"]
    if objective in {"arcface_triplet", "arcface_supcon"}:
        positive_mask = None
        if config["metric_cross_day_only"]:
            if capture_dates is None or capture_dates.shape != targets.shape:
                raise ValueError("Cross-day hybrid loss requires a capture date for every original session")
            positive_mask = capture_dates[:, None] != capture_dates[None, :]
        logits = model.classification_logits(embeddings, targets)
        loss, diagnostics = hybrid_identity_loss(embeddings, targets, logits,
            metric_type=objective.removeprefix("arcface_"), weight=config["metric_loss_weight"],
            margin=config["triplet_margin"], temperature=config["supcon_temperature"], positive_mask=positive_mask)
        with torch.no_grad():
            predictions = model.classification_logits(embeddings.detach())
        return loss, predictions, diagnostics
    if objective == "triplet":
        loss, diagnostics = batch_hard_triplet_loss(embeddings, targets, config["triplet_margin"])
        return loss, None, diagnostics
    if objective == "supcon":
        loss, diagnostics = supervised_contrastive_loss(embeddings, targets, config["supcon_temperature"])
        return loss, None, diagnostics
    logits = model.classification_logits(embeddings, targets)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    with torch.no_grad():
        predictions = model.classification_logits(embeddings.detach())
    return loss, predictions, {}


def capture_rng(generator: torch.Generator) -> dict:
    numpy_state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (numpy_state[0], numpy_state[1].tolist(), numpy_state[2], numpy_state[3], numpy_state[4]),
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict, generator: torch.Generator):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32),
                         numpy_state[2], numpy_state[3], numpy_state[4]))
    torch.set_rng_state(state["torch"].cpu())
    generator.set_state(state["loader"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def protocol_class_map(train: FaceDataset, gallery: FaceDataset, probe: FaceDataset) -> dict:
    class_map = {}
    label_to_id = {}
    for row in train.rows:
        identity, label = row["id"], row["label"]
        if label < 0 or (identity in class_map and class_map[identity] != label):
            raise ValueError("Each training identity needs one nonnegative label")
        if label in label_to_id and label_to_id[label] != identity:
            raise ValueError("Different training identities share a label")
        class_map[identity], label_to_id[label] = label, identity
    if sorted(label_to_id) != list(range(len(class_map))) or len(class_map) < 2:
        raise ValueError("Training labels must be contiguous 0..N-1 for at least two identities")
    if set(class_map) & {row["id"] for row in gallery.rows + probe.rows}:
        raise ValueError("Validation identities must be disjoint from training identities")
    gallery_keys = {(row["id"], row["session"]) for row in gallery.rows}
    if gallery_keys & {(row["id"], row["session"]) for row in probe.rows}:
        raise ValueError("Validation gallery and probe sessions overlap")
    if not {row["id"] for row in probe.rows}.issubset({row["id"] for row in gallery.rows}):
        raise ValueError("Closed-set validation probes need gallery identities")
    return class_map


def manifest_hashes(config: dict) -> dict:
    keys = PATH_KEYS[:3] + (TEST_PATH_KEYS if config.get("monitor_test", False) else ())
    return {key: sha256_file(config[key]) for key in keys}


def validate_test_protocol(class_map: dict, validation_gallery: FaceDataset,
                           validation_probe: FaceDataset, gallery: FaceDataset, probe: FaceDataset):
    test_ids = {row["id"] for row in gallery.rows + probe.rows}
    validation_ids = {row["id"] for row in validation_gallery.rows + validation_probe.rows}
    if test_ids & (set(class_map) | validation_ids):
        raise ValueError("Test identities must be disjoint from training and validation identities")
    gallery_ids = {row["id"] for row in gallery.rows}
    if len(gallery_ids) < 2 or not {row["id"] for row in probe.rows}.issubset(gallery_ids):
        raise ValueError("Closed-set test monitoring needs at least two gallery identities and matching probes")
    gallery_keys = {(row["id"], row["session"]) for row in gallery.rows}
    if gallery_keys & {(row["id"], row["session"]) for row in probe.rows}:
        raise ValueError("Test gallery and probe sessions overlap")


def selection_score(validation: dict, metric: str = DEFAULT_SELECTION_METRIC) -> float:
    """Read one supported validation score; empty cohorts cannot select a model."""
    if not isinstance(metric, str) or metric not in SELECTION_METRICS:
        raise ValueError(f"Unsupported selection_metric: {metric}")
    _, cohort, name = metric.split(".")
    score = validation.get(cohort, {}).get(name)
    if (isinstance(score, bool) or not isinstance(score, (int, float))
            or not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError(f"selection_metric {metric} requires a finite score in [0, 1] and eligible validation probes")
    return float(score)


def selection_summary(history: list[dict], metric: str = DEFAULT_SELECTION_METRIC) -> dict:
    """Keep selection scores separate from the legacy maximum micro Rank-1."""
    if not history:
        raise ValueError("Checkpoint selection requires nonempty epoch history")
    scores = [selection_score(record["validation"], metric) for record in history]
    micro_scores = [selection_score(record["validation"]) for record in history]
    # max keeps the first equal score, matching strict-improvement checkpointing.
    selected_index = max(range(len(history)), key=scores.__getitem__)
    selected_epoch = history[selected_index]["epoch"]
    if isinstance(selected_epoch, bool) or not isinstance(selected_epoch, int) or selected_epoch < 1:
        raise ValueError("Checkpoint selected_epoch must be a positive, one-based epoch")
    return {"selection_metric": metric, "best_selection_score": scores[selected_index],
            "selected_epoch": selected_epoch, "selected_validation_rank1": micro_scores[selected_index],
            "best_validation_rank1": max(micro_scores)}


def _checkpoint_selection_state(checkpoint: dict) -> dict:
    metric = loss_config_defaults(checkpoint["config"])["selection_metric"]
    history = checkpoint["history"]
    epochs = [record.get("epoch") for record in history]
    if (not history or any(isinstance(epoch, bool) or not isinstance(epoch, int) for epoch in epochs)
            or epochs != list(range(1, len(history) + 1))
            or isinstance(checkpoint.get("epoch"), bool) or checkpoint.get("epoch") != len(history) - 1):
        raise ValueError("Resume rejected: checkpoint best score/epoch history is not contiguous")
    state = selection_summary(history, metric)
    legacy_micro = checkpoint.get("best_rank1")
    if (isinstance(legacy_micro, bool) or not isinstance(legacy_micro, (int, float))
            or not math.isfinite(legacy_micro) or legacy_micro != state["best_validation_rank1"]):
        raise ValueError("Resume rejected: checkpoint best score/epoch is inconsistent with its history")
    if "best_validation_rank1" in checkpoint and checkpoint["best_validation_rank1"] != state["best_validation_rank1"]:
        raise ValueError("Resume rejected: checkpoint best score/epoch micro summary differs from its history")
    fields = ("selection_metric", "best_selection_score", "selected_epoch", "selected_validation_rank1")
    present = [field in checkpoint for field in fields]
    if not any(present):
        if metric != DEFAULT_SELECTION_METRIC:
            raise ValueError("Resume rejected: nonlegacy selection_metric requires checkpoint selection metadata")
        return state
    if not all(present):
        raise ValueError("Resume rejected: incomplete checkpoint best score/epoch selection metadata")
    for field in fields:
        actual = checkpoint[field]
        if (actual != state[field]
                or (field != "selection_metric" and isinstance(actual, bool))
                or (field == "selected_epoch" and not isinstance(actual, int))):
            raise ValueError("Resume rejected: checkpoint best score/epoch selection metadata differs from its history")
    return state


def validate_resume(checkpoint: dict, config: dict, hashes: dict, class_map: dict):
    if checkpoint.get("format_version") != 1:
        raise ValueError("Resume rejected: checkpoint format changed")
    if checkpoint["manifest_sha256"] != hashes:
        raise ValueError("Resume rejected: protocol manifest SHA256 changed")
    if checkpoint["class_map"] != class_map:
        raise ValueError("Resume rejected: training class map changed")
    if checkpoint["preprocess_version"] != preprocess_version_for(config):
        raise ValueError("Resume rejected: preprocessing changed")
    if checkpoint["architecture_version"] != ARCHITECTURE_VERSION:
        raise ValueError("Resume rejected: architecture changed")
    old = {k: v for k, v in loss_config_defaults(checkpoint["config"]).items() if k not in RESUME_RUNTIME_KEYS}
    current = {k: v for k, v in loss_config_defaults(config).items() if k not in RESUME_RUNTIME_KEYS}
    if old != current:
        changed = sorted(key for key in set(old) | set(current) if old.get(key) != current.get(key))
        raise ValueError(f"Resume rejected: training/preprocessing config changed: {changed}")
    if checkpoint.get("preprocess_assets", {}) != preprocess_assets(config):
        raise ValueError("Resume rejected: normal axes or landmark table SHA256 changed")
    if loss_config_defaults(config)["ema_decay"] is not None and (
            "raw_model_state" not in checkpoint or "ema_state" not in checkpoint):
        raise ValueError("Resume rejected: EMA run checkpoint lacks raw_model_state/ema_state")
    _checkpoint_selection_state(checkpoint)


def _atomic_copy(source: Path, destination: Path):
    if source.resolve() == destination.resolve():
        return
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def preserve_resume_best(resume_path: str | Path, checkpoint: dict, output: Path,
                         config: dict, hashes: dict, class_map: dict) -> dict:
    """Carry the actual selected checkpoint into a new cloud output directory."""
    state = _checkpoint_selection_state(checkpoint)
    if state["selected_epoch"] == checkpoint["epoch"] + 1:
        # The resumed epoch is itself the selected one: best.pt was written from the same state right after
        # last.pt, so last.pt is the exact best checkpoint (also when an interruption left best.pt stale).
        source, destination = Path(resume_path).resolve(), output / "best.pt"
        _atomic_copy(source, destination)
        return {"source": str(source), "source_sha256": sha256_file(source), "destination": str(destination),
                "selected_epoch": state["selected_epoch"], "selection_metric": state["selection_metric"],
                "best_selection_score": state["best_selection_score"],
                "selected_validation_rank1": state["selected_validation_rank1"]}
    source = Path(resume_path).resolve().parent / "best.pt"
    if not source.is_file():
        raise FileNotFoundError("Resume requires sibling best.pt: keep both last.pt and best.pt "
                                "in the same directory when moving a run to another session")
    prior_best = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    validate_resume(prior_best, config, hashes, class_map)
    prior_state = _checkpoint_selection_state(prior_best)
    if (prior_state["selection_metric"] != state["selection_metric"]
            or prior_state["best_selection_score"] != state["best_selection_score"]
            or prior_state["selected_validation_rank1"] != state["selected_validation_rank1"]
            or prior_best["epoch"] + 1 != state["selected_epoch"]
            or prior_state["selected_epoch"] != state["selected_epoch"]
            or prior_best["epoch"] > checkpoint["epoch"]
            or selection_score(prior_best["history"][-1]["validation"], state["selection_metric"]) != state["best_selection_score"]):
        raise ValueError("Resume rejected: sibling best.pt is inconsistent with the resumed run's best score/epoch")
    selected_epoch = prior_best["epoch"] + 1
    del prior_best
    destination = output / "best.pt"
    _atomic_copy(source, destination)
    return {"source": str(source), "source_sha256": sha256_file(source),
            "destination": str(destination), "selected_epoch": selected_epoch,
            "selection_metric": state["selection_metric"], "best_selection_score": state["best_selection_score"],
            "selected_validation_rank1": state["selected_validation_rank1"]}


def epoch_learning_rates(config: dict, epoch: int, fraction: float = 1.0) -> tuple[float, float]:
    """Backbone/head LR; fraction in (0, 1] is the completed share of `epoch` at this step.

    During the first unfreeze_warmup_epochs after freezing, the backbone LR ramps
    linearly per step from ~0 to its cosine value; otherwise fraction is ignored.
    """
    warmup = config["freeze_epochs"]
    if epoch < warmup:
        return 0.0, config["head_lr"]
    # The schedule is indexed by the absolute epoch, making resume unambiguous.
    progress = (epoch - warmup) / max(1, config["epochs"] - warmup - 1)
    multiplier = 0.5 * (1 + math.cos(math.pi * progress))
    multiplier = 0.01 + 0.99 * multiplier
    backbone = config["backbone_lr"] * multiplier
    ramp = config.get("unfreeze_warmup_epochs", 0)
    if ramp and epoch < warmup + ramp:
        backbone *= min(1.0, (epoch - warmup + fraction) / ramp)
    return backbone, config["head_lr"] * multiplier


def in_unfreeze_warmup(config: dict, epoch: int) -> bool:
    ramp = config.get("unfreeze_warmup_epochs", 0)
    return bool(ramp) and config["freeze_epochs"] <= epoch < config["freeze_epochs"] + ramp


def optimizer_step(optimizer, scaler, parameters, max_norm: float = 5.0) -> dict:
    """Clip finite unscaled gradients, or let AMP skip/back off overflowed steps.

    Dynamic loss scaling can overflow while choosing an appropriate scale. The
    scaler must see those gradients and update its scale; they must never reach
    optimizer.step() or gradient clipping. Full-precision nonfinite gradients
    remain a hard error.
    """
    parameters = [parameter for parameter in parameters if parameter.grad is not None]
    if not parameters:
        raise RuntimeError("No gradients were produced for optimizer parameters")
    scaler.unscale_(optimizer)
    finite = all(bool(torch.isfinite(parameter.grad).all()) for parameter in parameters)
    scale_before = float(scaler.get_scale())
    if not finite:
        if not scaler.is_enabled():
            raise FloatingPointError("Nonfinite gradient with AMP disabled")
        scaler.step(optimizer)  # GradScaler skips the optimizer update on inf/NaN.
        scaler.update()
        scale_after = float(scaler.get_scale())
        if not math.isfinite(scale_after) or scale_after <= 0:
            raise FloatingPointError("AMP loss scale became nonpositive or nonfinite")
        return {"step_applied": False, "gradients_finite": False,
                "gradient_l2_before_clip": None, "scale_before": scale_before,
                "scale_after": scale_after}
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm, error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    return {"step_applied": True, "gradients_finite": True,
            "gradient_l2_before_clip": float(norm), "scale_before": scale_before,
            "scale_after": float(scaler.get_scale())}


def save_checkpoint(path: str | Path, model, optimizer, scaler, config, class_map,
                    hashes, generator, epoch: int, best_rank1: float, history: list[dict],
                    ema: ModelEMA | None = None, extras: dict | None = None):
    """With EMA, model_state holds the EMA weights (what load_checkpoint serves);
    the optimized weights are kept in raw_model_state for exact resume."""
    state = selection_summary(history, config.get("selection_metric", DEFAULT_SELECTION_METRIC))
    if best_rank1 != state["best_validation_rank1"]:
        raise ValueError("Checkpoint best_rank1 must remain the maximum validation micro Rank-1")
    ramp = config.get("unfreeze_warmup_epochs", 0)
    checkpoint = {"format_version": 1, "architecture_version": ARCHITECTURE_VERSION,
                  "preprocess_version": preprocess_version_for(config), "config": config, "class_map": class_map,
                  "manifest_sha256": hashes, "model_state": (ema.module if ema else model).state_dict(),
                  "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
                  "schedule_state": {"policy": "frozen_head_warmup_cosine_v1" if ramp else "frozen_head_then_cosine_v1",
                                     "next_epoch": epoch + 1, "total_epochs": config["epochs"],
                                     "freeze_epochs": config["freeze_epochs"], **({"unfreeze_warmup_epochs": ramp} if ramp else {})},
                  "rng_state": capture_rng(generator), "epoch": epoch, "best_rank1": best_rank1,
                  **state, "history": history, "torch_version": str(torch.__version__), **(extras or {})}
    if ema:
        checkpoint.update(raw_model_state=model.state_dict(), ema_state=ema.state())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def log_training_event(output: Path, event: dict):
    text = json.dumps(event, allow_nan=False)
    with (output / "training_events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(text, flush=True)


def train(config_path: str | Path, resume: str | None = None,
          stop_after_epochs: int | None = None) -> dict:
    config = load_config(config_path)
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose CPU explicitly for pipeline checks")
    threads = int(config.get("num_threads", config.get("cpu_threads", 4)))
    seed_everything(config["seed"], threads)
    evaluation_options = dataset_options(config)
    train_options = dataset_options(config, train=True, landmarks=evaluation_options["landmarks"],
                                    axes=evaluation_options["axes"])
    datasets = [FaceDataset(config[key], config["data_root"], config["image_size"], config["modality"],
                            **(train_options if key == "train_manifest" else evaluation_options))
                for key in PATH_KEYS[:3]]
    train_data, gallery_data, probe_data = datasets
    assets = preprocess_assets(config)
    checkpoint_extras = {"preprocess_assets": assets} if assets else {}
    if train_options["axes"] is not None:
        checkpoint_extras["normal_axes"] = train_data.axes
    alignment_summary = {split: data.alignment_summary for split, data in
                         zip(("train", "validation_gallery", "validation_probe"), datasets)}         if config["preprocess_variant"] in LANDMARK_VARIANTS else None
    class_map = protocol_class_map(*datasets)
    if config["selection_metric"].startswith("validation.cross_day_closed_set."):
        gallery_dates = {identity: {row["capture_date"] for row in gallery_data.rows if row["id"] == identity}
                         for identity in {row["id"] for row in gallery_data.rows}}
        if not any(row["capture_date"] not in gallery_dates[row["id"]] for row in probe_data.rows):
            raise ValueError("Cross-day selection_metric requires eligible cross-day validation probes")
    test_datasets = None
    if config["monitor_test"]:
        test_datasets = [FaceDataset(config[key], config["data_root"], config["image_size"], config["modality"],
                                     **evaluation_options) for key in TEST_PATH_KEYS]
        validate_test_protocol(class_map, gallery_data, probe_data, *test_datasets)
    hashes = manifest_hashes(config)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if not resume and (output / "last.pt").exists():
        raise FileExistsError("Output already has last.pt; choose a new directory or --resume")
    amp_enabled = config["amp"] and str(device).startswith("cuda")
    progress_every = config.get("progress_every_batches", 100)
    log_training_event(output, {"event": "training_start", "stage": "initializing_model",
                               "model": config["model"], "modality": config["modality"],
                               "classes": len(class_map), "device": str(device),
                               "amp_enabled": amp_enabled, "workers": config["workers"],
                               "pretrained_requested": config["pretrained"],
                               "train_samples": len(train_data), "batch_size": config["batch_size"],
                               "epochs": config["epochs"], "resume": str(resume) if resume else None,
                               "loss_type": config["loss_type"], "arcface_scale": config["arcface_scale"],
                               "arcface_margin": config["arcface_margin"], "monitor_test": config["monitor_test"],
                               "selection_metric": config["selection_metric"],
                               "preprocess_variant": config["preprocess_variant"],
                               "preprocess_version": preprocess_version_for(config),
                               "alignment_summary": alignment_summary,
                               "augmentation": train_data.augmentation, "ema_decay": config["ema_decay"],
                               "unfreeze_warmup_epochs": config["unfreeze_warmup_epochs"],
                               "output_dir": str(output), "progress_every_batches": progress_every})
    generator = torch.Generator().manual_seed(config["seed"])
    checkpoint = None
    preserved_best = None
    if resume:
        checkpoint, model = load_checkpoint(resume, device)
        validate_resume(checkpoint, config, hashes, class_map)
        preserved_best = preserve_resume_best(resume, checkpoint, output, config, hashes, class_map)
    else:
        model = build_model(config, len(class_map))
        if config["backbone_init_path"]:
            # SHA256 of the file is pinned with the other assets (preprocess_assets -> backbone_init_sha256).
            meta = load_backbone_init(model, config["backbone_init_path"], config["backbone_init_branches"])
            log_training_event(output, {"event": "backbone_init", "branches": config["backbone_init_branches"],
                                        "sha256": assets.get("backbone_init_sha256"),
                                        "source": meta.get("source"), "train_identities": meta.get("train_identities"),
                                        "epochs": meta.get("epochs")})
        model = model.to(device)
    ema = None
    if config["ema_decay"] is not None:
        # load_checkpoint served the EMA weights; restore the optimized ones underneath.
        ema = ModelEMA(model, config["ema_decay"], checkpoint["ema_state"]["updates"] if checkpoint else 0)
        if checkpoint:
            model.load_state_dict(checkpoint["raw_model_state"], strict=True)
    adversary = config["attribute_adversary"]
    adversary_parameters = list(model.attribute_adversary.parameters()) if adversary else []
    heads = config["attribute_heads"]
    adversary_parameters += list(model.attribute_heads.parameters()) if heads else []
    optimizer = torch.optim.AdamW([
        {"params": list(model.backbones.parameters()), "lr": config["backbone_lr"], "name": "backbones"},
        {"params": list(model.projection.parameters()) + list(model.classifier.parameters()) + adversary_parameters,
         "lr": config["head_lr"], "name": "head"}], weight_decay=config["weight_decay"])
    attribute_labels = attribute_weights = None
    if adversary:
        attribute_labels = load_attribute_labels(config["attribute_labels_path"], train_data.rows, adversary["attributes"])
        positives = attribute_labels.sum(0).float()
        if ((positives == 0) | (positives == len(attribute_labels))).any():
            raise ValueError("Every adversary attribute needs both values among the training sessions")
        # Class-balanced cross-entropy: n / (2 n_c) per value of each attribute.
        attribute_weights = torch.stack([len(attribute_labels) / (2 * (len(attribute_labels) - positives)),
                                         len(attribute_labels) / (2 * positives)], dim=1).to(device)
        log_training_event(output, {"event": "attribute_adversary", **adversary,
                                    "train_positive_sessions": dict(zip(adversary["attributes"], positives.int().tolist())),
                                    "train_sessions": len(attribute_labels)})
    head_labels = head_weights = None
    if heads:
        head_labels = load_attribute_labels(config["attribute_labels_path"], train_data.rows, heads["attributes"])
        head_weights = class_balanced_weights(head_labels).to(device)
        log_training_event(output, {"event": "attribute_heads", **heads,
                                    "train_positive_sessions": dict(zip(heads["attributes"], head_labels.sum(0).int().tolist())),
                                    "train_sessions": len(head_labels)})
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history, best_rank1, best_selection_score, start_epoch = [], -1.0, -1.0, 0
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        restore_rng(checkpoint["rng_state"], generator)
        history, best_rank1 = checkpoint["history"], checkpoint["best_rank1"]
        best_selection_score = _checkpoint_selection_state(checkpoint)["best_selection_score"]
        start_epoch = checkpoint["schedule_state"]["next_epoch"]
        if start_epoch > config["epochs"] or start_epoch != checkpoint["epoch"] + 1:
            raise ValueError("Resume rejected: invalid schedule/epoch state")
    loader = make_training_loader(train_data, config, generator, device)
    contrastive, memory, teacher = config["contrastive"], None, None
    if contrastive is not None:
        # The XBM queue restarts empty after resume; it refills within memory_size / batch_size steps.
        memory = CrossBatchMemory(contrastive["memory_size"], config["embedding_dim"], device)
        if uses_teacher_targets(contrastive):
            if contrastive["embedding_distill_weight"] > 0 and config["embedding_dim"] != 512:
                raise ValueError("embedding_distill_weight requires embedding_dim 512 (teacher width)")
            teacher = load_teacher(config["contrastive_teacher_path"], train_data.rows).to(device)
    classifier_training = config["loss_type"] in {"cross_entropy", "arcface", "arcface_triplet", "arcface_supcon"}
    started = time.perf_counter()
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    if stop_after_epochs is not None and stop_after_epochs < 1:
        raise ValueError("stop_after_epochs must be positive")
    end_epoch = config["epochs"] if stop_after_epochs is None else min(config["epochs"], start_epoch + stop_after_epochs)
    (output / "resolved_config.json").write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8")
    if checkpoint:
        # A checkpoint is the committed epoch boundary. Rebuild its full metric
        # history when moving directories or recovering after a interrupted write.
        (output / "metrics.jsonl").write_text("".join(json.dumps(record, allow_nan=False) + "\n"
                                                      for record in history), encoding="utf-8")
    if checkpoint and start_epoch == end_epoch:
        # A completed run resumed into a new directory still has both artifacts.
        _atomic_copy(Path(resume).resolve(), output / "last.pt")
    for epoch in range(start_epoch, end_epoch):
        epoch_started = time.perf_counter()
        if (config["sampler_type"] in {"pk", "identity_balanced", "coverage_pairs", "contrastive_pk"}
                or isinstance(loader.batch_sampler, SeededBatchSampler)):
            loader.batch_sampler.set_epoch(epoch)
        model.train()
        model.freeze_backbones(epoch < config["freeze_epochs"])
        warming = in_unfreeze_warmup(config, epoch)
        backbone_lr, head_lr = epoch_learning_rates(config, epoch, 1 / len(loader) if warming else 1.0)
        optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = backbone_lr, head_lr
        log_training_event(output, {"event": "epoch_start", "epoch": epoch + 1,
                                   "epochs": config["epochs"], "batches": len(loader),
                                   "backbone_frozen": epoch < config["freeze_epochs"],
                                   "backbone_lr": backbone_lr, "head_lr": head_lr})
        total_loss, total_correct, count, gradient_max = 0.0, 0, 0, 0.0
        optimizer_steps, amp_skipped_steps = 0, 0
        diagnostic_totals, indices_seen, identities_seen = {}, set(), set()
        batch_digest = hashlib.sha256()
        for batch_index, (inputs, targets, indices) in enumerate(loader, start=1):
            index_list = indices.tolist()
            batch_digest.update((json.dumps(index_list, separators=(",", ":")) + "\n").encode())
            indices_seen.update(index_list)
            identities_seen.update(train_data.rows[index]["id"] for index in index_list)
            inputs, targets = inputs.to(device), targets.to(device)
            capture_dates = (batch_capture_dates(train_data.rows, index_list, device)
                             if config["loss_type"] in {"arcface_triplet", "arcface_supcon"} else None)
            if warming:
                optimizer.param_groups[0]["lr"] = epoch_learning_rates(config, epoch, batch_index / len(loader))[0]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=torch.device(device).type, enabled=amp_enabled):
                embeddings, head_logits = model.embed_with_attributes(inputs)
                if contrastive is not None:
                    use_memory = memory.size and epoch >= contrastive["memory_start_epoch"]
                    loss, diagnostics = contrastive_loss(embeddings, targets, contrastive,
                        memory=memory.get() if use_memory else None,
                        teacher=teacher[indices.to(teacher.device)] if teacher is not None else None)
                    accuracy_logits = None
                else:
                    loss, accuracy_logits, diagnostics = training_objective(model, embeddings, targets, config, capture_dates)
                if adversary:
                    progress = (epoch * len(loader) + batch_index) / (config["epochs"] * len(loader))
                    coefficient = grl_coefficient(progress, adversary["grl_max"])
                    logits = model.attribute_adversary(embeddings, coefficient)
                    labels = attribute_labels[indices].to(device)
                    adversary_loss, diagnostics = 0.0, dict(diagnostics, mean_grl_coefficient=coefficient)
                    for column, attribute in enumerate(adversary["attributes"]):
                        adversary_loss = adversary_loss + torch.nn.functional.cross_entropy(
                            logits[attribute].float(), labels[:, column], weight=attribute_weights[column])
                        diagnostics[f"mean_adversary_{attribute.lower()}_accuracy"] = float(
                            (logits[attribute].argmax(1) == labels[:, column]).float().mean())
                    adversary_loss = adversary_loss / len(adversary["attributes"])
                    diagnostics["mean_adversary_loss"] = float(adversary_loss.detach())
                    loss = loss + adversary["weight"] * adversary_loss
                if heads:
                    labels = head_labels[indices].to(device)
                    # Tasks: one per attribute head, then (adversarial) one per gradient-reversed head, same label.
                    task_names = model.attribute_heads.task_names
                    columns = [heads["attributes"].index(task.split(":")[0]) for task in task_names]
                    task_losses = torch.stack([torch.nn.functional.cross_entropy(
                        head_logits[task].float(), labels[:, column], weight=head_weights[column])
                        for task, column in zip(task_names, columns)])
                    head_loss = model.attribute_heads.weighted_loss(task_losses)
                    diagnostics = dict(diagnostics, mean_attribute_head_loss=float(head_loss.detach()))
                    log_vars = model.attribute_heads.log_vars
                    for index, (task, column) in enumerate(zip(task_names, columns)):
                        name = task.split(":")[0].lower() + ("_adversary" if task.endswith(":adversary") else "")
                        diagnostics[f"mean_{name}_head_loss"] = float(task_losses[index].detach())
                        diagnostics[f"mean_{name}_head_accuracy"] = float(
                            (head_logits[task].argmax(1) == labels[:, column]).float().mean())
                        if log_vars is not None:  # effective weight 0.5 exp(-s_k)
                            diagnostics[f"mean_{name}_task_weight"] = float(0.5 * torch.exp(-log_vars[index].detach()))
                    loss = loss + heads["weight"] * head_loss
                    if isinstance(heads.get("adversarial"), dict):
                        # Bounded adversary: heads learn on detached remainders; features are pushed to uniform
                        # predictions (>= ln 2) with a weight that ramps up after the backbone is unfrozen.
                        confusion = heads["adversarial"]
                        ramp = confusion_ramp(config, epoch, batch_index, len(loader))
                        adversary_losses, confusion_losses = [], []
                        for attribute in confusion["attributes"]:
                            column, name = heads["attributes"].index(attribute), attribute.lower()
                            adv_logits = head_logits[f"{attribute}:adversary"].float()
                            adversary_losses.append(torch.nn.functional.cross_entropy(
                                adv_logits, labels[:, column], weight=head_weights[column]))
                            confusion_losses.append(-torch.nn.functional.log_softmax(
                                head_logits[f"{attribute}:confusion"].float(), dim=1).mean(dim=1).mean())
                            diagnostics[f"mean_{name}_adversary_head_loss"] = float(adversary_losses[-1].detach())
                            diagnostics[f"mean_{name}_adversary_head_accuracy"] = float(
                                (adv_logits.argmax(1) == labels[:, column]).float().mean())
                            diagnostics[f"mean_{name}_confusion_loss"] = float(confusion_losses[-1].detach())
                        diagnostics["mean_confusion_weight"] = confusion["weight"] * ramp
                        loss = (loss + torch.stack(adversary_losses).mean()
                                + confusion["weight"] * ramp * torch.stack(confusion_losses).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}")
            scaler.scale(loss).backward()
            step = optimizer_step(optimizer, scaler, model.parameters())
            if memory is not None and epoch >= contrastive["memory_start_epoch"]:
                memory.enqueue(embeddings, targets)
            if step["step_applied"]:
                optimizer_steps += 1
                if ema is not None:
                    ema.update(model)
                gradient_max = max(gradient_max, step["gradient_l2_before_clip"])
            else:
                amp_skipped_steps += 1
                event = {"event": "amp_step_skipped", "epoch": epoch + 1,
                         "batch": batch_index, **step}
                log_training_event(output, event)
            total_loss += float(loss.detach()) * len(targets)
            if accuracy_logits is not None:
                total_correct += int((accuracy_logits.argmax(1) == targets).sum())
            for key, value in diagnostics.items():
                weighted = key.startswith("mean_") or (contrastive is not None and key.endswith(("_loss", "_fraction", "_distance")))
                diagnostic_totals[key] = diagnostic_totals.get(key, 0) + value * (len(targets) if weighted else 1)
            count += len(targets)
            if batch_index == 1 or batch_index % progress_every == 0 or batch_index == len(loader):
                log_training_event(output, {"event": "batch_progress", "epoch": epoch + 1,
                                           "batch": batch_index, "batches": len(loader),
                                           "samples_seen": count, "running_train_loss": total_loss / count,
                                           "running_train_accuracy": total_correct / count if classifier_training else None,
                                           "optimizer_steps": optimizer_steps,
                                           "amp_skipped_steps": amp_skipped_steps,
                                           "amp_loss_scale": float(scaler.get_scale()),
                                           "epoch_wall_seconds": time.perf_counter() - epoch_started})
        if optimizer_steps == 0:
            raise FloatingPointError(f"No optimizer updates in epoch {epoch + 1}; AMP skipped every batch. "
                                     "Inspect training_events.jsonl and rerun with AMP disabled if overflow persists")
        if config["sampler_type"] == "coverage_pairs" and len(indices_seen) != len(train_data):
            raise RuntimeError("Coverage-pair sampler failed to visit every original training session")
        train_wall_seconds = time.perf_counter() - epoch_started
        evaluation_started = time.perf_counter()
        log_training_event(output, {"event": "validation_start", "epoch": epoch + 1,
                                   "gallery_samples": len(gallery_data), "probe_samples": len(probe_data)})
        evaluated = ema.module if ema is not None else model
        validation, _, _ = evaluate_model(evaluated, gallery_data, probe_data, device,
                                          config["batch_size"], config["workers"],
                                          arcface_scale=config["arcface_scale"], arcface_margin=config["arcface_margin"])
        validation_wall_seconds = time.perf_counter() - evaluation_started
        test_metrics = None
        test_wall_seconds = None
        if test_datasets:
            evaluation_started = time.perf_counter()
            log_training_event(output, {"event": "test_monitoring_start", "epoch": epoch + 1,
                                       "gallery_samples": len(test_datasets[0]), "probe_samples": len(test_datasets[1]),
                                       "purpose": f"monitoring only; model selection uses {config['selection_metric']}"})
            test_metrics, _, _ = evaluate_model(evaluated, *test_datasets, device,
                                                config["batch_size"], config["workers"],
                                                arcface_scale=config["arcface_scale"], arcface_margin=config["arcface_margin"])
            test_wall_seconds = time.perf_counter() - evaluation_started
        rank1 = validation["closed_set"]["rank1"]
        score = selection_score(validation, config["selection_metric"])
        record = {"epoch": epoch + 1, "train_loss": total_loss / count,
                  "selection_metric": config["selection_metric"], "selection_score": score,
                  "train_loss_type": config["loss_type"], "validation_loss": validation["loss"],
                  "test_loss": test_metrics["loss"] if test_metrics else None,
                  "evaluation_loss_type": validation["loss_type"],
                  "train_accuracy": total_correct / count if classifier_training else None, "train_samples": count,
                  "train_accuracy_definition": "training classifier argmax without angular margin; online batches" if classifier_training else None,
                  "objective_diagnostics": {key: value / count if key.startswith("mean_") or (
                                                contrastive is not None and key.endswith(("_loss", "_fraction", "_distance"))) else value
                                            for key, value in diagnostic_totals.items()},
                  "sampler_type": config["sampler_type"], "batches_per_epoch": len(loader),
                  "batch_sequence_sha256": batch_digest.hexdigest(),
                  "unique_train_sessions_seen": len(indices_seen), "unique_train_identities_seen": len(identities_seen),
                  "train_wall_seconds": train_wall_seconds, "validation_wall_seconds": validation_wall_seconds,
                  "test_wall_seconds": test_wall_seconds, "train_samples_per_second": count / train_wall_seconds,
                  "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None,
                  "max_gradient_l2_before_clip": gradient_max,
                  "gradients_finite": amp_skipped_steps == 0, "applied_gradients_finite": True,
                  "optimizer_steps": optimizer_steps, "amp_skipped_steps": amp_skipped_steps,
                  "amp_loss_scale": float(scaler.get_scale()),
                  "backbone_frozen": epoch < config["freeze_epochs"], "backbone_lr": backbone_lr,
                  "head_lr": head_lr, "validation": validation, "test": test_metrics,
                  "backbone_lr_last_step": optimizer.param_groups[0]["lr"],
                  "evaluated_weights": "ema" if ema is not None else "raw",
                  "ema_state": ema.state() if ema is not None else None,
                  "epoch_wall_seconds": time.perf_counter() - epoch_started}
        history.append(record)
        is_best = score > best_selection_score
        best_selection_score = max(best_selection_score, score)
        best_rank1 = max(best_rank1, rank1)
        save_checkpoint(output / "last.pt", model, optimizer, scaler, config, class_map, hashes,
                        generator, epoch, best_rank1, history, ema=ema, extras=checkpoint_extras)
        if is_best:
            save_checkpoint(output / "best.pt", model, optimizer, scaler, config, class_map, hashes,
                            generator, epoch, best_rank1, history, ema=ema, extras=checkpoint_extras)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)
    wall_seconds = time.perf_counter() - started
    selected = selection_summary(history, config["selection_metric"])
    report = {"model": config["model"], "modality": config["modality"],
              "fusion": "two independent encoders; concatenate features; project; unit embedding" if config["modality"] == "normal_albedo" else "single encoder",
              "pipeline_only": config["model"] == "tiny_conv", "device": str(device),
              "amp_enabled": amp_enabled, "num_threads": threads,
              "train_identity_count": len(class_map), "train_session_count": len(train_data),
              "validation_identity_count": len({row["id"] for row in gallery_data.rows}),
              "test_used": config["monitor_test"], "test_used_for_selection": False,
              "test_usage": "per-epoch monitoring; no longer a blind held-out test" if config["monitor_test"] else "unused",
              **selected, "loss_type": config["loss_type"],
              "sampler_type": config["sampler_type"], "batches_per_epoch": len(loader),
              "triplet_distance": config["triplet_distance"] if config["loss_type"] in {"triplet", "arcface_triplet"} else None,
              "triplet_mining": config["triplet_mining"] if config["loss_type"] in {"triplet", "arcface_triplet"} else None,
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "pretrained_weights": (Path(config["fr_onnx_path"]).name if config["model"] in FR_MODELS
                                     else f"{config['model']}.IMAGENET1K_V1" if config["pretrained"] else None),
              "evaluation_loss_type": "gallery_arcface", "arcface_scale": config["arcface_scale"],
              "arcface_margin": config["arcface_margin"],
              "loss_comparability_note": "Train uses its configured objective; validation/test use fixed gallery ArcFace diagnostics, not the training classifier or Triplet/SupCon objective. Absolute losses are not a train/evaluation generalization gap.",
              "timing_note": "epoch_wall_seconds includes training and validation/test, excludes checkpoint writes; invocation wall time includes writes and resume overhead",
              "last_validation_loss": history[-1]["validation"].get("loss"),
              "last_test_loss": (history[-1].get("test") or {}).get("loss"),
              "preprocess_version": preprocess_version_for(config),
              "preprocess_variant": config["preprocess_variant"], "alignment_summary": alignment_summary,
              "augmentation": train_data.augmentation, "ema_decay": config["ema_decay"],
              "unfreeze_warmup_epochs": config["unfreeze_warmup_epochs"],
              "evaluated_weights": "ema" if ema is not None else "raw",
              "preprocess_assets": assets,
              "manifest_sha256": hashes, "best_validation_rank1": best_rank1,
              "best_validation_rank1_definition": "maximum validation.closed_set.rank1 over all completed epochs; selected_validation_rank1 is the micro score at the selection-selected epoch",
              "config": config, "preserved_best_on_resume": preserved_best,
              "epochs_completed": len(history), "epochs_this_invocation": len(history) - start_epoch,
              "training_complete": len(history) == config["epochs"],
              "wall_seconds_this_invocation": wall_seconds,
              "epoch_wall_seconds_total": sum(record["epoch_wall_seconds"] for record in history),
              "all_gradients_finite": all(record["gradients_finite"] for record in history),
              "all_applied_gradients_finite": all(record.get("applied_gradients_finite", record["gradients_finite"]) for record in history),
              "amp_skipped_steps_total": sum(record.get("amp_skipped_steps", 0) for record in history),
              "overfit_check": {"first_train_loss": history[0]["train_loss"],
                                "last_train_loss": history[-1]["train_loss"],
                                "loss_decreased": history[-1]["train_loss"] < history[0]["train_loss"],
                                "last_train_accuracy": history[-1]["train_accuracy"],
                                "purpose": "training pipeline check; not evidence of held-out recognition quality"},
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None,
              "best_checkpoint": str(output / "best.pt"), "last_checkpoint": str(output / "last.pt")}
    (output / "run_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--stop-after-epochs", type=int,
                        help="Pause after N additional epochs without changing the configured LR schedule")
    args = parser.parse_args()
    report = train(args.config, args.resume, args.stop_after_epochs)
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
