"""Fine-tune the pretrained 2D FR network (InsightFace ArcFace ONNX) on normal maps or albedo.

The ONNX graph (Conv / BatchNormalization / PRelu / Add / Flatten / Gemm) is rebuilt as a
trainable torch module with the same weights, so epoch 0 equals the released FR model.
Inputs follow the ArcFace 112 five-point template: albedo as in faceid.fr_albedo
(gray / p99 of valid pixels, mapped to [-1, 1]), normals as unit vectors in [-1, 1]
warped with masked interpolation and rotated with the alignment (faceid.data).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .augment import augment_sample
from .data import decode_normals, masked_grid_sample, rotate_inplane_normals
from .fr_albedo import ARCFACE_TEMPLATE_112, center_crop_matrix
from .landmarks import similarity_from_5pt

FR_SIZE = 112
ARMS = ("normal", "albedo")
SUPPORTED_OPS = {"Conv", "BatchNormalization", "PRelu", "Add", "Flatten", "Gemm"}


class OnnxFaceNet(nn.Module):
    """Sequential interpreter of the ArcFace ONNX graph with trainable weights.

    BatchNorm uses the stored running statistics unless update_bn_stats is True
    (small fine-tuning batches would otherwise overwrite the pretrained statistics).
    """

    def __init__(self, onnx_path: str | Path, update_bn_stats: bool = False):
        super().__init__()
        import onnx
        from onnx import numpy_helper
        graph = onnx.load(str(onnx_path)).graph
        ops = {node.op_type for node in graph.node}
        if ops - SUPPORTED_OPS:
            raise ValueError(f"Unsupported ONNX ops: {sorted(ops - SUPPORTED_OPS)}")
        self.input_name, self.output_name = graph.input[0].name, graph.output[0].name
        self.names = {}  # ONNX initializer name -> module attribute
        self.params = nn.ParameterDict()
        stats = {node.input[i] for node in graph.node if node.op_type == "BatchNormalization" for i in (3, 4)}
        for index, tensor in enumerate(graph.initializer):
            key = f"w{index}"
            value = torch.from_numpy(numpy_helper.to_array(tensor).copy()).float()
            if tensor.name in stats:
                self.register_buffer(key, value)
            else:
                self.params[key] = nn.Parameter(value)
            self.names[tensor.name] = key
        self.nodes = []
        for node in graph.node:
            attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            self.nodes.append((node.op_type, list(node.input), list(node.output), attributes))
        self.update_bn_stats = update_bn_stats

    def _tensor(self, name: str, values: dict) -> torch.Tensor:
        if name in values:
            return values[name]
        key = self.names[name]
        return self.params[key] if key in self.params else getattr(self, key)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = {self.input_name: x}
        for op, inputs, outputs, attributes in self.nodes:
            args = [self._tensor(name, values) for name in inputs]
            if op == "Conv":
                pads = attributes.get("pads", [0, 0, 0, 0])
                out = F.conv2d(args[0], args[1], args[2] if len(args) > 2 else None,
                               stride=tuple(attributes.get("strides", [1, 1])), padding=(pads[0], pads[1]),
                               dilation=tuple(attributes.get("dilations", [1, 1])), groups=attributes.get("group", 1))
            elif op == "BatchNormalization":
                running = self.training and self.update_bn_stats
                out = F.batch_norm(args[0], args[3], args[4], args[1], args[2], training=running,
                                   momentum=1 - attributes.get("momentum", 0.9), eps=attributes.get("epsilon", 1e-5))
            elif op == "PRelu":
                slope = args[1]
                out = torch.where(args[0] >= 0, args[0], args[0] * slope.reshape(1, -1, *([1] * (args[0].ndim - 2))))
            elif op == "Add":
                out = args[0] + args[1]
            elif op == "Flatten":
                out = torch.flatten(args[0], attributes.get("axis", 1))
            else:  # Gemm
                weight = args[1] if attributes.get("transB", 0) else args[1].T
                out = attributes.get("alpha", 1.0) * F.linear(args[0], weight) + attributes.get("beta", 1.0) * args[2]
            values[outputs[0]] = out
        return values[self.output_name]

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self(x).float(), dim=1)


def template_matrix(shape: tuple[int, int], record: dict | None) -> tuple[np.ndarray, bool]:
    """2 x 3 crop -> 112 matrix (ArcFace five-point template), centre crop when points are missing."""
    usable = record is not None and record.get("status") == "ok" and record.get("points") is not None
    if usable:
        return similarity_from_5pt(record["points"], ARCFACE_TEMPLATE_112), True
    return center_crop_matrix(shape), False


def matrix_grid(matrix: np.ndarray, shape: tuple[int, int], size: int = FR_SIZE) -> tuple[torch.Tensor, complex]:
    """grid_sample grid of a pixel-centre affine (as cv2.warpAffine) and its unit in-plane rotation."""
    inverse = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))[:2]
    ys, xs = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64), indexing="ij")
    src = np.stack([xs, ys], -1) @ inverse[:, :2].T + inverse[:, 2]
    height, width = shape
    grid = np.stack([(2 * src[..., 0] + 1) / width - 1, (2 * src[..., 1] + 1) / height - 1], -1)[None]
    rotation = complex(matrix[0, 0], matrix[1, 0])
    return torch.from_numpy(grid.astype(np.float32)), rotation / abs(rotation)


def prepare_pair(normal: np.ndarray, albedo: np.ndarray, record: dict | None, axes: dict,
                 size: int = FR_SIZE) -> tuple[torch.Tensor, bool]:
    """6 x 112 x 112: aligned unit normals (rotated with the warp) + gray albedo / p99 in [0, 1] (3 copies)."""
    normals, mask = decode_normals(normal)
    if not mask.any():
        raise ValueError("Normal map has no usable finite vectors")
    matrix, aligned = template_matrix(tuple(mask.shape), record)
    grid, rotation = matrix_grid(matrix, tuple(mask.shape), size)
    warped, kept = masked_grid_sample(normals, mask, grid, renormalize=True)
    warped = torch.where(kept.unsqueeze(0), rotate_inplane_normals(warped, rotation, axes), 0.0)
    gray = torch.from_numpy(np.asarray(albedo, np.float32)).mean(dim=-1)
    gray_mask = mask & torch.isfinite(gray)
    if not gray_mask.any():
        raise ValueError("Albedo has no valid pixels")
    gray = torch.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0)
    scale = float(torch.quantile(gray[gray_mask].double(), 0.99))
    if not math.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Albedo 99th percentile is not positive")
    gray = (gray / scale).clamp(0.0, 1.0)
    sampled, _ = masked_grid_sample(gray[None], gray_mask, grid)
    sampled = torch.where(kept.unsqueeze(0), sampled, 0.0)
    return torch.cat([warped, sampled.expand(3, -1, -1)], dim=0), aligned


def arm_input(x: torch.Tensor, arm: str) -> torch.Tensor:
    """N x 6 x H x W prepared (and possibly augmented) pairs -> N x 3 network input in [-1, 1]."""
    if arm == "normal":
        return x[:, :3]
    if arm == "albedo":
        return 2.0 * x[:, 3:].clamp(0.0, 1.0) - 1.0
    raise ValueError(f"arm must be one of {ARMS}")


def augment_batch(x: torch.Tensor, seeds: list[int], params: dict, axes: dict) -> torch.Tensor:
    """Physically consistent augmentation of each prepared 6-channel pair (faceid.augment)."""
    out = []
    for item, seed in zip(x, seeds):
        generator = torch.Generator().manual_seed(int(seed))
        out.append(augment_sample(item.float(), generator, params, axes))
    return torch.stack(out)


class PreparedPairs(torch.utils.data.Dataset):
    """Cached prepared pairs; items are keyed (index, seed) so augmentation is reproducible with workers."""

    def __init__(self, prepared: torch.Tensor, labels: torch.Tensor, params: dict | None, axes: dict):
        self.prepared, self.labels, self.params, self.axes = prepared, labels, params, axes

    def __len__(self):
        return len(self.prepared)

    def __getitem__(self, key):
        index, seed = key
        x = self.prepared[index].float()
        if self.params is not None:
            x = augment_sample(x, torch.Generator().manual_seed(int(seed)), self.params, self.axes)
        return x, self.labels[index]


class SeededPK(torch.utils.data.Sampler):
    """Wrap a batch sampler of indices into (index, seed) keys that depend on (seed, epoch, position)."""

    def __init__(self, batches, seed: int):
        self.batches, self.seed, self.epoch = batches, int(seed), 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self.batches.set_epoch(epoch)

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        base = (self.seed * 1_000_003 + self.epoch) * 100_000
        for number, batch in enumerate(self.batches):
            yield [(index, base + number * 64 + slot) for slot, index in enumerate(batch)]


def identity_folds(rows: list[dict], folds: int, seed: int) -> list[list[str]]:
    """Disjoint identity folds (sorted ids shuffled by seed, dealt round-robin)."""
    ids = sorted({row["id"] for row in rows})
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
    return [sorted(ids[i] for i in order[k::folds]) for k in range(folds)]


def first_session_protocol(rows: list[dict]) -> dict:
    """Gallery = earliest session per identity; probes = the rest; cross-day = date differs from the gallery's."""
    first = {}
    for index in sorted(range(len(rows)), key=lambda i: (rows[i]["id"], rows[i]["session"])):
        first.setdefault(rows[index]["id"], index)
    ids = sorted(first)
    gallery = [first[i] for i in ids]
    probes = [i for i in range(len(rows)) if i not in set(gallery)]
    return {"ids": ids, "gallery": gallery, "probes": probes,
            "truth": np.array([ids.index(rows[i]["id"]) for i in probes]),
            "cross_day": np.array([rows[i]["capture_date"] != rows[first[rows[i]["id"]]]["capture_date"] for i in probes])}


def identity_scores(embeddings: np.ndarray, protocol: dict) -> np.ndarray:
    """Probe x identity cosine (one gallery session per identity)."""
    return embeddings[protocol["probes"]] @ embeddings[protocol["gallery"]].T


def closed_set_metrics(scores: np.ndarray, protocol: dict) -> dict:
    """Rank-1 correctness per probe, margin to the best other identity and FNIR at FPIR 1 %
    (each probe also acts as a stranger with its own identity removed from the gallery)."""
    truth, n = protocol["truth"], len(protocol["probes"])
    true = scores[np.arange(n), truth]
    other = np.where(np.arange(scores.shape[1])[None] == truth[:, None], -np.inf, scores).max(1)
    correct = true > other
    threshold = np.quantile(other, 0.99, method="higher")
    accepted = correct & (true > threshold)  # identified and above the FPIR 1 % stranger threshold
    return {"correct": correct, "accepted": accepted, "margin": true - other,
            "fnir_at_fpir1": float(np.mean(~accepted))}


def train_epoch(model: OnnxFaceNet, loader, optimizer, scaler, params: dict, arm: str, device,
                amp_dtype=None, schedule=None) -> dict:
    """One pass of triplet batch-hard + SupCon (faceid.contrastive) on the FR embedding."""
    from .contrastive import contrastive_loss
    model.train()
    parts = []
    for x, labels in loader:
        inputs = arm_input(x, arm).to(device, non_blocking=True)
        with torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype, enabled=amp_dtype is not None):
            embeddings = model(inputs)
        loss, info = contrastive_loss(embeddings.float(), labels.to(device), params)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        if schedule is not None:
            schedule.step()
        parts.append({"loss": float(loss.detach()), **{k: v for k, v in info.items() if isinstance(v, float)}})
    model.eval()
    return {key: float(np.mean([p[key] for p in parts if key in p])) for key in parts[0]}


@torch.inference_mode()
def embed_inputs(model: OnnxFaceNet, prepared: torch.Tensor, arm: str, device, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(prepared), batch):
        x = arm_input(prepared[start:start + batch].float(), arm).to(device)
        out.append(model.embed(x).cpu().numpy())
    return np.concatenate(out)
