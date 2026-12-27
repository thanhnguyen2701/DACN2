"""Inference-speed compression of a trained ConvNeXt encoder: structured MLP pruning and distillation.

Each ConvNeXt block spends most of its compute in the inverted-bottleneck MLP
(Linear C->4C, GELU, Linear 4C->C). Pruning removes hidden units of that MLP only:
the residual stream, the depthwise convolutions, the projection head and the
embedding dimension stay unchanged, so the pruned encoder is an ordinary dense
model (real speed-up on any hardware, no sparse kernels). Hidden units are ranked
by mean |GELU activation| on train images times the norm of their output weights.
A short embedding distillation from the unpruned model then restores accuracy.

A compressed file stores the source config, the kept widths and a plain
state_dict, so it loads with ``torch.load(weights_only=True)`` like a checkpoint.
"""
from __future__ import annotations

import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .models import ARCHITECTURE_VERSION, build_model

COMPRESSED_FORMAT = "faceid_compressed_v1"


def mlp_blocks(model: nn.Module) -> dict[str, nn.Sequential]:
    """``{qualified name: block.block}`` for every ConvNeXt CNBlock (Linear at 3, GELU at 4, Linear at 5)."""
    from torchvision.models.convnext import CNBlock
    blocks = {name: module.block for name, module in model.named_modules() if isinstance(module, CNBlock)}
    if not blocks:
        raise ValueError("Model has no ConvNeXt blocks; MLP pruning applies to convnext_* encoders only")
    for name, block in blocks.items():
        if not (isinstance(block[3], nn.Linear) and isinstance(block[5], nn.Linear)):
            raise ValueError(f"Unexpected ConvNeXt block layout at {name}")
    return blocks


def hidden_widths(model: nn.Module) -> dict[str, int]:
    return {name: block[3].out_features for name, block in mlp_blocks(model).items()}


@torch.inference_mode()
def hidden_importance(model: nn.Module, batches, device: str) -> dict[str, torch.Tensor]:
    """Mean |GELU output| per hidden unit over ``batches`` (input tensors), times ||W_out[:, j]||."""
    blocks = mlp_blocks(model)
    sums = {name: torch.zeros(block[3].out_features, dtype=torch.float64) for name, block in blocks.items()}
    counts = dict.fromkeys(blocks, 0)
    hooks = []
    for name, block in blocks.items():
        def hook(_, __, output, name=name):
            flat = output.detach().float().abs().reshape(-1, output.shape[-1])
            sums[name] += flat.sum(0).double().cpu()
            counts[name] += flat.shape[0]
        hooks.append(block[4].register_forward_hook(hook))
    model.eval()
    try:
        for inputs in batches:
            model.embed(inputs.to(device))
    finally:
        for handle in hooks:
            handle.remove()
    if not all(counts.values()):
        raise ValueError("No calibration images reached the MLP blocks")
    return {name: (sums[name] / counts[name]).float() * blocks[name][5].weight.detach().float().norm(dim=0).cpu()
            for name in blocks}


def kept_width(width: int, ratio: float, round_to: int = 8) -> int:
    if not 0.0 <= ratio < 1.0:
        raise ValueError("prune ratio must be in [0, 1)")
    keep = int(round(width * (1.0 - ratio) / round_to)) * round_to
    return max(round_to, min(width, keep))


@torch.no_grad()
def _shrink(block: nn.Sequential, keep: torch.Tensor):
    first, second = block[3], block[5]
    keep = keep.to(first.weight.device)
    pruned_first = nn.Linear(first.in_features, len(keep), bias=True).to(first.weight)
    pruned_first.weight.copy_(first.weight[keep])
    pruned_first.bias.copy_(first.bias[keep])
    pruned_second = nn.Linear(len(keep), second.out_features, bias=True).to(second.weight)
    pruned_second.weight.copy_(second.weight[:, keep])
    pruned_second.bias.copy_(second.bias)
    block[3], block[5] = pruned_first, pruned_second


def prune_mlp(model: nn.Module, scores: dict[str, torch.Tensor], ratio: float, round_to: int = 8) -> dict[str, int]:
    """Remove the lowest-scoring ``ratio`` of hidden units in every block (in place); returns kept widths."""
    blocks = mlp_blocks(model)
    if set(scores) != set(blocks):
        raise ValueError("Importance scores do not match the model blocks")
    widths = {}
    for name, block in blocks.items():
        keep = kept_width(block[3].out_features, ratio, round_to)
        order = torch.argsort(scores[name], descending=True, stable=True)[:keep]
        _shrink(block, torch.sort(order).values)
        widths[name] = keep
    return widths


def resize_to_widths(model: nn.Module, widths: dict[str, int]) -> nn.Module:
    """Give a freshly built model the pruned layer shapes (values are then loaded from a state_dict)."""
    blocks = mlp_blocks(model)
    if set(widths) != set(blocks):
        raise ValueError("Stored widths do not match the model blocks")
    for name, block in blocks.items():
        _shrink(block, torch.arange(int(widths[name])))
    return model


def save_compressed(path: str | Path, model: nn.Module, source: dict, widths: dict[str, int], info: dict) -> Path:
    """``source``: the loaded source checkpoint (config, class_map, preprocessing, axes)."""
    payload = {"format": COMPRESSED_FORMAT, "architecture_version": ARCHITECTURE_VERSION,
               "config": source["config"], "class_map": source["class_map"],
               "preprocess_version": source["preprocess_version"], "normal_axes": source.get("normal_axes"),
               "epoch": source.get("epoch"), "widths": {k: int(v) for k, v in widths.items()},
               "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "info": info}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def load_compressed(path: str | Path, device: str = "cpu") -> tuple[dict, nn.Module]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != COMPRESSED_FORMAT or payload.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("Not a compatible compressed encoder file")
    model = build_model(payload["config"], len(payload["class_map"]), reload_weights=True)
    resize_to_widths(model, payload["widths"])
    model.load_state_dict(payload["model_state"], strict=True)
    return payload, model.to(device).eval()


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def forward_gflops(model: nn.Module, image_size: int, channels: int = 6) -> float:
    """Multiply-add FLOPs of one embedding (counted by PyTorch's FlopCounterMode, 2 FLOPs per MAC)."""
    from torch.utils.flop_counter import FlopCounterMode
    device = next(model.parameters()).device
    counter = FlopCounterMode(display=False)
    with torch.inference_mode(), counter:
        model.embed(torch.zeros(1, channels, image_size, image_size, device=device))
    return counter.get_total_flops() / 1e9


def time_call(function, repeats: int = 30, warmup: int = 5, cuda: bool = False) -> dict:
    """Median/p90 wall time of ``function()`` in milliseconds."""
    for _ in range(warmup):
        function()
    if cuda:
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        if cuda:
            torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - started))
    samples.sort()
    return {"median_ms": statistics.median(samples), "p90_ms": samples[min(len(samples) - 1, math.ceil(0.9 * len(samples)) - 1)],
            "repeats": repeats}


def distillation_loss(student: torch.Tensor, teacher: torch.Tensor, relation_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """1 - cos(student, teacher) per image, plus matching of the in-batch cosine-similarity matrix.

    Both inputs are unit embeddings. The relational term keeps the neighbourhood
    structure (who is close to whom), which is what identification ranks on.
    """
    student, teacher = student.float(), teacher.float()
    direct = (1 - (student * teacher).sum(1)).mean()
    relation = F.mse_loss(student @ student.T, teacher @ teacher.T) if len(student) > 1 else student.new_zeros(())
    total = direct + relation_weight * relation
    return total, {"direct": float(direct.detach()), "relation": float(relation.detach())}
