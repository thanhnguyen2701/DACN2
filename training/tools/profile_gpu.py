"""Measure the actual paired model on the selected machine, without a checkpoint."""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from faceid.data import FaceDataset
from faceid.models import build_model
from faceid.train import load_config, make_training_loader, training_objective, optimizer_step, seed_everything, batch_capture_dates


def profile(config_path: Path, steps: int = 5):
    if steps < 1:
        raise ValueError("steps must be positive")
    config_path = config_path.resolve()
    config = load_config(config_path)
    seed_everything(int(config["seed"]), int(config.get("num_threads", 4)))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if config["device"] == "auto" else config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime before profiling the CUDA configuration")
    base = config_path.parent
    data = FaceDataset((base / config["train_manifest"]).resolve(),
                       (base / config["data_root"]).resolve(),
                       int(config["image_size"]), config["modality"])
    class_count = len({row["id"] for row in data.rows})
    batch_size = int(config["batch_size"])
    loader = make_training_loader(data, {**config, "workers": 0}, device=device)
    io_started = time.monotonic()
    inputs, labels, indices = next(iter(loader))
    capture_dates = (batch_capture_dates(data.rows, indices.tolist(), device)
                     if config["loss_type"] in {"arcface_triplet", "arcface_supcon"} else None)
    first_batch_load_seconds = time.monotonic() - io_started
    model = build_model(config, class_count).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["backbone_lr"]))
    amp_enabled = device.type == "cuda" and bool(config.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    inputs, labels = inputs.to(device), labels.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    measured = []
    completed, skipped, attempts = 0, 0, 0
    while completed < 2 + steps and attempts < 2 + steps + 32:
        attempts += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=amp_enabled):
            embeddings = model.embed(inputs)
            loss, _, diagnostics = training_objective(model, embeddings, labels, config, capture_dates)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss while profiling")
        scaler.scale(loss).backward()
        update = optimizer_step(optimizer, scaler, model.parameters())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if not update["step_applied"]:
            skipped += 1
            print(json.dumps({"event": "profile_amp_overflow_skipped", **update}), flush=True)
            continue
        if completed >= 2:
            measured.append(time.monotonic() - started)
        completed += 1
    if completed < 2 + steps:
        raise FloatingPointError("AMP did not recover enough finite updates to profile the model")
    seconds_per_step = sum(measured) / len(measured)
    batches = len(loader)
    return {
        "purpose": "Actual full-finetune compute/memory profile; no final weights saved",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__,
        "model": config["model"], "modality": config["modality"],
        "loss_type": config.get("loss_type", "cross_entropy"),
        "sampler_type": config["sampler_type"], "batches_per_epoch": batches,
        "objective_diagnostics": diagnostics,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_size": len(inputs), "image_size": config["image_size"],
        "amp": amp_enabled, "steps_measured": steps, "amp_skipped_steps": skipped,
        "attempted_steps": attempts, "amp_loss_scale": float(scaler.get_scale()),
        "seconds_per_step": seconds_per_step,
        "first_batch_load_seconds": first_batch_load_seconds,
        "compute_only_epoch_seconds": batches * seconds_per_step,
        "compute_only_total_hours": batches * seconds_per_step * int(config["epochs"]) / 3600,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "limitation": "Compute-only estimate excludes subsequent data reads, validation/test evaluation and checkpoint writes; confirm the first full epoch before locking the epoch budget. Profile updates a disposable model only.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = profile(args.config, args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
