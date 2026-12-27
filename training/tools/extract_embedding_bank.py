"""Extract one checkpoint's embedding bank (npz) for protocol splits; no test metrics.

Example (validation only, CPU):
  python -m tools.extract_embedding_bank --checkpoint best.pt --output bank.npz \
      --manifest-dir ../artifacts/experiments/protocol_v2 --data-root ../datasets/Photometric_DB_Full \
      --splits validation_gallery validation_probe
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faceid.embedding_bank import SPLITS, bank_rows, extract_checkpoint_bank, write_bank  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest-dir", help="Directory holding <split>.csv protocol manifests")
    parser.add_argument("--manifest", action="append", default=[], metavar="SPLIT=PATH",
                        help="Explicit manifest per split (overrides --manifest-dir)")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    parser.add_argument("--axes", help="normal_axes.json; enables physically-correct flip-TTA arrays")
    parser.add_argument("--landmarks-csv", help="landmarks_5pt.csv for landmark-aligned checkpoints")
    parser.add_argument("--source-name")
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        parser.error(f"{output} exists; pass --overwrite to replace it")
    manifests = {}
    if args.manifest_dir:
        manifests.update({split: str(Path(args.manifest_dir) / f"{split}.csv") for split in args.splits})
    for item in args.manifest:
        split, _, path = item.partition("=")
        if split not in SPLITS or not path:
            parser.error(f"Bad --manifest {item!r}")
        manifests[split] = path
    missing = [split for split in args.splits if split not in manifests]
    if missing:
        parser.error(f"No manifest for splits {missing}")
    if args.threads:
        torch.set_num_threads(args.threads)
    axes = None
    if args.axes:
        from faceid.normal_axes import load_axes
        axes = load_axes(args.axes)
    start = time.perf_counter()
    bank = extract_checkpoint_bank(args.checkpoint, {split: manifests[split] for split in args.splits},
                                   args.data_root, args.device, args.batch_size, axes=axes,
                                   splits=args.splits, source_name=args.source_name,
                                   landmarks_csv=args.landmarks_csv, progress_every=args.progress_every)
    write_bank(bank, output)
    summary = {"output": str(output), "source_name": bank["meta"]["source_name"],
               "checkpoint_sha256": bank["meta"]["checkpoint_sha256"], "epoch": bank["meta"]["epoch"],
               "flip_tta_arrays": axes is not None, "timing": bank["meta"]["timing"],
               "wall_seconds": time.perf_counter() - start}
    if {"validation_gallery", "validation_probe"} <= set(bank["splits"]):
        # Validation sanity only; test splits are never scored here.
        from faceid.evaluate import evaluate_embeddings
        report = evaluate_embeddings(bank["splits"]["validation_gallery"]["emb"], bank_rows(bank, "validation_gallery"),
                                     bank["splits"]["validation_probe"]["emb"], bank_rows(bank, "validation_probe"),
                                     include_verification=False)
        summary["validation"] = {key: {"rank1": report[key]["rank1"], "probe_count": report[key]["probe_count"]}
                                 for key in ("closed_set", "cross_day_closed_set")}
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    main()
