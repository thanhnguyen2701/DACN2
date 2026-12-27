"""Package a locked fusion selection into a self-verifying release directory.

Example:
  python -m tools.package_release --lock ../artifacts/final_selection/selection_lock.json \
      --out ../artifacts/final_selection/release/v1.0 \
      --source M1_best=/content/drive/.../best.pt --bank M1_best=banks/M1_best.npz \
      --source fr_buffalo_l=models/w600k_r50.onnx --bank fr_buffalo_l=banks/fr_buffalo_l.npz \
      --open-set open_set_validation.json --fpir-target 0.01
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faceid.pipeline import FusionPipeline, package_release  # noqa: E402


def _pairs(parser, items: list[str], flag: str) -> dict[str, str]:
    result = {}
    for item in items:
        name, _, path = item.partition("=")
        if not name or not path:
            parser.error(f"{flag} expects NAME=PATH, got {item!r}")
        result[name] = path
    return result


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source", action="append", default=[], help="NAME=checkpoint.pt|model.onnx")
    parser.add_argument("--bank", action="append", default=[], help="NAME=bank.npz (train split needed for stats)")
    parser.add_argument("--open-set", help="JSON from fusion.leave_one_identity_out_open_set on validation")
    parser.add_argument("--fpir-target", type=float)
    parser.add_argument("--axes", help="normal_axes.json (required if a checkpoint source uses flip-TTA)")
    parser.add_argument("--validation-report", help="Validation metrics JSON recorded in the model card")
    parser.add_argument("--version", default="v1.0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if (args.open_set is None) != (args.fpir_target is None):
        parser.error("--open-set and --fpir-target go together")
    read = lambda path: json.loads(Path(path).read_text(encoding="utf-8")) if path else None  # noqa: E731
    validation = read(args.validation_report)
    if validation and "closed_set" in validation:
        validation = {f"{key}.{field}": validation[key][field] for key in ("closed_set", "cross_day_closed_set")
                      for field in ("rank1", "rank1_correct", "probe_count", "macro_rank1") if field in validation[key]}
    config = package_release(args.lock, args.out, _pairs(parser, args.source, "--source"),
                             _pairs(parser, args.bank, "--bank"), read(args.open_set), args.fpir_target,
                             read(args.axes), args.version, validation, args.overwrite)
    FusionPipeline.load(args.out)  # round-trip: checksums verify and every model loads
    summary = {"release": str(Path(args.out).resolve()), "sources": [s["name"] for s in config["sources"]],
               "weights": config["weights"], "threshold": config["threshold"],
               "lock_spec_sha256": config["lock_spec_sha256"]}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
