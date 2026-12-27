"""Time every ONNX encoder in a folder on this machine's CPU (batch 1), e.g. the notebook 13 exports.

Uses a fixed random 6 x 224 x 224 input: speed only, accuracy is reported by notebook 13.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from faceid.compress import time_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import onnxruntime as ort
    inputs = np.random.default_rng(0).standard_normal((1, 6, args.image_size, args.image_size)).astype(np.float32)
    rows = []
    for path in sorted(args.folder.glob("*.onnx")):
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        timing = time_call(lambda: session.run(None, {"input": inputs}), repeats=args.repeats, warmup=3)
        rows.append({"model": path.name, "mb": round(path.stat().st_size / 2**20, 1),
                     "median_ms": round(timing["median_ms"], 1), "p90_ms": round(timing["p90_ms"], 1)})
        print(f"{path.name:32s} {rows[-1]['mb']:7.1f} MB  {rows[-1]['median_ms']:8.1f} ms  (p90 {rows[-1]['p90_ms']:.1f})", flush=True)
    result = {"threads": args.threads, "cpu_count": os.cpu_count(), "results": rows}
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
