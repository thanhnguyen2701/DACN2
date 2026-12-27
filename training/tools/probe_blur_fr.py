"""Probe blur on the FR models, run locally (validation only; test manifests are never opened).

FR albedo = notebook 02 pipeline (faceid.fr_albedo.prepare_session, uint8); FR normal = notebook 14
epoch 0 (faceid.fr_finetune.prepare_pair, normal arm). Gallery = clean sessions, probes = blurred
(faceid.probe_blur). C1 needs its checkpoint on Drive and is run in notebook 24.

  python -m tools.probe_blur_fr --out ../artifacts/experiments/probe_blur/fr_probe_blur.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from faceid import probe_blur as pb  # noqa: E402
from faceid.data import read_manifest  # noqa: E402
from faceid.fr_albedo import prepare_session  # noqa: E402
from faceid.fr_finetune import prepare_pair  # noqa: E402
from faceid.landmarks import load_landmarks  # noqa: E402
from faceid.normal_axes import load_axes  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/Photometric_DB_Full"
FINAL = ROOT / "artifacts/final_selection"
PROTOCOLS = {"v2": ROOT / "artifacts/experiments/protocol_v2", "v3": ROOT / "artifacts/experiments/protocol_v3_val"}


def load_validation():
    proto = {name: {s: read_manifest(root / f"{s}.csv") for s in ("validation_gallery", "validation_probe")}
             for name, root in PROTOCOLS.items()}
    rows = {(r["id"], r["session"]): r for p in proto.values() for rs in p.values() for r in rs}
    sessions = sorted(rows)
    assert len(sessions) == 250, len(sessions)
    return proto, rows, sessions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", default=str(FINAL / "fr_models/w600k_r50.onnx"))
    parser.add_argument("--levels", type=float, nargs="+", default=list(pb.LEVELS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    proto, rows, sessions = load_validation()
    landmarks, axes = load_landmarks(FINAL / "landmarks_5pt.csv"), load_axes(FINAL / "normal_axes.json")
    ids = np.array([k[0] for k in sessions])
    dates = np.array([rows[k]["capture_date"] for k in sessions])
    raw = [(np.load(DATA / rows[k]["normal_path"]), np.load(DATA / rows[k]["albedo_path"])) for k in sessions]
    iod = np.array([pb.inter_ocular(landmarks[k]) for k in sessions])

    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(args.onnx, options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def run(batch):
        out = np.concatenate([session.run(None, {name: np.ascontiguousarray(batch[s:s + 32], np.float32)})[0]
                              for s in range(0, len(batch), 32)]).astype(np.float64)
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def embed(level):
        albedo_in, normal_in = [], []
        for k, (normal, albedo), d in zip(sessions, raw, iod):
            n, a = pb.blur_maps(normal, albedo, level * d, "both")
            image, _, _ = prepare_session(a, n, landmarks.get(k))
            rgb = image[..., ::-1].astype(np.float32)
            albedo_in.append(((rgb - 127.5) / 127.5).transpose(2, 0, 1))
            normal_in.append(prepare_pair(n, a, landmarks.get(k), axes)[0][:3].numpy())
        return {"FR albedo": run(np.stack(albedo_in)), "FR normal": run(np.stack(normal_in))}

    started = time.time()
    clean = embed(0.0)
    results = {m: {} for m in clean}
    for level in args.levels:
        blurred = clean if level == 0 else embed(level)
        for m in clean:
            S = blurred[m] @ clean[m].T
            results[m][f"{level:g}"] = pb.score_all(S, sessions, ids, dates, proto)
            r = results[m][f"{level:g}"]
            print(f"{m:9s} k={level:<5g} v2 {r['v2']['cross_day'][0]}/178  v3 {r['v3']['cross_day'][0]}/178  "
                  f"val2 strict {r['validation2']['strict_cross_day']}/2116  "
                  f"mean {100 * r['validation2']['exact_mean_cross_day']:.2f}%  "
                  f"gen {r['validation2']['mean_genuine_cos_cross_day']:.3f}  ({time.time() - started:.0f}s)", flush=True)
    payload = {"split": "validation", "test_read": False, "blur": "probe only, both maps, sigma = level x IOD",
               "median_iod_px": float(np.median(iod)), "levels": args.levels, "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1, default=int), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
