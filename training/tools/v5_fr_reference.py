"""InsightFace w600k_r50 (buffalo_l, not retrained) on the protocol v5 test: upper-bound reference row. Same
preprocessing as notebooks 02/14/23:

- FR albedo: ``fr_albedo.prepare_session`` (gray albedo, ArcFace 5-point alignment 112x112, uint8), (x-127.5)/127.5;
- FR normal: ``fr_finetune.prepare_pair`` (aligned unit normals, in-plane rotation applied), fed as they are;
- FR fused: both unit embeddings concatenated / sqrt(2), i.e. the mean of the two cosines.

CPU only (onnxruntime), about 2 minutes for the 356 test sessions. Writes embeddings, a JSON report and a Markdown
table to ``artifacts/experiments/protocol_v5_results``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from faceid.fr_albedo import prepare_session, read_manifest_rows, sha256_file  # noqa: E402
from faceid.fr_finetune import prepare_pair  # noqa: E402
from faceid.landmarks import load_landmarks  # noqa: E402
from faceid.normal_axes import load_axes  # noqa: E402
from faceid.v5_metrics import compare_hits, score_v5  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
OFFICIAL_ONNX_SHA = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
SPLITS = ("test_gallery", "test_probe")


def run_onnx(session, batch: np.ndarray) -> np.ndarray:
    name = session.get_inputs()[0].name
    out = np.concatenate([session.run(None, {name: np.ascontiguousarray(batch[s:s + 32], np.float32)})[0]
                          for s in range(0, len(batch), 32)]).astype(np.float64)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, default=PROJECT / "artifacts/experiments/protocol_v5")
    parser.add_argument("--data-root", type=Path, default=PROJECT / "datasets/Photometric_DB_Full")
    parser.add_argument("--onnx", type=Path, default=PROJECT / "artifacts/final_selection/fr_models/w600k_r50.onnx")
    parser.add_argument("--landmarks", type=Path, default=PROJECT / "artifacts/final_selection/landmarks_5pt.csv")
    parser.add_argument("--axes", type=Path, default=PROJECT / "artifacts/final_selection/normal_axes.json")
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/experiments/protocol_v5_results")
    args = parser.parse_args(argv)
    import onnxruntime as ort

    onnx_sha = sha256_file(args.onnx)
    if onnx_sha != OFFICIAL_ONNX_SHA:
        raise SystemExit(f"{args.onnx} is not the official w600k_r50.onnx (sha256 {onnx_sha})")
    options = ort.SessionOptions()
    options.log_severity_level = 3  # the export declares a static batch of 1; batched runs only warn
    session = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
    landmarks, axes = load_landmarks(args.landmarks), load_axes(args.axes)
    rows = {split: read_manifest_rows(args.protocol / f"{split}.csv") for split in SPLITS}
    emb, aligned = {}, {}
    for split in SPLITS:
        images, pairs, count = [], [], 0
        for row in rows[split]:
            key = (row["id"], row["session"])
            normal = np.load(args.data_root / row["normal_path"], allow_pickle=False)
            albedo = np.load(args.data_root / row["albedo_path"], allow_pickle=False)
            image, ok, _ = prepare_session(albedo, normal, landmarks.get(key))
            images.append(image)
            count += ok
            pairs.append(prepare_pair(normal, albedo, landmarks.get(key), axes)[0].numpy())
        images, pairs = np.stack(images), np.stack(pairs)
        rgb = images[..., ::-1].astype(np.float32)
        albedo_emb = run_onnx(session, ((rgb - 127.5) / 127.5).transpose(0, 3, 1, 2))
        normal_emb = run_onnx(session, pairs[:, :3])
        emb[split] = {"FR albedo": albedo_emb, "FR normal": normal_emb,
                      "FR fused": np.concatenate([albedo_emb, normal_emb], axis=1) / np.sqrt(2)}
        aligned[split] = f"{count}/{len(rows[split])}"
        print(f"{split}: {len(rows[split])} sessions, landmark-aligned {aligned[split]}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for model in ("FR albedo", "FR normal", "FR fused"):
        results[model] = score_v5(emb["test_gallery"][model], rows["test_gallery"],
                                  emb["test_probe"][model], rows["test_probe"])
    comparisons = {"FR albedo vs FR normal": compare_hits(results["FR albedo"]["hits_all"], results["FR normal"]["hits_all"])}
    summary = json.loads((args.protocol / "summary.json").read_text(encoding="utf-8"))
    report = {"protocol": "protocol_v5", "protocol_sha256": summary["protocol_sha256"],
              "model": "InsightFace buffalo_l w600k_r50 (iResNet-50, ArcFace, WebFace600K), not retrained",
              "onnx_sha256": onnx_sha, "landmark_aligned": aligned,
              "probe_keys": [[r["id"], r["session"]] for r in rows["test_probe"]],
              "results": results, "comparisons": comparisons,
              "note": "Reference / upper bound trained on external large-scale 2D data; not a proposed method."}
    (args.output / "v5_fr_reference.json").write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    np.savez_compressed(args.output / "v5_fr_embeddings.npz",
                        **{f"{split}__{model.replace(' ', '_')}": e for split in SPLITS for model, e in emb[split].items()},
                        **{f"{split}__keys": np.array([[r["id"], r["session"]] for r in rows[split]]) for split in SPLITS})
    lines = ["| Mô hình | Rank-1 (288) | Rank-5 (288) | Rank-1 khác ngày (157) | AUC | EER | TAR@FAR1% |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for model, r in results.items():
        s = r["summary"]
        lines.append(f"| {model} | {s['correct_all']}/{s['probes_all']} ({100 * s['rank1_all']:.2f}%) | "
                     f"{100 * s['rank5_all']:.2f}% | {s['correct_cross_day']}/{s['probes_cross_day']} "
                     f"({100 * s['rank1_cross_day']:.2f}%) | {s['auc']:.4f} | {100 * s['eer']:.2f}% | "
                     f"{100 * s['tar_far_1e-2']:.2f}% |")
    (args.output / "v5_fr_reference.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
