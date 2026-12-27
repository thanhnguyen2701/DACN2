"""Zero-shot ONNX face recognition on aligned albedo: download, extract banks, overlays, validation report.

Subcommands
  download  fetch buffalo_l (w600k_r50) / antelopev2 (glintr100) and record sha256
  extract   write an embedding bank (plain + mirrored) for chosen splits; needs onnxruntime only
  overlays  aligned 112x112 albedo with template/landmark points for visual checks
  evaluate  VALIDATION-ONLY metrics with faceid.evaluate.evaluate_embeddings (needs torch);
            test splits are refused here - test scoring lives in fusion.evaluate_test_once.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from faceid.fr_albedo import (ARCFACE_TEMPLATE_112, FRModel, MODEL_URLS, SPLITS, build_fr_bank,  # noqa: E402
                              combine_flip, download_model, prepare_session, read_manifest_rows, save_fr_bank)
from faceid.landmarks import LANDMARK_FILE, apply_affine, load_landmarks, parse_crop_landmarks  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
DEFAULTS = {"manifest_dir": PROJECT / "artifacts/experiments/protocol_v2",
            "data_root": PROJECT / "datasets/Photometric_DB_Full",
            "landmarks": PROJECT / "artifacts/final_selection/landmarks_5pt.csv",
            "models": PROJECT / "artifacts/final_selection/fr_models"}
VALIDATION_SPLITS = ("validation_gallery", "validation_probe")


def _manifests(manifest_dir: Path, splits: list[str]) -> dict[str, list[dict]]:
    return {split: read_manifest_rows(manifest_dir / f"{split}.csv") for split in splits}


def command_download(args):
    for name in args.names:
        try:
            print(json.dumps(download_model(name, args.models_dir)))
        except Exception as error:  # antelopev2 is optional; report and continue
            print(json.dumps({"name": name, "error": repr(error)}))
            if name == "buffalo_l":
                raise


def command_extract(args):
    splits = args.splits.split(",")
    if any(s.startswith("test") for s in splits) and not args.include_test:
        raise SystemExit("Test splits need --include-test (extraction only; never scored here)")
    model = FRModel(args.onnx, args.providers.split(",") if args.providers else None)
    landmarks = load_landmarks(args.landmarks)
    start = time.perf_counter()
    report = lambda split, done, total: print(f"{split}: {done}/{total}", flush=True) \
        if done == total or done % (args.batch_size * 8) == 0 else None
    bank = build_fr_bank(_manifests(Path(args.manifest_dir), splits), args.data_root, landmarks, model,
                         args.batch_size, flip=True, source_name=args.source_name, progress=report)
    bank["meta"]["timing_seconds"] = time.perf_counter() - start
    path = save_fr_bank(bank, args.output)
    print(json.dumps({"output": str(path), "providers": model.providers, "onnx_sha256": model.sha256,
                      "fallbacks": bank["meta"]["landmark_fallback_counts"],
                      "seconds": round(bank["meta"]["timing_seconds"], 1)}))


def command_overlays(args):
    import cv2
    rows = [r for split in VALIDATION_SPLITS for r in read_manifest_rows(Path(args.manifest_dir) / f"{split}.csv")]
    landmarks = load_landmarks(args.landmarks)
    by_id = {}
    for row in sorted(rows, key=lambda r: (r["id"], r["session"])):
        by_id.setdefault(row["id"], []).append(row)
    ids = sorted(by_id)
    chosen = [by_id[ids[int(i)]][k % len(by_id[ids[int(i)]])]
              for k, i in enumerate(np.linspace(0, len(ids) - 1, args.count).round())]
    extra = [tuple(key.split("/")) for key in args.extra]
    chosen += [{"id": i, "session": s, "normal_path": f"{i}/{s}/normal_map_new_crop.exr.npy",
                "albedo_path": f"{i}/{s}/albedo_map_new_crop.exr.npy"} for i, s in extra]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    root, scale, written = Path(args.data_root), 3, []
    for row in chosen:
        session_dir = root / row["id"] / row["session"]
        albedo = np.load(root / row["albedo_path"], allow_pickle=False)
        normal = np.load(root / row["normal_path"], allow_pickle=False)
        record = landmarks.get((row["id"], row["session"]))
        image, aligned, matrix = prepare_session(albedo, normal, record)
        canvas = cv2.resize(image, (112 * scale, 112 * scale), interpolation=cv2.INTER_NEAREST)
        _, mesh = parse_crop_landmarks(session_dir / LANDMARK_FILE)
        for x, y in apply_affine(matrix, mesh[np.isfinite(mesh).all(axis=1)]):
            cv2.circle(canvas, (int(x * scale), int(y * scale)), 1, (255, 200, 0), -1)  # all mesh points (cyan)
        for x, y in ARCFACE_TEMPLATE_112:
            cv2.drawMarker(canvas, (int(x * scale), int(y * scale)), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        if record is not None and record["points"] is not None:
            for x, y in apply_affine(matrix, record["points"]):
                cv2.circle(canvas, (int(x * scale), int(y * scale)), 4, (0, 0, 255), 2)  # mapped 5 points (red)
        cv2.putText(canvas, f"{row['id']} {row['session'][:10]} {'aligned' if aligned else 'fallback'}", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        path = output / f"{row['id']}_{row['session']}.png"
        cv2.imwrite(str(path), canvas)
        written.append(path.name)
    (output / "index.json").write_text(json.dumps({
        "legend": "green cross = ArcFace template; red circle = mapped 5 points; cyan = all 478 mapped mesh points",
        "files": written}, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output), "files": written}))


def command_evaluate(args):
    from faceid.embedding_bank import bank_rows, load_bank
    from faceid.evaluate import evaluate_embeddings
    bank = load_bank(args.bank)
    missing = [s for s in VALIDATION_SPLITS if s not in bank["splits"]]
    if missing:
        raise SystemExit(f"Bank lacks {missing}")
    gallery, probe = (bank["splits"][s] for s in VALIDATION_SPLITS)
    rows = {s: bank_rows(bank, s) for s in VALIDATION_SPLITS}
    report = {"split": "validation", "source": bank["meta"].get("source_name"),
              "onnx_sha256": bank["meta"].get("onnx_sha256"), "bank": str(args.bank),
              "landmark_fallback_counts": {s: bank["meta"].get("landmark_fallback_counts", {}).get(s)
                                           for s in VALIDATION_SPLITS},
              "metric_definition": "faceid.evaluate.evaluate_embeddings (identity score = max template cosine)",
              "variants": {}}
    variants = {"plain": (gallery["emb"], probe["emb"])}
    if gallery["emb_flip"] is not None and probe["emb_flip"] is not None:
        variants["flip_tta"] = (combine_flip(gallery["emb"], gallery["emb_flip"]),
                                combine_flip(probe["emb"], probe["emb_flip"]))
    summary = {}
    for name, (g, p) in variants.items():
        result = evaluate_embeddings(g, rows["validation_gallery"], p, rows["validation_probe"], include_verification=True)
        for key in ("verification", "cross_day_verification"):
            result[key].pop("roc", None)
        report["variants"][name] = result
        summary[name] = {block: {k: result[block][k] for k in ("rank1", "macro_rank1", "rank5", "probe_count",
                                                               "identity_count")}
                         for block in ("closed_set", "cross_day_closed_set")}
        summary[name]["cross_day_correct"] = round(summary[name]["cross_day_closed_set"]["rank1"]
                                                   * summary[name]["cross_day_closed_set"]["probe_count"])
        summary[name]["eer"] = result["verification"]["eer_interpolated"]
    report["summary"] = summary
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download")
    p.add_argument("--names", nargs="+", default=["buffalo_l"], choices=sorted(MODEL_URLS))
    p.add_argument("--models-dir", default=str(DEFAULTS["models"]))
    p.set_defaults(func=command_download)
    for name, func in (("extract", command_extract), ("overlays", command_overlays)):
        p = sub.add_parser(name)
        p.add_argument("--manifest-dir", default=str(DEFAULTS["manifest_dir"]))
        p.add_argument("--data-root", default=str(DEFAULTS["data_root"]))
        p.add_argument("--landmarks", default=str(DEFAULTS["landmarks"]))
        p.set_defaults(func=func)
        if name == "extract":
            p.add_argument("--onnx", default=str(DEFAULTS["models"] / "w600k_r50.onnx"))
            p.add_argument("--splits", default="train,validation_gallery,validation_probe")
            p.add_argument("--include-test", action="store_true", help="also embed test splits (no scoring)")
            p.add_argument("--providers", default="", help="comma list, default CUDA then CPU")
            p.add_argument("--batch-size", type=int, default=32)
            p.add_argument("--source-name", default="fr_buffalo_l_w600k_r50")
            p.add_argument("--output", required=True)
        else:
            p.add_argument("--count", type=int, default=12)
            p.add_argument("--extra", nargs="*", default=[], help="id/session keys to add (e.g. QC failures)")
            p.add_argument("--output-dir", default=str(PROJECT / "artifacts/final_selection/landmark_overlays"))
    p = sub.add_parser("evaluate")
    p.add_argument("--bank", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=command_evaluate)
    args = parser.parse_args()
    if getattr(args, "splits", None) and any(s not in SPLITS for s in args.splits.split(",")):
        parser.error(f"splits must be among {SPLITS}")
    args.func(args)


if __name__ == "__main__":
    main()
