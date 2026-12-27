"""Enroll sessions into a gallery and identify a probe with a packaged release.

A session directory holds normal_map_new_crop.exr.npy, albedo_map_new_crop.exr.npy
and (optionally) face_mesh_landmarks_crop.txt.

  python -m tools.enroll_identify enroll --release v1.0 --gallery g.npz --id 1010 --session-dir S1 --session-dir S2
  python -m tools.enroll_identify enroll --release v1.0 --gallery g.npz --manifest gallery.csv --data-root DB
  python -m tools.enroll_identify identify --release v1.0 --gallery g.npz --session-dir P --top-k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faceid.data import read_manifest, resolve_sample_path  # noqa: E402
from faceid.pipeline import FusionPipeline  # noqa: E402

NORMAL, ALBEDO, MESH = "normal_map_new_crop.exr.npy", "albedo_map_new_crop.exr.npy", "face_mesh_landmarks_crop.txt"


def session_sample(directory: str | Path, normal: str | None = None, albedo: str | None = None,
                   landmarks: str | None = None) -> dict:
    directory = Path(directory) if directory else None
    mesh = Path(landmarks) if landmarks else (directory / MESH if directory else None)
    return {"normal": Path(normal) if normal else directory / NORMAL,
            "albedo": Path(albedo) if albedo else directory / ALBEDO,
            "landmarks": mesh if mesh is not None and mesh.is_file() else None}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("enroll", "identify"):
        sub = commands.add_parser(name)
        sub.add_argument("--release", required=True)
        sub.add_argument("--gallery", required=True, help="Gallery npz (created by enroll)")
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--session-dir", action="append", default=[])
        sub.add_argument("--normal")
        sub.add_argument("--albedo")
        sub.add_argument("--landmarks")
    enroll, identify = commands.choices["enroll"], commands.choices["identify"]
    enroll.add_argument("--id")
    enroll.add_argument("--manifest", help="CSV with id,session,normal_path,albedo_path")
    enroll.add_argument("--data-root")
    identify.add_argument("--top-k", type=int, default=5)
    identify.add_argument("--threshold", default="release", help="'release', 'none', or a number")
    args = parser.parse_args(argv)
    pipeline = FusionPipeline.load(args.release, args.device)
    gallery = Path(args.gallery)
    if gallery.exists():
        pipeline.load_gallery(gallery)
    if args.command == "enroll":
        added = 0
        if args.manifest:
            if not args.data_root:
                parser.error("--manifest needs --data-root")
            for row in read_manifest(args.manifest):
                normal = resolve_sample_path(args.data_root, row["normal_path"])
                sample = session_sample(normal.parent, str(normal),
                                        str(resolve_sample_path(args.data_root, row["albedo_path"])))
                added += pipeline.enroll(row["id"], [sample])
        if args.session_dir or args.normal:
            if not args.id:
                parser.error("--id is required with --session-dir/--normal")
            samples = [session_sample(d) for d in args.session_dir] or [session_sample(None, args.normal, args.albedo, args.landmarks)]
            added += pipeline.enroll(args.id, samples)
        if not added:
            parser.error("Nothing to enroll")
        gallery.parent.mkdir(parents=True, exist_ok=True)
        pipeline.save_gallery(gallery)
        result = {"gallery": str(gallery), "added_templates": added, "templates": len(pipeline.gallery_ids),
                  "identities": len(set(pipeline.gallery_ids))}
    else:
        if not gallery.exists():
            parser.error("Gallery does not exist; enroll first")
        directory = args.session_dir[0] if args.session_dir else None
        threshold = None if args.threshold == "none" else args.threshold if args.threshold == "release" else float(args.threshold)
        result = pipeline.identify(session_sample(directory, args.normal, args.albedo, args.landmarks),
                                   args.top_k, threshold)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


if __name__ == "__main__":
    main()
