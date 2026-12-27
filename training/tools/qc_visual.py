"""Create a contact sheet for manual crop review, never training inputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--qc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.qc.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["pair_valid"].lower() in {"true", "1"}]
    selected = []
    used = set()
    # Include deterministic coverage across IDs and specific flagged crops.
    candidates = [r for r in rows if int(r.get("crop_landmarks_outside_crop", "0") or 0) > 0][:4]
    candidates += [rows[int(i)] for i in np.linspace(0, len(rows)-1, 12)]
    for row in candidates:
        key = row["id"], row["session"]
        if key not in used:
            selected.append(row)
            used.add(key)
    tile_w, tile_h = 320, 204
    sheet = Image.new("RGB", (tile_w * 4, tile_h * 4 + 42), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 5), "Crop review: left=albedo, right=stored normal channels", fill="black")
    draw.text((8, 22), "Display only: albedo clipped at 1; numerical inputs are NOT clipped.", fill="black")
    for index, row in enumerate(selected[:16]):
        x, y = (index % 4)*tile_w, (index // 4)*tile_h + 42
        for offset, field in ((0, "albedo_path"), (160, "normal_path")):
            array = np.load(args.root / row[field], allow_pickle=False)
            preview = Image.fromarray(np.round(np.clip(array, 0, 1)*255).astype(np.uint8))
            preview = ImageOps.contain(preview, (156, 164))
            sheet.paste(preview, (x + offset + (160-preview.width)//2, y))
        draw.text((x+3, y+166), f"ID {row['id']} | {row['session']}", fill="black")
        draw.text((x+3, y+183), f"Outside landmarks: {row.get('crop_landmarks_outside_crop', 'unknown')}", fill="black")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    report = [{"id": r["id"], "session": r["session"], "outside_landmarks": r.get("crop_landmarks_outside_crop", "")}
              for r in selected[:16]]
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
