"""Validation-only retrieval report in the style of Tran Ngoc Minh's thesis: CMC and ROC curves, a top-5
retrieval sheet and an attribute-leakage table.

Only the ``train``/``validation_*`` arrays of each embedding bank are opened (``np.load`` reads npz members
lazily, so test arrays are never decompressed). Bank sessions must equal the protocol manifests exactly, so a
v2 bank cannot be scored against the v4 protocol by mistake.

    python -m tools.report_retrieval --prefix v2 --model C1=C1_best.npz --model FR=fr_w600k_r50.npz
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from faceid.evaluate import identification_metrics
from faceid.fusion import verification_from_scores

ROOT = Path(__file__).resolve().parents[2]
EVAL_SPLITS = ("validation_gallery", "validation_probe")
ATTRIBUTES = ("Gender", "Spectacles", "Facial_Hair", "Pose", "Emotion")
SESSION_ATTRIBUTES = ("Pose", "Emotion")  # change between sessions of one person: nuisance for identity
TAGS = {"Spectacles": "kính", "Emotion": "biểu cảm", "Pose": "nghiêng"}  # shown when the value is 1
DEFAULT_MODELS = ("FR=fr_w600k_r50.npz", "C1=C1_best.npz", "C7=C7_best.npz", "C1A=C1A_best.npz",
                  "C1N=C1N_best.npz", "M0=M0_best.npz")


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_split(path: str | Path, split: str, flip_tta: bool = False) -> dict:
    if split.startswith("test"):
        raise ValueError("report_retrieval never reads test arrays")
    with np.load(path, allow_pickle=False) as stored:
        emb = _unit(stored[f"{split}_emb"])
        if flip_tta:
            emb = _unit(emb + _unit(stored[f"{split}_emb_flip"]))
        return {"emb": emb, "ids": stored[f"{split}_ids"].astype(str).tolist(),
                "sessions": stored[f"{split}_sessions"].astype(str).tolist(),
                "dates": stored[f"{split}_dates"].astype(str).tolist()}


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_against_manifest(record: dict, rows: list[dict], label: str):
    bank = sorted(zip(record["ids"], record["sessions"]))
    manifest = sorted((row["id"], row["session"]) for row in rows)
    if bank != manifest:
        raise ValueError(f"{label}: bank sessions differ from the protocol manifest (wrong protocol?)")


def cross_day_mask(gallery: dict, probe: dict) -> np.ndarray:
    dates = {}
    for identity, date in zip(gallery["ids"], gallery["dates"]):
        dates.setdefault(identity, set()).add(date)
    return np.array([date not in dates[identity] for identity, date in zip(probe["ids"], probe["dates"])])


def identity_scores(gallery: dict, probe: dict) -> tuple[np.ndarray, list[str]]:
    identities = sorted(set(gallery["ids"]))
    scores = probe["emb"] @ gallery["emb"].T
    gallery_ids = np.asarray(gallery["ids"])
    return np.column_stack([scores[:, gallery_ids == i].max(axis=1) for i in identities]), identities


def score_model(gallery: dict, probe: dict, top_k: int = 5) -> dict:
    crossday = cross_day_mask(gallery, probe)
    closed = identification_metrics(gallery["emb"], gallery["ids"], probe["emb"], probe["ids"])
    cross = identification_metrics(gallery["emb"], gallery["ids"], probe["emb"][crossday],
                                   [i for i, keep in zip(probe["ids"], crossday) if keep])
    matrix, identities = identity_scores(gallery, probe)
    verification = verification_from_scores(matrix, identities, probe["ids"])
    order = np.argsort(-matrix, axis=1, kind="stable")[:, :top_k]
    retrieval = [{"id": pid, "session": session, "cross_day": bool(cd),
                  "genuine_score": float(matrix[row, identities.index(pid)]),
                  "top": [{"id": identities[c], "score": float(matrix[row, c])} for c in order[row]]}
                 for row, (pid, session, cd) in enumerate(zip(probe["ids"], probe["sessions"], crossday))]
    roc = verification.pop("roc")
    keep = np.unique(np.r_[0, np.geomspace(1, len(roc["far"]) - 1, 400).astype(int), len(roc["far"]) - 1])
    verification["roc_sampled"] = {key: [roc[key][i] for i in keep] for key in ("far", "tar")}
    return {"closed_set": closed, "cross_day": cross, "verification": verification, "retrieval": retrieval}


def balanced_logistic(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray,
                      l2: float = 1e-3, steps: int = 800, lr: float = 0.5) -> float:
    """Class-balanced L2 logistic regression (full-batch gradient descent); returns test balanced accuracy."""
    mean, std = train_x.mean(0), train_x.std(0) + 1e-8
    x, z = (train_x - mean) / std, (test_x - mean) / std
    y = train_y.astype(np.float64)
    weights = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        g = weights * (p - y)
        w -= lr * (x.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    pred = (z @ w + b) > 0
    return float(np.mean([np.mean(pred[test_y == c] == c) for c in (0, 1)]))


def attribute_analysis(train: dict, gallery: dict, probe: dict, metadata: dict, scored: dict,
                       attributes=ATTRIBUTES) -> dict:
    """Is an attribute linearly readable from the embedding (unseen identities), and does a probe/gallery
    mismatch in it lower the genuine score and cause Rank-1 errors?"""
    label = lambda record, a: np.array([int(metadata[(i, s)][a]) for i, s in zip(record["ids"], record["sessions"])])
    evaluation = {"emb": np.vstack([gallery["emb"], probe["emb"]]),
                  "ids": gallery["ids"] + probe["ids"], "sessions": gallery["sessions"] + probe["sessions"]}
    gallery_session = dict(zip(gallery["ids"], gallery["sessions"]))
    out = {}
    for attribute in attributes:
        y_train, y_eval = label(train, attribute), label(evaluation, attribute)
        entry = {"varies_within_person": attribute in SESSION_ATTRIBUTES,
                 "validation_positive": int(y_eval.sum()), "validation_total": len(y_eval),
                 "balanced_accuracy": (balanced_logistic(train["emb"], y_train, evaluation["emb"], y_eval)
                                       if len(set(y_eval)) == 2 and len(set(y_train)) == 2 else None)}
        groups = {"same": [], "different": []}
        for item in scored["retrieval"]:
            same = (metadata[(item["id"], item["session"])][attribute]
                    == metadata[(item["id"], gallery_session[item["id"]])][attribute])
            groups["same" if same else "different"].append(item)
        for name, items in groups.items():
            entry[f"{name}_probes"] = len(items)
            entry[f"{name}_mean_genuine"] = float(np.mean([i["genuine_score"] for i in items])) if items else None
            entry[f"{name}_rank1_errors"] = sum(i["top"][0]["id"] != i["id"] for i in items)
        out[attribute] = entry
    return out


def _albedo(path: Path, size: int) -> np.ndarray:
    from PIL import Image
    albedo = np.load(path).astype(np.float32)
    gray = albedo.mean(axis=2) if albedo.ndim == 3 else albedo
    gray = np.clip(gray / max(np.percentile(gray[gray > 0], 99), 1e-6), 0, 1)
    return np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR))


def pick_rows(scored: dict, metadata: dict, gallery_session: dict, correct_examples: int = 2) -> list[dict]:
    """All cross-day Rank-1 errors, then the hardest correct cross-day probes whose expression differs."""
    cross = [r for r in scored["retrieval"] if r["cross_day"]]
    errors = [r for r in cross if r["top"][0]["id"] != r["id"]]
    margin = lambda r: r["genuine_score"] - r["top"][1]["score"]
    hard = sorted((r for r in cross if r["top"][0]["id"] == r["id"]
                   and metadata[(r["id"], r["session"])]["Emotion"] != metadata[(r["id"], gallery_session[r["id"]])]["Emotion"]),
                  key=margin)
    return hard[:correct_examples] + errors


def tags(metadata: dict, key: tuple[str, str]) -> str:
    return ", ".join(text for attribute, text in TAGS.items() if metadata[key][attribute] == "1")


def plot_top5(rows: list[dict], gallery_session: dict, paths: dict, data_root: Path, metadata: dict,
              model: str, output: Path, size: int = 160):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    k = len(rows[0]["top"])
    fig, axes = plt.subplots(len(rows), k + 1, figsize=(1.8 * (k + 1), 2.25 * len(rows) + 0.4), squeeze=False)
    for r, row in enumerate(rows):
        cells = [(row["id"], row["session"], None)] + [(t["id"], gallery_session[t["id"]], t) for t in row["top"]]
        for c, (identity, session, top) in enumerate(cells):
            axis = axes[r, c]
            axis.imshow(_albedo(data_root / paths[(identity, session)], size), cmap="gray", vmin=0, vmax=255)
            axis.set_xticks([]); axis.set_yticks([])
            extra = tags(metadata, (identity, session)) or "trung tính"
            if top is None:
                axis.set_title(f"probe {identity} · {session[:10]}\n{extra}", fontsize=7)
                axis.set_ylabel("SAI" if row["top"][0]["id"] != row["id"] else "đúng (khó)", fontsize=8)
                color = "black"
            else:
                axis.set_title(f"#{c} {identity} · {top['score']:.3f}\n{extra}", fontsize=7)
                color = "#1a9850" if identity == row["id"] else "#d73027"
            for spine in axis.spines.values():
                spine.set_edgecolor(color); spine.set_linewidth(3 if top is not None else 1)
    fig.suptitle(f"{model}: probe khác ngày và top-{k} trong gallery (albedo, cosine). "
                 "Viền xanh = đúng người, đỏ = người khác", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=1.2)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_curves(results: dict, output: Path, max_rank: int = 10):
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, result in results.items():
        cmc = result["cross_day"]["cmc"]
        ranks = [r for r in range(1, max_rank + 1) if str(r) in cmc]
        left.plot(ranks, [100 * cmc[str(r)] for r in ranks], marker="o", ms=3,
                  label=f"{name} (R1 {100 * cmc['1']:.1f}%)")
        v = result["verification"]
        right.plot(v["roc_sampled"]["far"], v["roc_sampled"]["tar"],
                   label=f"{name} (AUC {v['auc']:.4f}, EER {100 * v['eer_interpolated']:.2f}%)")
    probes = next(iter(results.values()))["cross_day"]["probe_count"]
    left.set(xlabel="Hạng k", ylabel="Tỉ lệ đúng trong top-k (%)", xticks=range(1, max_rank + 1),
             title=f"CMC, probe khác ngày (n={probes})")
    pairs = next(iter(results.values()))["verification"]
    right.set(xscale="log", xlim=(max(1 / pairs["impostor_pairs"], 1e-4), 1), xlabel="FAR (thang log)",
              ylabel="TAR", title=f"ROC xác minh ({pairs['genuine_pairs']} cặp cùng người, "
                                  f"{pairs['impostor_pairs']} cặp khác người)")
    for axis in (left, right):
        axis.grid(alpha=.3); axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=150)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def markdown(results: dict, attributes: dict, top5_model: str) -> str:
    lines = ["| Mô hình | Rank-1 khác ngày | Rank-5 khác ngày | Rank-1 toàn bộ | AUC | EER | TAR@FAR1% |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        cd, cs, v = r["cross_day"], r["closed_set"], r["verification"]
        n = cd["probe_count"]
        lines.append(f"| {name} | {round(cd['rank1'] * n)}/{n} ({100 * cd['rank1']:.2f}%) | {100 * cd['rank5']:.2f}% | "
                     f"{round(cs['rank1'] * cs['probe_count'])}/{cs['probe_count']} | {v['auc']:.4f} | "
                     f"{100 * v['eer_interpolated']:.2f}% | {100 * v['tar_at_far']['0.01']['tar']:.1f}% |")
    lines += ["", f"Rò rỉ thuộc tính trong embedding {top5_model} (hồi quy logistic cân bằng, train → validation; 50% = ngẫu nhiên):", "",
              "| Thuộc tính | Đổi theo phiên | Đoán đúng (cân bằng) | cos cùng người: giống / khác thuộc tính | Lỗi Rank-1: giống / khác |",
              "|---|---|---|---|---|"]
    for attribute, a in attributes.items():
        acc = "—" if a["balanced_accuracy"] is None else f"{100 * a['balanced_accuracy']:.1f}%"
        fmt = lambda x: "—" if x is None else f"{x:.3f}"
        lines.append(f"| {attribute} | {'có' if a['varies_within_person'] else 'không'} | {acc} | "
                     f"{fmt(a['same_mean_genuine'])} (n={a['same_probes']}) / {fmt(a['different_mean_genuine'])} "
                     f"(n={a['different_probes']}) | {a['same_rank1_errors']} / {a['different_rank1_errors']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bank-dir", default="G:/My Drive/DATN/final/banks")
    parser.add_argument("--protocol-dir", default=str(ROOT / "artifacts/experiments/protocol_v2"))
    parser.add_argument("--data-root", default=str(ROOT / "datasets/Photometric_DB_Full"))
    parser.add_argument("--metadata", default=str(ROOT / "datasets/Photometric_DB_Full/encoded_metadata.csv"))
    parser.add_argument("--model", action="append", help="LABEL=bank file in --bank-dir (repeatable)")
    parser.add_argument("--top5-model", default=None, help="model for the top-5 sheet and leakage (default: 2nd, else 1st)")
    parser.add_argument("--flip-tta", action="store_true", help="average with flipped embeddings (locked C1 uses plain)")
    parser.add_argument("--prefix", default="v2")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts/experiments/retrieval_report"))
    args = parser.parse_args(argv)

    models = dict(item.split("=", 1) for item in (args.model or DEFAULT_MODELS))
    top5_model = args.top5_model or list(models)[min(1, len(models) - 1)]
    protocol, out = Path(args.protocol_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifests = {split: read_manifest(protocol / f"{split}.csv") for split in EVAL_SPLITS}
    paths = {(r["id"], r["session"]): r["albedo_path"] for rows in manifests.values() for r in rows}
    with open(args.metadata, encoding="utf-8", newline="") as stream:
        metadata = {(r["id"], r["session"]): r for r in csv.DictReader(stream)}

    results, records = {}, {}
    for name, file in models.items():
        bank = Path(args.bank_dir) / file
        gallery, probe = (load_split(bank, split, args.flip_tta) for split in EVAL_SPLITS)
        for split, record in zip(EVAL_SPLITS, (gallery, probe)):
            check_against_manifest(record, manifests[split], f"{name}/{split}")
        results[name], records[name] = score_model(gallery, probe), (bank, gallery, probe)
        cd = results[name]["cross_day"]
        print(f"{name}: cross-day {round(cd['rank1'] * cd['probe_count'])}/{cd['probe_count']}, "
              f"AUC {results[name]['verification']['auc']:.4f}", flush=True)

    bank, gallery, probe = records[top5_model]
    gallery_session = dict(zip(gallery["ids"], gallery["sessions"]))
    attributes = attribute_analysis(load_split(bank, "train", args.flip_tta), gallery, probe, metadata,
                                    results[top5_model])
    rows = pick_rows(results[top5_model], metadata, gallery_session)
    plot_curves(results, out / f"{args.prefix}_cmc_roc")
    if rows:
        plot_top5(rows, gallery_session, paths, Path(args.data_root), metadata, top5_model,
                  out / f"{args.prefix}_top5_{top5_model}.png")
    summary = {"protocol_dir": str(protocol), "split": "validation", "test_read": False, "flip_tta": args.flip_tta,
               "models": models, "top5_model": top5_model, "top5_rows": [(r["id"], r["session"]) for r in rows],
               "results": {n: {k: v for k, v in r.items() if k != "retrieval"} for n, r in results.items()},
               "attributes": attributes}
    (out / f"{args.prefix}_retrieval.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False),
                                                       encoding="utf-8")
    table = markdown(results, attributes, top5_model)
    (out / f"{args.prefix}_retrieval.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
