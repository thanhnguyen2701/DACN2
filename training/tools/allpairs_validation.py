"""Validation set 2: every possible gallery/probe assignment of the validation identities.

Same 35 identities / 250 sessions as protocol v2 validation (train and test untouched; test
arrays in the banks are never read). Instead of one fixed gallery session per person, every
session may be the gallery:

* trial (i, g, p): identity i, gallery session g, probe session p != g of the same identity;
  all ordered pairs, sum_i n_i (n_i - 1) trials. cross-day = capture dates of g and p differ.
* the competitors of a trial are the galleries of the other 34 identities, and every one of
  them may be any of that identity's sessions (prod_j n_j gallery configurations in total).

Per trial, with s = cos(p, g):
* strict  : s > cos(p, x) for every session x of every other identity, i.e. correct in
            *all* gallery configurations (worst case).
* expected: fraction of the configurations in which it is correct =
            prod_{j != i} #{x in S_j : cos(p, x) < s} / n_j   (exact, configurations are a product).
Config-level Rank-1 (215 probes per configuration, like v2) is estimated by sampling random
configurations; its exact mean is also given in closed form.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

SPLITS = ("validation_gallery", "validation_probe")


def load_validation(path: Path, flip_tta: bool = False) -> dict:
    """{(id, session): (unit embedding, date)} from the validation arrays only."""
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for split in SPLITS:
            emb = z[f"{split}_emb"].astype(np.float64)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True)
            if flip_tta:
                flip = z[f"{split}_emb_flip"].astype(np.float64)
                emb = emb + flip / np.linalg.norm(flip, axis=1, keepdims=True)
                emb /= np.linalg.norm(emb, axis=1, keepdims=True)
            for key, vec, date in zip(zip(z[f"{split}_ids"].astype(str), z[f"{split}_sessions"].astype(str)),
                                      emb, z[f"{split}_dates"].astype(str)):
                out[key] = (vec, date)
    return out


def load_fr_finetune(path: Path, arm: str, dates: dict) -> dict:
    """FR epoch-0 embeddings of NB14 (keys = id, session) for one arm."""
    with np.load(path, allow_pickle=False) as z:
        emb = z[arm].astype(np.float64)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        return {(str(k[0]), str(k[1])): (v, dates[(str(k[0]), str(k[1]))]) for k, v in zip(z["keys"], emb)}


def build_set(reference: dict):
    keys = sorted(reference)
    ids = np.array([k[0] for k in keys])
    dates = np.array([reference[k][1] for k in keys])
    people = sorted(set(ids))
    members = {p: np.flatnonzero(ids == p) for p in people}
    trials = [(i, g, p) for i in people for g in members[i] for p in members[i] if g != p]
    return keys, ids, dates, people, members, trials


def evaluate(bank: dict, keys, ids, dates, people, members, trials, samples: int, seed: int) -> dict:
    missing = [k for k in keys if k not in bank]
    if missing or len(bank) != len(keys):
        raise ValueError(f"session set differs from reference: missing {missing[:5]}")
    emb = np.stack([bank[k][0] for k in keys])
    sim = emb @ emb.T
    n = {p: len(members[p]) for p in people}
    strict, expected = np.zeros(len(trials), bool), np.zeros(len(trials))
    # per probe and other identity: sorted similarities to that identity's sessions
    sorted_sims = {p: {j: np.sort(sim[p][members[j]]) for j in people} for p in range(len(keys))}
    for t, (i, g, p) in enumerate(trials):
        s = sim[p, g]
        frac, worst = 1.0, -np.inf
        for j in people:
            if j == i:
                continue
            row = sorted_sims[p][j]
            worst = max(worst, row[-1])
            frac *= np.searchsorted(row, s, side="left") / n[j]
        strict[t] = s > worst
        expected[t] = frac
    cross = np.array([dates[g] != dates[p] for _, g, p in trials])

    # exact config-level mean Rank-1: each configuration has 215 probes; trial (i,g,p) occurs with prob 1/n_i
    weight = np.array([1.0 / n[i] for i, _, _ in trials])
    probes_per_config = sum(n[p] - 1 for p in people)
    exact_mean_all = float((weight * expected).sum() / probes_per_config)
    exact_mean_cross = float((weight * expected * cross).sum() / (weight * cross).sum())

    # sampled configurations: distribution of Rank-1 over random gallery choices
    rng = np.random.default_rng(seed)
    index = {(i, g, p): t for t, (i, g, p) in enumerate(trials)}
    acc_all, acc_cross = [], []
    for _ in range(samples):
        gallery = np.array([rng.choice(members[p]) for p in people])
        gallery_ids = np.array(people)
        correct = total = c_correct = c_total = 0
        for k, i in enumerate(people):
            g = gallery[k]
            for p in members[i]:
                if p == g:
                    continue
                scores = sim[p, gallery]
                ok = gallery_ids[int(np.argmax(scores))] == i
                correct += ok
                total += 1
                if dates[p] != dates[g]:
                    c_correct += ok
                    c_total += 1
        acc_all.append(correct / total)
        acc_cross.append(c_correct / c_total)
    acc_all, acc_cross = np.array(acc_all), np.array(acc_cross)

    def dist(a):
        return {"mean": float(a.mean()), "min": float(a.min()), "p5": float(np.percentile(a, 5)),
                "median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max()),
                "share_100pct": float((a >= 1 - 1e-12).mean())}

    return {
        "strict": strict, "expected": expected, "cross": cross,
        "summary": {
            "trials": {"all": len(trials), "cross_day": int(cross.sum())},
            "strict_correct": {"all": int(strict.sum()), "cross_day": int(strict[cross].sum())},
            "expected_rank1_trial_mean": {"all": float(expected.mean()), "cross_day": float(expected[cross].mean())},
            "config_rank1_exact_mean": {"all": exact_mean_all, "cross_day": exact_mean_cross},
            "config_rank1_sampled": {"samples": samples, "seed": seed, "all": dist(acc_all), "cross_day": dist(acc_cross)},
        },
    }


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    k, m = min(only_a, only_b), only_a + only_b
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, x) for x in range(k + 1)) / 2 ** m)
    return {"only_A": only_a, "only_B": only_b, "p_exact": p}


def fixed_gallery_cross_day(bank: dict, protocol: Path) -> tuple[int, int]:
    """Rank-1 cross-day on a fixed-gallery protocol (v2/v3) for reference."""
    read = lambda name: list(csv.DictReader((protocol / name).open(encoding="utf-8-sig")))
    gallery, probes = read("validation_gallery.csv"), read("validation_probe.csv")
    matrix = np.stack([bank[(r["id"], r["session"])][0] for r in gallery])
    gallery_ids = [r["id"] for r in gallery]
    gallery_date = {r["id"]: r["capture_date"] for r in gallery}
    correct = total = 0
    for r in probes:
        if r["capture_date"] == gallery_date[r["id"]]:
            continue
        total += 1
        correct += gallery_ids[int(np.argmax(matrix @ bank[(r["id"], r["session"])][0]))] == r["id"]
    return correct, total


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--final-root", type=Path, default=Path("G:/My Drive/DATN/final"))
    ap.add_argument("--out", type=Path, default=root / "artifacts/experiments/validation_allpairs")
    ap.add_argument("--bank-dir", type=Path, help="default: <final-root>/banks")
    ap.add_argument("--models", nargs="*", help="bank stems (default: every *_best bank)")
    ap.add_argument("--reference", default="C1")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--quiet-table", action="store_true",
                    help="do not print the table (notebooks display validation_allpairs_table.md as Markdown)")
    args = ap.parse_args()

    banks = args.bank_dir or args.final_root / "banks"
    c1 = load_validation(banks / "C1_best.npz")
    dates = {k: v[1] for k, v in c1.items()}
    sources = {"FR_albedo": load_validation(banks / "fr_w600k_r50.npz")}
    fr_normal = args.final_root / "fr_finetune/validation_embeddings.npz"
    if fr_normal.is_file():
        sources["FR_normal"] = load_fr_finetune(fr_normal, "normal", dates)
    stems = args.models or sorted(p.stem for p in banks.glob("*_best.npz"))
    for stem in stems:
        sources[stem.removesuffix("_best")] = load_validation(banks / f"{stem}.npz")
    keys, ids, dates_arr, people, members, trials = build_set(c1)
    args.out.mkdir(parents=True, exist_ok=True)

    with (args.out / "validation_allpairs_trials.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "gallery_session", "gallery_date", "probe_session", "probe_date", "cross_day"])
        for i, g, p in trials:
            w.writerow([i, keys[g][1], dates_arr[g], keys[p][1], dates_arr[p], int(dates_arr[g] != dates_arr[p])])

    results = {}
    for name, bank in sources.items():
        results[name] = evaluate(bank, keys, ids, dates_arr, people, members, trials, args.samples, args.seed)
        for tag, folder in (("v2", "protocol_v2"), ("v3", "protocol_v3_val")):
            folder = root / "artifacts/experiments" / folder
            results[name]["summary"][f"{tag}_cross_day"] = (fixed_gallery_cross_day(bank, folder)
                                                            if (folder / "validation_gallery.csv").is_file() else None)
        print(name, results[name]["summary"]["config_rank1_exact_mean"], flush=True)
    cross = results[args.reference]["cross"]
    report = {
        "set": {"identities": len(people), "sessions": len(keys),
                "sessions_per_identity": {p: len(members[p]) for p in people},
                "gallery_configurations": float(np.prod([float(len(members[p])) for p in people])),
                "trials": len(trials), "cross_day_trials": int(cross.sum())},
        "reference": args.reference,
        "models": {name: r["summary"] for name, r in results.items()},
        "mcnemar_strict_vs_reference": {}, "errors_strict": {},
    }
    for name, r in results.items():
        if name != args.reference:
            report["mcnemar_strict_vs_reference"][name] = {
                scope: mcnemar(r["strict"][mask], results[args.reference]["strict"][mask])
                for scope, mask in (("all", slice(None)), ("cross_day", cross))}
        per_id = defaultdict(lambda: [0, 0])
        for (i, _, _), ok in zip(trials, r["strict"]):
            per_id[i][0] += int(not ok)
            per_id[i][1] += 1
        report["errors_strict"][name] = {i: f"{e}/{t}" for i, (e, t) in sorted(per_id.items()) if e}
    (args.out / "validation_allpairs_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with (args.out / "validation_allpairs_per_trial.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "gallery_session", "probe_session", "cross_day"]
                   + [f"{n}_{m}" for n in results for m in ("strict", "expected")])
        for t, (i, g, p) in enumerate(trials):
            w.writerow([i, keys[g][1], keys[p][1], int(cross[t])]
                       + [v for n in results for v in (int(results[n]["strict"][t]), f"{results[n]['expected'][t]:.6f}")])

    # ranking table (cross-day), sorted by exact configuration mean
    n_cross = int(cross.sum())
    lines = ["| Mô hình | TB mọi tổ hợp | p5 | min | Đúng mọi tổ hợp | v2 | v3 | McNemar vs "
             f"{args.reference} (chỉ A / chỉ {args.reference}, p) |", "|---|---|---|---|---|---|---|---|"]
    fixed = lambda value: "–" if value is None else f"{value[0]}/{value[1]}"
    order = sorted(results, key=lambda n: -results[n]["summary"]["config_rank1_exact_mean"]["cross_day"])
    for name in order:
        s = results[name]["summary"]
        dist = s["config_rank1_sampled"]["cross_day"]
        m = report["mcnemar_strict_vs_reference"].get(name, {}).get("cross_day")
        test = "mốc" if m is None else f"{m['only_A']} / {m['only_B']}, {m['p_exact']:.2g}"
        lines.append(f"| {name} | {100 * s['config_rank1_exact_mean']['cross_day']:.2f}% | {100 * dist['p5']:.1f}% | "
                     f"{100 * dist['min']:.1f}% | {s['strict_correct']['cross_day']}/{n_cross} | "
                     f"{fixed(s['v2_cross_day'])} | {fixed(s['v3_cross_day'])} | {test} |")
    table = "\n".join(lines)
    (args.out / "validation_allpairs_table.md").write_text(table + "\n", encoding="utf-8")
    if not args.quiet_table:
        try:
            print(table)
        except UnicodeEncodeError:  # e.g. a cp1252 Windows console
            print(table.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
