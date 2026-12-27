"""Build one self-contained notebook that re-evaluates every trained model on validation (protocol v2 and v3).

The notebook only reads embedding banks (DATN/final/banks/*.npz) and never loads test arrays. Manifests of
both validation protocols are embedded (id, session, capture_date) with the SHA-256 of their source CSVs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training/notebooks/evaluation/11_Validation_Report_All_Models.ipynb"
PROTOCOLS = {"v2": ROOT / "artifacts/experiments/protocol_v2", "v3": ROOT / "artifacts/experiments/protocol_v3_val"}

INTRO = """# 11 — Đánh giá lại validation cho mọi mô hình đã huấn luyện (protocol v2 và v3)

**Mục đích.** Một bảng thống nhất cho mọi mô hình: M0–M5 (ArcFace), C1/C1B (học tương phản, mô hình đã khóa),
C1A/C1N (một nhánh), C5/C6 (FR làm thầy), C7/C7B (che mắt/miệng + chuẩn hóa albedo) và FR (tham chiếu).

- **v2**: gallery gốc (phiên sớm nhất của mỗi người).
- **v3**: gallery đạt chuẩn đăng ký (miệng khép, không cười rộng, |yaw| ≤ 15°, không che mặt/nhắm mắt, kính theo thói quen);
  10/35 gallery được thay, ảnh cũ chuyển thành probe. v3 được xác định **sau** khi phân tích lỗi nên chỉ dùng để
  báo cáo song song, **không** dùng để chọn lại mô hình (C1 vẫn là mô hình đã khóa).

**Chỉ số.** Rank-1 micro (k/n, Wilson 95%), Macro Rank-1 khác ngày, CMC hạng 1–5, McNemar chính xác so với C1
trên cùng tập probe khác ngày, danh sách probe sai. Có biến thể lật ảnh khi suy luận (flip-TTA) nếu bank có.

**Đầu vào.** Chỉ các bank embedding (không cần GPU, không cần giải nén dữ liệu, không đọc mảng test).
**Đầu ra.** `REPORT_DIR/11_validation_all_models.{json,csv,md}` và hình `11_validation_all_models.png`.
Chạy được trên Colab (CPU) hoặc máy cục bộ (đổi `BANK_DIR`).
"""

PARAMS = """from pathlib import Path
import os
# ---- Tham số (chỉ sửa ô này) ----
IN_COLAB = 'COLAB_RELEASE_TAG' in os.environ
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    FINAL_ROOT = Path('/content/drive/MyDrive/DATN/final')
else:
    FINAL_ROOT = Path('G:/My Drive/DATN/final')          # Google Drive for Desktop trên máy cục bộ
BANK_DIR = FINAL_ROOT / 'banks'
REPORT_DIR = FINAL_ROOT / 'reports'
REFERENCE = 'C1_best'              # mô hình đã khóa, dùng làm mốc McNemar
MODELS = None                      # None = mọi *_best.npz + fr_w600k_r50 có trong BANK_DIR
DATA_ROOT = None                   # tùy chọn: thư mục Photometric_DB_Full để vẽ ảnh probe sai
"""

LOAD = """import json, math
import numpy as np
from math import comb
PROTOCOLS = json.loads(PROTOCOLS_JSON)
for name, p in PROTOCOLS.items():
    print(name, {k: len(v) for k, v in p['rows'].items()}, 'nguồn', {k: v[:12] for k, v in p['sha256'].items()})
available = sorted(p.stem for p in BANK_DIR.glob('*.npz'))
models = MODELS or [m for m in available if m.endswith('_best') or m == 'fr_w600k_r50']
missing = [m for m in models if m not in available]
if missing:
    raise FileNotFoundError(f'Thiếu bank: {missing}')
ORDER = ['M0_best', 'M1_best', 'M2_best', 'M3_best', 'M4_best', 'M5_best', 'C1_best', 'C1B_best', 'C1A_best', 'C1N_best',
         'C5_best', 'C6_best', 'C7_best', 'C7B_best', 'fr_w600k_r50']
models = sorted(models, key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m))

def load_validation(name):
    # Only validation arrays are read; test arrays in the same file are never accessed.
    with np.load(BANK_DIR / f'{name}.npz', allow_pickle=False) as z:
        emb, flip = {}, {}
        for split in ('validation_gallery', 'validation_probe'):
            keys = list(zip(z[f'{split}_ids'].astype(str), z[f'{split}_sessions'].astype(str)))
            for k, e in zip(keys, z[f'{split}_emb']):
                emb[k] = e.astype(np.float64)
            if f'{split}_emb_flip' in z.files:
                for k, e in zip(keys, z[f'{split}_emb_flip']):
                    flip[k] = e.astype(np.float64)
    return emb, (flip or None)
banks = {m: load_validation(m) for m in models}
print('Mô hình:', models)
"""

METRICS = """def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)] if k < n else [max(0.0, c - h), 1.0]

def evaluate(emb, protocol):
    # Same rule as faceid.evaluate: identity score = max cosine over its gallery templates;
    # cross-day probes = capture date differs from every gallery date of that identity, full gallery kept.
    gallery, probe = protocol['rows']['gallery'], protocol['rows']['probe']
    G = unit(np.stack([emb[(r['id'], r['session'])] for r in gallery]))
    Q = unit(np.stack([emb[(r['id'], r['session'])] for r in probe]))
    gid = [r['id'] for r in gallery]; ids = sorted(set(gid))
    S = Q @ G.T
    I = np.column_stack([S[:, [j for j, g in enumerate(gid) if g == i]].max(1) for i in ids])
    order = np.argsort(-I, axis=1, kind='stable')
    truth = np.array([ids.index(r['id']) for r in probe])
    rank = np.argmax(order == truth[:, None], axis=1) + 1
    dates = {i: {r['capture_date'] for r in gallery if r['id'] == i} for i in ids}
    xd = np.array([r['capture_date'] not in dates[r['id']] for r in probe])
    def block(mask):
        k, n = int((rank[mask] == 1).sum()), int(mask.sum())
        pid = np.array([r['id'] for r in probe])[mask]
        macro = float(np.mean([np.mean(rank[mask][pid == i] == 1) for i in sorted(set(pid))]))
        return {'correct': k, 'n': n, 'rank1': k / n, 'ci95': wilson(k, n), 'macro_rank1': macro,
                'cmc': {str(c): float(np.mean(rank[mask] <= c)) for c in range(1, 6)}}
    errors = [{'id': r['id'], 'session': r['session'], 'cross_day': bool(x), 'rank': int(rk),
               'predicted': ids[order[n, 0]], 'true_score': float(I[n, truth[n]]), 'top_score': float(I[n].max())}
              for n, (r, x, rk) in enumerate(zip(probe, xd, rank)) if rk != 1]
    correct_xd = {(r['id'], r['session']): bool(rk == 1) for r, x, rk in zip(probe, xd, rank) if x}
    return {'closed_set': block(np.ones(len(probe), bool)), 'cross_day': block(xd), 'errors': errors}, correct_xd

def mcnemar(a, b):
    keys = sorted(a)
    x = sum(a[k] and not b[k] for k in keys); y = sum(b[k] and not a[k] for k in keys); n = x + y
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return {'ref_only_correct': x, 'model_only_correct': y, 'p_exact': p}
"""

RUN = """results, per_probe = {}, {}
for m in models:
    emb, flip = banks[m]
    variants = {'plain': emb}
    if flip is not None:
        variants['flip_tta'] = {k: unit(np.stack([emb[k], flip[k]])).sum(0) for k in emb}
    for pname, protocol in PROTOCOLS.items():
        for vname, table in variants.items():
            res, correct = evaluate(table, protocol)
            results[(m, pname, vname)] = res; per_probe[(m, pname, vname)] = correct
for (m, pname, vname), res in results.items():
    ref = per_probe.get((REFERENCE, pname, 'plain'))
    res['mcnemar_vs_reference'] = mcnemar(ref, per_probe[(m, pname, vname)]) if ref and m != REFERENCE else None
print('Đã chấm', len(results), 'tổ hợp (mô hình × protocol × biến thể). Không đọc mảng test.')
"""

TABLE = """import csv
def fmt(b):
    return f"{b['correct']}/{b['n']} ({100 * b['rank1']:.2f}%)"
lines = ['| Mô hình | Biến thể | v2 khác ngày | v2 toàn bộ | v2 macro | v3 khác ngày | v3 toàn bộ | v3 macro | McNemar v3 so với C1 |',
         '|---|---|---|---|---|---|---|---|---|']
csv_rows = []
for m in models:
    for v in ('plain', 'flip_tta'):
        if (m, 'v2', v) not in results:
            continue
        a, b = results[(m, 'v2', v)], results[(m, 'v3', v)]
        mc = b['mcnemar_vs_reference']
        mc_text = '—' if mc is None else f"{mc['ref_only_correct']}/{mc['model_only_correct']}, p={mc['p_exact']:.3f}"
        lines.append(f"| {m} | {v} | {fmt(a['cross_day'])} | {fmt(a['closed_set'])} | {100 * a['cross_day']['macro_rank1']:.2f}% | "
                     f"{fmt(b['cross_day'])} | {fmt(b['closed_set'])} | {100 * b['cross_day']['macro_rank1']:.2f}% | {mc_text} |")
        for pname, r in (('v2', a), ('v3', b)):
            csv_rows.append({'model': m, 'variant': v, 'protocol': pname,
                             'cross_day_correct': r['cross_day']['correct'], 'cross_day_n': r['cross_day']['n'],
                             'cross_day_rank1': r['cross_day']['rank1'], 'cross_day_ci_low': r['cross_day']['ci95'][0],
                             'cross_day_ci_high': r['cross_day']['ci95'][1], 'cross_day_macro': r['cross_day']['macro_rank1'],
                             'closed_correct': r['closed_set']['correct'], 'closed_n': r['closed_set']['n'],
                             'cmc2_cross_day': r['cross_day']['cmc']['2'], 'cmc5_cross_day': r['cross_day']['cmc']['5']})
table_md = '\\n'.join(lines)
try:
    from IPython.display import Markdown, display
    display(Markdown(table_md))
except ImportError:
    print(table_md)
"""

SEEDS = """# Seed averages: the comparison that is robust to a single lucky run.
pairs = [('C1_best', 'C1B_best'), ('C7_best', 'C7B_best')]
seed_lines = ['| Cặp seed | v2 khác ngày (TB) | v3 khác ngày (TB) | v2 toàn bộ (TB) | v3 toàn bộ (TB) |', '|---|---|---|---|---|']
for a, b in pairs:
    if (a, 'v2', 'plain') in results and (b, 'v2', 'plain') in results:
        mean = lambda p, k: np.mean([results[(x, p, 'plain')][k]['correct'] for x in (a, b)])
        seed_lines.append(f"| {a[:-5]} / {b[:-5]} | {mean('v2', 'cross_day'):.1f}/178 | {mean('v3', 'cross_day'):.1f}/178 | "
                          f"{mean('v2', 'closed_set'):.1f}/215 | {mean('v3', 'closed_set'):.1f}/215 |")
seed_md = '\\n'.join(seed_lines)
try:
    display(Markdown(seed_md))
except NameError:
    print(seed_md)
"""

ERRORS = """# Cross-day probes each model gets wrong (plain embeddings).
for pname in PROTOCOLS:
    print(f'===== Protocol {pname}: probe khác ngày bị sai =====')
    for m in models:
        errs = [e for e in results[(m, pname, 'plain')]['errors'] if e['cross_day']]
        print(f"{m:14s} ({len(errs)}): " + ', '.join(f"{e['id']}/{e['session']}→{e['predicted']}(h{e['rank']})" for e in errs))
"""

PLOT = """import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
for ax, pname in zip(axes, PROTOCOLS):
    vals = [results[(m, pname, 'plain')]['cross_day'] for m in models]
    y = [100 * v['rank1'] for v in vals]
    err = [[max(0.0, 100 * (v['rank1'] - v['ci95'][0])) for v in vals], [max(0.0, 100 * (v['ci95'][1] - v['rank1'])) for v in vals]]
    colors = ['#888' if m.startswith('M') else '#d62728' if m == REFERENCE else '#1f77b4' if m.startswith('C') else '#2ca02c' for m in models]
    ax.bar(range(len(models)), y, yerr=err, color=colors, capsize=3)
    ax.axhline(95, color='red', ls='--', lw=1, label='mục tiêu 95%')
    ax.set_xticks(range(len(models))); ax.set_xticklabels([m.replace('_best', '') for m in models], rotation=60, fontsize=8)
    ax.set_title(f'Validation khác ngày — protocol {pname}'); ax.set_ylim(85, 101); ax.grid(axis='y', alpha=.3); ax.legend(fontsize=8)
axes[0].set_ylabel('Rank-1 khác ngày (%) ± Wilson 95%')
fig.tight_layout()
REPORT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(REPORT_DIR / '11_validation_all_models.png', dpi=150)
plt.show()
"""

SAVE = """payload = {'split': 'validation', 'test_scored': False, 'reference': REFERENCE,
           'protocols': {k: {'sha256': v['sha256'], 'counts': {s: len(r) for s, r in v['rows'].items()}, 'note': v['note']}
                         for k, v in PROTOCOLS.items()},
           'results': [{'model': m, 'protocol': p, 'variant': v, **r} for (m, p, v), r in results.items()]}
(REPORT_DIR / '11_validation_all_models.json').write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding='utf-8')
with open(REPORT_DIR / '11_validation_all_models.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(csv_rows[0])); w.writeheader(); w.writerows(csv_rows)
(REPORT_DIR / '11_validation_all_models.md').write_text('# Validation mọi mô hình (v2 và v3)\\n\\n' + table_md + '\\n\\n' + seed_md + '\\n',
                                                          encoding='utf-8')
print('Đã lưu vào', REPORT_DIR)
"""

IMAGES = """# Tùy chọn: ảnh albedo của các probe khác ngày mà mô hình tham chiếu sai, cạnh gallery đúng và người bị nhận nhầm.
if DATA_ROOT is None:
    print('Bỏ qua: đặt DATA_ROOT = thư mục Photometric_DB_Full để xem ảnh.')
else:
    from PIL import Image
    for pname, protocol in PROTOCOLS.items():
        gal = {r['id']: r['session'] for r in protocol['rows']['gallery']}
        errs = [e for e in results[(REFERENCE, pname, 'plain')]['errors'] if e['cross_day']]
        if not errs:
            continue
        fig, axes = plt.subplots(len(errs), 3, figsize=(7.5, 2.6 * len(errs)), squeeze=False)
        for row, e in zip(axes, errs):
            for ax, (i, s, t) in zip(row, [(e['id'], e['session'], 'probe'), (e['id'], gal[e['id']], 'gallery đúng'),
                                           (e['predicted'], gal[e['predicted']], 'bị nhận nhầm')]):
                ax.imshow(Image.open(Path(DATA_ROOT) / i / s / 'albedo_map_new_crop_preview.png'), cmap='gray')
                ax.set_title(f'{t}: {i} {s[:10]}', fontsize=8); ax.axis('off')
        fig.suptitle(f'{REFERENCE} — probe sai, protocol {pname}'); fig.tight_layout(); plt.show()
"""


def read_rows(folder: Path, name: str) -> list[dict]:
    with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
        return [{"id": r["id"], "session": r["session"], "capture_date": r["capture_date"]} for r in csv.DictReader(stream)]


def build() -> nbformat.NotebookNode:
    protocols = {}
    for key, folder in PROTOCOLS.items():
        protocols[key] = {
            "rows": {"gallery": read_rows(folder, "validation_gallery.csv"), "probe": read_rows(folder, "validation_probe.csv")},
            "sha256": {n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
                       for n in ("validation_gallery.csv", "validation_probe.csv")},
            "note": "original gallery (earliest session)" if key == "v2" else
                    "quality gallery defined after error analysis (report alongside v2 only)"}
    embedded = "PROTOCOLS_JSON = r'''" + json.dumps(protocols, ensure_ascii=False, separators=(",", ":")) + "'''\n"
    cells = [("md", INTRO), ("code", PARAMS), ("code", "# @title Manifest validation v2/v3 (nhúng sẵn)\n" + embedded),
             ("md", "## Nạp bank (chỉ validation)\n"), ("code", LOAD), ("md", "## Hàm đánh giá\n"), ("code", METRICS),
             ("md", "## Chấm mọi mô hình\n"), ("code", RUN), ("md", "## Bảng tổng hợp\n"), ("code", TABLE),
             ("md", "## Trung bình theo seed\n"), ("code", SEEDS), ("md", "## Probe khác ngày bị sai\n"), ("code", ERRORS),
             ("md", "## Biểu đồ\n"), ("code", PLOT), ("md", "## Lưu kết quả\n"), ("code", SAVE),
             ("md", "## Ảnh các probe sai của mô hình tham chiếu (tùy chọn)\n"), ("code", IMAGES)]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(cells):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else nbformat.v4.new_code_cell(source)
        cell["id"] = f"validation11-{index:02d}"
        if "PROTOCOLS_JSON" in source and kind == "code" and "@title" in source:
            cell.metadata["cellView"] = "form"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": OUT.name, "provenance": []}}
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"cell_{index}", "exec")
            if "test_gallery" in cell.source or "test_probe" in cell.source:
                raise ValueError("The validation report must not reference test arrays")
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(build(), target)
    print(target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
