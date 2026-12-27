"""Build notebook 33: summary table of every protocol-v4 run (notebook 28 onward), recomputed from the Drive banks.

The notebook is self-contained (numpy, pandas, matplotlib): it does not need the runtime bundle, so it runs on Colab
(Drive mounted) or locally with Google Drive for desktop. It discovers the runs by folder name (runs/C1V4*), so runs
added after this notebook was built appear without rebuilding it. Validation only; test arrays are never read
(protocol v4 has no test split).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat

from tools import build_contrastive_notebook as contrastive
from tools import build_final_notebooks as final

NAME = "33_Summary_Table_Protocol_v4.ipynb"
ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_SUMMARY = ROOT / "artifacts/experiments/protocol_v4_val100/summary.json"


def old_validation_ids() -> list[str]:
    """The 35 validation identities kept byte-identical from protocol v2 (comparable with C1 = 174/178)."""
    summary = json.loads(PROTOCOL_SUMMARY.read_text(encoding="utf-8"))
    ids = sorted(summary["identity_partition"]["validation_v2"])
    if len(ids) != 35:
        raise ValueError(f"expected 35 old validation identities, got {len(ids)}")
    return ids


INTRO = r"""# 33 — Bảng tổng hợp protocol v4 (notebook 28 đến mới nhất)

Notebook tự tìm mọi run của protocol v4 (thư mục `DATN/final/runs/C1V4*`) và tính lại mọi số **từ bank embedding**
`DATN/final/banks/<RUN_ID>_best.npz`. Run mới sau notebook 32 tự xuất hiện, không cần sinh lại notebook.

**Dữ liệu.** Validation v4: 100 người, 633 probe, 511 probe khác ngày (95 người). Protocol v4 không có test.
Đọc embedding thường (không lật ảnh), đúng như mọi bảng của notebook 28–32.

**Các cột.**
- **Khác ngày**: Rank-1 trên 511 probe khác ngày; khoảng tin cậy Wilson 95%. **Toàn bộ**: Rank-1 trên 633 probe.
- **EER**, **TAR@FAR1%**: xác minh probe–gallery (mọi cặp probe × người trong gallery), cùng định nghĩa với
  `faceid.evaluate.verification_metrics`.
- **Khác đợt**: số lỗi trên các probe khác đợt chụp với ảnh gallery (ranh giới 2008-09-01). **Hạng 2–3**: lỗi có người đúng ở hạng 2 hoặc 3.
- **35 cũ** / **65 mới**: Rank-1 khác ngày khi chỉ dùng gallery và probe của nhóm đó (35 người validation v2,
  so được với C1 = 174/178). Hai nhóm có gallery riêng, nên cộng lại không ra cột Khác ngày.
- **TB ep 21–25**: trung bình Rank-1 khác ngày của epoch 21–25 trong `metrics.jsonl` (không chọn đỉnh trên validation).
- **Lỗi cứng**: số probe được sửa trong nhóm probe mà cả C1V4, C1V4B, C1V4R2, C1V4R2B đều sai.
- **McNemar**: so với `BASELINE` (mặc định C1V4) trên 511 probe khác ngày, kiểm định chính xác hai phía. Chỉ các phép
  so sánh đã ghi trong notebook gốc là "cố định trước"; các p khác chỉ để tham khảo.

Run chưa xong (chưa có bank hoặc chưa đủ epoch) vẫn có dòng trong bảng, với số tốt nhất tạm thời lấy từ `metrics.jsonl`.

**Đầu ra** (trong `OUT_DIR`, mặc định `DATN/final/reports/`): `33_v4_summary.csv`, `.md`, `.json`, ảnh bảng
`33_v4_summary_table.png` và đường học `33_v4_learning_curves.png`.
"""

CONFIG = r"""# Paths. On Colab the Drive is mounted; locally Google Drive for desktop is used (G:/My Drive by default).
import os, sys, re, json, math, datetime
from pathlib import Path
import numpy as np
import pandas as pd

IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_ROOT = Path('/content/drive/MyDrive')
else:
    DRIVE_ROOT = Path(os.environ.get('DRIVE_ROOT', 'G:/My Drive'))
FINAL_ROOT = DRIVE_ROOT / 'DATN/final'
RUNS, BANKS, REPORTS = FINAL_ROOT / 'runs', FINAL_ROOT / 'banks', FINAL_ROOT / 'reports'
OUT_DIR = Path(os.environ.get('V4_SUMMARY_OUT', REPORTS))
OUT_DIR.mkdir(parents=True, exist_ok=True)

RUN_PREFIX = 'C1V4'               # protocol-v4 run folders: runs/C1V4*
BASELINE = 'C1V4'                 # McNemar reference
BOUNDARY = '2008-09-01'           # capture periods: 12/2007-6/2008 vs 6/2009-2/2010
SEEDS = {20261022: 'A', 20261023: 'B'}
# Equal-weight ensembles (mean cosine), added only when every member has finished and has a bank.
ENSEMBLES = {'Ensemble mốc': ('C1V4', 'C1V4B'), 'R3': ('C1V4R2', 'C1V4R2B'), 'Ensemble P2D': ('C1V4P2D', 'C1V4R2P2D')}
HARD_SET = ('C1V4', 'C1V4B', 'C1V4R2', 'C1V4R2B')   # "hard" probes = wrong in all four
# Comparisons fixed before the corresponding notebook was run (notebook: (baseline, model)).
PREREGISTERED = {('C1V4', 'C1V4E'), ('C1V4', 'R3'), ('Ensemble mốc', 'R3'), ('C1V4', 'C1V4P2D')}
# FR zero-shot on albedo (upper reference, external data). First existing path is used; none = no FR row.
FR_BANKS = [BANKS / 'fr_w600k_r50_v4_validation.npz',
            Path('../../../artifacts/final_selection/drive_results_20261203/fr_zero_shot_v4/fr_w600k_r50_v4_validation.npz')]
OLD_VALIDATION_IDS = set(__OLD_IDS__)   # 35 validation identities of protocol v2, unchanged in v4

# Short descriptions; a new run without an entry gets its catalog/config purpose or '—'.
DESCRIPTION = {
    'C1V4': 'Mốc: công thức C1 giữ nguyên, train v4',
    'C1V4B': 'Mốc với seed B',
    'C1V4E': '+ đầu đối kháng biểu cảm (GRL)',
    'C1V4R1': 'Chuẩn hóa normal/albedo + tăng cường theo đợt',
    'C1V4R2': 'R1 + sampler ưu tiên cặp khác đợt',
    'C1V4R2B': 'R2 với seed B',
    'C1V4P2D': 'C1V4 + khởi tạo DigiFace',
    'C1V4R2P2D': 'R2 + khởi tạo DigiFace',
    'Ensemble mốc': 'Ensemble C1V4 + C1V4B',
    'R3': 'Ensemble C1V4R2 + C1V4R2B',
    'Ensemble P2D': 'Ensemble C1V4P2D + C1V4R2P2D',
    'FR albedo': 'FR w600k_r50 huấn luyện sẵn, không train lại (mốc trên)',
}
print('FINAL_ROOT:', FINAL_ROOT, '| tồn tại:', FINAL_ROOT.is_dir())
print('OUT_DIR:', OUT_DIR)
"""

HELPERS = r"""# Scoring helpers (same definitions as faceid.evaluate / tools.report_retrieval).
SPLITS = ('validation_gallery', 'validation_probe')

def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def load_bank(path):
    with np.load(path, allow_pickle=False) as z:   # validation arrays only; protocol v4 has no test split
        return {split: {'emb': unit(z[f'{split}_emb'].astype(np.float64)),
                        'ids': z[f'{split}_ids'].astype(str), 'sessions': z[f'{split}_sessions'].astype(str),
                        'dates': z[f'{split}_dates'].astype(str)} for split in SPLITS}

def same_order(a, b):
    return all(np.array_equal(a[s][k], b[s][k]) for s in SPLITS for k in ('ids', 'sessions'))

def ensemble(banks):
    first = banks[0]
    for other in banks[1:]:
        if not same_order(first, other):
            raise ValueError('bank khác thứ tự phiên')
    # concatenated unit vectors / sqrt(n): dot product = mean of the members' cosines
    return {s: {**first[s], 'emb': np.hstack([b[s]['emb'] for b in banks]) / math.sqrt(len(banks))} for s in SPLITS}

def verification(scores, genuine, far_target=0.01):
    scores, genuine = scores.ravel(), genuine.ravel()
    pos, neg = int(genuine.sum()), int((~genuine).sum())
    order = np.argsort(-scores, kind='stable')
    s, g = scores[order], genuine[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tpr = np.r_[0.0, np.cumsum(g)[ends] / pos]
    fpr = np.r_[0.0, np.cumsum(~g)[ends] / neg]
    diff = fpr - (1 - tpr)
    c = int(np.flatnonzero(diff >= 0)[0])
    eer = float(fpr[0]) if c == 0 else float(fpr[c - 1] + (-diff[c - 1] / (diff[c] - diff[c - 1])) * (fpr[c] - fpr[c - 1]))
    tar = float(tpr[int(np.flatnonzero(fpr <= far_target)[-1])])
    return eer, tar

def score(bank, keep_ids=None):
    g, p = bank['validation_gallery'], bank['validation_probe']
    gmask = np.ones(len(g['ids']), bool) if keep_ids is None else np.isin(g['ids'], list(keep_ids))
    pmask = np.ones(len(p['ids']), bool) if keep_ids is None else np.isin(p['ids'], list(keep_ids))
    gids, gdates = g['ids'][gmask], g['dates'][gmask]
    identities = sorted(set(gids))
    raw = p['emb'][pmask] @ g['emb'][gmask].T
    matrix = np.column_stack([raw[:, gids == i].max(axis=1) for i in identities])  # identity score = best template
    pids, pdates, psess = p['ids'][pmask], p['dates'][pmask], p['sessions'][pmask]
    enrolled = {i: set(gdates[gids == i]) for i in identities}
    cross = np.array([d not in enrolled[i] for i, d in zip(pids, pdates)])
    truth = np.array([identities.index(i) for i in pids])
    order = np.argsort(-matrix, axis=1, kind='stable')
    rank = np.argmax(order == truth[:, None], axis=1) + 1
    first_date = {i: min(enrolled[i]) for i in identities}
    period_shift = np.array([(d >= BOUNDARY) != (first_date[i] >= BOUNDARY) for i, d in zip(pids, pdates)])
    out = {'correct_all': rank == 1, 'cross': cross, 'keys': list(zip(pids, psess)), 'rank': rank,
           'period_shift': period_shift}
    if keep_ids is None:
        out['eer'], out['tar'] = verification(matrix, pids[:, None] == np.asarray(identities)[None, :])
    return out

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def mcnemar(a, b):  # a, b: dict probe-key -> correct (cross-day probes)
    only_a = sum(a[k] and not b[k] for k in a)
    only_b = sum(b[k] and not a[k] for k in a)
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p

def fmt_p(p):
    return '—' if p is None else (f'{p:.1e}' if p < 1e-3 else f'{p:.3f}')
print('OK')
"""

DISCOVER = r"""# Discover protocol-v4 runs on Drive: status, selected epoch, notebook number, seed.
def read_metrics(run_dir):
    path = run_dir / 'metrics.jsonl'
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def notebook_of(run_id):
    pattern = re.compile(rf'^(\d\d)_{re.escape(run_id)}_')
    numbers = sorted({m.group(1) for f in REPORTS.glob(f'*_{run_id}_*') if (m := pattern.match(f.name)) and m.group(1) != '06'})
    return numbers[0] if numbers else '—'

catalog = {}
for candidate in (Path('../../configs/contrastive/catalog.json'), Path('training/configs/contrastive/catalog.json')):
    if candidate.is_file():
        catalog = {e['experiment_id']: e.get('purpose', '') for e in json.loads(candidate.read_text(encoding='utf-8'))['experiments']}
        break

runs = {}
for run_dir in sorted(RUNS.glob(f'{RUN_PREFIX}*')):
    if not run_dir.is_dir():
        continue
    run_id = run_dir.name.split('_')[0]
    config = json.loads((run_dir / 'resolved_config.json').read_text(encoding='utf-8')) if (run_dir / 'resolved_config.json').is_file() else {}
    metrics = read_metrics(run_dir)
    epochs = int(config.get('epochs', 25))
    curve = [(m['epoch'], m['validation']['cross_day_closed_set']['rank1'], m['validation']['closed_set']['rank1']) for m in metrics]
    best = max(curve, key=lambda t: (t[1], -t[0])) if curve else None   # highest cross-day, ties -> earliest epoch
    bank = BANKS / f'{run_id}_best.npz'
    done = len(curve) >= epochs and bank.is_file()
    status = 'xong' if done else (f'đang chạy {len(curve)}/{epochs}' if len(curve) < epochs else 'chờ bank')
    late = [r for e, r, _ in curve if 21 <= e <= 25]
    runs[run_id] = {'run_dir': run_dir, 'nb': notebook_of(run_id), 'seed': SEEDS.get(config.get('seed'), str(config.get('seed', '—'))),
                    'status': status, 'done': done, 'epochs_done': len(curve), 'epochs': epochs,
                    'selected_epoch': best[0] if best else None, 'best_cross': best[1] if best else None,
                    'best_closed': best[2] if best else None, 'late_mean': float(np.mean(late)) if len(late) == 5 else None,
                    'curve': curve, 'bank': bank if bank.is_file() else None,
                    'description': DESCRIPTION.get(run_id) or catalog.get(run_id) or '—'}
order = sorted(runs, key=lambda r: (runs[r]['nb'], r != BASELINE, r))
for r in order:
    v = runs[r]
    print(f"NB{v['nb']} {r:<10} seed {v['seed']:<2} {v['status']:<16} epoch chọn {v['selected_epoch']}, "
          f"khác ngày tốt nhất {v['best_cross']:.2%}" if v['best_cross'] is not None else f'{r}: chưa có metrics')
"""

SCORE = r"""# Score every finished run, the ensembles and FR from their banks.
banks = {r: load_bank(runs[r]['bank']) for r in order if runs[r]['done']}
for name, members in ENSEMBLES.items():
    if all(m in banks for m in members):
        banks[name] = ensemble([banks[m] for m in members])
fr_path = next((p for p in FR_BANKS if p.is_file()), None)
if fr_path:
    banks['FR albedo'] = load_bank(fr_path)
reference = next(iter(banks.values()))
for name, bank in banks.items():
    if not same_order(reference, bank):
        raise ValueError(f'{name}: bank khác danh sách phiên validation (sai protocol?)')

scored, cross_correct = {}, {}
for name, bank in banks.items():
    s = score(bank)
    c = s['cross']
    cross_correct[name] = {k: bool(ok) for k, ok, cd in zip(s['keys'], s['correct_all'], c) if cd}
    s['old'] = score(bank, OLD_VALIDATION_IDS)
    s['new'] = score(bank, set(bank['validation_gallery']['ids']) - OLD_VALIDATION_IDS)
    scored[name] = s
hard_keys = [k for k in cross_correct.get(BASELINE, {}) if all(m in cross_correct for m in HARD_SET)
             and not any(cross_correct[m][k] for m in HARD_SET)]

def crossday_text(s):
    c = s['cross']
    return f"{int(s['correct_all'][c].sum())}/{int(c.sum())}"

rows = []
def add_row(name, kind):
    info = runs.get(name, {})
    s = scored.get(name)
    row = {'NB': info.get('nb', '—'), 'Mô hình': name, 'Thay đổi': DESCRIPTION.get(name, info.get('description', '—')),
           'Seed': info.get('seed', '—'), 'Trạng thái': info.get('status', kind), 'Epoch chọn': info.get('selected_epoch')}
    if s is None:   # unfinished run: provisional numbers from metrics.jsonl only
        n = 511
        row.update({'Khác ngày': f"{round(info['best_cross'] * n)}/{n} (tạm)", 'Khác ngày %': 100 * info['best_cross'],
                    'Toàn bộ': f"{round(info['best_closed'] * 633)}/633 (tạm)"})
        rows.append(row)
        return
    c = s['cross']
    k, n = int(s['correct_all'][c].sum()), int(c.sum())
    lo, hi = wilson(k, n)
    wrong_cross = c & ~s['correct_all']
    row.update({'Khác ngày': f'{k}/{n}', 'Khác ngày %': 100 * k / n, 'CI95': f'{100 * lo:.1f}–{100 * hi:.1f}',
                'Toàn bộ': f"{int(s['correct_all'].sum())}/{len(c)}", 'EER %': 100 * s['eer'], 'TAR@FAR1% %': 100 * s['tar'],
                'Khác đợt': f"{int((wrong_cross & s['period_shift']).sum())}/{int((c & s['period_shift']).sum())}",
                'Hạng 2–3': int((wrong_cross & (s['rank'] <= 3)).sum()),
                '35 cũ': crossday_text(s['old']), '65 mới': crossday_text(s['new']),
                'TB ep 21–25 %': 100 * info['late_mean'] if info.get('late_mean') is not None else None})
    if hard_keys and name not in HARD_SET and not (name in ENSEMBLES and set(ENSEMBLES[name]) <= set(HARD_SET)):
        row['Lỗi cứng sửa'] = f"{sum(cross_correct[name][key] for key in hard_keys)}/{len(hard_keys)}"
    if name != BASELINE and BASELINE in cross_correct and name != 'FR albedo':
        a, b, p = mcnemar(cross_correct[BASELINE], cross_correct[name])
        row.update({f'chỉ {BASELINE} đúng': a, 'chỉ mô hình đúng': b, f'p vs {BASELINE}': p,
                    'Cố định trước': 'có' if (BASELINE, name) in PREREGISTERED else ''})
    if info.get('done') and info.get('best_cross') is not None and abs(info['best_cross'] - k / n) > 1e-9:
        print(f'CẢNH BÁO {name}: bank {k}/{n} khác metrics epoch {info["selected_epoch"]} ({info["best_cross"]:.4f})')
    rows.append(row)

for r in order:
    add_row(r, 'run')
for name in ENSEMBLES:
    if name in scored:
        add_row(name, 'ensemble')
if 'FR albedo' in scored:
    add_row('FR albedo', 'mốc trên')
table = pd.DataFrame(rows)
print(f'{len(table)} dòng; lỗi cứng: {len(hard_keys)} probe; FR bank: {fr_path}')
"""

DISPLAY = r"""# Styled table (best trained model highlighted).
from IPython.display import display, Markdown
show = table.copy()
for col, digits in (('Khác ngày %', 2), ('EER %', 2), ('TAR@FAR1% %', 1), ('TB ep 21–25 %', 2)):
    if col in show:
        show[col] = show[col].map(lambda v: '' if pd.isna(v) else f'{v:.{digits}f}')
pcol = f'p vs {BASELINE}'
if pcol in show:
    show[pcol] = table[pcol].map(lambda v: '' if pd.isna(v) else fmt_p(v))
for col in ('Epoch chọn', 'Hạng 2–3', f'chỉ {BASELINE} đúng', 'chỉ mô hình đúng'):
    if col in show:
        show[col] = show[col].map(lambda v: '' if pd.isna(v) else str(int(v)))
show = show.fillna('')
trained = table[(table['Mô hình'] != 'FR albedo') & table['CI95'].notna()] if 'CI95' in table else table.iloc[:0]
best_name = trained.loc[trained['Khác ngày %'].idxmax(), 'Mô hình'] if len(trained) else None

def highlight(row):
    return ['font-weight: bold; background-color: #e6f4ea' if row['Mô hình'] == best_name else '' for _ in row]
display(show.style.apply(highlight, axis=1).hide(axis='index'))
if best_name:
    best = table.set_index('Mô hình').loc[best_name]
    display(Markdown(f"**Mô hình tự huấn luyện tốt nhất (đã xong):** {best_name} = {best['Khác ngày']} "
                     f"({best['Khác ngày %']:.2f}%), {'đạt' if best['Khác ngày %'] >= 95 else 'chưa đạt'} mục tiêu 95% (≥ 486/511)."))
"""

SAVE = r"""# Save CSV / Markdown / JSON.
stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
table.to_csv(OUT_DIR / '33_v4_summary.csv', index=False, encoding='utf-8-sig')
md = [f'# Bảng tổng hợp protocol v4 ({stamp})', '',
      'Validation 100 người, 511 probe khác ngày, 633 probe toàn bộ; embedding thường. "(tạm)" = run chưa xong, số tốt nhất trong metrics.', '',
      '| ' + ' | '.join(show.columns) + ' |', '|' + '---|' * len(show.columns)]
md += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in show.itertuples(index=False)]
(OUT_DIR / '33_v4_summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
(OUT_DIR / '33_v4_summary.json').write_text(json.dumps({
    'generated': stamp, 'baseline': BASELINE, 'boundary': BOUNDARY, 'ensembles': {k: list(v) for k, v in ENSEMBLES.items()},
    'hard_probes': len(hard_keys), 'fr_bank': str(fr_path) if fr_path else None,
    'rows': json.loads(table.to_json(orient='records', force_ascii=False))}, ensure_ascii=False, indent=1), encoding='utf-8')
print('Đã ghi:', *(OUT_DIR / f for f in ('33_v4_summary.csv', '33_v4_summary.md', '33_v4_summary.json')), sep='\n  ')
"""

FIGURE = r"""# The table as an image (for slides / the report).
import matplotlib.pyplot as plt
cols = [c for c in ('NB', 'Mô hình', 'Thay đổi', 'Seed', 'Trạng thái', 'Epoch chọn', 'Khác ngày', 'Khác ngày %', 'Toàn bộ', 'EER %',
                    'TAR@FAR1% %', 'Khác đợt', '35 cũ', '65 mới', f'p vs {BASELINE}') if c in show]
cells = show[cols].astype(str).values.tolist()
fig, ax = plt.subplots(figsize=(19, 0.33 * (len(cells) + 1)))
ax.axis('off')
tab = ax.table(cellText=cells, colLabels=cols, loc='upper center', cellLoc='center')
tab.auto_set_font_size(False)
tab.set_fontsize(8.5)
tab.scale(1, 1.45)
widths = {'Thay đổi': 0.22, 'Mô hình': 0.075, 'Trạng thái': 0.08}
for (r, c), cell in tab.get_celld().items():
    cell.set_width(widths.get(cols[c], 0.052))
    cell.set_edgecolor('#d0d0d0')
    if r == 0:
        cell.set_facecolor('#f2f2f2')
        cell.set_text_props(weight='bold', color='#191919')
    elif cells[r - 1][cols.index('Mô hình')] == best_name:
        cell.set_facecolor('#e6f4ea')
        cell.set_text_props(weight='bold')
    if cols[c] == 'Thay đổi' and r > 0:
        cell.set_text_props(ha='left')
        cell._loc = 'left'
ax.set_title(f'Protocol v4 — validation 100 người (511 probe khác ngày), cập nhật {stamp}', fontsize=11, loc='left', color='#191919')
fig.tight_layout()
fig.savefig(OUT_DIR / '33_v4_summary_table.png', dpi=160, bbox_inches='tight')
plt.show()
"""

CURVES = r"""# Learning curves: cross-day Rank-1 per epoch for every discovered run (colour = recipe, dashes = seed B).
import matplotlib.pyplot as plt
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']   # fixed order
def recipe(run_id):   # seed-B twins share the colour of their seed-A run
    return run_id[:-1] if runs[run_id]['seed'] == 'B' and run_id[:-1] in runs else run_id
recipes = list(dict.fromkeys(recipe(r) for r in order))
ends = []
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.hlines(95, 1, max(v['epochs'] for v in runs.values()), color='#666666', lw=1, ls=':')
ax.text(1.2, 95.3, 'mục tiêu 95%', color='#666666', fontsize=8)
for r in order:
    if not runs[r]['curve']:
        continue
    x = [e for e, _, _ in runs[r]['curve']]
    y = [100 * v for _, v, _ in runs[r]['curve']]
    color = PALETTE[recipes.index(recipe(r)) % len(PALETTE)]
    label = r + ('' if runs[r]['done'] else ' (đang chạy)')
    ax.plot(x, y, color=color, lw=2, ls='--' if runs[r]['seed'] == 'B' else '-', label=label)
    ends.append([y[-1], y[-1], x[-1], f'{r} {y[-1]:.1f}'])
# End labels, pushed apart so that close curves stay readable (min gap 1.6 points of the y axis).
ends.sort()
for i in range(1, len(ends)):
    ends[i][1] = max(ends[i][1], ends[i - 1][1] + 1.6)
for y_end, y_label, x_end, text in ends:
    ax.annotate(text, (x_end, y_end), xytext=(x_end + 0.6, y_label), fontsize=7, va='center',
                arrowprops={'arrowstyle': '-', 'color': '#b0b0b0', 'lw': 0.6})
ax.set_ylim(50, 100)
ax.set_xlim(0.5, max(v['epochs'] for v in runs.values()) + 5)
ax.set_xlabel('Epoch')
ax.set_ylabel('Rank-1 khác ngày (%)')
ax.grid(axis='y', color='#e5e5e5')
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.legend(fontsize=7.5, frameon=False, ncol=2, loc='lower right')
fig.tight_layout()
fig.savefig(OUT_DIR / '33_v4_learning_curves.png', dpi=160)
plt.show()
"""

PAIRS = r"""# Extra pairwise McNemar (cross-day probes). Add pairs as needed; missing models are skipped.
PAIRS = [('C1V4', 'C1V4B'), ('C1V4R2', 'C1V4R2B'), ('Ensemble mốc', 'R3'), ('R3', 'C1V4P2D'),
         ('C1V4R2', 'C1V4R2P2D'), ('C1V4P2D', 'C1V4R2P2D'), ('R3', 'Ensemble P2D')]
pair_rows = []
for a, b in PAIRS:
    if a in cross_correct and b in cross_correct:
        only_a, only_b, p = mcnemar(cross_correct[a], cross_correct[b])
        pair_rows.append({'So sánh': f'{a} → {b}', f'chỉ thứ nhất đúng': only_a, 'chỉ thứ hai đúng': only_b,
                          'p': fmt_p(p), 'Cố định trước': 'có' if (a, b) in PREREGISTERED else ''})
display(pd.DataFrame(pair_rows))
"""


def build() -> nbformat.NotebookNode:
    config = CONFIG.replace("__OLD_IDS__", repr(old_validation_ids()))
    parts = [("md", INTRO), ("md", "## 1. Cấu hình\n"), ("code", config), ("code", HELPERS),
             ("md", "## 2. Tìm các run protocol v4 trên Drive\n"), ("code", DISCOVER),
             ("md", "## 3. Tính lại từ bank\n"), ("code", SCORE),
             ("md", "## 4. Bảng tổng hợp\n"), ("code", DISPLAY), ("code", SAVE),
             ("md", "## 5. Ảnh bảng\n"), ("code", FIGURE),
             ("md", "## 6. Đường học\n"), ("code", CURVES),
             ("md", "## 7. McNemar từng cặp\n"), ("code", PAIRS)]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else nbformat.v4.new_code_cell(source)
        cell["id"] = f"summary33-{index:02d}"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": NAME, "provenance": []},
                         "experiment_series": "contrastive", "protocol_version": 4}
    nbformat.validate(notebook)
    code = [c.source for c in notebook.cells if c.cell_type == "code"]
    for index, source in enumerate(code):
        compile(source, f"33_cell_{index}", "exec")
    hits = [t for s in code for t in final.TEST_SCORING_TOKENS if t in s]
    if hits:
        raise ValueError(f"Test scoring tokens in notebook 33: {hits}")
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an executed notebook")
    args = parser.parse_args()
    target = contrastive.NOTEBOOKS / NAME
    if target.exists() and final.is_executed(target) and not args.force:
        raise FileExistsError(f"Preserve executed notebook: {target} (use --force)")
    nbformat.write(build(), target)
    print(target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
