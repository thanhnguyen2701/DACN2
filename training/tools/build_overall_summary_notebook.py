"""Build notebook 35: every result from the start of protocol v4 (notebook 28) to now (protocol v5, notebook 34).

Recomputed from the Drive banks, like notebook 33 (whose scoring helpers it reuses), with:

- protocol v4 (validation 100 IDs, 511 cross-day probes): runs/C1V4*, banks <RUN_ID>_best.npz (epoch picked on validation),
  the three two-seed ensembles and FR w600k_r50 on albedo when its bank is reachable;
- protocol v5 (the reference split, 68 test IDs, 288 probes, 157 cross-day): runs/C1V5*, banks <RUN_ID>_last.npz (epoch 25,
  fixed before training, primary) and <RUN_ID>_best.npz (best epoch on test, optimistic), FR from v5_fr_reference.json,
  attribute heads from 34_<RUN_ID>_attributes.json;
- one cross-protocol overview (recipe x protocol), a timeline by notebook, the key McNemar tests, and figures.

Self-contained (numpy, pandas, matplotlib): runs on Colab with Drive mounted or locally with Google Drive for desktop.
Runs are discovered by folder name, so later runs appear without rebuilding. In v5 the bank arrays are named validation_*
but hold the v5 test (validation_*.csv of protocol v5 are copies of test_*.csv), as notebook 34 documents.
"""
from __future__ import annotations

import argparse

import nbformat

from tools import build_contrastive_notebook as contrastive
from tools import build_final_notebooks as final
from tools import build_v4_summary_notebook as nb33

NAME = "35_Summary_All_Results_Protocol_v4_v5.ipynb"

INTRO = r"""# 35 — Tổng hợp kết quả từ protocol v4 đến nay (notebook 28–34)

Mọi số được **tính lại từ bank embedding** trên Drive (`DATN/final/banks`), không chép tay. Run mới (thư mục
`DATN/final/runs/C1V4*`, `C1V5*`) tự xuất hiện, không cần sinh lại notebook.

| | Protocol v4 (notebook 28–33) | Protocol v5 (notebook 34) |
|---|---|---|
| Tập đánh giá | validation 100 người, 633 probe, **511 probe khác ngày** | test 68 người (= test v2), **288 probe**, 157 khác ngày |
| Train | 320 người | 352 người (split của đồ án tham chiếu) |
| Chọn epoch | epoch tốt nhất trên validation (`_best.npz`) | **epoch 25 cố định trước** (`_last.npz`); epoch tốt nhất trên test chỉ là số lạc quan |
| Chỉ số chính | Rank-1 khác ngày /511 | Rank-1 /288 (như đồ án tham chiếu), kèm khác ngày /157 |

Hai protocol khác tập đánh giá, nên **chỉ so sánh trong cùng một cột**. Số v2 (C1 = 174/178) không nằm ở đây.
Embedding thường (không lật ảnh), mỗi người một điểm = cosine lớn nhất với các ảnh gallery của người đó.

**Các phần.** 2 – protocol v4; 3 – protocol v5; 4 – bảng tổng quan công thức × protocol và hình; 5 – dòng thời gian theo
notebook; 6 – các kiểm định McNemar chính (chính xác, hai phía; "cố định trước" = ghi trong notebook gốc trước khi chạy);
7 – lỗi còn lại; 8 – đường học; 9 – lưu file. "Ngày xong" = lần sửa cuối của `metrics.jsonl` trên Drive.

FR w600k_r50 (InsightFace, huấn luyện sẵn trên dữ liệu 2D lớn, không train lại) chỉ là **mốc trên**, không phải phương pháp
đề xuất. Trên Colab, dòng FR v4 chỉ có khi bank FR nằm trên Drive; chạy local thì lấy từ `artifacts/`.

**Đầu ra** (`OUT_DIR`, mặc định `DATN/final/reports/`): `35_overview.{csv,md}`, `35_v4.csv`, `35_v5.csv`, `35_timeline.csv`,
`35_key_tests.csv`, `35_summary.{json,md}`, `35_overview.png`, `35_learning_curves.png`.
"""

CONFIG = r"""# Paths and fixed choices. On Colab the Drive is mounted; locally Google Drive for desktop (G:/My Drive by default).
import os, sys, re, json, math, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, Markdown

IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_ROOT = Path('/content/drive/MyDrive')
else:
    DRIVE_ROOT = Path(os.environ.get('DRIVE_ROOT', 'G:/My Drive'))
FINAL_ROOT = DRIVE_ROOT / 'DATN/final'
RUNS, BANKS, REPORTS = FINAL_ROOT / 'runs', FINAL_ROOT / 'banks', FINAL_ROOT / 'reports'
OUT_DIR = Path(os.environ.get('OVERALL_SUMMARY_OUT', REPORTS))
OUT_DIR.mkdir(parents=True, exist_ok=True)
# Repository root when run locally (notebook folder or repo root as working directory); unused on Colab.
REPO_CANDIDATES = [Path('../../..'), Path('.'), Path('..')]

BOUNDARY = '2008-09-01'           # capture periods: 12/2007-6/2008 vs 6/2009-2/2010
SEEDS = {20261022: 'A', 20261023: 'B'}
V4_BASELINE, V5_BASELINE = 'C1V4', 'C1V5R2P2D'   # McNemar references (as in notebooks 33 and 34)
V4_ENSEMBLES = {'Ensemble mốc': ('C1V4', 'C1V4B'), 'R3': ('C1V4R2', 'C1V4R2B'), 'Ensemble P2D': ('C1V4P2D', 'C1V4R2P2D')}
V4_HARD_SET = ('C1V4', 'C1V4B', 'C1V4R2', 'C1V4R2B')   # "hard" v4 probes = wrong in all four
OLD_VALIDATION_IDS = set(__OLD_IDS__)   # 35 validation identities of protocol v2, unchanged in v4
V4_FR_BANKS = [BANKS / 'fr_w600k_r50_v4_validation.npz',
               *(r / 'artifacts/final_selection/drive_results_20261203/fr_zero_shot_v4/fr_w600k_r50_v4_validation.npz' for r in REPO_CANDIDATES)]
V5_FR_REPORTS = [REPORTS / 'v5_fr_reference.json',
                 *(r / 'artifacts/experiments/protocol_v5_results/v5_fr_reference.json' for r in REPO_CANDIDATES)]
REFERENCE_REPORTED_V5 = '≈36–37%'   # reference thesis, best model, Rank-1 /288 as reported (epoch chosen on test)

DESCRIPTION = {
    'C1V4': 'Mốc: công thức C1, khởi tạo ImageNet', 'C1V4B': 'Mốc, seed B',
    'C1V4E': '+ đầu đối kháng biểu cảm (GRL)', 'C1V4R1': 'R1: chuẩn hóa normal/albedo theo đợt + tăng cường',
    'C1V4R2': 'R2: R1 + sampler ưu tiên cặp khác đợt', 'C1V4R2B': 'R2, seed B',
    'C1V4P2D': 'P2D: mốc + khởi tạo DigiFace', 'C1V4R2P2D': 'R2 + khởi tạo DigiFace',
    'Ensemble mốc': 'Ensemble C1V4 + C1V4B', 'R3': 'Ensemble C1V4R2 + C1V4R2B', 'Ensemble P2D': 'Ensemble C1V4P2D + C1V4R2P2D',
    'C1V5': 'Mốc: công thức C1, khởi tạo ImageNet', 'C1V5R2': 'R2 (chống lệch đợt chụp)', 'C1V5P2D': 'Mốc + khởi tạo DigiFace',
    'C1V5R2P2D': 'R2 + khởi tạo DigiFace (tốt nhất trên v4)', 'C1V5MT': 'R2P2D + đầu kính/cảm xúc trên embedding chung',
    'C1V5MTD': 'R2P2D + tách đặc trưng thuộc tính bằng attention',
    'FR albedo': 'FR w600k_r50 trên albedo, không train lại (mốc trên)', 'FR normal': 'FR w600k_r50 trên normal (mốc trên)',
    'FR fused': 'FR albedo + normal (mốc trên)',
}
# One row per recipe; (label, v4 model, v5 model). A model that does not exist (yet) leaves its cell empty.
RECIPES = [
    ('Mốc C1 (ImageNet init)', 'C1V4', 'C1V5'),
    ('Mốc, seed B', 'C1V4B', None),
    ('Ensemble mốc (2 seed)', 'Ensemble mốc', None),
    ('+ đối kháng biểu cảm (GRL)', 'C1V4E', None),
    ('R1: chuẩn hóa + tăng cường theo đợt', 'C1V4R1', None),
    ('R2: R1 + sampler khác đợt', 'C1V4R2', 'C1V5R2'),
    ('R2, seed B', 'C1V4R2B', None),
    ('R3 = ensemble R2 (2 seed)', 'R3', None),
    ('P2D: khởi tạo DigiFace', 'C1V4P2D', 'C1V5P2D'),
    ('R2 + P2D', 'C1V4R2P2D', 'C1V5R2P2D'),
    ('Ensemble P2D + R2P2D', 'Ensemble P2D', None),
    ('R2P2D + đa nhiệm kính/cảm xúc', None, 'C1V5MT'),
    ('R2P2D + đa nhiệm, tách attention', None, 'C1V5MTD'),
    ('FR w600k_r50 albedo (mốc trên)', 'FR albedo', 'FR albedo'),
]
# Qualitative conclusion of each notebook (the numbers next to it are recomputed below).
CONCLUSION = {
    '28': 'Mốc v4: công thức C1 train lại trên train v4.',
    '29': 'Âm tính: GRL không xóa được biểu cảm khỏi embedding và làm Rank-1 giảm có ý nghĩa.',
    '30': 'Chống lệch đợt chụp: R1/R2 tăng nhẹ, một seed không có ý nghĩa; sampler khác đợt không thêm gì; R3 là số chính cố định trước.',
    '31': 'Mốc rất ổn định theo seed; R3 so với ensemble mốc không có ý nghĩa.',
    '32': 'Khởi tạo DigiFace là bước tăng lớn nhất (có ý nghĩa, vượt 95%); thêm R2 tăng tiếp nhưng không có ý nghĩa.',
    '34': 'v5 (split đồ án tham chiếu): khởi tạo DigiFace vẫn là thành phần giúp rõ nhất; R2P2D, đa nhiệm và tách attention '
          'ngang nhau; đầu thuộc tính đoán kính tốt, cảm xúc vừa phải, không giúp nhận dạng.',
}
# Key McNemar tests: (protocol, model a, model b, fixed before the run?[, note])
KEY_TESTS = [
    ('v4', 'C1V4', 'C1V4E', True), ('v4', 'C1V4', 'R3', True), ('v4', 'Ensemble mốc', 'R3', True),
    ('v4', 'C1V4', 'C1V4P2D', True), ('v4', 'C1V4', 'C1V4B', False, 'cùng công thức, chỉ khác seed'),
    ('v4', 'C1V4R2', 'C1V4R2B', False, 'cùng công thức, chỉ khác seed: dao động seed của R2'),
    ('v4', 'C1V4R2', 'C1V4R2P2D', False), ('v4', 'C1V4P2D', 'C1V4R2P2D', False), ('v4', 'R3', 'Ensemble P2D', False),
    ('v5', 'C1V5R2P2D', 'C1V5MT', True), ('v5', 'C1V5R2P2D', 'C1V5MTD', True), ('v5', 'C1V5MT', 'C1V5MTD', True),
    ('v5', 'C1V5R2P2D', 'C1V5P2D', True), ('v5', 'C1V5R2P2D', 'C1V5R2', True), ('v5', 'C1V5R2P2D', 'C1V5', True),
    ('v5', 'C1V5', 'C1V5P2D', False, 'thăm dò: tác dụng của khởi tạo DigiFace trên v5'),
]
# Recipe colours, shared by both protocols (run id without the C1V4/C1V5 prefix and the seed-B suffix), fixed order.
RECIPE_COLOURS = {'': '#257de0', 'E': '#f47230', 'R1': '#00b894', 'R2': '#f2a600', 'P2D': '#ee7fac', 'R2P2D': '#008a17',
                  'MT': '#6a4ce2', 'MTD': '#ec4647'}

def first_existing(paths):
    return next((p for p in paths if p.is_file()), None)

print('FINAL_ROOT:', FINAL_ROOT, '| tồn tại:', FINAL_ROOT.is_dir())
print('OUT_DIR:', OUT_DIR)
"""

EXTRA_HELPERS = r"""# Extra helpers: ROC AUC, run discovery (both protocols), Markdown tables.
def roc_auc(scores, genuine):   # Mann-Whitney U with tied scores averaged = area under the ROC step curve
    s, g = scores.ravel(), genuine.ravel().astype(bool)
    order = np.argsort(s, kind='stable')
    _, inverse, counts = np.unique(s[order], return_inverse=True, return_counts=True)
    ranks = np.empty(len(s))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    pos, neg = int(g.sum()), int((~g).sum())
    return float((ranks[g].sum() - pos * (pos + 1) / 2) / (pos * neg))

def read_metrics(run_dir):
    path = run_dir / 'metrics.jsonl'
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def notebook_of(run_id):
    pattern = re.compile(rf'^(\d\d)_{re.escape(run_id)}_')
    numbers = sorted({m.group(1) for f in REPORTS.glob(f'*_{run_id}_*') if (m := pattern.match(f.name)) and m.group(1) != '06'})
    return numbers[0] if numbers else '—'

def discover(prefix, primary_bank):
    # Run folders <prefix>*: status, epoch picked by the run's own selection metric (ties -> earliest), curves, banks.
    runs = {}
    for run_dir in sorted(RUNS.glob(f'{prefix}*')):
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name.split('_')[0]
        cfg_path = run_dir / 'resolved_config.json'
        config = json.loads(cfg_path.read_text(encoding='utf-8')) if cfg_path.is_file() else {}
        metrics = read_metrics(run_dir)
        epochs = int(config.get('epochs', 25))
        curve = [(m['epoch'], m['validation']['cross_day_closed_set']['rank1'], m['validation']['closed_set']['rank1'],
                  m['validation']['closed_set'].get('rank5')) for m in metrics]
        best = max(metrics, key=lambda m: (m['selection_score'], -m['epoch'])) if metrics else None
        bank = BANKS / f'{run_id}_{primary_bank}.npz'
        best_bank = BANKS / f'{run_id}_best.npz'
        done = len(curve) >= epochs and bank.is_file()
        late = [r for e, r, _, _ in curve if 21 <= e <= 25]
        finished = datetime.date.fromtimestamp((run_dir / 'metrics.jsonl').stat().st_mtime).isoformat() if done else None
        runs[run_id] = {'run_dir': run_dir, 'nb': notebook_of(run_id), 'done': done, 'epochs': epochs, 'curve': curve,
                        'seed': SEEDS.get(config.get('seed'), str(config.get('seed', '—'))),
                        'status': 'xong' if done else (f'đang chạy {len(curve)}/{epochs}' if len(curve) < epochs else 'chờ bank'),
                        'selected_epoch': best['epoch'] if best else None,
                        'selection_metric': best['selection_metric'] if best else None,
                        'late_mean': float(np.mean(late)) if len(late) == 5 else None, 'finished': finished,
                        'bank': bank if bank.is_file() else None, 'best_bank': best_bank if best_bank.is_file() else None}
    return runs

def ordered(runs, column):
    # notebook number, then the recipe order of RECIPES (column 1 = v4, 2 = v5), then name
    rank = {recipe[column]: i for i, recipe in enumerate(RECIPES) if recipe[column]}
    return sorted(runs, key=lambda r: (runs[r]['nb'], rank.get(r, len(rank)), r))

def recipe_colour(run_id):
    key = re.sub(r'^C1V\d', '', run_id)
    key = key[:-1] if key.endswith('B') and key[:-1] in RECIPE_COLOURS else key
    return RECIPE_COLOURS.get(key, '#8c8c8c')

def md_table(df):
    df = df.fillna('').astype(str)
    lines = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    return '\n'.join(lines + ['| ' + ' | '.join(v.replace('|', '/') for v in row) + ' |' for row in df.itertuples(index=False)])

def pct(v, digits=2):
    return '' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.{digits}f}'
print('OK')
"""

V4 = r"""# Protocol v4: every C1V4* run (best epoch on validation), the two-seed ensembles and FR albedo.
v4_runs = discover('C1V4', 'best')
v4_order = ordered(v4_runs, 1)
v4_banks = {r: load_bank(v4_runs[r]['bank']) for r in v4_order if v4_runs[r]['done']}
for name, members in V4_ENSEMBLES.items():
    if all(m in v4_banks for m in members):
        v4_banks[name] = ensemble([v4_banks[m] for m in members])
v4_fr_path = first_existing(V4_FR_BANKS)
if v4_fr_path:
    v4_banks['FR albedo'] = load_bank(v4_fr_path)
reference = next(iter(v4_banks.values()))
for name, bank in v4_banks.items():
    if not same_order(reference, bank):
        raise ValueError(f'{name}: bank khác danh sách phiên validation v4')

v4_scored, v4_cross = {}, {}
for name, bank in v4_banks.items():
    s = score(bank)
    s['old'] = score(bank, OLD_VALIDATION_IDS)
    s['new'] = score(bank, set(bank['validation_gallery']['ids']) - OLD_VALIDATION_IDS)
    v4_cross[name] = {k: bool(ok) for k, ok, cd in zip(s['keys'], s['correct_all'], s['cross']) if cd}
    v4_scored[name] = s
v4_hard = [k for k in v4_cross.get(V4_BASELINE, {}) if all(m in v4_cross for m in V4_HARD_SET)
           and not any(v4_cross[m][k] for m in V4_HARD_SET)]

def crossday_text(s):
    return f"{int(s['correct_all'][s['cross']].sum())}/{int(s['cross'].sum())}"

v4_rows = []
for name in [*v4_order, *[e for e in V4_ENSEMBLES if e in v4_scored], *(['FR albedo'] if 'FR albedo' in v4_scored else [])]:
    info, s = v4_runs.get(name, {}), v4_scored.get(name)
    row = {'NB': info.get('nb', '—'), 'Mô hình': name, 'Thay đổi': DESCRIPTION.get(name, '—'), 'Seed': info.get('seed', ''),
           'Trạng thái': info.get('status', 'ensemble' if name in V4_ENSEMBLES else 'mốc trên'),
           'Epoch chọn': info.get('selected_epoch'), 'Ngày xong': info.get('finished')}
    if s is None:   # unfinished: provisional best cross-day from metrics.jsonl
        if info.get('curve'):
            r = max(v for _, v, _, _ in info['curve'])
            row.update({'Khác ngày': f'{round(r * 511)}/511 (tạm)', 'Khác ngày %': 100 * r})
        v4_rows.append(row)
        continue
    c, ok = s['cross'], s['correct_all']
    k, n = int(ok[c].sum()), int(c.sum())
    lo, hi = wilson(k, n)
    wrong = c & ~ok
    row.update({'Khác ngày': f'{k}/{n}', 'Khác ngày %': 100 * k / n, 'CI95': f'{100 * lo:.1f}–{100 * hi:.1f}',
                'Toàn bộ': f'{int(ok.sum())}/{len(ok)}', 'Rank-5 khác ngày %': 100 * float((s['rank'][c] <= 5).mean()),
                'EER %': 100 * s['eer'], 'TAR@FAR1% %': 100 * s['tar'], 'AUC': s['auc'],
                'Lỗi khác đợt': f"{int((wrong & s['period_shift']).sum())}/{int((c & s['period_shift']).sum())}",
                '35 cũ': crossday_text(s['old']), '65 mới': crossday_text(s['new']),
                'TB ep 21–25 %': 100 * info['late_mean'] if info.get('late_mean') is not None else None})
    if v4_hard and name not in V4_HARD_SET and name not in ('Ensemble mốc', 'R3'):
        row['Lỗi cứng sửa'] = f'{sum(v4_cross[name][key] for key in v4_hard)}/{len(v4_hard)}'
    if name not in (V4_BASELINE, 'FR albedo') and V4_BASELINE in v4_cross:
        row[f'p vs {V4_BASELINE}'] = mcnemar(v4_cross[V4_BASELINE], v4_cross[name])[2]
    if info.get('done') and info['curve']:
        logged = next(v for e, v, _, _ in info['curve'] if e == info['selected_epoch'])
        if abs(logged - k / n) > 1e-9:
            print(f'CẢNH BÁO {name}: bank {k}/{n} khác metrics epoch {info["selected_epoch"]} ({logged:.4f})')
    v4_rows.append(row)
v4_table = pd.DataFrame(v4_rows)
print(f'v4: {len(v4_runs)} run, {len(v4_table)} dòng, lỗi cứng {len(v4_hard)} probe, FR bank: {v4_fr_path}')
"""

V4_SHOW = r"""# Protocol v4 table (best trained model(s) in bold).
def styled(table, key, exclude=('FR',)):
    show = table.copy()
    for col in show.columns:
        if col.endswith('%'):
            show[col] = show[col].map(lambda v: pct(v, 1 if col.startswith(('TAR', 'Rank-5', 'Kính', 'Cảm')) else 2))
        elif col.startswith('p vs') or col.startswith('p '):
            show[col] = show[col].map(lambda v: '' if pd.isna(v) else fmt_p(v))
        elif col in ('AUC',):
            show[col] = show[col].map(lambda v: '' if pd.isna(v) else f'{v:.4f}')
        elif col.startswith('Epoch'):
            show[col] = show[col].map(lambda v: '' if pd.isna(v) else str(int(v)))
    show = show.fillna('')
    trained = table[~table['Mô hình'].str.startswith(exclude) & table[key].notna()]
    best = list(trained.loc[trained[key] == trained[key].max(), 'Mô hình'])   # every model tied for the top
    return show, best

v4_show, v4_best = styled(v4_table, 'Khác ngày %')
display(v4_show.style.apply(lambda row: ['font-weight: bold; background-color: #e6f4ea' if row['Mô hình'] in v4_best else ''
                                         for _ in row], axis=1).hide(axis='index'))
if v4_best:
    b = v4_table.set_index('Mô hình').loc[v4_best[0]]
    display(Markdown(f"**v4 — tốt nhất (tự huấn luyện):** {', '.join(v4_best)} = {b['Khác ngày']} ({b['Khác ngày %']:.2f}%), "
                     f"{'đạt' if b['Khác ngày %'] >= 95 else 'chưa đạt'} mục tiêu 95% (≥ 486/511)."))
"""

V5 = r"""# Protocol v5: every C1V5* run at epoch 25 (primary) and at its best epoch on test (optimistic), FR, attribute heads.
v5_runs = discover('C1V5', 'last')
v5_order = ordered(v5_runs, 2)
v5_primary, v5_optimistic, v5_all, v5_cross = {}, {}, {}, {}
for r in v5_order:
    if not v5_runs[r]['done']:
        continue
    v5_primary[r] = score(load_bank(v5_runs[r]['bank']))
    if v5_runs[r]['best_bank']:
        v5_optimistic[r] = score(load_bank(v5_runs[r]['best_bank']))
    s = v5_primary[r]
    v5_all[r] = dict(zip(s['keys'], map(bool, s['correct_all'])))
    v5_cross[r] = {k: bool(ok) for k, ok, cd in zip(s['keys'], s['correct_all'], s['cross']) if cd}
v5_keys = next(iter(v5_primary.values()))['keys'] if v5_primary else []
for r, s in v5_primary.items():
    if s['keys'] != v5_keys:
        raise ValueError(f'{r}: bank khác danh sách probe v5')

v5_fr_path = first_existing(V5_FR_REPORTS)
v5_fr = json.loads(v5_fr_path.read_text(encoding='utf-8')) if v5_fr_path else None
if v5_fr and [tuple(k) for k in v5_fr['probe_keys']] != [tuple(k) for k in v5_keys] and v5_keys:
    raise ValueError('FR v5 khác thứ tự probe')

def attributes(run_id):
    path = first_existing(sorted(REPORTS.glob(f'*_{run_id}_attributes.json')))
    if not path:
        return {}
    last = json.loads(path.read_text(encoding='utf-8')).get('last_epoch25', {})
    return {'Kính bal. acc %': 100 * last['Spectacles']['balanced_accuracy'] if 'Spectacles' in last else None,
            'Cảm xúc bal. acc %': 100 * last['Emotion']['balanced_accuracy'] if 'Emotion' in last else None}

v5_rows = []
for r in v5_order:
    info = v5_runs[r]
    row = {'NB': info['nb'], 'Mô hình': r, 'Thay đổi': DESCRIPTION.get(r, '—'), 'Seed': info['seed'],
           'Trạng thái': info['status'], 'Ngày xong': info['finished']}
    s = v5_primary.get(r)
    if s is None:
        if info['curve']:
            e, _, closed, _ = info['curve'][-1]
            row.update({'Rank-1 /288 (ep 25)': f'{round(closed * 288)}/288 (tạm, ep {e})', 'Rank-1 %': 100 * closed})
        v5_rows.append(row)
        continue
    ok, c = s['correct_all'], s['cross']
    k, n = int(ok.sum()), len(ok)
    lo, hi = wilson(k, n)
    row.update({'Rank-1 /288 (ep 25)': f'{k}/{n}', 'Rank-1 %': 100 * k / n, 'CI95': f'{100 * lo:.1f}–{100 * hi:.1f}',
                'Rank-5 %': 100 * float((s['rank'] <= 5).mean()), 'Khác ngày /157': f'{int(ok[c].sum())}/{int(c.sum())}',
                'AUC': s['auc'], 'EER %': 100 * s['eer'], 'TAR@FAR1% %': 100 * s['tar']})
    o = v5_optimistic.get(r)
    if o is not None:
        row['Tốt nhất trên test (lạc quan)'] = f"{int(o['correct_all'].sum())}/{n} (ep {info['selected_epoch']})"
    if r != V5_BASELINE and V5_BASELINE in v5_all:
        row[f'p vs {V5_BASELINE} (288)'] = mcnemar(v5_all[V5_BASELINE], v5_all[r])[2]
    row.update(attributes(r))
    logged = next((closed for e, _, closed, _ in info['curve'] if e == 25), None)
    if logged is not None and abs(logged - k / n) > 1e-9:
        print(f'CẢNH BÁO {r}: bank epoch 25 {k}/{n} khác metrics ({logged:.4f})')
    v5_rows.append(row)
if v5_fr:
    for model, result in v5_fr['results'].items():
        s = result['summary']
        lo, hi = s['rank1_all_ci95']
        v5_rows.append({'NB': '—', 'Mô hình': model, 'Thay đổi': DESCRIPTION.get(model, '—'), 'Trạng thái': 'mốc trên',
                        'Rank-1 /288 (ep 25)': f"{s['correct_all']}/{s['probes_all']}", 'Rank-1 %': 100 * s['rank1_all'],
                        'CI95': f'{100 * lo:.1f}–{100 * hi:.1f}', 'Rank-5 %': 100 * s['rank5_all'],
                        'Khác ngày /157': f"{s['correct_cross_day']}/{s['probes_cross_day']}", 'AUC': s['auc'],
                        'EER %': 100 * s['eer'], 'TAR@FAR1% %': 100 * s['tar_far_1e-2']})
v5_rows.append({'NB': '—', 'Mô hình': 'Đồ án tham chiếu', 'Thay đổi': 'mô hình tốt nhất, số báo cáo (epoch chọn trên test)',
                'Trạng thái': 'tham khảo', 'Rank-1 /288 (ep 25)': REFERENCE_REPORTED_V5})
v5_table = pd.DataFrame(v5_rows)
print(f'v5: {len(v5_runs)} run, {len(v5_primary)} có bank epoch 25; FR: {v5_fr_path}')
"""

V5_SHOW = r"""# Protocol v5 table (epoch 25 = primary; best trained model(s) in bold).
v5_show, v5_best = styled(v5_table, 'Rank-1 %', exclude=('FR', 'Đồ án'))
display(v5_show.style.apply(lambda row: ['font-weight: bold; background-color: #e6f4ea' if row['Mô hình'] in v5_best else ''
                                         for _ in row], axis=1).hide(axis='index'))
if v5_best:
    b = v5_table.set_index('Mô hình')
    display(Markdown(f"**v5 — tốt nhất (tự huấn luyện, epoch 25):** {', '.join(v5_best)} = {b.loc[v5_best[0], 'Rank-1 /288 (ep 25)']} "
                     f"({b.loc[v5_best[0], 'Rank-1 %']:.2f}%; khác ngày " + ', '.join(f"{m} {b.loc[m, 'Khác ngày /157']}" for m in v5_best)
                     + f"). Đồ án tham chiếu báo cáo {REFERENCE_REPORTED_V5}."))
"""

OVERVIEW = r"""# Recipe x protocol overview: the main number of each protocol side by side (compare within a column only).
def v4_cell(name):
    row = v4_table.set_index('Mô hình').loc[name] if name in set(v4_table['Mô hình']) else None
    return (None, None) if row is None or pd.isna(row.get('Khác ngày %')) else (row['Khác ngày'], row['Khác ngày %'])

def v5_cell(name):
    row = v5_table.set_index('Mô hình').loc[name] if name in set(v5_table['Mô hình']) else None
    if row is None or pd.isna(row.get('Rank-1 %')):
        return None, None, None
    return row['Rank-1 /288 (ep 25)'], row['Rank-1 %'], row.get('Khác ngày /157')

overview_rows = []
for label, m4, m5 in RECIPES:
    t4, p4 = v4_cell(m4) if m4 else (None, None)
    t5, p5, c5 = v5_cell(m5) if m5 else (None, None, None)
    if t4 is None and t5 is None:
        continue
    overview_rows.append({'Công thức': label, 'v4 mô hình': m4 if t4 else '', 'v4 khác ngày /511': t4, 'v4 %': p4,
                          'v5 mô hình': m5 if t5 else '', 'v5 Rank-1 /288 (ep 25)': t5, 'v5 %': p5, 'v5 khác ngày /157': c5})
overview_rows.append({'Công thức': 'Đồ án tham chiếu (số báo cáo)', 'v5 Rank-1 /288 (ep 25)': REFERENCE_REPORTED_V5})
overview = pd.DataFrame(overview_rows)
overview_show = overview.copy()
for col in ('v4 %', 'v5 %'):
    overview_show[col] = overview[col].map(lambda v: pct(v))
overview_show = overview_show.fillna('')
display(overview_show.style.hide(axis='index'))
"""

OVERVIEW_FIGURE = r"""# Figure: one panel per protocol (different test sets, so no shared axis); trained models blue, FR grey.
import matplotlib.pyplot as plt
TRAINED, REFERENCE_C, INK, MUTED, GRID = '#257de0', '#8c8c8c', '#191919', '#666666', '#e5e5e5'
panels = [('v4 %', 'v4 khác ngày /511', 'Protocol v4 — Rank-1 khác ngày (511 probe)', 95),
          ('v5 %', 'v5 Rank-1 /288 (ep 25)', 'Protocol v5 — Rank-1 epoch 25 (288 probe)', None)]
data = overview[overview['Công thức'] != 'Đồ án tham chiếu (số báo cáo)']
labels = list(data['Công thức'])[::-1]
fig, axes = plt.subplots(1, 2, figsize=(12, 0.36 * len(labels) + 1.4), sharey=True)
for ax, (col, text_col, title, target) in zip(axes, panels):
    values = list(data[col])[::-1]
    texts = list(data[text_col])[::-1]
    present = [v for v in values if v is not None and not pd.isna(v)]
    low = math.floor(min(present) / 5) * 5 - 2 if present else 80
    for y, (label, v, t) in enumerate(zip(labels, values, texts)):
        if v is None or pd.isna(v):
            ax.text(low + 0.3, y, '—', va='center', color=MUTED, fontsize=8)
            continue
        color = REFERENCE_C if label.startswith('FR') else TRAINED
        ax.hlines(y, low, v, color=GRID, lw=2)
        ax.plot(v, y, 'o', ms=8, color=color, mec='white', mew=2)
        ax.text(v + 0.25, y, f'{t}  {v:.1f}%', va='center', fontsize=7.5, color=INK)
    if target:
        ax.axvline(target, color=MUTED, lw=1, ls=':')
        ax.text(target, len(labels) - 0.4, 'mục tiêu 95%', color=MUTED, fontsize=7.5, ha='center')
    ax.set_xlim(low, 100 + 0.22 * (100 - low))   # room for the value labels
    ax.set_xticks([t for t in ax.get_xticks() if low <= t <= 100])
    ax.set_ylim(-0.7, len(labels) - 0.2)
    ax.set_title(title, fontsize=10, loc='left', color=INK)
    ax.set_xlabel('%', color=MUTED)
    ax.grid(axis='x', color=GRID)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', length=0)
axes[0].set_yticks(range(len(labels)))
axes[0].set_yticklabels(labels, fontsize=8.5, color=INK)
stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
fig.suptitle(f'Kết quả từ protocol v4 đến nay (cập nhật {stamp}) — hai tập đánh giá khác nhau, chỉ so trong từng cột',
             fontsize=10.5, x=0.01, ha='left', color=INK)
fig.tight_layout()
fig.savefig(OUT_DIR / '35_overview.png', dpi=160, bbox_inches='tight')
plt.show()
"""

TIMELINE = r"""# Timeline by notebook: runs, the main number of each, finish date and the conclusion.
def headline(name):
    if name in v4_runs:
        t, p = v4_cell(name)
        return f'{name} {t}' if t else f"{name} ({v4_runs[name]['status']})"
    t, p, c = v5_cell(name)
    return f'{name} {t}' if t else f"{name} ({v5_runs[name]['status']})"

timeline_rows = []
all_runs = {**v4_runs, **v5_runs}
for nb in sorted({v['nb'] for v in all_runs.values()}):
    members = [r for r in [*v4_order, *v5_order] if all_runs[r]['nb'] == nb]
    dates = [all_runs[r]['finished'] for r in members if all_runs[r]['finished']]
    protocol = 'v4 (validation /511)' if members[0].startswith('C1V4') else 'v5 (test /288, ep 25)'
    extra = []
    if nb == '30' and v4_cell('R3')[0]:
        extra.append(f"R3 {v4_cell('R3')[0]}")
    if nb == '31' and v4_cell('Ensemble mốc')[0]:
        extra.append(f"Ensemble mốc {v4_cell('Ensemble mốc')[0]}")
    if nb == '32' and v4_cell('Ensemble P2D')[0]:
        extra.append(f"Ensemble P2D {v4_cell('Ensemble P2D')[0]}")
    timeline_rows.append({'NB': nb, 'Xong': max(dates) if dates else '', 'Protocol': protocol,
                          'Kết quả': '; '.join([headline(r) for r in members] + extra), 'Kết luận': CONCLUSION.get(nb, '')})
timeline = pd.DataFrame(timeline_rows)
display(timeline.style.hide(axis='index').set_properties(subset=['Kết quả', 'Kết luận'], **{'text-align': 'left'}))
display(Markdown('NB33 là bảng tổng hợp protocol v4 (không train). NB27 (Marigold, pseudo-normal) thuộc giai đoạn chuẩn bị v4, '
                 'không có run nhận dạng nên không nằm trong bảng.'))
"""

TESTS = r"""# Key McNemar tests (exact, two-sided). v4: 511 cross-day probes; v5: 288 probes (and the 157 cross-day ones), epoch 25.
test_rows = []
for protocol, a, b, fixed, *note in KEY_TESTS:
    if protocol == 'v4':
        if a not in v4_cross or b not in v4_cross:
            continue
        only_a, only_b, p = mcnemar(v4_cross[a], v4_cross[b])
        diff = sum(v4_cross[b].values()) - sum(v4_cross[a].values())
        row = {'Protocol': 'v4', 'So sánh': f'{a} → {b}', 'Chênh (probe)': f'{diff:+d} /511',
               'chỉ A đúng': only_a, 'chỉ B đúng': only_b, 'p': fmt_p(p), 'p khác ngày (v5)': ''}
    else:
        if a not in v5_all or b not in v5_all:
            continue
        only_a, only_b, p = mcnemar(v5_all[a], v5_all[b])
        p_cross = mcnemar(v5_cross[a], v5_cross[b])[2]
        diff = sum(v5_all[b].values()) - sum(v5_all[a].values())
        row = {'Protocol': 'v5', 'So sánh': f'{a} → {b}', 'Chênh (probe)': f'{diff:+d} /288',
               'chỉ A đúng': only_a, 'chỉ B đúng': only_b, 'p': fmt_p(p), 'p khác ngày (v5)': fmt_p(p_cross)}
    row['Cố định trước'] = 'có' if fixed else ''
    row['Kết luận'] = 'có ý nghĩa (p < 0,05)' if p < 0.05 else 'không có ý nghĩa'
    row['Ghi chú'] = note[0] if note else ''
    test_rows.append(row)
key_tests = pd.DataFrame(test_rows)
display(key_tests.style.hide(axis='index'))
"""

ERRORS = r"""# Remaining errors: probes wrong in every finished trained model of each protocol (gallery and probe sessions listed).
def remaining(protocol, correct_maps, scored):
    names = [n for n in correct_maps if not n.startswith('FR')]
    if not names:
        return pd.DataFrame()
    keys = [k for k in correct_maps[names[0]] if not any(correct_maps[n][k] for n in names)]
    s = scored[names[0]]
    info = {k: (cd, ps) for k, cd, ps in zip(s['keys'], s['cross'], s['period_shift'])}
    return pd.DataFrame([{'Protocol': protocol, 'Người': i, 'Phiên probe': sess, 'Khác ngày': 'có' if info[(i, sess)][0] else '',
                          'Khác đợt': 'có' if info[(i, sess)][1] else ''} for i, sess in keys])

v4_models = {n: v for n, v in v4_cross.items() if n in v4_runs}
v5_models = dict(v5_all)
errors = pd.concat([remaining('v4 (khác ngày)', v4_models, v4_scored), remaining('v5 (288 probe, ep 25)', v5_models, v5_primary)],
                   ignore_index=True)
display(Markdown(f"Lỗi chung cho **mọi** run v4 ({len(v4_models)} run): "
                 f"{int((errors['Protocol'] == 'v4 (khác ngày)').sum()) if len(errors) else 0} probe; "
                 f"cho mọi run v5 ({len(v5_models)} run): {int((errors['Protocol'] != 'v4 (khác ngày)').sum()) if len(errors) else 0} probe."))
if len(errors):
    display(errors.style.hide(axis='index'))
"""

CURVES = r"""# Learning curves: v4 cross-day Rank-1 per epoch (left), v5 Rank-1 /288 per epoch (right). Colour = recipe, seed B dashed.
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, runs, order, idx, title in ((axes[0], v4_runs, v4_order, 1, 'Protocol v4 — Rank-1 khác ngày (validation, %)'),
                                    (axes[1], v5_runs, v5_order, 2, 'Protocol v5 — Rank-1 /288 (test, %)')):
    ends = []
    for r in order:
        if not runs[r]['curve']:
            continue
        x = [t[0] for t in runs[r]['curve']]
        y = [100 * t[idx] for t in runs[r]['curve']]
        color = recipe_colour(r)   # same recipe = same colour in both panels; seed B dashed
        ax.plot(x, y, color=color, lw=2, ls='--' if runs[r]['seed'] == 'B' else '-',
                label=r + ('' if runs[r]['done'] else ' (đang chạy)'))
        ends.append([y[-1], y[-1], x[-1], f'{r} {y[-1]:.1f}'])
    ends.sort()
    for i in range(1, len(ends)):   # push end labels apart (min gap 1.6 points)
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 1.6)
    for y_end, y_label, x_end, text in ends:
        ax.annotate(text, (x_end, y_end), xytext=(x_end + 0.6, y_label), fontsize=7, va='center',
                    arrowprops={'arrowstyle': '-', 'color': '#b0b0b0', 'lw': 0.6})
    last_epoch = max((v['epochs'] for v in runs.values()), default=25)
    ax.axhline(95, color='#666666', lw=1, ls=':')
    ax.set_ylim(50, 100)
    ax.set_xlim(0.5, last_epoch + 6)
    ax.set_title(title, fontsize=10, loc='left')
    ax.set_xlabel('Epoch')
    ax.grid(axis='y', color='#e5e5e5')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc='lower right')
axes[1].text(1, 51.5, 'epoch 25 cố định trước; đỉnh ở epoch khác là chọn trên test (lạc quan)', fontsize=7, color='#666666')
fig.tight_layout()
fig.savefig(OUT_DIR / '35_learning_curves.png', dpi=160)
plt.show()
"""

SAVE = r"""# Save CSV / Markdown / JSON.
stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
outputs = {'35_overview.csv': overview, '35_v4.csv': v4_table, '35_v5.csv': v5_table, '35_timeline.csv': timeline,
           '35_key_tests.csv': key_tests}
for name, df in outputs.items():
    df.to_csv(OUT_DIR / name, index=False, encoding='utf-8-sig')
(OUT_DIR / '35_overview.md').write_text(f'# Tổng quan v4–v5 ({stamp})\n\n' + md_table(overview_show) + '\n', encoding='utf-8')
md = [f'# Tổng hợp kết quả từ protocol v4 đến nay ({stamp})', '',
      'v4: validation 100 người, Rank-1 trên 511 probe khác ngày, epoch chọn trên validation. '
      'v5: test 68 người (split đồ án tham chiếu), Rank-1 trên 288 probe, epoch 25 cố định trước. Chỉ so trong cùng protocol.', '',
      '## Tổng quan', '', md_table(overview_show), '', '## Dòng thời gian', '', md_table(timeline), '',
      '## Kiểm định McNemar chính', '', md_table(key_tests), '', '## Protocol v4', '', md_table(v4_show), '',
      '## Protocol v5', '', md_table(v5_show), '']
(OUT_DIR / '35_summary.md').write_text('\n'.join(md), encoding='utf-8')
records = lambda df: json.loads(df.to_json(orient='records', force_ascii=False))
(OUT_DIR / '35_summary.json').write_text(json.dumps({
    'generated': stamp, 'v4': {'baseline': V4_BASELINE, 'ensembles': {k: list(v) for k, v in V4_ENSEMBLES.items()},
                               'hard_probes': len(v4_hard), 'fr_bank': str(v4_fr_path) if v4_fr_path else None,
                               'best_trained': v4_best, 'rows': records(v4_table)},
    'v5': {'baseline': V5_BASELINE, 'primary': 'epoch 25 (fixed before training)', 'fr_report': str(v5_fr_path) if v5_fr_path else None,
           'best_trained': v5_best, 'rows': records(v5_table)},
    'overview': records(overview), 'timeline': records(timeline), 'key_tests': records(key_tests),
    'remaining_errors': records(errors)}, ensure_ascii=False, indent=1), encoding='utf-8')
print('Đã ghi vào', OUT_DIR, ':', *outputs, '35_overview.md', '35_summary.md', '35_summary.json', '35_overview.png',
      '35_learning_curves.png', sep='\n  ')
"""


def helpers() -> str:
    """Notebook 33's scoring helpers, with ROC AUC added to the full-gallery score (defined in EXTRA_HELPERS)."""
    target = "        out['eer'], out['tar'] = verification(matrix, pids[:, None] == np.asarray(identities)[None, :])\n"
    if nb33.HELPERS.count(target) != 1:
        raise ValueError("notebook 33 helpers changed: cannot add AUC")
    patched = target + "        out['auc'] = roc_auc(matrix, pids[:, None] == np.asarray(identities)[None, :])\n"
    return nb33.HELPERS.replace(target, patched).replace("# Scoring helpers", "# Scoring helpers of notebook 33")


def build() -> nbformat.NotebookNode:
    config = CONFIG.replace("__OLD_IDS__", repr(nb33.old_validation_ids()))
    parts = [("md", INTRO), ("md", "## 1. Cấu hình\n"), ("code", config), ("code", EXTRA_HELPERS), ("code", helpers()),
             ("md", "## 2. Protocol v4 (notebook 28–32)\n"), ("code", V4), ("code", V4_SHOW),
             ("md", "## 3. Protocol v5 (notebook 34)\n"), ("code", V5), ("code", V5_SHOW),
             ("md", "## 4. Tổng quan: công thức × protocol\n"), ("code", OVERVIEW), ("code", OVERVIEW_FIGURE),
             ("md", "## 5. Dòng thời gian theo notebook\n"), ("code", TIMELINE),
             ("md", "## 6. Kiểm định McNemar chính\n"), ("code", TESTS),
             ("md", "## 7. Lỗi còn lại\n"), ("code", ERRORS),
             ("md", "## 8. Đường học\n"), ("code", CURVES),
             ("md", "## 9. Lưu file\n"), ("code", SAVE)]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else nbformat.v4.new_code_cell(source)
        cell["id"] = f"summary35-{index:02d}"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": NAME, "provenance": []},
                         "experiment_series": "contrastive", "protocol_version": [4, 5]}
    nbformat.validate(notebook)
    code = [c.source for c in notebook.cells if c.cell_type == "code"]
    for index, source in enumerate(code):
        compile(source, f"35_cell_{index}", "exec")
    hits = [t for s in code for t in final.TEST_SCORING_TOKENS if t in s]
    if hits:
        raise ValueError(f"Test scoring tokens in notebook 35: {hits}")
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
