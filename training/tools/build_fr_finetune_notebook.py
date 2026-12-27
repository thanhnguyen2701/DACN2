"""Build notebook 14: fine-tune the pretrained FR network on normal maps vs albedo (validation only).

Advisor request (29/10/2026): fine-tune FR on normal maps with a low learning rate, evaluating after
0, 1, 2, ... epochs and stopping at the best, to see whether 3D (normals) beats 2D (albedo). The FR
network sees exactly one modality per arm; both arms use the same recipe. Because zero-shot FR is
already at 100 % on the 35-identity validation, the number of epochs is chosen by identity-disjoint
cross-validation on the training identities; validation v2/v3 only confirms the final models.
"""
from __future__ import annotations

import argparse
import json

import nbformat

from tools import build_contrastive_notebook as contrastive
from tools import build_final_notebooks as final
from tools import build_validation_report_notebook as v11

NAME = "14_FR_Finetune_Normal_vs_Albedo_Colab.ipynb"
FR_SHA256 = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"

INTRO = """# 14 — Fine-tune mô hình FR trên bản đồ pháp tuyến và albedo

**Câu hỏi.** Khi cùng một mô hình nhận diện khuôn mặt huấn luyện sẵn trên ảnh 2D (FR: InsightFace ArcFace `w600k_r50`)
được fine-tune với learning rate thấp, dữ liệu 3D (bản đồ pháp tuyến) có cho kết quả tốt hơn dữ liệu 2D (albedo) không?
Mỗi nhánh được đánh giá sau 0, 1, 2, … epoch và dừng ở epoch tốt nhất. Hai nhánh dùng cùng một công thức fine-tune.

| Nhánh | Đầu vào của mạng | Epoch 0 |
|---|---|---|
| `normal` (3D) | 3 kênh vector pháp tuyến, căn chỉnh về khung ArcFace 112×112, vector được quay theo phép căn chỉnh | FR gốc áp dụng trực tiếp |
| `albedo` (2D) | albedo xám, chia cho phân vị 99 như notebook 02 | FR gốc (mốc 2D, 178/178) |

**Kết quả ở epoch 0 (FR gốc, chạy cục bộ).** Trên 317 người của tập train (FR chưa từng thấy), albedo nhận đúng
1844/1846 probe khác ngày, pháp tuyến 1834/1846 (McNemar 11/1, p = 0,006); FNIR tại FPIR 1%: albedo 1,75%, pháp tuyến
5,45%. Vì FR được huấn luyện trên ảnh 2D, kết quả ở epoch 0 nghiêng về albedo; fine-tune cho biết nhánh pháp tuyến
có bắt kịp khi mạng được thích nghi với dữ liệu 3D hay không.

**Chọn số epoch bằng kiểm định chéo.** Ở epoch 0, cả hai nhánh đã đạt 178/178 trên validation (35 người), nên
validation không phân biệt được các epoch. Vì vậy 317 người của tập train được chia thành 4 phần rời nhau theo danh tính:
mỗi lượt fine-tune trên 3 phần và chấm trên phần còn lại (ảnh đăng ký là phiên sớm nhất, probe là các phiên khác).
Gộp 4 phần được khoảng 2.000 probe trên 317 người. Validation v2/v3 chỉ dùng để xác nhận mô hình cuối; test không được mở.

**Công thức (chung cho hai nhánh).** Triplet batch-hard + SupCon như C1 (P8×K4, ưu tiên positive khác ngày), AdamW với
`LR` thấp và không đổi sau warmup ngắn, BatchNorm giữ thống kê gốc, tăng cường bảo toàn vật lý như C1 (lật kèm đổi dấu
kênh ngang, xoay kèm quay vector), embedding 512 chiều của FR. Một epoch là một lượt qua các phiên dùng để fine-tune.

**Quy tắc xác định trước khi chạy.**
1. *Chọn epoch* (mỗi nhánh): xét lần lượt epoch 0, 1, 2, …; giữ epoch có số probe khác ngày đúng (gộp 4 phần) cao nhất,
   hòa thì chọn FNIR tại FPIR 1% thấp hơn, rồi số epoch ít hơn; dừng khi `PATIENCE` epoch liên tiếp không cải thiện.
2. *So sánh 3D với 2D*: kiểm định McNemar chính xác trên probe khác ngày của kiểm định chéo, mỗi nhánh ở epoch đã chọn,
   với hai thước đo: Rank-1 (chính) và open-set (nhận đúng và vượt ngưỡng người lạ tại FPIR 1%; phụ, nhạy hơn khi
   Rank-1 gần 100%). Nếu p < 0,05, nhánh đúng nhiều hơn được xem là tốt hơn; nếu không, hai nhánh chưa phân biệt được.
3. *Đóng góp bổ sung của pháp tuyến*: ghép điểm trọng số đều albedo + pháp tuyến so với albedo, cùng kiểm định.

**Thời gian chạy.** GPU T4 là đủ (ResNet-50, ảnh 112×112): tiền xử lý khoảng 5 phút, mỗi epoch vài chục giây, toàn bộ
khoảng 40–60 phút với tham số mặc định. Kết quả của từng nhánh được lưu và nạp lại khi chạy lại.

**Đầu ra.** `DATN/final/fr_finetune/` (đường cong theo epoch, điểm từng phần, trọng số cuối) và báo cáo
`DATN/final/reports/14_fr_finetune.{json,md,png}`.
"""

SETUP = '''import copy, math
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxruntime'], check=True)
import numpy as np
import torch
from torch.utils.data import DataLoader
from faceid import fr_finetune as ff
from faceid.augment import resolve_augmentation
from faceid.contrastive import ContrastivePKSampler, resolve_contrastive
from faceid.data import read_manifest
from faceid.landmarks import load_landmarks
from faceid.normal_axes import load_axes
from faceid.train import seed_worker

if sha256(FR_ONNX) != FR_SHA256:
    raise ValueError(f'{FR_ONNX} khác SHA256 của w600k_r50 đã dùng ở notebook 02')
AXES = load_axes(AXES_PATH)
LANDMARKS = load_landmarks(LANDMARKS_CSV)
OUT = FINAL_ROOT / 'fr_finetune'
OUT.mkdir(parents=True, exist_ok=True)
AUGMENT = resolve_augmentation({'enabled': True, 'crop_scale': [0.85, 1.0], 'translate_px': 4.0, 'hflip_p': 0.5,
                                'rotate_degrees': 10.0, 'albedo_gain': [0.7, 1.4], 'albedo_gamma': [0.8, 1.25],
                                'albedo_noise_std': 0.01, 'erase_p': 0.25, 'erase_area': [0.02, 0.15],
                                'erase_aspect': [0.3, 3.3]})
LOSS = resolve_contrastive({'pk_identities': 8, 'pk_slots': 4, 'prefer_cross_day': True, 'triplet_weight': 1.0,
                            'triplet_margin': 0.2, 'supcon_weight': 1.0, 'supcon_temperature': 0.1, 'memory_size': 0})
SETTINGS = {'fr_sha256': FR_SHA256, 'lr': LR, 'weight_decay': WEIGHT_DECAY, 'warmup_steps': WARMUP_STEPS,
            'max_epochs': MAX_EPOCHS, 'folds': FOLDS, 'seed': SEED, 'update_bn_stats': UPDATE_BN_STATS,
            'augment': AUGMENT, 'loss': {k: LOSS[k] for k in ('pk_identities', 'pk_slots', 'triplet_margin', 'supcon_temperature')}}
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cudnn.benchmark = True

# Prepare every train + validation session once (6 x 112 x 112, fp16), cached on the Colab disk.
SPLITS_USED = ('train', 'validation_gallery', 'validation_probe')
ROWS = {split: read_manifest(MANIFESTS[split]) for split in SPLITS_USED}
cache_path = PROJECT_ROOT / 'fr_finetune_cache.pt'
cache_key = {'fr_preprocess': 'arcface112_normal_albedo_p99_v1',
             'manifests': {s: sha256(MANIFESTS[s]) for s in SPLITS_USED}, 'landmarks': sha256(LANDMARKS_CSV)}
if cache_path.is_file() and torch.load(cache_path, weights_only=True)['key'] == json.dumps(cache_key, sort_keys=True):
    PREPARED = torch.load(cache_path, weights_only=True)['tensors']
    print('Nạp cache tiền xử lý', cache_path)
else:
    PREPARED, started = {}, time.time()
    for split in SPLITS_USED:
        items, fallback = [], 0
        for row in ROWS[split]:
            pair, aligned = ff.prepare_pair(np.load(DATA_ROOT / row['normal_path']), np.load(DATA_ROOT / row['albedo_path']),
                                            LANDMARKS.get((row['id'], row['session'])), AXES)
            items.append(pair.half()); fallback += not aligned
        PREPARED[split] = torch.stack(items)
        print(f'{split}: {len(items)} phiên, {fallback} phiên thiếu landmark (cắt giữa)')
    torch.save({'key': json.dumps(cache_key, sort_keys=True), 'tensors': PREPARED}, cache_path)
    print(f'Tiền xử lý xong sau {time.time() - started:.0f} s')
'''

CHECK = '''# The torch rebuild of the ONNX graph must reproduce onnxruntime, and epoch 0 on albedo must reproduce notebook 02.
import onnxruntime as ort
base = ff.OnnxFaceNet(FR_ONNX)
probe_x = ff.arm_input(PREPARED['validation_probe'][:8].float(), 'albedo')
session = ort.InferenceSession(str(FR_ONNX), providers=['CPUExecutionProvider'])
reference = session.run(None, {session.get_inputs()[0].name: probe_x.numpy()})[0]
with torch.no_grad():
    rebuilt = base.eval()(probe_x).numpy()
print('max |torch - onnxruntime| =', float(np.abs(rebuilt - reference).max()))
if float(np.abs(rebuilt - reference).max()) > 1e-3:
    raise ValueError('Mạng FR dựng lại khác ONNX gốc')
VAL_KEYS = [(r['id'], r['session']) for split in ('validation_gallery', 'validation_probe') for r in ROWS[split]]
VAL_X = torch.cat([PREPARED['validation_gallery'], PREPARED['validation_probe']])

def validation_results(model, arm):
    emb = ff.embed_inputs(model.to(DEVICE), VAL_X, arm, DEVICE)
    table = {k: e.astype(np.float64) for k, e in zip(VAL_KEYS, emb)}
    out = {p: evaluate(table, PROTOCOLS[p]) for p in PROTOCOLS}
    return {p: r for p, (r, _) in out.items()}, {p: c for p, (_, c) in out.items()}, emb

EPOCH0 = {arm: validation_results(base, arm) for arm in ff.ARMS}
for arm in ff.ARMS:
    r = EPOCH0[arm][0]
    print(f"epoch 0 {arm:6s}: v2 khác ngày {r['v2']['cross_day']['correct']}/178, v3 {r['v3']['cross_day']['correct']}/178")
'''

CV = '''# Identity-disjoint cross-validation on the TRAIN identities: curve of held-out results for epochs 0..MAX_EPOCHS.
TRAIN_ROWS, TRAIN_X = ROWS['train'], PREPARED['train']
FOLD_IDS = ff.identity_folds(TRAIN_ROWS, FOLDS, SEED)

def make_model():
    return ff.OnnxFaceNet(FR_ONNX, update_bn_stats=UPDATE_BN_STATS).to(DEVICE)

def make_loader(indices, seed):
    rows = [TRAIN_ROWS[i] for i in indices]
    names = sorted({r['id'] for r in rows})
    labels = torch.tensor([names.index(r['id']) for r in rows])
    batches = max(1, round(len(rows) / (LOSS['pk_identities'] * LOSS['pk_slots'])))
    pk = ContrastivePKSampler(rows, LOSS['pk_identities'], LOSS['pk_slots'], batches, seed, prefer_cross_day=True)
    sampler = ff.SeededPK(pk, seed)
    data = ff.PreparedPairs(TRAIN_X[indices], labels, AUGMENT, AXES)
    loader = DataLoader(data, batch_sampler=sampler, num_workers=NUM_WORKERS, worker_init_fn=seed_worker,
                        pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    return loader, sampler

def make_optimizer(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / WARMUP_STEPS))
    return optimizer, schedule, torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)

def held_out(model, arm, indices, protocol):
    emb = ff.embed_inputs(model, TRAIN_X[indices], arm, DEVICE)
    scores = ff.identity_scores(emb, protocol)
    return scores, ff.closed_set_metrics(scores, protocol)

def run_cv(arm):
    path = OUT / f'cv_{arm}.json'
    if path.is_file():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if saved['settings'] == json.loads(json.dumps(SETTINGS)):
            print(f'{arm}: nạp lại {path}')
            return saved, dict(np.load(OUT / f'cv_{arm}_scores.npz'))
        raise ValueError(f'{path} được tạo với tham số khác; đổi tên/xóa file nếu muốn chạy lại')
    curve, scores_out, protocols = [], {}, {}
    for fold, held_ids in enumerate(FOLD_IDS):
        held = set(held_ids)
        test_idx = [i for i, r in enumerate(TRAIN_ROWS) if r['id'] in held]
        fit_idx = [i for i, r in enumerate(TRAIN_ROWS) if r['id'] not in held]
        protocol = ff.first_session_protocol([TRAIN_ROWS[i] for i in test_idx])
        torch.manual_seed(SEED + fold)
        model = make_model()
        loader, sampler = make_loader(fit_idx, SEED + fold)
        optimizer, schedule, scaler = make_optimizer(model)
        for epoch in range(MAX_EPOCHS + 1):
            info, started = {}, time.time()
            if epoch:
                sampler.set_epoch(epoch - 1)
                info = ff.train_epoch(model, loader, optimizer, scaler, LOSS, arm, DEVICE, AMP_DTYPE, schedule)
            scores, m = held_out(model, arm, test_idx, protocol)
            xd = protocol['cross_day']
            scores_out[f'f{fold}_e{epoch}'] = scores.astype(np.float16)
            curve.append({'fold': fold, 'epoch': epoch, 'cross_day_correct': int(m['correct'][xd].sum()), 'cross_day_n': int(xd.sum()),
                          'all_correct': int(m['correct'].sum()), 'all_n': len(xd), 'fnir_at_fpir1': m['fnir_at_fpir1'],
                          'mean_margin_cross_day': float(m['margin'][xd].mean()), 'seconds': round(time.time() - started, 1),
                          **{f'train_{k}': v for k, v in info.items()}})
            c = curve[-1]
            print(f"{arm} fold {fold} epoch {epoch}: khác ngày {c['cross_day_correct']}/{c['cross_day_n']}, "
                  f"FNIR@1% {c['fnir_at_fpir1']:.3f}, loss {info.get('loss', float('nan')):.3f}, {c['seconds']} s", flush=True)
        protocols[str(fold)] = {'truth': protocol['truth'].tolist(), 'cross_day': protocol['cross_day'].tolist(),
                                'probes': [[TRAIN_ROWS[test_idx[i]]['id'], TRAIN_ROWS[test_idx[i]]['session']] for i in protocol['probes']]}
        del model, optimizer; torch.cuda.empty_cache()
    saved = {'settings': SETTINGS, 'folds': FOLD_IDS, 'curve': curve, 'protocols': protocols}
    np.savez_compressed(OUT / f'cv_{arm}_scores.npz', **scores_out)
    path.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding='utf-8')
    return saved, dict(np.load(OUT / f'cv_{arm}_scores.npz'))

def pooled(curve):
    rows = []
    for epoch in sorted({c['epoch'] for c in curve}):
        part = [c for c in curve if c['epoch'] == epoch]
        n = sum(c['cross_day_n'] for c in part); weights = [c['all_n'] for c in part]
        rows.append({'epoch': epoch, 'cross_day_correct': sum(c['cross_day_correct'] for c in part), 'cross_day_n': n,
                     'all_correct': sum(c['all_correct'] for c in part), 'all_n': sum(weights),
                     'fnir_at_fpir1': float(np.average([c['fnir_at_fpir1'] for c in part], weights=weights)),
                     'mean_margin_cross_day': float(np.average([c['mean_margin_cross_day'] for c in part],
                                                               weights=[c['cross_day_n'] for c in part]))})
    return rows

def select_epoch(rows):
    # Pre-registered: walk 0, 1, 2, ...; stop after PATIENCE epochs without improvement.
    key = lambda r: (r['cross_day_correct'], -r['fnir_at_fpir1'])
    best, waited = rows[0], 0
    for r in rows[1:]:
        if key(r) > key(best):
            best, waited = r, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    return best['epoch'], r['epoch']

CV_RESULTS, CV_SCORES, CV_POOLED, CHOSEN = {}, {}, {}, {}
for arm in ARMS_TO_RUN:
    CV_RESULTS[arm], CV_SCORES[arm] = run_cv(arm)
    CV_POOLED[arm] = pooled(CV_RESULTS[arm]['curve'])
    CHOSEN[arm], stopped = select_epoch(CV_POOLED[arm])
    print(f'==> {arm}: chọn epoch {CHOSEN[arm]} (quy tắc dừng tại epoch {stopped})')
'''

FINAL = '''# Final model per arm: fine-tune on ALL train identities for the chosen number of epochs; confirm on validation v2/v3.
FINAL_RESULTS, FINAL_PROBES, FINAL_EMB = {}, {}, {}
for arm in ARMS_TO_RUN:
    epochs = CHOSEN[arm]
    weights = OUT / f'final_{arm}_e{epochs}.pt'
    model = make_model()
    if epochs == 0:
        print(f'{arm}: epoch 0 được chọn, dùng FR gốc (không fine-tune)')
    elif weights.is_file():
        model.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True)); print(f'{arm}: nạp lại {weights}')
    else:
        torch.manual_seed(SEED)
        loader, sampler = make_loader(list(range(len(TRAIN_ROWS))), SEED)
        optimizer, schedule, scaler = make_optimizer(model)
        for epoch in range(epochs):
            sampler.set_epoch(epoch)
            info = ff.train_epoch(model, loader, optimizer, scaler, LOSS, arm, DEVICE, AMP_DTYPE, schedule)
            print(f"{arm} toàn bộ train, epoch {epoch + 1}/{epochs}: loss {info['loss']:.3f}", flush=True)
        torch.save(model.state_dict(), weights)
    FINAL_RESULTS[arm], FINAL_PROBES[arm], FINAL_EMB[arm] = validation_results(model.eval(), arm)
    r = FINAL_RESULTS[arm]
    print(f"{arm} (epoch {epochs}): v2 khác ngày {r['v2']['cross_day']['correct']}/178, v3 {r['v3']['cross_day']['correct']}/178")
    del model; torch.cuda.empty_cache()
np.savez_compressed(OUT / 'validation_embeddings.npz', keys=np.array(VAL_KEYS), **{a: FINAL_EMB[a] for a in FINAL_EMB})
'''

SUMMARY = '''# Comparison (pre-registered rules), curves and report.
import matplotlib.pyplot as plt

def cv_correct(arm, epoch, fusion_with=None, field='correct'):
    """Pooled held-out cross-day flags (fold order fixed), optionally equal-weight score fusion.
    field='correct': Rank-1; field='accepted': Rank-1 and above the fold's FPIR 1 % stranger threshold."""
    flags = []
    for fold in range(FOLDS):
        p = CV_RESULTS[arm]['protocols'][str(fold)]
        s = CV_SCORES[arm][f'f{fold}_e{epoch}'].astype(np.float64)
        if fusion_with:
            other, other_epoch = fusion_with
            s = 0.5 * s + 0.5 * CV_SCORES[other][f'f{fold}_e{other_epoch}'].astype(np.float64)
        protocol = {'probes': list(range(len(p['truth']))), 'truth': np.array(p['truth'])}
        flags.extend(ff.closed_set_metrics(s, protocol)[field][np.array(p['cross_day'], bool)].tolist())
    return dict(enumerate(flags))

lines, report = [], {'split': 'validation + cross-validation on train identities', 'test_scored': False,
                     'settings': SETTINGS, 'chosen_epoch': CHOSEN}
if set(ARMS_TO_RUN) == set(ff.ARMS):
    a, n = CHOSEN['albedo'], CHOSEN['normal']
    pairs = {
        '2D (albedo) so với 3D (normal), epoch đã chọn': (('albedo', a, None), ('normal', n, None)),
        '2D so với 3D, epoch 0 (FR gốc, chưa fine-tune)': (('albedo', 0, None), ('normal', 0, None)),
        'albedo + normal (ghép điểm đều) so với albedo': (('albedo', a, None), ('albedo', a, ('normal', n))),
        'normal: epoch đã chọn so với epoch 0': (('normal', 0, None), ('normal', n, None)),
        'albedo: epoch đã chọn so với epoch 0': (('albedo', 0, None), ('albedo', a, None))}
    report['comparisons'] = {}
    for field, title in (('correct', 'Rank-1'), ('accepted', 'Open-set: nhận đúng và vượt ngưỡng FPIR 1%')):
        lines += [f'**{title}** (probe khác ngày, kiểm định chéo)', '',
                  '| So sánh A → B | Đúng A · B | Chỉ A / chỉ B | p (McNemar) | Kết luận |', '|---|---|---|---|---|']
        for name, (left, right) in pairs.items():
            ref, other = cv_correct(*left, field=field), cv_correct(*right, field=field)
            mc = mcnemar(ref, other); total = len(ref)
            verdict = ('B tốt hơn' if mc['model_only_correct'] > mc['ref_only_correct'] else 'A tốt hơn') if mc['p_exact'] < 0.05 \
                else 'chưa phân biệt được'
            lines.append(f"| {name} | {sum(ref.values())}/{total} · {sum(other.values())}/{total} | "
                         f"{mc['ref_only_correct']} / {mc['model_only_correct']} | {mc['p_exact']:.4f} | {verdict} |")
            report['comparisons'][f'{field}: {name}'] = {'a_correct': sum(ref.values()), 'b_correct': sum(other.values()),
                                                          'n': total, **mc, 'verdict': verdict}
        lines.append('')
lines += ['', '| Nhánh | Epoch chọn | CV khác ngày | CV FNIR@FPIR1% | v2 khác ngày | v3 khác ngày | v2 toàn bộ |', '|---|---|---|---|---|---|---|']
for arm in ARMS_TO_RUN:
    c = next(r for r in CV_POOLED[arm] if r['epoch'] == CHOSEN[arm]); r = FINAL_RESULTS[arm]
    lines.append(f"| {arm} | {CHOSEN[arm]} | {c['cross_day_correct']}/{c['cross_day_n']} | {c['fnir_at_fpir1']:.3f} | "
                 f"{r['v2']['cross_day']['correct']}/178 | {r['v3']['cross_day']['correct']}/178 | {r['v2']['closed_set']['correct']}/215 |")
table_md = '\\n'.join(lines)
try:
    from IPython.display import Markdown, display
    display(Markdown(table_md))
except ImportError:
    print(table_md)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for arm, colour in (('albedo', 'tab:blue'), ('normal', 'tab:orange')):
    if arm not in CV_POOLED:
        continue
    rows = CV_POOLED[arm]
    axes[0].plot([r['epoch'] for r in rows], [100 * r['cross_day_correct'] / r['cross_day_n'] for r in rows], 'o-', c=colour,
                 label=f'{arm} (chọn epoch {CHOSEN[arm]})')
    axes[1].plot([r['epoch'] for r in rows], [100 * r['fnir_at_fpir1'] for r in rows], 'o-', c=colour, label=arm)
    for ax in axes:
        ax.axvline(CHOSEN[arm], c=colour, ls=':', lw=1)
axes[0].set_ylabel('Rank-1 khác ngày, kiểm định chéo (%)'); axes[1].set_ylabel('FNIR @ FPIR 1% (%), thấp là tốt')
for ax in axes:
    ax.set_xlabel('Số epoch fine-tune (0 = FR gốc)'); ax.grid(alpha=.3); ax.legend()
fig.suptitle('Fine-tune FR: normal (3D) so với albedo (2D), người chưa thấy khi fine-tune'); fig.tight_layout()
fig.savefig(REPORTS / '14_fr_finetune.png', dpi=150); plt.show()

report.update({'cv_pooled': CV_POOLED, 'epoch0_validation': {a: EPOCH0[a][0] for a in EPOCH0},
               'final_validation': FINAL_RESULTS})
(REPORTS / '14_fr_finetune.json').write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
(REPORTS / '14_fr_finetune.md').write_text('# Fine-tune FR: normal so với albedo\\n\\n' + table_md + '\\n', encoding='utf-8')
print('Đã lưu', REPORTS / '14_fr_finetune.json')
'''


def build():
    bundle = contrastive.build_bundle()
    params = [("FR_ONNX", "Path('/content/drive/MyDrive/DATN/final/fr_models/w600k_r50.onnx')", "FR gốc (notebook 02)"),
              ("FR_SHA256", repr(FR_SHA256), ""),
              ("ARMS_TO_RUN", "['normal', 'albedo']", "albedo là đối chứng 2D cùng công thức"),
              ("LR", "1e-5", "learning rate thấp, không đổi sau warmup"), ("WEIGHT_DECAY", "5e-4", ""),
              ("WARMUP_STEPS", "50", ""), ("MAX_EPOCHS", "10", "đường cong đo đủ 0..MAX_EPOCHS"),
              ("PATIENCE", "3", "quy tắc dừng: số epoch liên tiếp không cải thiện"),
              ("FOLDS", "4", "số phần kiểm định chéo theo danh tính trên train"), ("SEED", "20261029", ""),
              ("UPDATE_BN_STATS", "False", "True: BatchNorm cập nhật thống kê theo dữ liệu mới"),
              ("NUM_WORKERS", "2", "")]
    cells = final.base_cells(bundle, params, "required")
    protocols = v11.build().cells[2].source
    parts = [("md", INTRO), *[("code", c) for c in cells],
             ("md", "## Nạp FR và tiền xử lý (khung ArcFace 112×112, pháp tuyến và albedo)\n"), ("code", SETUP),
             ("md", "## Protocol validation v2/v3 và hàm đánh giá (như notebook 11)\n"), ("code", protocols),
             ("code", "from math import comb\nPROTOCOLS = json.loads(PROTOCOLS_JSON)\n" + v11.METRICS),
             ("md", "## Kiểm tra mạng dựng lại từ ONNX và kết quả epoch 0 trên validation\n"), ("code", CHECK),
             ("md", "## Kiểm định chéo 4 phần trên tập train: kết quả theo epoch\n"), ("code", CV),
             ("md", "## Mô hình cuối của mỗi nhánh và xác nhận trên validation\n"), ("code", FINAL),
             ("md", "## So sánh theo quy tắc xác định trước\n"), ("code", SUMMARY)]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else final.code_cell(source)
        if kind == "code" and source.startswith("# @title Manifest"):
            cell.metadata["cellView"] = "form"
        cell["id"] = f"frft14-{index:02d}"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": NAME, "provenance": []},
                         "experiment_series": "contrastive", "protocol_version": 2, "accelerator": "GPU"}
    nbformat.validate(notebook)
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    for index, source in enumerate(code):
        compile(final.strip_magics(source), f"14_cell_{index}", "exec")
    hits = [token for source in code for token in final.TEST_SCORING_TOKENS if token in source]
    if hits or any("test_gallery" in s or "test_probe" in s for s in code[5:]):
        raise ValueError(f"Test data referenced in the FR fine-tune notebook: {hits}")
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    target = contrastive.NOTEBOOKS / NAME
    if target.exists() and final.is_executed(target):
        raise FileExistsError(f"Preserve executed notebook: {target}")
    nbformat.write(build(), target)
    print(json.dumps({"notebook": str(target), "bytes": target.stat().st_size}))


if __name__ == "__main__":
    main()
