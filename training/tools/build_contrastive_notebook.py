"""Build the contrastive C1-C4 Colab notebook (training/notebooks/contrastive).

Reuses the final-selection runtime, bootstrap, data staging and protocol-v2 checks
(tools.build_final_notebooks) and adds configs/contrastive. The frozen FR teacher
embeddings of the train split (4.5 MB) stay out of the embedded runtime, which would
otherwise make the notebook too heavy for Colab's editor: they are read from Drive
and pinned by SHA256. Validation only: test is never scored.
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import stat
import zipfile
from pathlib import Path

import nbformat

from tools import build_final_notebooks as final

ROOT = final.ROOT
NOTEBOOKS = ROOT / "training/notebooks/contrastive"
CONFIGS = ROOT / "training/configs/contrastive"
TEACHER = ROOT / "artifacts/final_selection/fr_teacher_train_w600k_r50.npz"
TEACHER_DRIVE = "Path('/content/drive/MyDrive/DATN/final/assets/fr_teacher_train_w600k_r50.npz')"
NOTEBOOK_NAME = "06_Train_C_Contrastive_Colab.ipynb"
RUNTIME_NAME = "faceid_contrastive_runtime.zip"
PROTOCOL_V4 = ROOT / "artifacts/experiments/protocol_v4_val100"


def build_bundle() -> dict:
    base = final.build_bundle()
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(base["payload_b64"]))) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    for path in [*CONFIGS.glob("*.json"), ROOT / "training/tools/make_contrastive_configs.py",
                 ROOT / "artifacts/final_selection/expression_scores.csv", ROOT / "training/tools/allpairs_validation.py",
                 ROOT / "artifacts/final_selection/attribute_labels.csv", ROOT / "training/tools/report_retrieval.py",
                 *(ROOT / "artifacts/experiments/protocol_v3_val" / name for name in ("validation_gallery.csv", "validation_probe.csv")),
                 *(path for path in PROTOCOL_V4.iterdir() if path.suffix in {".csv", ".json"}),
                 *(path for path in (ROOT / "artifacts/experiments/protocol_v5").iterdir() if path.suffix in {".csv", ".json"}),
                 ROOT / "artifacts/experiments/protocol_v5_results/v5_fr_reference.json"]:
        members[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    if "training/faceid/contrastive.py" not in members:
        raise FileNotFoundError("Runtime lacks faceid/contrastive.py")
    catalog = json.loads(members["training/configs/contrastive/catalog.json"])
    for entry in catalog["experiments"]:
        if final.digest(members["training/configs/contrastive/" + entry["config"]]) != entry["config_sha256"]:
            raise ValueError(f"Contrastive catalog/config sha256 mismatch: {entry['config']}")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    payload = buffer.getvalue()
    inventory = copy.deepcopy(base["inventory"])
    inventory["code"] = {"path": RUNTIME_NAME, "sha256": final.digest(payload), "bytes": len(payload), "files": len(members)}
    return {"payload_b64": base64.b64encode(payload).decode("ascii"), "sha256": final.digest(payload),
            "inventory": inventory, "teacher_sha256": final.digest(TEACHER.read_bytes()), "files": {name: final.digest(value) for name, value in sorted(members.items())}}


INTRO = '''# 06 — Thí nghiệm C: contrastive learning (Triplet + SupCon), ConvNeXt / Swin-T

**Mục đích.** Huấn luyện mô hình hai nhánh (normal + albedo căn chỉnh landmark) bằng **contrastive learning**:
Triplet batch-hard + SupCon trên batch P×K = 8 người × 4 view (người một phiên: 2 lần augmentation khác nhau
làm positive), bộ nhớ XBM 2048 embedding để giữ negative khó. C2/C4/C5/C6 dùng thêm FR (w600k_r50, đóng băng) làm
**thầy**: chọn người khó (negative) cho batch và relational distillation. Embedding nhận diện vẫn là của mô hình.

| RUN_ID | Backbone | FR làm thầy |
|---|---|---|
| C1 | ConvNeXt Small | Không |
| C2 | ConvNeXt Small | Có |
| C3 | Swin-T | Không |
| C4 | Swin-T | Có |
| **C5** | ConvNeXt Small, embedding 512 | Có + **distillation trực tiếp embedding** (ưu tiên số 1) |
| C6 | Swin-T, embedding 512 | Như C5 |
| C1B | ConvNeXt Small | Không — như C1, seed 20261023 (kiểm tra độ ổn định) |

**Đánh giá.** Chỉ **validation** (test niêm phong, `monitor_test=false`). Chọn `best.pt` theo Rank-1 micro
validation khác ngày. **Mục tiêu:** ≥ 170/178 khác ngày và ≥ 205/215 toàn bộ (95%). Mốc so sánh: M0 164/178.

**Cách chạy.** Chọn `RUN_ID`. Lần đầu giữ `STOP_AFTER_EPOCHS=1` (thử 1 epoch, xem log/VRAM). Sau đó đặt
`STOP_AFTER_EPOCHS=None`, giữ `RESUME='auto'`, chạy lại toàn bộ notebook: bước đã xong được bỏ qua.
GPU: A100 khuyến nghị (~1,5–2 giờ/run). Batch 32 có thể thiếu VRAM trên T4.

**Đầu ra.** `DATN/final/runs/<run>/` (best.pt, last.pt, metrics.jsonl, learning_curves.png,
augmentation_check.png, sampler_check.json), bank `DATN/final/banks/<RUN_ID>_best.npz`,
báo cáo `DATN/final/reports/06_<RUN_ID>_validation.json`.

**Thứ tự đề xuất:** C5 → C1 (đối chứng) → C6 → C2/C3/C4 nếu còn GPU.
'''

CONFIG = '''CONTRASTIVE_CATALOG = TRAINING_ROOT / 'configs/contrastive/catalog.json'
contrastive_catalog = json.loads(CONTRASTIVE_CATALOG.read_text(encoding='utf-8'))
experiments = [e for e in contrastive_catalog['experiments'] if e['experiment_id'] == RUN_ID]
if len(experiments) != 1:
    raise ValueError(f"RUN_ID {RUN_ID} không có trong configs/contrastive/catalog.json")
experiment = experiments[0]
source_config = CONTRASTIVE_CATALOG.parent / experiment['config']
if sha256(source_config) != experiment['config_sha256']:
    raise ValueError('Config contrastive sai SHA256; mở lại notebook đã đồng bộ.')
config = json.loads(source_config.read_text(encoding='utf-8'))
RUN_ROOT = FINAL_ROOT / 'runs' / experiment['run_dir']
config.update(data_root=str(DATA_ROOT), output_dir=str(RUN_ROOT), workers=NUM_WORKERS, device='cuda',
              normal_axes_path=str(AXES_PATH), landmarks_csv=str(LANDMARKS_CSV))
if config.get('expression_scores_path'):
    config['expression_scores_path'] = str(FINAL_ASSETS / 'expression_scores.csv')
if config.get('attribute_labels_path'):
    config['attribute_labels_path'] = str(FINAL_ASSETS / 'attribute_labels.csv')
if config.get('contrastive_teacher_path'):
    if not Path(TEACHER_PATH).is_file():
        raise FileNotFoundError(f'{RUN_ID} cần file thầy FR: tải fr_teacher_train_w600k_r50.npz lên {TEACHER_PATH}')
    if sha256(TEACHER_PATH) != TEACHER_SHA256:
        raise ValueError(f'File thầy FR sai SHA256 (cần {TEACHER_SHA256}): {TEACHER_PATH}')
    config['contrastive_teacher_path'] = str(TEACHER_PATH)
for field, split in [('train_manifest', 'train'), ('validation_gallery_manifest', 'validation_gallery'),
                     ('validation_probe_manifest', 'validation_probe'), ('test_gallery_manifest', 'test_gallery'),
                     ('test_probe_manifest', 'test_probe')]:
    config[field] = str(MANIFESTS[split])
if config['monitor_test'] is not False:
    raise ValueError('Tháng 10 chỉ đánh giá validation: monitor_test phải là false')
RUN_ROOT.mkdir(parents=True, exist_ok=True)
report_path, last_path, best_path = RUN_ROOT / 'run_report.json', RUN_ROOT / 'last.pt', RUN_ROOT / 'best.pt'
REPORT_COMPLETE = report_path.is_file() and bool(json.loads(report_path.read_text(encoding='utf-8')).get('training_complete'))
# best.pt may be deleted after its bank was checked; a finished run is then never retrained silently.
TRAINING_DONE = REPORT_COMPLETE and (best_path.is_file() or (BANKS / f'{RUN_ID}_best.npz').is_file())
if REPORT_COMPLETE and not TRAINING_DONE:
    raise FileNotFoundError(f'{RUN_ID} đã train xong nhưng thiếu cả best.pt và bank: khôi phục best.pt (Thùng rác Drive) '
                            'thay vì train lại; chỉ xóa run_report.json khi cố ý train lại')
if TRAINING_DONE:
    RESUME_CHECKPOINT = None  # nothing to resume; last.pt may already be deleted
elif RESUME == 'auto':
    RESUME_CHECKPOINT = last_path if last_path.is_file() else None
elif RESUME:
    RESUME_CHECKPOINT = last_path
else:
    RESUME_CHECKPOINT = None
    if last_path.is_file():
        raise ValueError("Run đã có last.pt: đặt RESUME='auto' hoặc xóa thư mục run một cách có chủ đích")
if RESUME_CHECKPOINT is not None and not (Path(RESUME_CHECKPOINT).is_file() and best_path.is_file()):
    raise FileNotFoundError('Resume cần cả last.pt và best.pt của đúng run này')
CONFIG_PATH = RUN_ROOT / 'runtime_config.json'
CONFIG_PATH.write_text(json.dumps(config, indent=2))
print(json.dumps({'experiment': RUN_ID, 'model': config['model'], 'run_root': str(RUN_ROOT),
                  'resume': str(RESUME_CHECKPOINT), 'training_done': TRAINING_DONE,
                  'batch': f"{config['contrastive']['pk_identities']} x {config['contrastive']['pk_slots']} + {config['contrastive'].get('negative_only_slots', 0)} negative",
                  'fr_teacher': bool(config.get('contrastive_teacher_path')),
                  'config_sha256': experiment['config_sha256']}, indent=2))
'''

SAMPLER_CHECK = '''# One full epoch of batch indices: identity/session coverage, cross-day positives, repeated-session views.
from faceid.train import training_batch_sampler
sampler_rows = FaceDataset(run_config['train_manifest'], DATA_ROOT, run_config['image_size'], run_config['modality'])
batch_sampler = training_batch_sampler(sampler_rows, run_config, None)
batches = list(batch_sampler)
ids_seen, sessions_seen, cross_day, repeated, groups = set(), set(), 0, 0, 0
for batch in batches:
    by_id = {}
    for index in batch:
        by_id.setdefault(sampler_rows.rows[index]['id'], []).append(index)
    for identity, indices in by_id.items():
        if len(indices) < 2:  # negative-only image, not a positive group
            continue
        groups += 1
        dates = {sampler_rows.rows[i]['capture_date'] for i in indices}
        cross_day += len(dates) > 1
        repeated += len(set(indices)) < len(indices)
    ids_seen.update(by_id)
    sessions_seen.update(batch)
summary = {'batches': len(batches), 'batch_size': len(batches[0]), 'identities_seen': len(ids_seen),
           'identities_total': len({r['id'] for r in sampler_rows.rows}), 'sessions_seen': len(sessions_seen),
           'sessions_total': len(sampler_rows), 'groups_with_cross_day_positive': round(cross_day / groups, 3),
           'groups_with_augmented_view_positive': round(repeated / groups, 3)}
(RUN_ROOT / 'sampler_check.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
if summary['identities_seen'] < 0.9 * summary['identities_total']:
    raise ValueError('Sampler bỏ sót quá nhiều người trong một epoch')
'''

TRAIN = '''from faceid.runtime import run_logged
if TRAINING_DONE:
    print('Đã train xong; bỏ qua. Xóa run_report.json chỉ khi cố ý train lại.')
else:
    if RESUME == 'auto' and last_path.is_file():  # last.pt written after the config cell ran (e.g. the 1-epoch check)
        if not best_path.is_file():
            raise FileNotFoundError('Resume cần cả last.pt và best.pt của đúng run này')
        RESUME_CHECKPOINT = last_path
    command = [sys.executable, '-u', '-m', 'faceid.train', '--config', str(CONFIG_PATH)]
    if RESUME_CHECKPOINT is not None:
        command += ['--resume', str(RESUME_CHECKPOINT)]
    if STOP_AFTER_EPOCHS is not None:
        command += ['--stop-after-epochs', str(STOP_AFTER_EPOCHS)]
    run_logged(command, RUN_ROOT / 'logs/train.log', cwd=TRAINING_ROOT)
run_report = json.loads((RUN_ROOT / 'run_report.json').read_text())
TRAINING_DONE = bool(run_report.get('training_complete'))
print({k: run_report.get(k) for k in ('epochs_completed', 'training_complete', 'selected_epoch', 'best_selection_score',
                                      'test_used', 'preprocess_version', 'peak_cuda_allocated_bytes')})
'''

CURVES = '''import matplotlib.pyplot as plt
history = [json.loads(line) for line in (RUN_ROOT / 'metrics.jsonl').read_text().splitlines() if line.strip()]
epochs = [r['epoch'] for r in history]
diag = lambda key: [r['objective_diagnostics'].get(key) for r in history]
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
axes[0].plot(epochs, [r['train_loss'] for r in history], label='tổng')
for key in ('triplet_loss', 'supcon_loss', 'pairwise_loss', 'distill_loss', 'embedding_distill_loss'):
    if any(v is not None for v in diag(key)):
        axes[0].plot(epochs, diag(key), label=key)
axes[0].set_title('Loss train')
for key, label in [('active_triplet_fraction', 'tỉ lệ triplet còn active'),
                   ('active_pairwise_negative_fraction', 'tỉ lệ anchor còn cặp negative active'),
                   ('mean_positive_distance', 'khoảng cách positive khó nhất'),
                   ('mean_negative_distance', 'khoảng cách negative khó nhất')]:
    if any(v is not None for v in diag(key)):
        axes[1].plot(epochs, diag(key), label=label)
axes[1].set_title('Tín hiệu học (không được về 0 sớm; SupCon không có chỉ số này)')
for kind, label in [('closed_set', 'toàn bộ'), ('cross_day_closed_set', 'khác ngày')]:
    axes[2].plot(epochs, [r['validation'][kind]['rank1'] for r in history], label=f'Rank-1 {label}')
axes[2].axhline(0.95, color='red', linestyle='--', label='mục tiêu 95%')
axes[2].set_title('Validation (EMA)')
for axis in axes:
    axis.set_xlabel('Epoch'); axis.grid(alpha=.3); axis.legend(fontsize=7)
fig.tight_layout()
fig.savefig(RUN_ROOT / 'learning_curves.png', dpi=150)
plt.show()
best = max(history, key=lambda r: r['selection_score'])
xd, cs = best['validation']['cross_day_closed_set'], best['validation']['closed_set']
print(f"Epoch chọn {best['epoch']}: khác ngày {xd['rank1']:.4f} ({round(xd['rank1'] * xd['probe_count'])}/{xd['probe_count']}),"
      f" toàn bộ {cs['rank1']:.4f} ({round(cs['rank1'] * cs['probe_count'])}/{cs['probe_count']})")
'''

BANK_EVAL = '''# Validation-only bank of best.pt (fp32, flip-TTA arrays) for later ensembling; test is never scored here.
if not TRAINING_DONE:
    print('Run chưa xong: đặt STOP_AFTER_EPOCHS=None, RESUME="auto" rồi chạy lại các cell train.')
else:
    name = f'{RUN_ID}_best'
    bank_path = BANKS / f'{name}.npz'
    if best_path.is_file():
        best_sha = sha256(best_path)
    else:  # best.pt deleted: the bank is trusted only if it is the one registered for that best.pt
        entry = json.loads(REGISTRY.read_text(encoding='utf-8'))['sources'].get(name, {}) if REGISTRY.is_file() else {}
        best_sha = entry.get('sha256')
        if not best_sha or entry.get('bank_sha256') != sha256(bank_path):
            raise ValueError(f'best.pt đã xóa và {bank_path} không khớp sources.json: không kiểm tra được bank')
        print('best.pt đã xóa; dùng bank đã đăng ký (SHA best.pt', best_sha[:12] + ')')
    reusable, reason = fs.bank_status(bank_path, best_sha, need_flip=True)
    if not reusable and not best_path.is_file():
        raise RuntimeError(f'Bank chưa hoàn chỉnh ({reason}) và best.pt đã xóa: không trích lại được')
    if not reusable:
        command = [sys.executable, '-u', '-m', 'tools.extract_embedding_bank', '--checkpoint', str(best_path),
                   '--output', str(bank_path), '--manifest-dir', str(PROTOCOL_ROOT), '--data-root', str(DATA_ROOT),
                   '--splits', *SPLITS, '--device', DEVICE, '--batch-size', str(BANK_BATCH_SIZE), '--axes', str(AXES_PATH),
                   '--landmarks-csv', str(LANDMARKS_CSV), '--source-name', name, '--progress-every', '512', '--overwrite']
        run_logged(command, LOGS / f'{name}_bank.log', cwd=TRAINING_ROOT)
        reusable, reason = fs.bank_status(bank_path, best_sha, need_flip=True)
        if not reusable:
            raise RuntimeError(f'Bank chưa hoàn chỉnh: {reason}')
    bank = load_bank(bank_path)
    rows = fs.source_option_rows({name: bank}, name)
    for row in rows:
        row['label'] = name + ' / ' + row['variant']
    print('\\n'.join(fs.table_lines(rows, 'label')))
    fs.update_registry(REGISTRY, name, {'kind': 'checkpoint', 'model_path': str(best_path), 'sha256': best_sha,
        'sha256_reference': str(report_path), 'epoch': bank['meta'].get('epoch'), 'bank': str(bank_path),
        'bank_sha256': sha256(bank_path), 'preprocess_version': bank['meta'].get('preprocess_version'),
        'preprocess_variant': bank['meta'].get('preprocess_variant'), 'flip_tta_arrays': True, 'family': RUN_ID})
    fs.write_json(REPORTS / f'06_{RUN_ID}_validation.json', {'split': 'validation', 'test_scored': False, 'rows': rows,
                                                            'run_report_selected_epoch': run_report.get('selected_epoch')})
    best_row = max(rows, key=lambda r: (r['cross_day_closed_set']['correct'], r['closed_set']['correct']))
    xd, cs = best_row['cross_day_closed_set'], best_row['closed_set']
    print(f"Tốt nhất ({best_row['variant']}): khác ngày {xd['correct']}/178, toàn bộ {cs['correct']}/215")
    print('MỤC TIÊU 95%:', 'ĐẠT' if xd['correct'] >= 170 and cs['correct'] >= 205 else
          f"chưa đạt (cần ≥170/178 và ≥205/215; M0 = 164/178)")
    print("Muốn đưa run này vào notebook 05: đặt TRAINED_SOURCES = ['M0_best', ..., '" + name + "'] trước khi ghi preregistration.")
'''


ABLATION_INTRO = '''# {key} — Ablation {run_id}: chỉ {branch}, cùng công thức C1

**Mục đích.** Kiểm tra lợi ích của việc kết hợp albedo + pháp tuyến trong C1 bằng cách huấn luyện **cùng công thức C1**
(ConvNeXt Small, triplet + SupCon, P8×K4 hai view, XBM 2048, căn chỉnh landmark, tăng cường bảo toàn vật lý, EMA,
25 epoch, seed 20261022) nhưng **chỉ dùng nhánh {branch}**. Ảnh vẫn được tiền xử lý và tăng cường đủ 6 kênh y hệt C1,
sau đó mới giữ lại 3 kênh {branch}; vì vậy khác biệt với C1 chỉ nằm ở phương thức đầu vào.

**So sánh.** C1 (albedo + pháp tuyến): 174/178 khác ngày, 211/215 toàn bộ trên validation. Chỉ validation; test niêm phong.

**Cách chạy.** Giữ `RUN_ID='{run_id}'`. Lần đầu `STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự resume).
Một nhánh nên nhanh và nhẹ hơn C1 (~1–1,5 giờ trên A100; checkpoint ~0,8 GB mỗi file). Có thể chạy song song với
notebook ablation còn lại trên phiên Colab khác (mỗi run ghi thư mục riêng).

**Đầu ra.** `DATN/final/runs/{run_dir}/`, bank `DATN/final/banks/{run_id}_best.npz`,
báo cáo `DATN/final/reports/06_{run_id}_validation.json`.
'''
C7_INTRO = """# {key} — {run_id}: C1 + che mắt/miệng + chuẩn hóa độ sáng albedo{seed_note}

**Mục đích.** Xử lý ba probe validation mà mọi mô hình tự huấn luyện đều sai (1032 mẫu đăng ký lè lưỡi;
2087 đăng ký đeo kính, probe rất tối; 2179 probe cười to). Công thức giữ nguyên C1 (ConvNeXt Small hai nhánh,
triplet + SupCon, P8×K4 hai view, XBM 2048, căn chỉnh landmark, tăng cường bảo toàn vật lý, EMA, 25 epoch) và thêm:

1. **Che vùng mắt** (xác suất 0,3): dải ngang qua hai mắt hoặc hai tròng kính tại vị trí mắt của khung đã căn chỉnh,
   mô phỏng kính và vùng mắt bị che. **Che vùng miệng** (xác suất 0,3) tại vị trí miệng trung vị của tập train,
   mô phỏng miệng mở, cười, lè lưỡi. Vùng che áp dụng trước biến đổi hình học nên di chuyển cùng khuôn mặt.
2. **Chuẩn hóa độ sáng albedo theo từng ảnh** (train, validation và suy luận): nhân albedo để trung vị vùng mặt
   bằng 0,3776 (trung vị của tập train). Độ sáng vùng mặt trong train chênh 2,86 lần giữa p5 và p95;
   probe 2087 (0,207) và mẫu đăng ký của nó (0,454) đều được đưa về 0,378.

**So sánh.** C1: 174/178 khác ngày, 211/215 toàn bộ (validation). Chỉ validation; test niêm phong.
Khác biệt 1–2 probe không có ý nghĩa thống kê; chạy cả seed A (C7) và seed B (C7B) để đối chiếu với C1/C1B.

**Cách chạy.** Giữ `RUN_ID='{run_id}'`. Lần đầu `STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự resume).
~2 giờ trên A100, ~3,2 GB trên Drive. C7 và C7B chạy song song được trên hai phiên Colab.

**Đầu ra.** `DATN/final/runs/{run_dir}/`, bank `DATN/final/banks/{run_id}_best.npz`,
báo cáo `DATN/final/reports/06_{run_id}_validation.json`.
"""
LOSS_INTRO = """# {key} — Ablation {run_id}: {title}

Thí nghiệm kiểm tra hai thay đổi so với C1: cách dùng người chỉ có một ảnh và hàm mất mát. Công thức còn lại giữ nguyên C1
(ConvNeXt Small hai nhánh, XBM 2048, căn chỉnh landmark, tăng cường bảo toàn vật lý, EMA, 25 epoch, seed 20261022). Chỉ
đánh giá trên validation; test được niêm phong.

**Người chỉ có một ảnh chỉ làm negative.** Trong tập train, 144/317 người chỉ có một phiên (6,1% số ảnh). C1 lặp ảnh của họ
với hai lần tăng cường để làm cặp positive. Ở cả bốn run dưới đây, ảnh của họ không lặp lại và không làm anchor, chỉ làm
negative cho người khác. Mỗi batch vẫn gồm 32 ảnh: 6 người × 4 ảnh lấy từ 173 người có ít nhất hai phiên, cộng 8 ảnh của 8 người
chỉ có một phiên.

| Run | Người một ảnh | Hàm mất mát | Notebook |
|---|---|---|---|
| C1 | Positive từ hai view | Triplet batch-hard (lề 0,2) + SupCon (nhiệt độ 0,1) | 06 |
| C1O | Chỉ negative | Triplet + SupCon như C1 | 15 |
| C1T | Chỉ negative | Chỉ triplet | 16 |
| C1S | Chỉ negative | Chỉ SupCon | 17 |
| C1P | Chỉ negative | Chỉ contrastive loss theo cặp | 18 |

C1 so với C1O cho biết tác động của quy tắc người một ảnh. C1O so với C1T, C1S và C1P cho biết tác động của hàm mất mát;
bốn run này dùng cùng seed và cùng thứ tự batch.

{detail}

**So sánh.** C1: 174/178 khác ngày và 211/215 toàn bộ trên validation v2, 174/178 khác ngày trên v3. Hai seed của C1 cho
kết quả bằng nhau trên v2, nên chênh lệch 1–2 probe không đủ để kết luận; McNemar được tính ở cuối notebook. C1 vẫn là mô
hình đã khóa, các run này không tham gia chọn mô hình.

**Cách chạy.** Giữ `RUN_ID='{run_id}'`. Lượt đầu `STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ
`last.pt`). Khoảng 2 giờ trên A100 và 3,2 GB trên Drive mỗi run khi đang train. Bốn notebook 15–18 chạy song song được
trên các phiên Colab khác nhau vì mỗi run ghi vào thư mục riêng.

**Dọn Drive.** Khi run xong và bank đã kiểm tra, `DELETE_LAST_AFTER = True` xóa `last.pt` (1,6 GB); `DELETE_BEST_AFTER = True`
xóa thêm `best.pt` (khi đó không trích lại bank được, nhưng chạy lại notebook vẫn dùng bank đã đăng ký và **không train lại**).
Với `PERMANENT_DELETE = True` tệp bị xóa vĩnh viễn qua Drive API, không vào Thùng rác (xóa thường trên Drive chỉ chuyển vào
Thùng rác và vẫn tính vào dung lượng). Với run đã xong như C1O, chạy lại notebook là đủ: train và bank được bỏ qua, chỉ dọn checkpoint.

**Đầu ra.** `DATN/final/runs/{run_dir}/`, bank `DATN/final/banks/{run_id}_best.npz`, báo cáo
`DATN/final/reports/06_{run_id}_validation.json`. Bảng so sánh chung `DATN/final/reports/15_loss_ablation_vs_C1.{{json,csv,md,png}}`
được ghi lại sau mỗi notebook và gồm mọi run đã có bank.
"""
LOSS_RUNS = ("C1O", "C1T", "C1S", "C1P")
CLEANUP = """# Free Drive space only once training is complete and this run's bank is verified.
removed = {}
if TRAINING_DONE and DELETE_LAST_AFTER:
    removed['last.pt'] = remove_checkpoint(last_path)
if TRAINING_DONE and DELETE_BEST_AFTER and best_path.is_file():
    if fs.bank_status(BANKS / f'{RUN_ID}_best.npz', best_sha, need_flip=True)[0]:
        removed['best.pt'] = remove_checkpoint(best_path)
print(removed or 'Không xóa gì (run chưa xong hoặc DELETE_* = False)')
"""
LOSS_REPORT = """BANK_DIR, REPORT_DIR, REFERENCE = BANKS, REPORTS, 'C1_best'
MODELS = ['C1_best', 'C1B_best'] + [f'{r}_best' for r in ('C1O', 'C1T', 'C1S', 'C1P') if (BANKS / f'{r}_best.npz').is_file()]
"""
LOSS_MCNEMAR = """# Exact McNemar on the cross-day probes of each protocol: every run against C1, and the loss runs against C1O.
for m in models:
    for baseline in (REFERENCE, 'C1O_best'):
        if m in (REFERENCE, baseline, 'C1B_best') or baseline not in models:
            continue
        for p in PROTOCOLS:
            mc = mcnemar(per_probe[(baseline, p, 'plain')], per_probe[(m, p, 'plain')])
            print(f"{m[:-5]} so với {baseline[:-5]}, {p}: {fmt(results[(m, p, 'plain')]['cross_day'])}; chỉ {baseline[:-5]} đúng "
                  f"{mc['ref_only_correct']}, chỉ {m[:-5]} đúng {mc['model_only_correct']}, p = {mc['p_exact']:.3f}")
"""
VARIANTS = [  # (notebook file, default RUN_ID, intro)
    (NOTEBOOK_NAME, "C1B", None),
    ("07_Ablation_C1A_Albedo_Only_Colab.ipynb", "C1A", ("07", "albedo")),
    ("08_Ablation_C1N_Normal_Only_Colab.ipynb", "C1N", ("08", "bản đồ pháp tuyến")),
    ("09_Train_C7_Occlusion_AlbedoNorm_Colab.ipynb", "C7", ("09", "")),
    ("10_Train_C7B_Occlusion_AlbedoNorm_SeedB_Colab.ipynb", "C7B", ("10", " (seed B)")),
]
LOSS_VARIANTS = [
    ("15_Ablation_C1O_Singles_Negative_Colab.ipynb", "C1O", ("15", "người một ảnh chỉ làm negative",
     "**Hàm mất mát của run này.** Triplet batch-hard + SupCon như C1. Đây là mốc so sánh của ba notebook 16–18, nên chạy trước.")),
    ("16_Ablation_C1T_Triplet_Only_Colab.ipynb", "C1T", ("16", "chỉ triplet, bỏ SupCon",
     "**Hàm mất mát của run này.** Triplet batch-hard như C1, lề 0,2 trên bình phương khoảng cách Euclid của embedding "
     "đơn vị. Đặt `supcon_weight = 0`.")),
    ("17_Ablation_C1S_SupCon_Only_Colab.ipynb", "C1S", ("17", "chỉ SupCon, bỏ triplet",
     "**Hàm mất mát của run này.** SupCon như C1, nhiệt độ 0,1. Đặt `triplet_weight = 0`.")),
    ("18_Ablation_C1P_Pairwise_Contrastive_Colab.ipynb", "C1P", ("18", "contrastive loss theo cặp",
     "**Hàm mất mát của run này.** Contrastive loss theo cặp trên cosine, dạng dùng trong bài báo XBM (Wang và cộng sự, "
     "2020), thay cho cả triplet và SupCon:\n\n"
     "$$L = \\\\frac{1}{|P_i|}\\\\sum_{j \\\\in P_i}(1 - s_{ij}) + \\\\frac{1}{|N_i^+|}\\\\sum_{j \\\\in N_i^+}(s_{ij} - \\\\lambda)$$\n\n"
     "với $P_i$ là các positive của anchor $i$, $N_i^+$ là các negative có $s_{ij} > \\\\lambda$, và ngưỡng $\\\\lambda = 0{,}5$ "
     "theo bài báo (tương ứng khoảng cách Euclid 1 trên embedding đơn vị). Ngưỡng này được cố định trước khi chạy, không tinh "
     "chỉnh trên validation. Lấy trung bình trên các negative còn active để 2048 khóa dễ trong XBM không làm loãng thành phần đẩy.")),
]


DUP_RUNS = ("C1TD", "C1SD", "C1PD")  # C1T/C1S/C1P with C1's single-session positives (augmented views)
DUP_PAIRS = {"C1TD": "C1T", "C1SD": "C1S", "C1PD": "C1P"}
DUP_INTRO = """# {key} — Ablation {run_id}: {title}, người một ảnh làm positive như C1

**Mục đích.** Notebook 16–18 đổi đồng thời hai thứ so với C1: hàm mất mát và cách dùng 144/317 người chỉ có một phiên
(ở đó họ chỉ làm negative). Run này giữ cách của C1 cho người một phiên: ảnh của họ được lặp trong batch với các lần tăng
cường khác nhau và làm positive cho nhau. Như vậy **{run_id} chỉ khác C1 ở hàm mất mát**, và chỉ khác {old} ở cách dùng
người một phiên.

| Run | Người một ảnh | Hàm mất mát | Notebook | Kết quả |
|---|---|---|---|---|
| C1 | Positive từ các view tăng cường | Triplet + SupCon | 06 | đã có |
| C1O / C1T / C1S / C1P | Chỉ negative | Triplet + SupCon / triplet / SupCon / theo cặp | 15–18 | đã có, **giữ nguyên** |
| C1TD | Positive như C1 | Chỉ triplet | 20 | |
| C1SD | Positive như C1 | Chỉ SupCon | 21 | |
| C1PD | Positive như C1 | Chỉ contrastive loss theo cặp (ngưỡng cosine 0,5) | 22 | |

Bản tương ứng của C1O (triplet + SupCon, người một ảnh làm positive) chính là C1, nên không chạy lại. Batch giống hệt C1
(P8×K4 ưu tiên khác ngày, cùng seed 20261022, cùng thứ tự batch); phần còn lại của công thức cũng giữ nguyên.

{detail}

**Kết quả cũ được giữ.** Run, bank và báo cáo của C1O/C1T/C1S/C1P (`15_loss_ablation_vs_C1.*`) không bị ghi đè. Run này ghi
vào thư mục riêng `DATN/final/runs/{run_dir}/`, bank `DATN/final/banks/{run_id}_best.npz`. Bảng so sánh mới
`DATN/final/reports/20_loss_ablation_singles_positive.{{json,csv,md,png}}` gồm C1, C1B, bốn run cũ và các run mới đã có bank;
McNemar so mỗi run mới với C1 và với run cũ cùng hàm mất mát. Validation 2 (mọi tổ hợp gallery/probe) ghi vào
`DATN/final/reports/20_loss_ablation_validation_allpairs/`.

**Chọn mô hình.** C1 vẫn là mô hình đã khóa; các run này chỉ là ablation. Chỉ validation; test niêm phong.

**Cách chạy.** Giữ `RUN_ID='{run_id}'`. Lượt đầu `STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ
`last.pt`). Khoảng 2 giờ trên A100 và 3,2 GB trên Drive khi đang train; ba notebook 20–22 chạy song song được trên các phiên
Colab khác nhau. Kiểm tra dung lượng Drive trước. `DELETE_LAST_AFTER = True` xóa `last.pt` sau khi bank đã kiểm tra;
đặt `False` nếu muốn giữ epoch cuối.
"""
DUP_DETAIL = {
    "C1TD": "**Hàm mất mát.** Triplet batch-hard như C1, lề 0,2 trên bình phương khoảng cách Euclid. `supcon_weight = 0`.",
    "C1SD": "**Hàm mất mát.** SupCon như C1, nhiệt độ 0,1. `triplet_weight = 0`.",
    "C1PD": ("**Hàm mất mát.** Contrastive loss theo cặp trên cosine như notebook 18 (bài báo XBM, Wang và cộng sự, 2020), "
             "ngưỡng $\\\\lambda = 0{,}5$ cố định trước, thay cho cả triplet và SupCon."),
}
DUP_REPORT = """BANK_DIR, REPORT_DIR, REFERENCE = BANKS, REPORTS, 'C1_best'
LOSS_ORDER = ('C1O', 'C1T', 'C1S', 'C1P', 'C1TD', 'C1SD', 'C1PD')
MODELS = ['C1_best', 'C1B_best'] + [f'{r}_best' for r in LOSS_ORDER if (BANKS / f'{r}_best.npz').is_file()]
"""
DUP_MCNEMAR = """# Exact McNemar on the cross-day probes: each new run against C1 (loss effect) and against the old run with the same
# loss (effect of using single-session identities as positives).
PAIRS = {'C1TD_best': 'C1T_best', 'C1SD_best': 'C1S_best', 'C1PD_best': 'C1P_best'}
for m, old in PAIRS.items():
    if m not in models:
        continue
    for baseline in (REFERENCE, old):
        if baseline not in models:
            continue
        for p in PROTOCOLS:
            mc = mcnemar(per_probe[(baseline, p, 'plain')], per_probe[(m, p, 'plain')])
            print(f"{m[:-5]} so với {baseline[:-5]}, {p}: {fmt(results[(m, p, 'plain')]['cross_day'])} so với "
                  f"{fmt(results[(baseline, p, 'plain')]['cross_day'])}; chỉ {baseline[:-5]} đúng {mc['ref_only_correct']}, "
                  f"chỉ {m[:-5]} đúng {mc['model_only_correct']}, p = {mc['p_exact']:.3f}")
"""
DUP_ALLPAIRS = """# Validation 2: every gallery/probe assignment of the 35 validation identities (same 250 sessions as v2; test unread).
from faceid.runtime import run_logged
if not TRAINING_DONE:
    print('Run chưa xong.')
else:
    models_2 = [m for m in ['C1_best', 'C1B_best'] + [f'{r}_best' for r in LOSS_ORDER] if (BANKS / f'{m}.npz').is_file()]
    allpairs_dir = REPORTS / '20_loss_ablation_validation_allpairs'
    run_logged([sys.executable, '-u', '-m', 'tools.allpairs_validation', '--final-root', str(FINAL_ROOT),
                '--models', *models_2, '--out', str(allpairs_dir), '--quiet-table'], LOGS / f'{RUN_ID}_allpairs.log', cwd=TRAINING_ROOT)
    table = (allpairs_dir / 'validation_allpairs_table.md').read_text(encoding='utf-8')
    try:
        from IPython.display import Markdown, display
        display(Markdown('Validation 2, probe khác ngày (2116 trial). TB = Rank-1 trung bình trên mọi tổ hợp gallery.\\n\\n' + table))
    except ImportError:
        print(table)
"""
DUP_VARIANTS = [
    ("20_Ablation_C1TD_Triplet_Only_SinglesPositive_Colab.ipynb", "C1TD", ("20", "chỉ triplet")),
    ("21_Ablation_C1SD_SupCon_Only_SinglesPositive_Colab.ipynb", "C1SD", ("21", "chỉ SupCon")),
    ("22_Ablation_C1PD_Pairwise_SinglesPositive_Colab.ipynb", "C1PD", ("22", "contrastive loss theo cặp")),
]


def dup_comparison_cells() -> list[str]:
    from tools import build_validation_report_notebook as v11
    protocols = v11.build().cells[2].source
    compare = "\n".join([DUP_REPORT, v11.LOAD, v11.METRICS, v11.RUN, v11.TABLE, v11.SEEDS, DUP_MCNEMAR,
                         v11.PLOT.replace("11_validation_all_models", "20_loss_ablation_singles_positive"),
                         v11.SAVE.replace("11_validation_all_models", "20_loss_ablation_singles_positive")])
    return [protocols, compare, DUP_ALLPAIRS]


FR_RUNS = ("FRC",)
FR_ONNX_DRIVE = "Path('/content/drive/MyDrive/DATN/final/fr_models/w600k_r50.onnx')"
FR_ONNX_SHA256 = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
FR_INTRO = """# 19 — FRC: mô hình FR hai nhánh (normal + albedo) huấn luyện theo công thức C1

**Câu hỏi.** Notebook 14 fine-tune FR (InsightFace ArcFace `w600k_r50`) trên **một** phương thức mỗi lần. Run này đặt
FR vào đúng vị trí của ConvNeXt trong C1: **hai nhánh FR** (một nhánh normal, một nhánh albedo, cả hai khởi tạo từ
`w600k_r50`), ghép đặc trưng 512 + 512 rồi chiếu xuống embedding 256 chiều (Linear + LayerNorm) như C1.

| | C1 | FRC |
|---|---|---|
| Backbone mỗi nhánh | ConvNeXt Small (ImageNet) | ResNet-50 FR `w600k_r50` (huấn luyện sẵn trên khuôn mặt) |
| Đầu vào | căn theo tâm mắt, 224×224, albedo màu | khung ArcFace 5 điểm 112×112 như notebook 02/14, albedo xám chia phân vị 99 |
| Hàm mất mát, batch, XBM | Triplet batch-hard (lề 0,2) + SupCon (0,1), P8×K4 ưu tiên khác ngày, XBM 2048 từ epoch 3 | giống C1 |
| Tối ưu | đóng băng backbone 2 epoch, warmup 1 epoch, LR backbone 3e-5 / đầu 3e-4, EMA 0,999, 25 epoch, seed 20261022 | giống C1 |
| Tăng cường | bảo toàn vật lý, dịch 8 px ở 224 | giống C1, dịch 4 px ở 112 (cùng tỉ lệ khuôn mặt) |
| Chọn checkpoint | Rank-1 khác ngày validation v2 /178, hòa thì epoch sớm hơn | giống C1 |

BatchNorm của FR giữ thống kê gốc (như notebook 14). Ô kiểm tra trước khi train xác nhận từng nhánh ở epoch 0 cho kết quả
như FR gốc, và nhánh albedo cho cùng embedding với bank FR của notebook 02.

**Lưu ý về chọn checkpoint.** FR gốc đã đạt 178/178 trên validation v2, nên nhiều epoch có thể cùng đạt 178/178 và quy tắc
của C1 sẽ chọn epoch **sớm nhất** trong số đó (có thể là epoch 1–2, khi backbone còn đóng băng và chỉ lớp chiếu được học).
Quy tắc được giữ nguyên để FRC so sánh được với C1. Ô cuối đánh giá thêm trên **validation 2** (mọi tổ hợp gallery/probe
của 35 người validation), nơi C1 chỉ đạt khoảng 94% nên khác biệt hiện rõ hơn.

**Chỉ validation.** Test được niêm phong (`monitor_test = false`); bank có mảng test nhưng không chấm.

**Cách chạy.** Giữ `RUN_ID='FRC'`. Lượt đầu `STOP_AFTER_EPOCHS=1` để kiểm tra VRAM và tốc độ, sau đó `None` và chạy lại toàn bộ
(tự tiếp tục từ `last.pt`). Cần `w600k_r50.onnx` ở `DATN/final/fr_models/` (đã có từ notebook 02; SHA256 được kiểm tra).
`best.pt` khoảng 0,7 GB, `last.pt` khoảng 1,4 GB; với `DELETE_LAST_AFTER = True`, `last.pt` bị xóa sau khi bank đã kiểm tra.
Kiểm tra dung lượng Drive trước khi chạy (Drive đầy từng làm hỏng run C1/C6).

**Đầu ra.** `DATN/final/runs/FRC_fr_r50_dualbranch_contrastive_arcface112/`, bank `DATN/final/banks/FRC_best.npz`,
báo cáo `DATN/final/reports/06_FRC_validation.json` và `DATN/final/reports/19_FRC_validation_allpairs/`.
"""
FR_CONFIG = """# FR backbone: the ONNX file is both the graph and the pretrained weights (checked against notebook 02's SHA256).
if config.get('fr_onnx_path'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx'], check=True)
    if not Path(FR_ONNX).is_file():
        raise FileNotFoundError(f'{RUN_ID} cần {FR_ONNX} (w600k_r50.onnx của notebook 02)')
    if sha256(FR_ONNX) != FR_ONNX_SHA256:
        raise ValueError(f'{FR_ONNX} khác SHA256 của w600k_r50 đã dùng ở notebook 02/14')
    config['fr_onnx_path'] = str(FR_ONNX)
"""
FR_CHECK = """# Epoch 0 check: each FR branch alone must reproduce zero-shot FR on validation v2 (albedo = notebook 02's bank).
import numpy as np
import torch
from faceid.data import FaceDataset, dataset_options
from faceid.models import build_model
from faceid.train import load_config
run_config = load_config(CONFIG_PATH)
options = dataset_options(run_config)
gallery_set = FaceDataset(run_config['validation_gallery_manifest'], DATA_ROOT, 112, 'normal_albedo', **options)
probe_set = FaceDataset(run_config['validation_probe_manifest'], DATA_ROOT, 112, 'normal_albedo', **options)
print({'gallery': gallery_set.alignment_summary, 'probe': probe_set.alignment_summary})
check_model = build_model(run_config, 2).to(DEVICE).eval()

@torch.inference_mode()
def branch_embeddings(dataset, branch):
    out = []
    for start in range(0, len(dataset), 32):
        x = torch.stack([dataset[i][0] for i in range(start, min(start + 32, len(dataset)))]).to(DEVICE)
        x = x[:, :3] if branch == 'normal' else x[:, 3:]
        out.append(torch.nn.functional.normalize(check_model.backbones[branch](x).float(), dim=1).cpu().numpy())
    return np.concatenate(out)

gallery_dates = {r['id']: r['capture_date'] for r in gallery_set.rows}
cross = np.array([r['capture_date'] != gallery_dates[r['id']] for r in probe_set.rows])
truth = np.array([r['id'] for r in probe_set.rows])
EPOCH0 = {}
for branch in ('albedo', 'normal'):
    g, q = branch_embeddings(gallery_set, branch), branch_embeddings(probe_set, branch)
    correct = np.array([r['id'] for r in gallery_set.rows])[np.argmax(q @ g.T, 1)] == truth
    EPOCH0[branch] = g
    print(f'epoch 0, chỉ nhánh {branch}: khác ngày {correct[cross].sum()}/{cross.sum()}, toàn bộ {correct.sum()}/{len(correct)}')
fr_bank = BANKS / 'fr_w600k_r50.npz'
if fr_bank.is_file():
    with np.load(fr_bank) as z:
        reference = {(str(i), str(s)): e for i, s, e in zip(z['validation_gallery_ids'], z['validation_gallery_sessions'],
                                                           z['validation_gallery_emb'])}
    agreement = min(float(e @ reference[(r['id'], r['session'])]) for e, r in zip(EPOCH0['albedo'], gallery_set.rows))
    print('cos nhỏ nhất giữa nhánh albedo và bank FR gốc:', round(agreement, 4))
    if agreement < 0.99:
        raise ValueError('Nhánh albedo khác FR gốc: kiểm tra tiền xử lý arcface112_v1 trước khi train')
del check_model; torch.cuda.empty_cache()
"""
FR_ALLPAIRS = """# Validation 2: every gallery/probe assignment of the 35 validation identities (same 250 sessions as v2; test unread).
# Strict = correct for every choice of the other identities' gallery sessions; mean = exact average over all choices.
from faceid.runtime import run_logged
if not TRAINING_DONE:
    print('Run chưa xong.')
else:
    models = [m for m in ('C1_best', 'C1B_best', 'C7B_best', f'{RUN_ID}_best') if (BANKS / f'{m}.npz').is_file()]
    allpairs_dir = REPORTS / f'19_{RUN_ID}_validation_allpairs'
    run_logged([sys.executable, '-u', '-m', 'tools.allpairs_validation', '--final-root', str(FINAL_ROOT),
                '--models', *models, '--out', str(allpairs_dir), '--quiet-table'], LOGS / f'{RUN_ID}_allpairs.log', cwd=TRAINING_ROOT)
    table = (allpairs_dir / 'validation_allpairs_table.md').read_text(encoding='utf-8')
    try:
        from IPython.display import Markdown, display
        display(Markdown('Validation 2, probe khác ngày (2116 trial). TB = Rank-1 trung bình trên mọi tổ hợp gallery.\\n\\n' + table))
    except ImportError:
        print(table)
"""
FR_VARIANTS = [("19_Train_FRC_FR_DualBranch_Colab.ipynb", "FRC", ("19",))]

PRETRAIN_RUNS = ("C1P2D", "C1P2DA")
BACKBONE_INIT_DRIVE = "Path('/content/drive/MyDrive/DATN/final/pretrain/digiface_convnext_small/backbone_init.pt')"
PRETRAIN_INTRO = """# 26 — C1P2D / C1P2DA: công thức C1, khởi tạo backbone từ DigiFace-1M (bước A)

**Câu hỏi.** C1 khởi tạo ConvNeXt Small từ ImageNet rồi học nhận dạng mặt chỉ từ 317 người của Photoface. Nếu backbone
đã được tiền huấn luyện nhận dạng mặt trên ảnh 2D (notebook 25: DigiFace-1M, ảnh xám căn theo đúng khung C1, ArcFace),
C1 có tốt hơn không?

| Run | Nhánh pháp tuyến | Nhánh albedo | Còn lại |
|---|---|---|---|
| C1 | ImageNet | ImageNet | — |
| **C1P2D** | DigiFace | DigiFace | giống hệt C1 |
| **C1P2DA** | ImageNet | DigiFace | giống hệt C1 |

Hai run chỉ khác C1 ở **trọng số khởi tạo backbone** (lớp chiếu và mọi siêu tham số giữ nguyên: triplet + SupCon,
P8×K4, XBM 2048, đóng băng backbone 2 epoch, EMA, 25 epoch, seed 20261022, chọn epoch theo v2 khác ngày). C1P2DA tách
được tác dụng lên nhánh albedo (cùng miền với ảnh tiền huấn luyện) khỏi tác dụng lên nhánh pháp tuyến (khác miền).

**Đầu vào.** `backbone_init.pt` của notebook 25 (`DATN/final/pretrain/digiface_convnext_small/`); SHA256 phải khớp
`pretrain_report.json` bên cạnh và được ghim vào checkpoint của run.

**Chỉ validation.** Test niêm phong (`monitor_test = false`). Ô cuối chấm **validation 2** (mọi tổ hợp gallery/probe),
nơi C1 đạt 94,29%. Muốn đo độ bền khi ảnh mờ: chạy notebook 24 với `C1_CHECKPOINT` trỏ tới `best.pt` của run này.

**Cách chạy.** `RUN_ID='C1P2D'` trước. Lượt đầu `STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ
`last.pt`). Khoảng 2 giờ trên A100, 3,2 GB trên Drive khi đang train. Sau đó có thể chạy `RUN_ID='C1P2DA'`.

**Đầu ra.** `DATN/final/runs/<run>/`, bank `DATN/final/banks/<RUN_ID>_best.npz`, báo cáo
`DATN/final/reports/06_<RUN_ID>_validation.json` và `DATN/final/reports/26_digiface_init_validation_allpairs/`.
"""
PRETRAIN_CONFIG = """# Face-pretrained backbone (notebook 25); its SHA256 is pinned in the run's checkpoints (backbone_init_sha256).
if config.get('backbone_init_branches'):
    init_path = Path(BACKBONE_INIT)
    if not init_path.is_file():
        raise FileNotFoundError(f'{RUN_ID} cần backbone_init.pt của notebook 25: {init_path}')
    pretrain_report = json.loads((init_path.parent / 'pretrain_report.json').read_text(encoding='utf-8'))
    if not pretrain_report.get('complete') or pretrain_report.get('backbone_init_sha256') != sha256(init_path):
        raise ValueError('backbone_init.pt không khớp pretrain_report.json (chưa xong hoặc đã bị thay)')
    config['backbone_init_path'] = str(init_path)
    final_epoch = pretrain_report['history'][-1]
    print({'backbone_init': str(init_path), 'sha256': pretrain_report['backbone_init_sha256'][:16],
           'branches': config['backbone_init_branches'], 'pretrain_identities': pretrain_report['train_identities'],
           'pretrain_epochs': pretrain_report['epochs_completed'],
           'photoface_zero_shot_final': final_epoch.get('photoface_zero_shot')})
"""
PRETRAIN_ALLPAIRS = FR_ALLPAIRS.replace(
    "('C1_best', 'C1B_best', 'C7B_best', f'{RUN_ID}_best')", "('C1_best', 'C1B_best', 'C1P2D_best', 'C1P2DA_best')").replace(
    "f'19_{RUN_ID}_validation_allpairs'", "'26_digiface_init_validation_allpairs'")
PRETRAIN_VARIANTS = [("26_Train_C1P2D_DigiFace_Init_Colab.ipynb", "C1P2D", ("26",))]

V4_RUNS = ("C1V4",)
V4_INTRO = """# 28 — C1V4: huấn luyện lại C1 trên protocol v4 (validation 100 người, không có test)

**Vì sao.** Theo hướng dẫn của thầy, bỏ tập test riêng: 68 người test cũ được gộp lại vào nhóm train, và **validation
được mở rộng từ 35 lên 100 người** để kết quả đáng tin hơn. Protocol v4 (`artifacts/experiments/protocol_v4_val100`,
seed 20261203, chỉ dùng metadata):

| | Protocol v2 (cũ) | Protocol v4 (mới) |
|---|---|---|
| Train | 317 người / 2371 phiên | **320 người / 2244 phiên** |
| Validation | 35 người, 215 probe (178 khác ngày) | **100 người**, 633 probe (**511 khác ngày**, 95 người) |
| Test | 68 người | **không có** (gộp vào train) |

35 người validation cũ giữ nguyên dòng và vai trò gallery/probe. 65 người mới (42 từ test cũ, 23 từ train cũ) được chọn
để có **nhiều probe nhất**: trong số người có 2–15 phiên ở ≥ 2 ngày, lấy người nhiều phiên nhất (người giàu dữ liệu hơn
và người một phiên ở lại train); những người hòa ở ranh giới (4 phiên) được chọn để phân bố metadata của cả 100 người
gần với toàn bộ dữ liệu nhất, và train vẫn giữ đủ mọi giá trị thuộc tính. Gallery của người mới theo quy tắc của Trần Ngọc
Minh (sắp xếp ổn định theo Pose, Emotion; phiên đầu là gallery), quy tắc này tái tạo đúng 68 gallery test cũ; mọi phiên
còn lại là probe. Vì C1 cũ đã học trên 23 người nay thuộc validation, **phải train lại** trên train v4.

**Công thức.** Giữ nguyên C1, chỉ đổi manifest: ConvNeXt Small hai nhánh, triplet batch-hard + SupCon, P8×K4 hai view,
XBM 2048, căn chỉnh landmark, tăng cường bảo toàn vật lý, EMA, 25 epoch × 149 batch, seed 20261022, chọn epoch theo
Rank-1 khác ngày trên validation (nay là /511, hòa thì epoch sớm hơn). Không dùng dữ liệu Marigold hay DigiFace.

**Chạy trên tài khoản Colab khác.** Notebook đọc dữ liệu ở `MyDrive/cloud` (6 data shard + `bundle_inventory.json`) và
ghi kết quả vào `MyDrive/DATN/final`. Trên tài khoản khác: chia sẻ thư mục `cloud` cho tài khoản đó rồi *Add shortcut to
Drive* vào `My Drive` (hoặc sửa `CLOUD_FILES`). Cần ~3,2 GB trống trên Drive của tài khoản chạy.

**Cách chạy.** Lượt đầu `STOP_AFTER_EPOCHS=1` (kiểm tra VRAM/tốc độ), sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ
`last.pt`). Khoảng 2,5–3 giờ trên T4/L4 (validation lớn gấp ba nên mỗi epoch chấm lâu hơn).

**Đầu ra.** `DATN/final/runs/C1V4_small_contrastive_align_protocol_v4/`, bank `DATN/final/banks/C1V4_best.npz`
(train + validation), báo cáo `DATN/final/reports/06_C1V4_validation.json` và `DATN/final/reports/28_C1V4_subsets.json`
(tách 35 người cũ / 65 người mới).
"""
V4_PROTOCOL = """# Protocol v4 (advisor, 2026-12-03): no test; validation 100 IDs (35 v2 + 65 new, most probes), train 320 IDs.
# Every v4 row must be a v2 row with the same NPY hashes (so the protocol-v2 data check above covers v4 too),
# and the 35 v2 validation IDs keep their rows and gallery/probe roles.
V2_PROTOCOL_ROOT, V2_SPLITS = PROTOCOL_ROOT, SPLITS
PROTOCOL_ROOT = RUNTIME_ROOT / 'artifacts/experiments/protocol_v4_val100'
SPLITS = ('train', 'validation_gallery', 'validation_probe')  # no test split in protocol v4
if sha256(PROTOCOL_ROOT / 'summary.json') != PROTOCOL_V4_SUMMARY_SHA256:
    raise ValueError('Protocol v4 summary khác bản đã ghim; mở lại notebook đã đồng bộ.')
protocol_v4 = json.loads((PROTOCOL_ROOT / 'summary.json').read_text(encoding='utf-8'))
for name, expected in protocol_v4['manifest_sha256'].items():
    if sha256(PROTOCOL_ROOT / name) != expected:
        raise ValueError(f'Protocol v4 manifest changed: {name}')

def manifest_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

v2_rows = {(r['id'], r['session']): (r['normal_sha256'], r['albedo_sha256'])
           for split in V2_SPLITS for r in manifest_rows(V2_PROTOCOL_ROOT / f'{split}.csv')}
v4_split_rows = {split: manifest_rows(PROTOCOL_ROOT / f'{split}.csv') for split in SPLITS}
v4_rows = {(r['id'], r['session']): (r['normal_sha256'], r['albedo_sha256']) for rows in v4_split_rows.values() for r in rows}
if v4_rows != v2_rows or sum(map(len, v4_split_rows.values())) != len(v4_rows):
    raise ValueError('Protocol v4 phải dùng đúng mỗi phiên (và NPY) của protocol v2 một lần')
ids = {split: {r['id'] for r in rows} for split, rows in v4_split_rows.items()}
if ids['train'] & (ids['validation_gallery'] | ids['validation_probe']):
    raise ValueError('Train và validation v4 phải rời nhau theo người')
OLD_VALIDATION_IDS = set(protocol_v4['identity_partition']['validation_v2'])
for split in ('validation_gallery', 'validation_probe'):
    old = sorted((r['id'], r['session']) for r in manifest_rows(V2_PROTOCOL_ROOT / f'{split}.csv'))
    kept = sorted((r['id'], r['session']) for r in v4_split_rows[split] if r['id'] in OLD_VALIDATION_IDS)
    if old != kept:
        raise ValueError(f'35 người validation cũ phải giữ nguyên vai trò: {split}')
MANIFESTS = {split: PROTOCOL_ROOT / f'{split}.csv' for split in SPLITS}
print({split: f"{len(ids[split])} người / {len(rows)} phiên" for split, rows in v4_split_rows.items()})
"""
V4_SUBSETS = """# Validation v4 split into the 35 v2 identities (comparable with C1's 174/178 on v2) and the 65 new ones.
# Each subset is scored as its own closed set (gallery = that subset's identities only); plain embeddings.
import numpy as np
if not TRAINING_DONE:
    print('Run chưa xong.')
else:
    bank = load_bank(BANKS / f'{RUN_ID}_best.npz')
    gallery, probe = bank['splits']['validation_gallery'], bank['splits']['validation_probe']

    def subset_rank1(keep):
        g = [i for i, identity in enumerate(gallery['ids']) if keep(identity)]
        q = [i for i, identity in enumerate(probe['ids']) if keep(identity)]
        g_ids = np.array([gallery['ids'][i] for i in g])
        g_date = {gallery['ids'][i]: gallery['dates'][i] for i in g}
        scores = probe['emb'][q] @ gallery['emb'][g].T
        hit = g_ids[np.argmax(scores, 1)] == np.array([probe['ids'][i] for i in q])
        cross = np.array([probe['dates'][i] != g_date[probe['ids'][i]] for i in q])
        return {'identities': len(g), 'cross_day': f'{int(hit[cross].sum())}/{int(cross.sum())}',
                'cross_day_rank1': round(float(hit[cross].mean()), 4), 'all_probes': f'{int(hit.sum())}/{len(hit)}'}

    subsets = {'all_100': subset_rank1(lambda i: True),
               'old_35 (so được với C1 = 174/178 trên v2)': subset_rank1(lambda i: i in OLD_VALIDATION_IDS),
               'new_65': subset_rank1(lambda i: i not in OLD_VALIDATION_IDS)}
    fs.write_json(REPORTS / f'28_{RUN_ID}_subsets.json', {'split': 'validation', 'protocol': protocol_v4['protocol_version'],
                                                          'subsets': subsets, 'variant': 'plain'})
    for name, row in subsets.items():
        print(f"{name}: khác ngày {row['cross_day']} ({row['cross_day_rank1']:.2%}), toàn bộ {row['all_probes']}")
"""
V4_VARIANTS = [("28_Train_C1V4_Protocol_v4_Val100_Colab.ipynb", "C1V4", ("28",))]

V4E_INTRO = """# 29 — C1V4E: C1V4 + đầu đối kháng biểu cảm (gradient reversal)

**Vì sao.** Phân tích validation v2 (báo cáo, mục "Đường CMC, ROC và lỗi theo thuộc tính") cho thấy embedding C1 vẫn còn
thông tin **biểu cảm**, dù đây là thuộc tính đổi theo phiên chứ không phải theo người. Một bộ phân loại tuyến tính đoán
đúng 76,3% (cân bằng) trên người chưa thấy. 3/4 probe khác ngày bị C1 nhận sai có biểu cảm khác ảnh đăng ký: probe 2179
đang cười bị nhận thành 1044, người có ảnh đăng ký cũng đang cười. Ý tưởng lấy từ đồ án của Trần Ngọc Minh (đầu thuộc
tính đối kháng qua lớp đảo gradient), nhưng **chỉ áp dụng cho biểu cảm**. Giới tính, kính và râu là thông tin của chính
người đó nên không bị loại bỏ.

**Công thức.** Giữ nguyên C1V4 (cùng protocol v4, seed, sampler, loss, 25 epoch). Thêm một đầu MLP 512→128→2 đoán
`Emotion` (nhãn metadata, `artifacts/final_selection/attribute_labels.csv`) từ embedding qua **lớp đảo gradient**:
- đầu học đọc biểu cảm (cross-entropy cân bằng lớp, trọng số 1,0);
- encoder nhận gradient ngược dấu nên học xóa biểu cảm, với hệ số tăng dần theo lịch DANN từ 0 lên 0,5.

Đầu này chỉ dùng khi train; embedding, bank và mọi phép chấm không dùng nó. Mọi module khác khởi tạo giống hệt C1V4.
Chọn epoch như C1V4 (Rank-1 khác ngày trên 511 probe). Cài đặt (trọng số 1,0, hệ số tối đa 0,5) được cố định trước
khi chạy và chỉ chạy một lần.

**Mốc so sánh.** C1V4 (notebook 28) trên cùng validation. **Chạy notebook này trên tài khoản Drive có bank
`DATN/final/banks/C1V4_best.npz`** để ô cuối so sánh được: Rank-1, kiểm định McNemar chính xác trên từng probe, lỗi theo
biểu cảm giống/khác ảnh đăng ký, và mức biểu cảm còn đọc được từ embedding.

**Cách chạy.** Lượt đầu `STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ `last.pt`). Khoảng
3 giờ trên T4/L4 (C1V4: ~7 phút/epoch). Nếu đơn vị điện toán sắp hết, đặt `STOP_AFTER_EPOCHS` nhỏ (vd. 5) để notebook tự
dừng và Drive kịp tải checkpoint lên.

**Dung lượng Drive.** Run cần ~3,2 GB (`last.pt` + `best.pt`), nhưng mỗi lần ghi đè checkpoint, Drive mount của Colab để
bản cũ lại ở gốc My Drive (khoảng 3,2 GB mỗi epoch; NB28 sinh ~30 GB như vậy). Với `CLEAN_ROOT_ORPHANS = True`, notebook
xin quyền Drive API một lần (chấp nhận trước khi rời máy) và một luồng chạy song song xóa vĩnh viễn các bản đó trong lúc
train. Nên còn ≥ 15 GB trống phòng khi Drive tải chậm. Sau lượt chạy, gốc My Drive không được còn `last (n).pt`/`best (n).pt`.

**Đầu ra.** `DATN/final/runs/C1V4E_small_contrastive_align_protocol_v4_emotion_adversary/`, bank
`DATN/final/banks/C1V4E_best.npz`, báo cáo `DATN/final/reports/06_C1V4E_validation.json`, `29_C1V4E_subsets.json` và
`29_C1V4E_vs_C1V4.json`.
"""
V4E_COMPARE = """# C1V4E vs C1V4 on the same validation v4 (plain embeddings): cross-day Rank-1, exact McNemar on paired probes,
# Rank-1 errors split by expression match with the enrolled image, and how much expression the embedding still encodes.
import math
from tools import report_retrieval as rr
if not TRAINING_DONE:
    print('Run chưa xong.')
else:
    with (FINAL_ASSETS / 'attribute_labels.csv').open(encoding='utf-8', newline='') as stream:
        session_labels = {(r['id'], r['session']): r for r in csv.DictReader(stream)}
    compared = {'C1V4': BANKS / 'C1V4_best.npz', RUN_ID: BANKS / f'{RUN_ID}_best.npz'}
    if not compared['C1V4'].is_file():
        print('Chưa có C1V4_best.npz trên Drive này: chạy notebook 28 trên cùng tài khoản rồi chạy lại ô này.')
    rows, correct = {}, {}
    for name, path in compared.items():
        if not path.is_file():
            continue
        gallery, probe = (rr.load_split(path, split) for split in rr.EVAL_SPLITS)
        for split, record in zip(rr.EVAL_SPLITS, (gallery, probe)):
            rr.check_against_manifest(record, manifest_rows(MANIFESTS[split]), f'{name}/{split}')
        scored = rr.score_model(gallery, probe)
        attributes = rr.attribute_analysis(rr.load_split(path, 'train'), gallery, probe, session_labels, scored,
                                           attributes=('Emotion', 'Pose'))
        cross = [r for r in scored['retrieval'] if r['cross_day']]
        correct[name] = {(r['id'], r['session']): r['top'][0]['id'] == r['id'] for r in cross}
        v = scored['verification']
        rows[name] = {'cross_day': f"{sum(correct[name].values())}/{len(cross)}",
                      'cross_day_rank1': sum(correct[name].values()) / len(cross),
                      'closed_set_rank1': scored['closed_set']['rank1'], 'auc': v['auc'], 'eer': v['eer_interpolated'],
                      'tar_at_far_1pct': v['tar_at_far']['0.01']['tar'], 'attributes': attributes}
    for name, row in rows.items():
        e = row['attributes']['Emotion']
        print(f"{name}: khác ngày {row['cross_day']} ({row['cross_day_rank1']:.2%}), toàn bộ {row['closed_set_rank1']:.2%}, "
              f"EER {row['eer']:.2%}, TAR@FAR1% {row['tar_at_far_1pct']:.1%} | biểu cảm đọc được {e['balanced_accuracy']:.1%} "
              f"| lỗi Rank-1 khi biểu cảm giống/khác ảnh đăng ký: {e['same_rank1_errors']}/{e['same_probes']} và "
              f"{e['different_rank1_errors']}/{e['different_probes']}")
    mcnemar = None
    if len(correct) == 2:
        base, new = correct['C1V4'], correct[RUN_ID]
        only_base = sum(base[k] and not new[k] for k in base)
        only_new = sum(new[k] and not base[k] for k in base)
        n = only_base + only_new
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_base, only_new) + 1)) / 2 ** n) if n else 1.0
        mcnemar = {'only_C1V4_correct': only_base, f'only_{RUN_ID}_correct': only_new, 'exact_two_sided_p': p}
        print(f"McNemar chính xác (probe khác ngày): chỉ C1V4 đúng {only_base}, chỉ {RUN_ID} đúng {only_new}, p = {p:.3f}")
    fs.write_json(REPORTS / f'29_{RUN_ID}_vs_C1V4.json', {'split': 'validation', 'protocol': protocol_v4['protocol_version'],
                                                         'variant': 'plain', 'models': rows, 'mcnemar_cross_day': mcnemar})
"""
V4E_VARIANTS = [("29_Train_C1V4E_Emotion_Adversary_Protocol_v4_Colab.ipynb", "C1V4E", ("29",))]
V4R_RUNS = ("C1V4R2", "C1V4R1", "C1V4R2B")  # R2 first (main run), R1 = its ablation, R2B = second ensemble member
V4R_INTRO = """# 30 — C1V4R: chống lệch giữa hai đợt chụp (R1, R2) và ensemble hai seed (R3)

**Vì sao.** Phân tích lỗi C1V4 (448/511 = 87,67% khác ngày, `drive_results_20261203/reports/v4_crossday_errors.md`):
Photoface có **hai đợt chụp** (đợt 1: 12/2007–6/2008, đợt 2: 6/2009–2/2010). Probe khác đợt với ảnh đăng ký sai **26/104
(25%)**, cùng đợt chỉ **37/407 (9%)**; 44/63 lỗi là "suýt đúng" (người đúng ở hạng 2–3). Hai đợt khác nhau ở:
- **khung pháp tuyến**: pháp tuyến trung bình của khuôn mặt lệch nhau **29,3°** giữa hai đợt (trong một đợt chỉ ~9–10°),
  tức hệ tọa độ/hiệu chỉnh của máy đo đã đổi, không phải khuôn mặt đổi;
- **độ nổi**: sau khi căn khung, pháp tuyến đợt 2 nghiêng khỏi trục sâu chỉ ~0,71 lần đợt 1 (mặt "phẳng" hơn);
- **albedo**: độ sáng (0,45 vs 0,28–0,32), độ tương phản (CV 0,21 vs 0,31), độ phân giải và độ nét.

Đây là **kỹ thuật** để mô hình bất biến với thiết bị đo, dữ liệu vẫn chỉ là Photoface (không thêm dữ liệu ngoài, không mô
hình FR tiền huấn luyện).

**R1 = C1V4R1** (chuẩn hóa + augmentation):
1. *Chuẩn hóa (train **và** validation, giống nhau, tất định):* albedo chia cho median vùng mặt (`face_median`, như C7);
   normal xoay bằng phép quay nhỏ nhất (Rodrigues) để pháp tuyến trung bình vùng mặt trùng trục sâu (`face_mean_frame`).
   Đo trên train: góc giữa pháp tuyến trung bình hai đợt **29,3° → 0,7°**. Phép quay giữ nguyên mọi góc giữa các pháp
   tuyến nên không mất thông tin hình dạng.
2. *Augmentation (chỉ train):* gain albedo 0,6–1,6, gamma 0,7–1,4 (độ tương phản); thu nhỏ rồi phóng lại 0,5–0,9
   (p = 0,25, độ phân giải); làm mờ Gauss σ 0,5–1,5 px (p = 0,25, độ nét); co giãn độ nổi normal 0,7–1,4× (p = 0,5);
   nhiễu góc normal 1–3° (p = 0,25). Mọi phép giữ mặt nạ và vector đơn vị.

**R2 = C1V4R2** (R1 + sampler theo đợt): trong batch P8×K4, 36 người train có ảnh ở cả hai đợt được lấy **xen kẽ** đợt
(2 + 2 ảnh) và xuất hiện **gấp đôi** mỗi vòng, nên positive khác đợt tăng từ ~7% lên ~20% số nhóm. Đây là run chính.

**R3** (không train thêm): **C1V4R2B** = R2 với seed 20261023; ensemble R3 = trung bình cosine của C1V4R2 và C1V4R2B
(trọng số bằng nhau, cố định trước). Ô cuối tự chấm R3 khi có đủ hai bank.

**Thứ tự chạy:** `RUN_ID='C1V4R2'` → `'C1V4R1'` (ablation: sampler đóng góp bao nhiêu) → `'C1V4R2B'` (cho R3). Mọi cài
đặt cố định trước khi chạy; mỗi run chạy một lần, chọn epoch theo Rank-1 khác ngày trên 511 probe như C1V4.

**Mốc so sánh.** C1V4 = 448/511 (87,67%). Mục tiêu 95% cần ≤ 25 lỗi. **Chạy trên tài khoản Drive có
`DATN/final/banks/C1V4_best.npz`** để ô cuối so sánh: Rank-1, McNemar chính xác, lỗi theo cùng/khác đợt và khoảng cách ngày.

**Cách chạy.** Lượt đầu `STOP_AFTER_EPOCHS=1` (xem ảnh augmentation, VRAM, tốc độ), sau đó `None` và chạy lại toàn bộ
(tự tiếp tục từ `last.pt`). Khoảng 3 giờ trên T4/L4; augmentation mới thêm ~10 ms/ảnh trên CPU (`NUM_WORKERS=2`).

**Dung lượng Drive.** Như NB29: `CLEAN_ROOT_ORPHANS = True` xóa vĩnh viễn `last (n).pt`/`best (n).pt` mà Drive mount để
lại ở gốc My Drive; nên còn ≥ 15 GB trống.

**Đầu ra.** `DATN/final/runs/<run_dir>/`, bank `DATN/final/banks/<RUN_ID>_best.npz`, báo cáo
`DATN/final/reports/06_<RUN_ID>_validation.json`, `30_<RUN_ID>_subsets.json`, `30_<RUN_ID>_normal_frame.json` và
`30_<RUN_ID>_capture_shift.json` (so sánh + R3).
"""
V4R_PARAM_NOTE = "'C1V4R2' (R1 + sampler theo đợt, chạy trước), 'C1V4R1' (chỉ chuẩn hóa + augmentation), 'C1V4R2B' (R2 seed B, cho ensemble R3)"
PERIOD_BOUNDARY = "2008-09-01"
V4R_FRAME_CHECK = """# Normal frame per capture period, before and after face_mean_frame (train rows only, no augmentation).
import numpy as np
from faceid.data import ALBEDO_FACE_BOX
BOUNDARY = run_config['contrastive']['cross_period_boundary'] or '""" + PERIOD_BOUNDARY + """'
depth = axes_report['depth_channel']
raw_options = dict(dataset_options(run_config, train=False))
raw_options.pop('normal_normalization', None)
frame_sets = {'trước': FaceDataset(run_config['train_manifest'], DATA_ROOT, run_config['image_size'], run_config['modality'],
                                   **raw_options),
              'sau': FaceDataset(run_config['train_manifest'], DATA_ROOT, run_config['image_size'], run_config['modality'],
                                 **dataset_options(run_config, train=False))}
period_of = lambda row: int(row['capture_date'] >= BOUNDARY)
rows_by_period = {p: [i for i, r in enumerate(frame_sets['sau'].rows) if period_of(r) == p] for p in (0, 1)}
picks = {p: rows[::max(1, len(rows) // 120)][:120] for p, rows in rows_by_period.items()}

def face_mean(x):
    h, w = x.shape[-2:]
    y0, y1, x0, x1 = ALBEDO_FACE_BOX
    box = x[:3, int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].double()
    valid = box.norm(dim=0) > .5
    return box[:, valid].mean(1), torch.rad2deg(torch.arccos(box[depth][valid].clamp(-1, 1))).median()

frame = {}
for stage, dataset in frame_sets.items():
    means, tilts = {}, {}
    for p, indices in picks.items():
        stats = [face_mean(dataset[i][0]) for i in indices]
        m = torch.stack([s[0] for s in stats]).mean(0)
        means[p], tilts[p] = m / m.norm(), float(torch.stack([s[1] for s in stats]).median())
    angle = float(torch.rad2deg(torch.arccos((means[0] @ means[1]).clamp(-1, 1))))
    frame[stage] = {'angle_between_period_means_deg': round(angle, 2),
                    'median_tilt_from_depth_deg': {f'period_{p + 1}': round(tilts[p], 2) for p in (0, 1)}}
    print(f"{stage} chuẩn hóa: góc giữa pháp tuyến trung bình hai đợt = {angle:.1f}°, độ nghiêng trung vị "
          f"đợt 1/2 = {tilts[0]:.1f}°/{tilts[1]:.1f}°")
fs.write_json(REPORTS / f'30_{RUN_ID}_normal_frame.json', {'boundary': BOUNDARY, 'rows_per_period': {
    f'period_{p + 1}': len(v) for p, v in picks.items()}, 'stages': frame})
if run_config.get('normal_normalization') and frame['sau']['angle_between_period_means_deg'] > 5:
    raise ValueError('Chuẩn hóa khung normal không gom được hai đợt; dừng trước khi train.')
"""
V4R_SAMPLER_EXTRA = """
# Capture periods: fraction of positive groups (>= 2 images of one identity) that span both periods.
BOUNDARY = run_config['contrastive']['cross_period_boundary'] or '""" + PERIOD_BOUNDARY + """'
period_groups = cross_period = 0
for batch in batches:
    by_id = {}
    for index in batch:
        by_id.setdefault(sampler_rows.rows[index]['id'], []).append(sampler_rows.rows[index]['capture_date'] >= BOUNDARY)
    for flags in by_id.values():
        if len(flags) >= 2:
            period_groups += 1
            cross_period += len(set(flags)) == 2
summary['groups_with_cross_period_positive'] = round(cross_period / period_groups, 3)
(RUN_ROOT / 'sampler_check.json').write_text(json.dumps(summary, indent=2))
print('Nhóm có positive khác đợt chụp:', summary['groups_with_cross_period_positive'],
      '(C1V4 ~0,07; R2 ~0,20)')
"""
V4R_COMPARE = """# C1V4 vs the capture-shift runs (and ensemble R3 = mean cosine of C1V4R2 + C1V4R2B, equal weights fixed in
# advance) on the same validation v4, plain embeddings: Rank-1, exact McNemar, errors by capture period and day gap.
import math
import numpy as np
from datetime import date
from tools import report_retrieval as rr
BOUNDARY = '""" + PERIOD_BOUNDARY + """'
if not TRAINING_DONE:
    print('Run chưa xong.')
else:
    records = {}
    for name in ('C1V4', 'C1V4R1', 'C1V4R2', 'C1V4R2B'):
        path = BANKS / f'{name}_best.npz'
        if not path.is_file():
            continue
        records[name] = tuple(rr.load_split(path, split) for split in rr.EVAL_SPLITS)
        for split, record in zip(rr.EVAL_SPLITS, records[name]):
            rr.check_against_manifest(record, manifest_rows(MANIFESTS[split]), f'{name}/{split}')
    if 'C1V4' not in records:
        print('Chưa có C1V4_best.npz trên Drive này: chạy notebook 28 trên cùng tài khoản rồi chạy lại ô này.')
    if 'C1V4R2' in records and 'C1V4R2B' in records:  # R3: [e1, e2] / sqrt(2) gives the mean of the two cosines
        pair = (records['C1V4R2'], records['C1V4R2B'])
        for a, b in zip(*pair):
            if (a['ids'], a['sessions']) != (b['ids'], b['sessions']):
                raise ValueError('Hai bank R2/R2B khác thứ tự phiên')
        records['R3_ensemble'] = tuple({**a, 'emb': np.hstack([a['emb'], b['emb']]) / math.sqrt(2)} for a, b in zip(*pair))

    def period(value):
        return int(value >= BOUNDARY)

    rows, correct = {}, {}
    for name, (gallery, probe) in records.items():
        scored = rr.score_model(gallery, probe)
        enrolled = {i: d for i, d in zip(gallery['ids'], gallery['dates'])}
        cross = [r for r, d in zip(scored['retrieval'], probe['dates']) if r['cross_day']]
        dates = [d for r, d in zip(scored['retrieval'], probe['dates']) if r['cross_day']]
        correct[name] = {(r['id'], r['session']): r['top'][0]['id'] == r['id'] for r in cross}
        by_period, by_gap = {}, {}
        for r, d in zip(cross, dates):
            ok = r['top'][0]['id'] == r['id']
            key = 'khác đợt' if period(d) != period(enrolled[r['id']]) else 'cùng đợt'
            gap = abs((date.fromisoformat(d) - date.fromisoformat(enrolled[r['id']])).days)
            gap_key = '≤30 ngày' if gap <= 30 else '31–365 ngày' if gap <= 365 else '>365 ngày'
            for table, k in ((by_period, key), (by_gap, gap_key)):
                table.setdefault(k, [0, 0])
                table[k][0] += not ok
                table[k][1] += 1
        v = scored['verification']
        near = sum(1 for r in cross if r['top'][0]['id'] != r['id'] and r['id'] in [t['id'] for t in r['top'][:3]])
        rows[name] = {'cross_day': f"{sum(correct[name].values())}/{len(cross)}",
                      'cross_day_rank1': sum(correct[name].values()) / len(cross),
                      'closed_set_rank1': scored['closed_set']['rank1'], 'eer': v['eer_interpolated'],
                      'tar_at_far_1pct': v['tar_at_far']['0.01']['tar'], 'errors_rank2_3': near,
                      'errors_by_period': {k: f'{e}/{n}' for k, (e, n) in sorted(by_period.items())},
                      'errors_by_gap': {k: f'{e}/{n}' for k, (e, n) in by_gap.items()}}
        print(f"{name}: khác ngày {rows[name]['cross_day']} ({rows[name]['cross_day_rank1']:.2%}), EER {v['eer_interpolated']:.2%}"
              f" | lỗi theo đợt {rows[name]['errors_by_period']} | theo khoảng ngày {rows[name]['errors_by_gap']}"
              f" | lỗi hạng 2–3: {near}")

    def mcnemar(base, new):
        a, b = correct[base], correct[new]
        only_base = sum(a[k] and not b[k] for k in a)
        only_new = sum(b[k] and not a[k] for k in a)
        n = only_base + only_new
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_base, only_new) + 1)) / 2 ** n) if n else 1.0
        print(f"McNemar {new} vs {base}: chỉ {base} đúng {only_base}, chỉ {new} đúng {only_new}, p = {p:.4f}")
        return {f'only_{base}_correct': only_base, f'only_{new}_correct': only_new, 'exact_two_sided_p': p}

    tests = {}
    for base, new in (('C1V4', 'C1V4R1'), ('C1V4', 'C1V4R2'), ('C1V4R1', 'C1V4R2'), ('C1V4', 'C1V4R2B'),
                      ('C1V4', 'R3_ensemble'), ('C1V4R2', 'R3_ensemble')):
        if base in correct and new in correct:
            tests[f'{new}_vs_{base}'] = mcnemar(base, new)
    best = max(rows, key=lambda k: rows[k]['cross_day_rank1']) if rows else None
    if best:
        print(f"Cao nhất: {best} = {rows[best]['cross_day_rank1']:.2%};",
              'ĐẠT 95%' if rows[best]['cross_day_rank1'] >= 0.95 else 'chưa đạt 95%')
    fs.write_json(REPORTS / f'30_{RUN_ID}_capture_shift.json', {
        'split': 'validation', 'protocol': protocol_v4['protocol_version'], 'variant': 'plain', 'boundary': BOUNDARY,
        'ensemble_R3': 'mean cosine of C1V4R2 and C1V4R2B, equal weights (fixed before running)',
        'models': rows, 'mcnemar_cross_day': tests})
"""
V4R_VARIANTS = [("30_Train_C1V4R_Capture_Shift_Protocol_v4_Colab.ipynb", "C1V4R2", ("30",))]
V4_RUNS = ("C1V4", "C1V4E") + V4R_RUNS
V4B_RUNS = ("C1V4B",)
V4B_INTRO = """# 31 — C1V4B: C1V4 với seed thứ hai (so sánh công bằng 2 seed với 2 seed)

**Vì sao.** Ở notebook 30, R2 và R2B có cùng cấu hình, chỉ khác seed, nhưng lệch nhau **12/511 probe khác ngày**
(452 so với 464). Mức lệch này lớn hơn phần R1/R2 hơn C1V4 (+4/+5). Lý do:
- hai run bất đồng ở 24 probe, và các probe này nằm sát ranh giới (margin ~0,03 cosine);
- seed đổi thứ tự batch, negative khó, augmentation và khởi tạo head.

Mốc C1V4 cũng mới có **một seed**, nên chưa biết 448 là may hay rủi. C1V4B chạy lại đúng C1V4 với seed của R2B
(20261023) để hai công thức đều có hai seed:

| Seed | Mốc (công thức C1) | R2 (chuẩn hóa + augmentation + sampler theo đợt) |
|---|---|---|
| A = 20261022 | C1V4 = 448 | C1V4R2 = 452 |
| B = 20261023 | **C1V4B = ?** | C1V4R2B = 464 |

**Công thức.** Giữ nguyên C1V4, chỉ đổi seed: cùng protocol v4, cùng config và 25 epoch, chọn epoch theo Rank-1 khác ngày
trên 511 probe. Không có chuẩn hóa hay augmentation mới.

**So sánh đã cố định trước khi chạy** (ô cuối):
1. **Chính:** ensemble mốc (C1V4 + C1V4B, trung bình cosine, trọng số bằng nhau) so với R3 (C1V4R2 + C1V4R2B), McNemar
   chính xác trên 511 probe.
2. Trung bình ± độ lệch của hai seed mỗi công thức, ở epoch được chọn và trung bình epoch 21–25. Trung bình epoch 21–25 ít
   bị lạc quan hơn vì không chọn đỉnh trên chính validation.
3. Cặp cùng seed: C1V4 so với C1V4R2 (seed A), C1V4B so với C1V4R2B (seed B). Thêm C1V4B so với C1V4 để đo riêng ảnh
   hưởng của seed.

**Mốc so sánh.** Chạy trên tài khoản Drive có `C1V4_best.npz`, `C1V4R2_best.npz` và `C1V4R2B_best.npz` (cùng tài khoản đã
chạy notebook 28/30) để ô cuối đủ dữ liệu.

**Cách chạy.** Lượt đầu `STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ `last.pt`). Khoảng
2,5–3 giờ trên T4/L4 (C1V4: ~6 phút train mỗi epoch). Giữ `CLEAN_ROOT_ORPHANS = True` và còn ≥ 15 GB trống trên Drive.

**Đầu ra.** `DATN/final/runs/C1V4B_small_contrastive_align_protocol_v4_seedB/`, bank `DATN/final/banks/C1V4B_best.npz`,
báo cáo `DATN/final/reports/06_C1V4B_validation.json`, `31_C1V4B_subsets.json` và `31_seed_paired_comparison.json`.
"""
V4B_COMPARE = """# Two seeds per recipe on validation v4 (plain embeddings, 511 cross-day probes). Fixed before running:
# main = baseline ensemble (C1V4 + C1V4B) vs R3 (C1V4R2 + C1V4R2B), equal-weight mean cosine, exact McNemar.
import math
import statistics
import numpy as np
from tools import report_retrieval as rr
BOUNDARY = '""" + PERIOD_BOUNDARY + """'
RECIPES = {'baseline (C1)': ('C1V4', 'C1V4B'), 'R2 (capture shift)': ('C1V4R2', 'C1V4R2B')}
ENSEMBLES = {'baseline_ensemble': ('C1V4', 'C1V4B'), 'R3_ensemble': ('C1V4R2', 'C1V4R2B')}
if not TRAINING_DONE:
    print('Run chưa xong.')
else:
    records = {}
    for name in ('C1V4', 'C1V4B', 'C1V4R1', 'C1V4R2', 'C1V4R2B'):
        path = BANKS / f'{name}_best.npz'
        if not path.is_file():
            print('Thiếu bank:', path.name)
            continue
        records[name] = tuple(rr.load_split(path, split) for split in rr.EVAL_SPLITS)
        for split, record in zip(rr.EVAL_SPLITS, records[name]):
            rr.check_against_manifest(record, manifest_rows(MANIFESTS[split]), f'{name}/{split}')
    for ensemble, members in ENSEMBLES.items():
        if all(m in records for m in members):  # [e1, e2] / sqrt(2): dot product = mean of the two cosines
            pair = [records[m] for m in members]
            for a, b in zip(*pair):
                if (a['ids'], a['sessions']) != (b['ids'], b['sessions']):
                    raise ValueError(f'{ensemble}: hai bank khác thứ tự phiên')
            records[ensemble] = tuple({**a, 'emb': np.hstack([a['emb'], b['emb']]) / math.sqrt(2)} for a, b in zip(*pair))

    catalog_runs = {e['experiment_id']: e['run_dir'] for e in contrastive_catalog['experiments']}
    def late_mean(name):  # mean cross-day Rank-1 of epochs 21-25 (no peak picking on validation)
        path = FINAL_ROOT / 'runs' / catalog_runs.get(name, '') / 'metrics.jsonl'
        if name not in catalog_runs or not path.is_file():
            return None
        scores = [json.loads(line)['selection_score'] for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        return float(np.mean(scores[20:25])) if len(scores) >= 25 else None

    rows, correct = {}, {}
    for name, (gallery, probe) in records.items():
        scored = rr.score_model(gallery, probe)
        enrolled = dict(zip(gallery['ids'], gallery['dates']))
        cross = [(r, d) for r, d in zip(scored['retrieval'], probe['dates']) if r['cross_day']]
        correct[name] = {(r['id'], r['session']): r['top'][0]['id'] == r['id'] for r, _ in cross}
        cross_period = [(r, d) for r, d in cross if (d >= BOUNDARY) != (enrolled[r['id']] >= BOUNDARY)]
        v = scored['verification']
        rows[name] = {'cross_day': f"{sum(correct[name].values())}/{len(cross)}",
                      'cross_day_rank1': sum(correct[name].values()) / len(cross),
                      'closed_set_rank1': scored['closed_set']['rank1'], 'eer': v['eer_interpolated'],
                      'cross_period_errors': f"{sum(r['top'][0]['id'] != r['id'] for r, _ in cross_period)}/{len(cross_period)}",
                      'late_epochs_21_25_rank1': late_mean(name)}
        late = rows[name]['late_epochs_21_25_rank1']
        print(f"{name}: khác ngày {rows[name]['cross_day']} ({rows[name]['cross_day_rank1']:.2%}), EER {v['eer_interpolated']:.2%}, "
              f"lỗi khác đợt {rows[name]['cross_period_errors']}" + (f", TB epoch 21–25 {late:.2%}" if late else ''))

    recipes = {}
    for recipe, seeds in RECIPES.items():
        if all(s in rows for s in seeds):
            chosen = [rows[s]['cross_day_rank1'] for s in seeds]
            late = [rows[s]['late_epochs_21_25_rank1'] for s in seeds]
            recipes[recipe] = {'seeds': list(seeds), 'selected_mean': statistics.mean(chosen), 'selected_sd': statistics.stdev(chosen),
                               'late_mean': statistics.mean(late) if None not in late else None}
            print(f"{recipe}: epoch chọn {statistics.mean(chosen):.2%} ± {statistics.stdev(chosen):.2%}"
                  + (f", TB epoch 21–25 {statistics.mean(late):.2%}" if None not in late else ''))

    def mcnemar(base, new):
        a, b = correct[base], correct[new]
        only_base = sum(a[k] and not b[k] for k in a)
        only_new = sum(b[k] and not a[k] for k in a)
        n = only_base + only_new
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_base, only_new) + 1)) / 2 ** n) if n else 1.0
        print(f"McNemar {new} vs {base}: chỉ {base} đúng {only_base}, chỉ {new} đúng {only_new}, p = {p:.4f}")
        return {f'only_{base}_correct': only_base, f'only_{new}_correct': only_new, 'exact_two_sided_p': p}

    tests = {}
    for base, new in (('baseline_ensemble', 'R3_ensemble'), ('C1V4', 'C1V4R2'), ('C1V4B', 'C1V4R2B'),
                      ('C1V4', 'C1V4B'), ('C1V4R2', 'C1V4R2B'), ('C1V4', 'baseline_ensemble')):
        if base in correct and new in correct:
            tests[f'{new}_vs_{base}'] = mcnemar(base, new)
    fs.write_json(REPORTS / '31_seed_paired_comparison.json', {
        'split': 'validation', 'protocol': protocol_v4['protocol_version'], 'variant': 'plain', 'boundary': BOUNDARY,
        'main_test': 'R3_ensemble_vs_baseline_ensemble (fixed before running)', 'ensembles': {k: list(v) for k, v in ENSEMBLES.items()},
        'models': rows, 'recipes': recipes, 'mcnemar_cross_day': tests})
"""
V4B_VARIANTS = [("31_Train_C1V4B_Seed_B_Protocol_v4_Colab.ipynb", "C1V4B", ("31",))]
V4_RUNS = V4_RUNS + V4B_RUNS
V4P_RUNS = ("C1V4P2D", "C1V4R2P2D")  # P2D first (isolates the init), then R2P2D (init + capture-shift recipe)
# Normal-frame and capture-period sampler checks: one notebook serves both NB32 runs, so both get them (the frame
# check only stops a run that normalizes the frame; C1V4P2D just reports the raw ~30 deg period gap).
CAPTURE_SHIFT_RUNS = V4R_RUNS + V4P_RUNS
V4P_INTRO = """# 32 — C1V4P2D / C1V4R2P2D: khởi tạo backbone từ DigiFace trên protocol v4

**Vì sao.** Sau notebook 28–31, protocol v4 dừng ở khoảng 88–90% khác ngày:

| | Seed A | Seed B | Ensemble hai seed |
|---|---|---|---|
| Mốc C1 (C1V4, C1V4B) | 448 | 449 | 452 |
| R2 (chống lệch đợt chụp) | 452 | 464 | 462 (R3) |

R2 chỉ thêm khoảng 2 điểm (R3 so với ensemble mốc: p = 0,16). Mục tiêu 95% cần ≤ 25 lỗi trên 511 probe, trong khi R3 còn 49.
Kỹ thuật có tác dụng lớn nhất đã đo được là **khởi tạo backbone từ DigiFace** (notebook 25–26, protocol v2): C1P2D giảm số
lỗi khác ngày trên validation 2 khoảng 65% so với C1 (cách tính chặt: 192 → 67 lỗi; trung bình theo gallery 94,29% → 97,32%).

**DigiFace là gì.** DigiFace-1M là ảnh mặt **tổng hợp** (render, không có người thật). Notebook 25 tự tiền huấn luyện
ConvNeXt Small trên 1.800 danh tính × 72 ảnh xám (ArcFace), rồi xuất `backbone_init.pt`. Đây là kỹ thuật tiền huấn luyện
bằng dữ liệu tổng hợp, không phải mô hình FR huấn luyện sẵn trên dữ liệu thật cực lớn: w600k_r50 vẫn chỉ là mốc trên.
Checkpoint lấy ở epoch cuối, không chọn theo Photoface, nên không rò thông tin validation v4.

| Run | Công thức | Khởi tạo backbone | Mốc so sánh (cùng seed A) |
|---|---|---|---|
| **C1V4P2D** | C1V4 | DigiFace (cả hai nhánh) | C1V4 = 448 |
| **C1V4R2P2D** | C1V4R2 | DigiFace (cả hai nhánh) | C1V4R2 = 452 |

Mỗi run chỉ khác mốc của nó ở **trọng số khởi tạo backbone**, giống quan hệ C1P2D/C1 trên v2 (cùng seed 20261022,
25 epoch, chọn epoch theo Rank-1 khác ngày trên 511 probe). `backbone_init.pt` là đúng tệp của notebook 25/26, kiểm SHA256.

**So sánh đã cố định trước khi chạy** (ô cuối):
1. **Chính:** C1V4P2D so với C1V4, McNemar chính xác trên 511 probe khác ngày.
2. C1V4R2P2D so với C1V4R2 và so với C1V4P2D.
3. Ensemble P2D = C1V4P2D + C1V4R2P2D (trung bình cosine, trọng số bằng nhau) so với R3 (hai ensemble hai mô hình).
4. Lỗi khác đợt chụp, lỗi "suýt đúng" (hạng 2–3), số trong 27 lỗi "cứng" (C1V4, C1V4B, C1V4R2, C1V4R2B đều sai) được sửa,
   và trung bình epoch 21–25.

**Thứ tự chạy:** `RUN_ID='C1V4P2D'` → `'C1V4R2P2D'`. Chạy trên tài khoản Drive có `DATN/final/pretrain/digiface_convnext_small/`
và bank của C1V4, C1V4B, C1V4R2, C1V4R2B (cùng tài khoản đã chạy notebook 28–31).

**Cách chạy.** Mỗi run: lượt đầu `STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ `last.pt`).
Khoảng 2,5–3 giờ trên T4/L4. Giữ `CLEAN_ROOT_ORPHANS = True` và còn ≥ 15 GB trống trên Drive.

**Đầu ra.** `DATN/final/runs/<run_dir>/`, bank `DATN/final/banks/<RUN_ID>_best.npz`, báo cáo
`DATN/final/reports/06_<RUN_ID>_validation.json`, `32_<RUN_ID>_subsets.json` và `32_<RUN_ID>_digiface_v4.json` (so sánh).
C1V4R2P2D ghi thêm `32_C1V4R2P2D_normal_frame.json`.
"""
V4P_PARAM_NOTE = "'C1V4P2D' (C1V4 + khởi tạo DigiFace, chạy trước) hoặc 'C1V4R2P2D' (C1V4R2 + khởi tạo DigiFace)"
V4P_COMPARE = """# DigiFace init on validation v4 (plain embeddings, 511 cross-day probes). Fixed before running:
# main = C1V4P2D vs C1V4 (only the backbone init differs, as C1P2D vs C1 on v2), exact McNemar;
# then C1V4R2P2D vs C1V4R2 and vs C1V4P2D, P2D_ensemble (C1V4P2D + C1V4R2P2D) vs R3_ensemble (C1V4R2 + C1V4R2B).
import math
import numpy as np
from tools import report_retrieval as rr
BOUNDARY = '""" + PERIOD_BOUNDARY + """'
MODELS = ('C1V4', 'C1V4B', 'C1V4R2', 'C1V4R2B', 'C1V4P2D', 'C1V4R2P2D')
ENSEMBLES = {'baseline_ensemble': ('C1V4', 'C1V4B'), 'R3_ensemble': ('C1V4R2', 'C1V4R2B'),
             'P2D_ensemble': ('C1V4P2D', 'C1V4R2P2D')}
HARD_SET = ('C1V4', 'C1V4B', 'C1V4R2', 'C1V4R2B')  # errors shared by all four earlier v4 models
if not TRAINING_DONE:
    print('Run chưa xong.')
else:
    records = {}
    for name in MODELS:
        path = BANKS / f'{name}_best.npz'
        if not path.is_file():
            print('Thiếu bank:', path.name)
            continue
        records[name] = tuple(rr.load_split(path, split) for split in rr.EVAL_SPLITS)
        for split, record in zip(rr.EVAL_SPLITS, records[name]):
            rr.check_against_manifest(record, manifest_rows(MANIFESTS[split]), f'{name}/{split}')
    for ensemble, members in ENSEMBLES.items():
        if all(m in records for m in members):  # [e1, e2] / sqrt(2): dot product = mean of the two cosines
            pair = [records[m] for m in members]
            for a, b in zip(*pair):
                if (a['ids'], a['sessions']) != (b['ids'], b['sessions']):
                    raise ValueError(f'{ensemble}: hai bank khác thứ tự phiên')
            records[ensemble] = tuple({**a, 'emb': np.hstack([a['emb'], b['emb']]) / math.sqrt(2)} for a, b in zip(*pair))

    catalog_runs = {e['experiment_id']: e['run_dir'] for e in contrastive_catalog['experiments']}
    def late_mean(name):  # mean cross-day Rank-1 of epochs 21-25 (no peak picking on validation)
        path = FINAL_ROOT / 'runs' / catalog_runs.get(name, '') / 'metrics.jsonl'
        if name not in catalog_runs or not path.is_file():
            return None
        scores = [json.loads(line)['selection_score'] for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        return float(np.mean(scores[20:25])) if len(scores) >= 25 else None

    rows, correct = {}, {}
    for name, (gallery, probe) in records.items():
        scored = rr.score_model(gallery, probe)
        enrolled = dict(zip(gallery['ids'], gallery['dates']))
        cross = [(r, d) for r, d in zip(scored['retrieval'], probe['dates']) if r['cross_day']]
        correct[name] = {(r['id'], r['session']): r['top'][0]['id'] == r['id'] for r, _ in cross}
        cross_period = [(r, d) for r, d in cross if (d >= BOUNDARY) != (enrolled[r['id']] >= BOUNDARY)]
        near = sum(1 for r, _ in cross if r['top'][0]['id'] != r['id'] and r['id'] in [t['id'] for t in r['top'][:3]])
        v = scored['verification']
        rows[name] = {'cross_day': f"{sum(correct[name].values())}/{len(cross)}",
                      'cross_day_rank1': sum(correct[name].values()) / len(cross),
                      'closed_set_rank1': scored['closed_set']['rank1'], 'eer': v['eer_interpolated'],
                      'tar_at_far_1pct': v['tar_at_far']['0.01']['tar'],
                      'cross_period_errors': f"{sum(r['top'][0]['id'] != r['id'] for r, _ in cross_period)}/{len(cross_period)}",
                      'errors_rank2_3': near, 'late_epochs_21_25_rank1': late_mean(name)}
        late = rows[name]['late_epochs_21_25_rank1']
        print(f"{name}: khác ngày {rows[name]['cross_day']} ({rows[name]['cross_day_rank1']:.2%}), EER {v['eer_interpolated']:.2%}, "
              f"lỗi khác đợt {rows[name]['cross_period_errors']}, lỗi hạng 2–3: {near}"
              + (f", TB epoch 21–25 {late:.2%}" if late else ''))

    hard = {}
    if all(m in correct for m in HARD_SET):
        hard_keys = [k for k in correct['C1V4'] if not any(correct[m][k] for m in HARD_SET)]
        for name in ('C1V4P2D', 'C1V4R2P2D', 'P2D_ensemble'):
            if name in correct:
                hard[name] = f"{sum(correct[name][k] for k in hard_keys)}/{len(hard_keys)}"
                print(f'{name} sửa được {hard[name]} lỗi "cứng" của 4 mô hình cũ')

    def mcnemar(base, new):
        a, b = correct[base], correct[new]
        only_base = sum(a[k] and not b[k] for k in a)
        only_new = sum(b[k] and not a[k] for k in a)
        n = only_base + only_new
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_base, only_new) + 1)) / 2 ** n) if n else 1.0
        print(f"McNemar {new} vs {base}: chỉ {base} đúng {only_base}, chỉ {new} đúng {only_new}, p = {p:.4f}")
        return {f'only_{base}_correct': only_base, f'only_{new}_correct': only_new, 'exact_two_sided_p': p}

    tests = {}
    for base, new in (('C1V4', 'C1V4P2D'), ('C1V4R2', 'C1V4R2P2D'), ('C1V4P2D', 'C1V4R2P2D'),
                      ('R3_ensemble', 'P2D_ensemble'), ('baseline_ensemble', 'P2D_ensemble')):
        if base in correct and new in correct:
            tests[f'{new}_vs_{base}'] = mcnemar(base, new)
    best = max(rows, key=lambda k: rows[k]['cross_day_rank1']) if rows else None
    if best:
        print(f"Cao nhất: {best} = {rows[best]['cross_day']} ({rows[best]['cross_day_rank1']:.2%});",
              'ĐẠT 95%' if rows[best]['cross_day_rank1'] >= 0.95 else 'chưa đạt 95% (cần ≥ 486/511)')
    fs.write_json(REPORTS / f'32_{RUN_ID}_digiface_v4.json', {
        'split': 'validation', 'protocol': protocol_v4['protocol_version'], 'variant': 'plain', 'boundary': BOUNDARY,
        'main_test': 'C1V4P2D_vs_C1V4 (fixed before running)', 'ensembles': {k: list(v) for k, v in ENSEMBLES.items()},
        'models': rows, 'hard_errors_fixed': hard, 'mcnemar_cross_day': tests})
"""
V4P_VARIANTS = [("32_Train_C1V4P2D_DigiFace_Init_Protocol_v4_Colab.ipynb", "C1V4P2D", ("32",))]
V4_RUNS = V4_RUNS + V4P_RUNS

V5_RUNS = ("C1V5R2P2D", "C1V5MT", "C1V5MTD", "C1V5P2D", "C1V5R2", "C1V5")  # core three first, then optional ablations
V5_INIT_RUNS = ("C1V5R2P2D", "C1V5MT", "C1V5MTD", "C1V5P2D")
V5_HEAD_RUNS = ("C1V5MT", "C1V5MTD")
PROTOCOL_V5 = ROOT / "artifacts/experiments/protocol_v5"
V5_FR_REFERENCE = ROOT / "artifacts/experiments/protocol_v5_results/v5_fr_reference.json"
CAPTURE_SHIFT_RUNS = CAPTURE_SHIFT_RUNS + ("C1V5R2", "C1V5R2P2D", "C1V5MT", "C1V5MTD")
V5_INTRO = """# 34 — Protocol v5: C1V5R2P2D và học đa nhiệm (kính, cảm xúc)

**Vì sao.** Thầy yêu cầu đánh giá thêm trên một cách chia train/test đã dùng trong một đồ án trước trên cùng dữ liệu
Photoface (đồ án tham chiếu), để có mốc so sánh; InsightFace chạy trên cùng test làm mốc trên. Protocol v5
(`artifacts/experiments/protocol_v5`, `faceid/v5_protocol.py`, chỉ dùng metadata):

| | Protocol v5 |
|---|---|
| Test | 68 người có 4–7 phiên trong `encoded_metadata.csv`; gallery 1 phiên/người (phiên đầu sau khi sắp theo Pose, Emotion), **288 probe**, 157 khác ngày. Trùng từng byte với test v2 |
| Train | **352 người / 2.621 phiên** = train v2 (317) + validation v2 (35) |
| Validation | không có |

**Test v2 được mở** theo yêu cầu của thầy. Số v5 báo riêng, không trộn với v2/v4.

**Chọn epoch khi không có validation.** Kết quả chính là **epoch cuối (25), cố định trước khi chạy** (bank `<RUN_ID>_last`).
`best.pt` = epoch có Rank-1 cao nhất trên chính 288 probe test, chỉ báo như con số **lạc quan**. Trong code huấn luyện,
`validation_*.csv` của v5 là bản sao của `test_*.csv`, nên "validation" trong log chính là test v5.

**Các run** (cùng seed 20261022, 25 epoch × 149 batch, như trên v4), theo thứ tự chạy:

| # | RUN_ID | Công thức | So với |
|---|---|---|---|
| 1 | **C1V5R2P2D** | C1 + chống lệch đợt chụp (R2) + khởi tạo DigiFace — công thức tốt nhất trên v4 (96,48%) | InsightFace |
| 2 | **C1V5MT** | C1V5R2P2D + **đầu phân loại kính và cảm xúc** trên embedding dùng chung | C1V5R2P2D |
| 3 | **C1V5MTD** | C1V5R2P2D + **tách đặc trưng thuộc tính bằng attention** ở cuối mỗi backbone; nhánh nhận dạng dùng phần còn lại | C1V5R2P2D, C1V5MT |
| tùy chọn | C1V5P2D, C1V5R2, C1V5 | bỏ từng thành phần của C1V5R2P2D (chỉ chạy nếu còn GPU) | C1V5R2P2D |

**Học đa nhiệm.** Nhãn nhị phân của `encoded_metadata.csv` (`Spectacles`: có/không kính; `Emotion`: bình thường/khác).
Đầu MTD: attention kênh trên đặc trưng gộp kim tự tháp (SPP, He 2015) và attention không gian kiểu CBAM (Woo 2018); phần
thuộc tính F_attr đi vào bộ phân loại, nhánh nhận dạng nhận F − F_attr. Cross-entropy cân bằng lớp, trọng số nhiệm vụ
tự học theo độ bất định (Kendall 2018); loss nhận diện giữ nguyên. **Không dùng đảo gradient**: trên v4, đầu đối kháng
cảm xúc (C1V4E) làm giảm 30 probe. Ô cuối báo độ chính xác cân bằng của hai đầu trên 356 phiên test.

**So sánh cố định trước khi chạy** (McNemar chính xác trên 288 probe và trên 157 probe khác ngày, epoch 25):
C1V5MT và C1V5MTD so với C1V5R2P2D; C1V5MTD so với C1V5MT; nếu có run tùy chọn: C1V5P2D, C1V5R2, C1V5 so với C1V5R2P2D.
Bảng có thêm InsightFace w600k_r50 (không huấn luyện lại, mốc trên) và một dòng số tham khảo của đồ án tham chiếu.

**Cách chạy.** Mỗi run một phiên Colab, chỉ đổi `RUN_ID`; ~2,5–3 giờ trên T4/L4. Lượt đầu có thể đặt `STOP_AFTER_EPOCHS=1`,
sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ `last.pt`). Cần `DATN/final/pretrain/digiface_convnext_small/` (khởi tạo
DigiFace). Giữ `CLEAN_ROOT_ORPHANS = True`, còn ≥ 15 GB trống.

**Đầu ra.** `DATN/final/runs/<run_dir>/`, bank `DATN/final/banks/<RUN_ID>_last.npz` (epoch 25) và `<RUN_ID>_best.npz`,
`DATN/final/reports/34_<RUN_ID>_attributes.json` (run đa nhiệm), `34_v5_summary.{json,md,png}`.
"""
V5_PARAM_NOTE = "thứ tự chạy: 'C1V5R2P2D' → 'C1V5MT' (+ đa nhiệm, embedding chung) → 'C1V5MTD' (+ đa nhiệm, tách attention); tùy chọn: 'C1V5P2D', 'C1V5R2', 'C1V5'"
V5_PROTOCOL = """# Protocol v5 (advisor, 2026-12-09): reference split. Train 352 IDs (v2 train + v2 validation), test 68 IDs
# (v2 test). validation_*.csv are byte copies of test_*.csv: the training code's per-epoch "validation" is the v5 test.
V2_PROTOCOL_ROOT, V2_SPLITS = PROTOCOL_ROOT, SPLITS
PROTOCOL_ROOT = RUNTIME_ROOT / 'artifacts/experiments/protocol_v5'
SPLITS = ('train', 'validation_gallery', 'validation_probe')
if sha256(PROTOCOL_ROOT / 'summary.json') != PROTOCOL_V5_SUMMARY_SHA256:
    raise ValueError('Protocol v5 summary khác bản đã ghim; mở lại notebook đã đồng bộ.')
protocol_v5 = json.loads((PROTOCOL_ROOT / 'summary.json').read_text(encoding='utf-8'))
for name, expected in protocol_v5['manifest_sha256'].items():
    if sha256(PROTOCOL_ROOT / name) != expected:
        raise ValueError(f'Protocol v5 manifest changed: {name}')
for alias, name in (('validation_gallery.csv', 'test_gallery.csv'), ('validation_probe.csv', 'test_probe.csv')):
    if (PROTOCOL_ROOT / alias).read_bytes() != (PROTOCOL_ROOT / name).read_bytes():
        raise ValueError(f'{alias} phải là bản sao của {name}')
    if (PROTOCOL_ROOT / name).read_bytes() != (V2_PROTOCOL_ROOT / name).read_bytes():
        raise ValueError(f'Test v5 phải trùng test v2: {name}')

def manifest_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

v2_rows = {(r['id'], r['session']): (r['normal_sha256'], r['albedo_sha256'])
           for split in V2_SPLITS for r in manifest_rows(V2_PROTOCOL_ROOT / f'{split}.csv')}
v5_split_rows = {split: manifest_rows(PROTOCOL_ROOT / f'{split}.csv') for split in ('train', 'test_gallery', 'test_probe')}
v5_rows = {(r['id'], r['session']): (r['normal_sha256'], r['albedo_sha256']) for rows in v5_split_rows.values() for r in rows}
if v5_rows != v2_rows or sum(map(len, v5_split_rows.values())) != len(v5_rows):
    raise ValueError('Protocol v5 phải dùng đúng mỗi phiên (và NPY) của protocol v2 một lần')
if {r['id'] for r in v5_split_rows['train']} & {r['id'] for r in v5_split_rows['test_gallery']}:
    raise ValueError('Train và test v5 phải rời nhau theo người')
MANIFESTS = {split: PROTOCOL_ROOT / f'{split}.csv' for split in SPLITS}
V5_LABELS = PROTOCOL_ROOT / 'attribute_labels.csv'
print({split: f"{len({r['id'] for r in rows})} người / {len(rows)} phiên" for split, rows in v5_split_rows.items()},
      '| validation_* = test_* (không có validation riêng)')
"""
V5_LAST_BANK = """# Bank of last.pt = epoch 25, fixed before training: the primary v5 result (v5 has no validation to pick an epoch).
LAST_SPLITS = ('validation_gallery', 'validation_probe')  # = test gallery / probe
if not TRAINING_DONE:
    print('Run chưa xong.')
else:
    last_name = f'{RUN_ID}_last'
    last_bank_path = BANKS / f'{last_name}.npz'
    if last_path.is_file():
        last_sha = sha256(last_path)
        reusable, reason = fs.bank_status(last_bank_path, last_sha, splits=LAST_SPLITS, need_flip=True)
        if not reusable:
            command = [sys.executable, '-u', '-m', 'tools.extract_embedding_bank', '--checkpoint', str(last_path),
                       '--output', str(last_bank_path), '--manifest-dir', str(PROTOCOL_ROOT), '--data-root', str(DATA_ROOT),
                       '--splits', *LAST_SPLITS, '--device', DEVICE, '--batch-size', str(BANK_BATCH_SIZE),
                       '--axes', str(AXES_PATH), '--landmarks-csv', str(LANDMARKS_CSV), '--source-name', last_name,
                       '--progress-every', '512', '--overwrite']
            run_logged(command, LOGS / f'{last_name}_bank.log', cwd=TRAINING_ROOT)
            reusable, reason = fs.bank_status(last_bank_path, last_sha, splits=LAST_SPLITS, need_flip=True)
            if not reusable:
                raise RuntimeError(f'Bank last chưa hoàn chỉnh: {reason}')
        fs.update_registry(REGISTRY, last_name, {'kind': 'checkpoint', 'model_path': str(last_path), 'sha256': last_sha,
            'bank': str(last_bank_path), 'bank_sha256': sha256(last_bank_path), 'family': RUN_ID, 'role': 'v5_last_epoch'})
    elif not last_bank_path.is_file():
        raise FileNotFoundError('last.pt đã xóa mà chưa có bank epoch 25: không chấm được kết quả chính của v5')
    last_bank = load_bank(last_bank_path)
    if last_bank['meta'].get('epoch') != run_config['epochs']:
        raise ValueError(f"Bank last là epoch {last_bank['meta'].get('epoch')}, cần epoch {run_config['epochs']}")
    from faceid.v5_metrics import score_v5
    g, p = last_bank['splits']['validation_gallery'], last_bank['splits']['validation_probe']
    rows_g = [{'id': i, 'session': s, 'capture_date': d} for i, s, d in zip(g['ids'], g['sessions'], g['dates'])]
    rows_p = [{'id': i, 'session': s, 'capture_date': d} for i, s, d in zip(p['ids'], p['sessions'], p['dates'])]
    s = score_v5(g['emb'], rows_g, p['emb'], rows_p)['summary']
    print(f"{RUN_ID} epoch 25 trên test v5: Rank-1 {s['correct_all']}/288 ({s['rank1_all']:.2%}), Rank-5 {s['rank5_all']:.2%}, "
          f"khác ngày {s['correct_cross_day']}/157 ({s['rank1_cross_day']:.2%}), AUC {s['auc']:.4f}, EER {s['eer']:.2%}")
"""
V5_ATTRIBUTES = """# Multi-task heads on the 356 test sessions (gallery + probes): balanced accuracy of spectacles / emotion,
# for last.pt (epoch 25, primary) and best.pt. Labels: binary encoding of encoded_metadata.csv (attribute_labels.csv).
import numpy as np, torch
from faceid.evaluate import load_checkpoint
from faceid.embedding_bank import checkpoint_dataset
from faceid.v5_metrics import balanced_accuracy
if not TRAINING_DONE:
    print('Run chưa xong.')
elif not run_config.get('attribute_heads'):
    print(RUN_ID, 'không có đầu thuộc tính (chỉ C1V5MT/C1V5MTD).')
else:
    labels = {(r['id'], r['session']): r for r in manifest_rows(V5_LABELS)}
    attribute_report = {}
    for role, path in (('last_epoch25', last_path), ('best_on_test', best_path)):
        if not path.is_file():
            print('Không còn', path.name, '- bỏ qua', role)
            continue
        checkpoint, model = load_checkpoint(path, DEVICE)
        attributes = checkpoint['config']['attribute_heads']['attributes']
        predictions, truth = {a: [] for a in attributes}, {a: [] for a in attributes}
        for split in LAST_SPLITS:
            dataset = checkpoint_dataset(checkpoint, MANIFESTS[split], DATA_ROOT, LANDMARKS_CSV)  # axes from the checkpoint
            loader = torch.utils.data.DataLoader(dataset, batch_size=BANK_BATCH_SIZE, shuffle=False, num_workers=0)
            index = 0
            with torch.inference_mode():
                for inputs, _, _ in loader:
                    logits = model.predict_attributes(inputs.to(DEVICE))
                    for a in attributes:
                        predictions[a] += logits[a].argmax(1).cpu().tolist()
                    for row in dataset.rows[index:index + len(inputs)]:
                        for a in attributes:
                            truth[a].append(int(labels[(row['id'], row['session'])][a]))
                    index += len(inputs)
        log_vars = model.attribute_heads.log_vars  # evaluated (EMA) weights, as for the embeddings
        attribute_report[role] = {'epoch': int(checkpoint['epoch']) + 1, 'sessions': len(truth[attributes[0]]), **{
            a: {'balanced_accuracy': balanced_accuracy(predictions[a], truth[a]),
                'accuracy': float(np.mean(np.array(predictions[a]) == np.array(truth[a]))),
                'positives': int(sum(truth[a])), 'predicted_positives': int(sum(predictions[a]))} for a in attributes},
            'task_weights_0.5exp(-s)': ({a: float(0.5 * torch.exp(-log_vars[i].detach().cpu())) for i, a in enumerate(attributes)}
                                        if log_vars is not None else None)}
        del model
        print(role, json.dumps(attribute_report[role], ensure_ascii=False))
    fs.write_json(REPORTS / f'34_{RUN_ID}_attributes.json', {'protocol': protocol_v5['protocol_version'],
        'split': 'test v5 (gallery + probes, 356 sessions)', 'labels': 'encoded_metadata.csv binary encoding', **attribute_report})
"""
# One reference row: best model reported by the earlier thesis on the same split (epoch picked on the test probes;
# Rank-1 read from its CMC figure, so approximate). Kept for reference only.
REFERENCE_REPORTED = {
    "Đồ án tham chiếu, mô hình tốt nhất (số báo cáo)": {"rank1_all": "≈36–37%", "rank5_all": "≈60%", "auc": None},
}
V5_SUMMARY = """# Protocol v5 summary: every v5 run found on Drive (epoch 25 = primary, best epoch on test = optimistic), InsightFace
# w600k_r50 (not retrained; computed locally by tools/v5_fr_reference.py, embedded in the runtime) and one reported
# reference row. McNemar pairs were fixed before running.
import math
import numpy as np
import matplotlib.pyplot as plt
from faceid.v5_metrics import compare_hits, score_v5
V5_MODELS = """ + repr(V5_RUNS) + """
REFERENCE_REPORTED = """ + repr(REFERENCE_REPORTED) + """
PAIRS = [('C1V5R2P2D', 'C1V5MT'), ('C1V5R2P2D', 'C1V5MTD'), ('C1V5MT', 'C1V5MTD'),  # core
         ('C1V5R2P2D', 'C1V5P2D'), ('C1V5R2P2D', 'C1V5R2'), ('C1V5R2P2D', 'C1V5')]  # optional ablations

def bank_rows(record):
    return [{'id': i, 'session': s, 'capture_date': d} for i, s, d in zip(record['ids'], record['sessions'], record['dates'])]

probe_manifest = manifest_rows(MANIFESTS['validation_probe'])
probe_keys = [(r['id'], r['session']) for r in probe_manifest]
gallery_date = {g['id']: g['capture_date'] for g in manifest_rows(MANIFESTS['validation_gallery'])}
cross = np.array([r['capture_date'] != gallery_date[r['id']] for r in probe_manifest])
assert cross.sum() == 157, cross.sum()
results, curves = {}, {}
for name in V5_MODELS:
    for role, suffix in (('epoch 25', 'last'), ('tốt nhất trên test', 'best')):
        path = BANKS / f'{name}_{suffix}.npz'
        if not path.is_file():
            continue
        bank = load_bank(path)
        g, p = bank['splits']['validation_gallery'], bank['splits']['validation_probe']
        if list(zip(p['ids'], p['sessions'])) != probe_keys:
            raise ValueError(f'{path.name}: thứ tự probe khác manifest')
        scored = score_v5(g['emb'], bank_rows(g), p['emb'], bank_rows(p))
        results[f'{name} ({role})'] = dict(scored['summary'], epoch=bank['meta'].get('epoch'), hits=scored['hits_all'],
                                         model=name, role=suffix)
        if suffix == 'last':
            curves[name] = scored['report']['roc_coarse']
fr = json.loads((RUNTIME_ROOT / 'artifacts/experiments/protocol_v5_results/v5_fr_reference.json').read_text(encoding='utf-8'))
if [tuple(k) for k in fr['probe_keys']] != probe_keys:
    raise ValueError('Bản tham chiếu FR có thứ tự probe khác')
for model in ('FR albedo', 'FR normal', 'FR fused'):
    results[f'InsightFace {model}'] = dict(fr['results'][model]['summary'], hits=fr['results'][model]['hits_all'],
                                           model=model, role='reference')
    curves[f'InsightFace {model}'] = fr['results'][model]['report']['roc_coarse']

lines = ['| Mô hình | Epoch | Rank-1 /288 | CI 95% | Rank-5 | Khác ngày /157 | AUC | EER | TAR@FAR1% |',
         '|---|---:|---:|---|---:|---:|---:|---:|---:|']
for name, s in results.items():
    lo, hi = s['rank1_all_ci95']
    lines.append(f"| {name} | {s.get('epoch') or '–'} | {s['correct_all']} ({s['rank1_all']:.2%}) | {lo:.1%}–{hi:.1%} | "
                 f"{s['rank5_all']:.2%} | {s['correct_cross_day']} ({s['rank1_cross_day']:.2%}) | {s['auc']:.4f} | "
                 f"{s['eer']:.2%} | {s['tar_far_1e-2']:.1%} |")
for name, s in REFERENCE_REPORTED.items():
    lines.append(f"| {name} | chọn trên test | {s['rank1_all']} | | {s['rank5_all'] or '–'} | – | {s['auc'] or '–'} | – | – |")
print('\\n'.join(lines))

tests = {}
for base, new in PAIRS:
    for role in ('epoch 25', 'tốt nhất trên test'):
        a, b = results.get(f'{base} ({role})'), results.get(f'{new} ({role})')
        if not (a and b):
            continue
        all_test = compare_hits(a['hits'], b['hits'])
        cross_test = compare_hits(np.array(a['hits'])[cross], np.array(b['hits'])[cross])
        tests[f'{new} vs {base} ({role})'] = {'all_288': all_test, 'cross_day_157': cross_test}
        print(f"{new} vs {base} ({role}): 288 probe chỉ {base} đúng {all_test['only_a']}, chỉ {new} đúng {all_test['only_b']}, "
              f"p = {all_test['mcnemar_exact_p']:.4f} | khác ngày {cross_test['only_a']}/{cross_test['only_b']}, "
              f"p = {cross_test['mcnemar_exact_p']:.4f}")

attributes = {}
for name in V5_MODELS:
    path = REPORTS / f'34_{name}_attributes.json'
    if path.is_file():
        attributes[name] = json.loads(path.read_text(encoding='utf-8'))
        last = attributes[name].get('last_epoch25', {})
        print(name, 'thuộc tính (epoch 25):', {a: f"{v['balanced_accuracy']:.1%}" for a, v in last.items()
                                                if isinstance(v, dict) and 'balanced_accuracy' in v})

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, s in results.items():
    if '(tốt nhất' in name:
        continue
    ranks = sorted(int(k) for k in s['cmc_all'])
    axes[0].plot(ranks, [s['cmc_all'][str(k)] for k in ranks], marker='.', label=name)
axes[0].set(xlabel='Rank', ylabel='Tỉ lệ nhận đúng', title='CMC trên 288 probe test v5 (68 gallery)', ylim=(0, 1.01))
for name, roc in curves.items():
    axes[1].plot(roc['far'], roc['tar'], label=name)
axes[1].set(xscale='log', xlim=(1e-4, 1), xlabel='FAR', ylabel='TAR', title='ROC (probe × gallery)')
for axis in axes:
    axis.grid(alpha=.3); axis.legend(fontsize=7)
fig.tight_layout(); fig.savefig(REPORTS / '34_v5_summary.png', dpi=150); plt.show()
(REPORTS / '34_v5_summary.md').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')
fs.write_json(REPORTS / '34_v5_summary.json', {
    'protocol': protocol_v5['protocol_version'], 'protocol_sha256': protocol_v5['protocol_sha256'],
    'primary': 'epoch 25 (fixed before training); best-on-test rows are optimistic',
    'results': {k: {kk: vv for kk, vv in v.items() if kk != 'hits'} for k, v in results.items()},
    'mcnemar': tests, 'attributes': attributes, 'reference_reported': REFERENCE_REPORTED})
"""
V5_VARIANTS = [("34_Train_C1V5R2P2D_MTL_Protocol_v5_Colab.ipynb", "C1V5R2P2D", ("34",))]  # default run first; MT/MTD build on it

# Notebook 36 (2026-12-13): C1V5 with NO pretraining (random-init ConvNeXt Small in both branches) + multi-task heads.
# Defined after V5_SUMMARY so notebook 34's embedded run list stays as it was built.
V5S_RUNS = ("C1V5MTS", "C1V5S")
V5_RUNS = V5_RUNS + V5S_RUNS
V5S_INTRO = """# 36 — Protocol v5: C1V5 không pretrain + học đa nhiệm (C1V5MTS)

**Câu hỏi.** Học đa nhiệm (đoán kính, cảm xúc) giúp được bao nhiêu khi backbone **không có bất kỳ trọng số huấn luyện
sẵn nào** (không ImageNet, không DigiFace)? Đây là phiên bản trên mô hình của đồ án này của thí nghiệm "không pretrain
+ multi-task" chạy song song bằng code của đồ án tham chiếu (`external/minh_repro`, cờ `--no-pretrain`).

**Protocol v5** như notebook 34: train 352 người / 2.621 phiên, test 68 người, 288 probe (157 khác ngày), không có
validation. Kết quả chính là **epoch 25, cố định trước khi chạy**; `best.pt` (chọn trên test) chỉ là số lạc quan.

| # | RUN_ID | Công thức | So với |
|---|---|---|---|
| 1 | **C1V5MTS** | C1V5 khởi tạo ngẫu nhiên cả hai nhánh + **đầu kính và cảm xúc** trên embedding dùng chung (như C1V5MT) | C1V5, C1V5S |
| 2 | C1V5S | C1V5 khởi tạo ngẫu nhiên, **không** đầu thuộc tính: đối chứng để tách tác dụng của đa nhiệm | C1V5 |

**Khác C1V5 ở đúng ba điểm** (thêm đầu thuộc tính ở C1V5MTS là điểm thứ tư):
- `pretrained = false`: ConvNeXt Small khởi tạo ngẫu nhiên, không tải `IMAGENET1K_V1`, không `backbone_init.pt`;
- `freeze_epochs = 0`, `unfreeze_warmup_epochs = 0`: đóng băng một backbone ngẫu nhiên là vô nghĩa;
- `backbone_lr = 3e-4` (bằng LR của đầu) thay vì 3e-5 của fine-tune: với LR fine-tune, backbone ngẫu nhiên gần như
  không học được trong 25 epoch.

Không dùng công thức R2 (chống lệch đợt chụp) để giữ đúng nền C1V5. Đầu thuộc tính giống C1V5MT: MLP 128 chiều,
cross-entropy cân bằng lớp, trọng số nhiệm vụ theo độ bất định (Kendall 2018), không đảo gradient.

**Kỳ vọng.** Với 352 người, train từ đầu sẽ kém hơn nhiều so với C1V5 (pretrain ImageNet). Câu hỏi chính là
C1V5MTS so với C1V5S (cùng không pretrain, chỉ khác đầu thuộc tính).

**So sánh cố định trước khi chạy** (McNemar chính xác, 288 probe và 157 probe khác ngày, epoch 25):
C1V5MTS vs C1V5S (tác dụng của đa nhiệm khi không pretrain), C1V5S vs C1V5 (giá trị của pretrain ImageNet),
C1V5MTS vs C1V5, C1V5MTS vs C1V5MT.

**Cách chạy.** Mỗi run một phiên Colab, chỉ đổi `RUN_ID`; ~2,5–3 giờ trên T4/L4. Lượt đầu có thể đặt
`STOP_AFTER_EPOCHS=1`, sau đó `None` và chạy lại toàn bộ (tự tiếp tục từ `last.pt`). Không cần thư mục DigiFace.
Giữ `CLEAN_ROOT_ORPHANS = True`, còn ≥ 15 GB trống. Bảng cuối đọc mọi bank `C1V5*` có trên Drive (của notebook 34
và 36).

**Đầu ra.** `DATN/final/runs/<run_dir>/`, bank `DATN/final/banks/<RUN_ID>_last.npz` (epoch 25) và `<RUN_ID>_best.npz`,
`DATN/final/reports/36_<RUN_ID>_attributes.json`, `36_<RUN_ID>_normal_frame.json`, `36_v5_scratch_summary.{json,md,png}`.
"""
V5S_PARAM_NOTE = "'C1V5MTS' (không pretrain + đa nhiệm, mặc định) → 'C1V5S' (không pretrain, không đa nhiệm: đối chứng)"
V5S_SUMMARY = (V5_SUMMARY
    .replace("V5_MODELS = " + repr(("C1V5R2P2D", "C1V5MT", "C1V5MTD", "C1V5P2D", "C1V5R2", "C1V5")),
             "V5_MODELS = " + repr(("C1V5MTS", "C1V5S", "C1V5", "C1V5MT", "C1V5R2P2D", "C1V5MTD", "C1V5P2D", "C1V5R2")))
    .replace("""PAIRS = [('C1V5R2P2D', 'C1V5MT'), ('C1V5R2P2D', 'C1V5MTD'), ('C1V5MT', 'C1V5MTD'),  # core
         ('C1V5R2P2D', 'C1V5P2D'), ('C1V5R2P2D', 'C1V5R2'), ('C1V5R2P2D', 'C1V5')]  # optional ablations""",
             """PAIRS = [('C1V5S', 'C1V5MTS'), ('C1V5', 'C1V5S'),  # core: multi-task without pretraining; value of pretraining
         ('C1V5', 'C1V5MTS'), ('C1V5MT', 'C1V5MTS')]""")
    .replace("path = REPORTS / f'34_{name}_attributes.json'",
             "path = next((p for p in (REPORTS / f'36_{name}_attributes.json', REPORTS / f'34_{name}_attributes.json')\n"
             "                 if p.is_file()), REPORTS / f'36_{name}_attributes.json')")
    .replace("'34_v5_summary", "'36_v5_scratch_summary"))
if V5S_SUMMARY.count("36_v5_scratch_summary") != 3 or "('C1V5S', 'C1V5MTS')" not in V5S_SUMMARY \
        or "'C1V5MTS', 'C1V5S', 'C1V5'" not in V5S_SUMMARY or "36_{name}_attributes" not in V5S_SUMMARY:
    raise ValueError("V5_SUMMARY changed: update V5S_SUMMARY")
V5S_VARIANTS = [("36_Train_C1V5MTS_Scratch_MTL_Protocol_v5_Colab.ipynb", "C1V5MTS", ("36",))]

# Notebook 38 (2026-12-20): the reference thesis' multi-task scheme (five attributes split off by cascaded attention,
# each classified, plus a gradient-reversed head per attribute on the remainder) on ImageNet-initialized backbones,
# instead of the DigiFace init of C1V5MT/MTD. Defined after V5S so notebooks 34 and 36 stay as they were built.
V5M_RUNS = ("C1V5R2MTR", "C1V5MTR")
V5_RUNS = V5_RUNS + V5M_RUNS
V5_NO_INIT_RUNS = V5S_RUNS + V5M_RUNS   # no DigiFace backbone_init.pt
CAPTURE_SHIFT_RUNS = CAPTURE_SHIFT_RUNS + ("C1V5R2MTR",)
V5M_INTRO = """# 38 — Protocol v5: học đa nhiệm theo cách của đồ án tham chiếu, khởi tạo ImageNet (C1V5R2MTR)

**Hai câu hỏi.**
1. Kết quả của đồ án có phải chỉ nhờ khởi tạo từ dữ liệu mặt lớn (DigiFace-1M) không? Trên test v5: C1V5R2 (ImageNet)
   271/288, C1V5R2P2D (DigiFace) 276/288. Ở đây bỏ DigiFace, quay về **ImageNet**, đúng loại khởi tạo đồ án tham chiếu dùng
   (ConvNeXt-V2 ImageNet), rồi thêm học đa nhiệm đầy đủ như họ.
2. Học đa nhiệm có cải thiện gì không? C1V5MT/C1V5MTD (trên DigiFace, 2 thuộc tính, không đối kháng) không khác C1V5R2P2D
   (p = 1.0). Ở đây đo lại khi không có DigiFace và với sơ đồ đa nhiệm đầy đủ của đồ án tham chiếu.

Lưu ý: ImageNet cũng là dữ liệu lớn (1,28 triệu ảnh) nhưng **không phải ảnh mặt**; mọi run v5 (của đồ án và của đồ án tham
chiếu) đều khởi tạo ít nhất từ ImageNet, chỉ C1V5*P2D/MT/MTD thêm DigiFace.

**Sơ đồ đa nhiệm (theo code đồ án tham chiếu, `MTLFaceRecognition`).** Trên bản đồ đặc trưng cuối của mỗi nhánh (normal,
albedo), 5 khối attention (kênh + không gian, SPP) lần lượt tách đặc trưng **kính → râu → cảm xúc → tư thế → giới tính**;
mỗi phần tách ra qua BatchNorm + pooling vào một đầu phân loại thuộc tính đó (đầu dương). Sau mỗi bước, **phần còn lại** đi
qua **lớp đảo gradient (GRL, hệ số 1)** vào một đầu đoán chính thuộc tính vừa tách (đầu đối kháng): đầu này học đọc thuộc tính
còn sót, gradient đảo dấu đẩy thuộc tính đó ra khỏi phần đi tiếp. Phần còn lại sau bước cuối là đặc trưng nhận dạng. Tổng
cộng 10 loss phụ (5 dương + 5 đối kháng), cross-entropy cân bằng lớp, cộng theo trọng số bất định (Kendall 2018).

| # | RUN_ID | Công thức | So với |
|---|---|---|---|
| 1 | **C1V5R2MTR** | C1V5R2 (R2, ImageNet) + đa nhiệm kiểu tham chiếu | C1V5R2 (chỉ khác phần đa nhiệm), C1V5R2P2D (DigiFace thay cho đa nhiệm) |
| 2 | C1V5MTR (tùy chọn) | C1V5 (công thức C1 gốc, ImageNet, không R2) + cùng đa nhiệm | C1V5 |

Config của mỗi run chỉ khác run nền ở `attribute_heads` và `attribute_labels_path` (đã kiểm trong test).

**Vẫn khác đồ án tham chiếu** (chỉ phần đa nhiệm được làm giống): loss nhận dạng là contrastive + căn chỉnh của C1 (họ
dùng MagFace); hai nhánh ConvNeXt-S train đầu cuối (họ ghép hai mô hình đơn đã đóng băng); attention trên 768 kênh (họ
có lớp chuyển về 512); trọng số bất định **được học** (code của họ không đưa `log_vars` vào optimizer nên thực chất cố
định 0,5); ảnh 224 px (họ 112 px); 25 epoch.

**Rủi ro đã biết.** Giới tính (và phần lớn kính, râu) không đổi giữa các phiên của một người, tức là thông tin nhận dạng.
Đầu đối kháng giới tính gắn vào chính đặc trưng nhận dạng nên có thể làm hại nhận dạng. Vẫn giữ để đúng sơ đồ tham chiếu;
độ chính xác của các đầu đối kháng trên test (mục "Đầu thuộc tính") cho biết thuộc tính còn sót lại bao nhiêu.

**So sánh cố định trước khi chạy** (McNemar chính xác, 288 probe và 157 probe khác ngày, epoch 25):
C1V5R2MTR vs C1V5R2 (**chính**: tác dụng của đa nhiệm khi không có DigiFace); C1V5R2MTR vs C1V5R2P2D (đa nhiệm thay được
DigiFace không); C1V5R2P2D vs C1V5R2 (tác dụng của DigiFace, nhắc lại); nếu có C1V5MTR: C1V5MTR vs C1V5.

**Đọc kết quả.** Nếu C1V5R2MTR ≈ C1V5R2 thì đa nhiệm không giúp, kể cả khi không có DigiFace. Nếu C1V5R2MTR < C1V5R2P2D
thì phần chênh còn lại là do DigiFace. Dù thế nào, C1V5R2 (ImageNet, không đa nhiệm) đã đạt 271/288 = 94,1%, nên kết quả
của đồ án **không** chỉ nhờ DigiFace: phần lớn đến từ công thức C1 + R2 trên Photoface.

**Cách chạy.** Mỗi run một phiên Colab, chỉ đổi `RUN_ID`. Nặng hơn C1V5MTD (5 khối attention mỗi nhánh thay vì 2), dự
kiến 3–4 giờ trên L4. Lượt đầu nên đặt `STOP_AFTER_EPOCHS=1` để xem VRAM/tốc độ, sau đó `None` và chạy lại toàn bộ (tự tiếp
tục từ `last.pt`). Không cần thư mục DigiFace. Giữ `CLEAN_ROOT_ORPHANS = True`, còn ≥ 15 GB trống. Bảng cuối đọc mọi bank
`C1V5*` có trên Drive.

**Đầu ra.** `DATN/final/runs/<run_dir>/`, bank `DATN/final/banks/<RUN_ID>_last.npz` (epoch 25) và `<RUN_ID>_best.npz`,
`DATN/final/reports/38_<RUN_ID>_attributes.json`, `38_<RUN_ID>_normal_frame.json`, `38_v5_mtl_reference_summary.{json,md,png}`.
"""
V5M_PARAM_NOTE = "'C1V5R2MTR' (R2 + ImageNet + đa nhiệm kiểu tham chiếu, mặc định) → 'C1V5MTR' (tùy chọn: C1V5 gốc + cùng đa nhiệm)"
V5M_SUMMARY = (V5_SUMMARY
    .replace("V5_MODELS = " + repr(("C1V5R2P2D", "C1V5MT", "C1V5MTD", "C1V5P2D", "C1V5R2", "C1V5")),
             "V5_MODELS = " + repr(("C1V5R2MTR", "C1V5R2", "C1V5R2P2D", "C1V5MTR", "C1V5", "C1V5MT", "C1V5MTD", "C1V5P2D")))
    .replace("""PAIRS = [('C1V5R2P2D', 'C1V5MT'), ('C1V5R2P2D', 'C1V5MTD'), ('C1V5MT', 'C1V5MTD'),  # core
         ('C1V5R2P2D', 'C1V5P2D'), ('C1V5R2P2D', 'C1V5R2'), ('C1V5R2P2D', 'C1V5')]  # optional ablations""",
             """PAIRS = [('C1V5R2', 'C1V5R2MTR'),  # core: multi-task without DigiFace
         ('C1V5R2P2D', 'C1V5R2MTR'), ('C1V5R2', 'C1V5R2P2D'),  # multi-task vs DigiFace; value of DigiFace (repeat)
         ('C1V5', 'C1V5MTR')]  # optional run""")
    .replace("path = REPORTS / f'34_{name}_attributes.json'",
             "path = next((p for p in (REPORTS / f'38_{name}_attributes.json', REPORTS / f'34_{name}_attributes.json')\n"
             "                 if p.is_file()), REPORTS / f'38_{name}_attributes.json')")
    .replace("'34_v5_summary", "'38_v5_mtl_reference_summary"))
if V5M_SUMMARY.count("38_v5_mtl_reference_summary") != 3 or "('C1V5R2', 'C1V5R2MTR')" not in V5M_SUMMARY \
        or "'C1V5R2MTR', 'C1V5R2'" not in V5M_SUMMARY or "38_{name}_attributes" not in V5M_SUMMARY:
    raise ValueError("V5_SUMMARY changed: update V5M_SUMMARY")
# Attribute cell: also the adversary heads (balanced accuracy of reading each attribute from the remainder; 50% = removed).
V5M_ATTRIBUTES = V5_ATTRIBUTES
for _old, _new in (
        ("predictions, truth = {a: [] for a in attributes}, {a: [] for a in attributes}",
         "tasks = model.attribute_heads.task_names  # attribute heads, then '<attribute>:adversary' heads\n"
         "        predictions, truth = {a: [] for a in tasks}, {a: [] for a in tasks}"),
        ("                    for a in attributes:\n                        predictions[a]",
         "                    for a in tasks:\n                        predictions[a]"),
        ("                        for a in attributes:\n                            truth[a].append(int(labels[(row['id'], row['session'])][a]))",
         "                        for a in tasks:\n                            truth[a].append(int(labels[(row['id'], row['session'])][a.split(':')[0]]))"),
        ("'predicted_positives': int(sum(predictions[a]))} for a in attributes}",
         "'predicted_positives': int(sum(predictions[a]))} for a in tasks}"),
        ("for i, a in enumerate(attributes)}", "for i, a in enumerate(tasks)}"),
        ("f'34_{RUN_ID}_attributes.json'", "f'38_{RUN_ID}_attributes.json'"),
        ("(chỉ C1V5MT/C1V5MTD)", "(chỉ run đa nhiệm)"),
        ("'labels': 'encoded_metadata.csv binary encoding',",
         "'labels': 'encoded_metadata.csv binary encoding', 'adversary_note': '<attribute>:adversary = read from the "
         "gradient-reversed remainder; 50% balanced accuracy = attribute removed',")):
    if V5M_ATTRIBUTES.count(_old) != 1:
        raise ValueError(f"V5_ATTRIBUTES changed: update V5M_ATTRIBUTES ({_old[:40]!r})")
    V5M_ATTRIBUTES = V5M_ATTRIBUTES.replace(_old, _new)
V5M_VARIANTS = [("38_Train_C1V5R2MTR_Reference_MTL_ImageNet_Protocol_v5_Colab.ipynb", "C1V5R2MTR", ("38",))]

# Notebook 39 (2026-12-21): notebook 38's C1V5R2MTR collapsed once the backbone was unfrozen (reversed cross-entropy of
# five adversaries at GRL coefficient 1 on the identity path; positive and negative distances both went to 0). Same
# five attribute heads; bounded confusion adversaries only for session attributes, ramped in after unfreezing.
V5C_RUNS = ("C1V5R2MTC",)
V5_RUNS = V5_RUNS + V5C_RUNS
V5_NO_INIT_RUNS = V5_NO_INIT_RUNS + V5C_RUNS
CAPTURE_SHIFT_RUNS = CAPTURE_SHIFT_RUNS + V5C_RUNS
V5C_INTRO = """# 39 — Protocol v5: học đa nhiệm 5 thuộc tính với đối kháng có chặn, khởi tạo ImageNet (C1V5R2MTC)

**Vì sao có notebook này.** Notebook 38 (C1V5R2MTR) bị **sụp**: 114/288 ở epoch 25 so với 271/288 của C1V5R2. Hai epoch
đầu (backbone đóng băng) vẫn ~65%; khi mở backbone ở epoch 3, gradient đảo của 5 đầu đối kháng (GRL hệ số 1, đặt ngay trên
đường đi của đặc trưng nhận dạng) đổ vào cùng lúc: chuẩn gradient 8 → 125, đầu đối kháng bị đẩy tới chỗ **sai một cách chắc
chắn** (loss kính 0,37 → 6,5; đúng 14%), khoảng cách positive và negative trong batch cùng về 0 (mọi ảnh thành một điểm;
triplet dừng ở đúng margin 0,2, SupCon ở ln 2079) và không phục hồi. Đảo cross-entropy là mục tiêu **không bị chặn**.

**Bốn thay đổi so với notebook 38** (phần còn lại giữ nguyên: C1V5R2, ImageNet, 5 đầu thuộc tính tách tuần tự bằng
attention kính → râu → cảm xúc → tư thế → giới tính, trọng số bất định cho 5 đầu đó):
1. **Không đảo gradient.** Đầu đối kháng học bằng cross-entropy trên phần còn lại **đã tách gradient** (chỉ đầu học, đặc trưng
   không bị kéo). Đặc trưng nhận một **confusion loss**: cùng đầu đó (trọng số tách gradient) chấm phần còn lại thật, và loss
   đẩy dự đoán về phân phối đều, $-\\tfrac12\\sum_c\\log p_c \\ge \\ln 2$. Loss này **bị chặn dưới**: khi đầu đối kháng đã phân
   vân thì gradient tắt, không có vòng tự khuếch đại như GRL.
2. **Trọng số tăng dần từ lúc mở backbone**: 0 trong 2 epoch đóng băng, rồi tăng theo lịch DANN
   $\\lambda_p = 2/(1+e^{-10p})-1$ ($p$ tính từ epoch 3 đến epoch 25) tới trọng số đỉnh **0,3**.
3. **Chỉ đối kháng với thuộc tính đổi giữa các phiên**: kính, cảm xúc, tư thế. Bỏ đối kháng giới tính và râu: đây là thuộc
   tính gần như cố định theo người, ép đặc trưng nhận dạng "quên" chúng là mâu thuẫn trực tiếp với nhận dạng.
4. **Đối kháng không nằm trong trọng số bất định** (ở notebook 38, $s_k$ của đầu đối kháng tăng khi loss tăng, làm méo cân
   bằng); trọng số của nó là lịch ở mục 2.

| # | RUN_ID | Công thức | So với |
|---|---|---|---|
| 1 | **C1V5R2MTC** | C1V5R2 (R2, ImageNet) + 5 đầu thuộc tính + đối kháng có chặn (kính, cảm xúc, tư thế) | C1V5R2 (chỉ khác phần đa nhiệm), C1V5R2MTR (notebook 38), C1V5R2P2D (DigiFace) |

Config chỉ khác C1V5R2 ở `attribute_heads` và `attribute_labels_path` (đã kiểm trong test). Khi suy luận, đầu thuộc tính
và đầu đối kháng không dùng; embedding tính như notebook 38.

**So sánh cố định trước khi chạy** (McNemar chính xác, 288 probe và 157 probe khác ngày, epoch 25):
C1V5R2MTC vs C1V5R2 (**chính**: đa nhiệm khi không có DigiFace); C1V5R2MTC vs C1V5R2MTR (đối kháng có chặn so với GRL);
C1V5R2MTC vs C1V5R2P2D (đa nhiệm thay được DigiFace không); C1V5R2P2D vs C1V5R2 (nhắc lại).

**Tiêu chí "không sụp" ghi trước:** ở epoch 25, khoảng cách negative trung bình trong batch > 0,5 và Rank-1 ≥ 250/288.
Nếu không đạt, run được ghi là sụp như notebook 38.

**Đọc kết quả.** Đầu đối kháng ~50% (độ chính xác cân bằng trên test) mà Rank-1 giữ ≈ C1V5R2 nghĩa là phần còn lại đã bỏ
được thuộc tính phiên mà không hại nhận dạng. Đầu đối kháng vẫn đọc được thuộc tính (≫ 50%) nghĩa là trọng số 0,3 quá
nhỏ để tách. Rank-1 > C1V5R2 có ý nghĩa thì đa nhiệm giúp.

**Cách chạy.** Một phiên Colab, ~3–4 giờ trên L4. **Lượt đầu đặt `STOP_AFTER_EPOCHS=5`**: hai epoch đóng băng và ba epoch
đầu sau khi mở backbone, đúng đoạn notebook 38 bị sụp. Xem bảng chẩn đoán theo epoch (mục huấn luyện): chuẩn gradient phải
ở cỡ 10–30 (notebook 38: ~125), khoảng cách negative phải tăng (notebook 38: 0,06 ở epoch 4). Ổn thì đặt `None` và chạy lại
toàn bộ (tự tiếp tục từ `last.pt`). Không cần thư mục DigiFace. Giữ `CLEAN_ROOT_ORPHANS = True`, còn ≥ 15 GB trống.

**Đầu ra.** `DATN/final/runs/<run_dir>/`, bank `DATN/final/banks/<RUN_ID>_last.npz` (epoch 25) và `<RUN_ID>_best.npz`,
`DATN/final/reports/39_<RUN_ID>_attributes.json`, `39_<RUN_ID>_normal_frame.json`, `39_v5_mtl_confusion_summary.{json,md,png}`.
"""
V5C_PARAM_NOTE = "'C1V5R2MTC' (R2 + ImageNet + 5 đầu thuộc tính + đối kháng có chặn với kính/cảm xúc/tư thế)"
V5C_SUMMARY = (V5_SUMMARY
    .replace("V5_MODELS = " + repr(("C1V5R2P2D", "C1V5MT", "C1V5MTD", "C1V5P2D", "C1V5R2", "C1V5")),
             "V5_MODELS = " + repr(("C1V5R2MTC", "C1V5R2", "C1V5R2MTR", "C1V5R2P2D", "C1V5MT", "C1V5MTD", "C1V5", "C1V5P2D")))
    .replace("""PAIRS = [('C1V5R2P2D', 'C1V5MT'), ('C1V5R2P2D', 'C1V5MTD'), ('C1V5MT', 'C1V5MTD'),  # core
         ('C1V5R2P2D', 'C1V5P2D'), ('C1V5R2P2D', 'C1V5R2'), ('C1V5R2P2D', 'C1V5')]  # optional ablations""",
             """PAIRS = [('C1V5R2', 'C1V5R2MTC'),  # core: multi-task without DigiFace
         ('C1V5R2MTR', 'C1V5R2MTC'), ('C1V5R2P2D', 'C1V5R2MTC'),  # bounded vs reversed adversary; multi-task vs DigiFace
         ('C1V5R2', 'C1V5R2P2D')]  # value of DigiFace (repeat)""")
    .replace("path = REPORTS / f'34_{name}_attributes.json'",
             "path = next((p for p in (REPORTS / f'39_{name}_attributes.json', REPORTS / f'38_{name}_attributes.json',\n"
             "                           REPORTS / f'34_{name}_attributes.json') if p.is_file()),\n"
             "                REPORTS / f'39_{name}_attributes.json')")
    .replace("'34_v5_summary", "'39_v5_mtl_confusion_summary"))
if V5C_SUMMARY.count("39_v5_mtl_confusion_summary") != 3 or "('C1V5R2', 'C1V5R2MTC')" not in V5C_SUMMARY \
        or "'C1V5R2MTC', 'C1V5R2'" not in V5C_SUMMARY or "39_{name}_attributes" not in V5C_SUMMARY:
    raise ValueError("V5_SUMMARY changed: update V5C_SUMMARY")
V5C_ATTRIBUTES = V5M_ATTRIBUTES
for _old, _new in (
        ("tasks = model.attribute_heads.task_names  # attribute heads, then '<attribute>:adversary' heads",
         "tasks = model.attribute_heads.report_names  # attribute heads, then '<attribute>:adversary' heads"),
        # confusion adversaries are outside uncertainty weighting: log_vars has one entry per attribute head only
        ("for i, a in enumerate(tasks)}", "for i, a in enumerate(model.attribute_heads.task_names)}"),
        ("f'38_{RUN_ID}_attributes.json'", "f'39_{RUN_ID}_attributes.json'"),
        ("'adversary_note': '<attribute>:adversary = read from the gradient-reversed remainder; 50% balanced accuracy = "
         "attribute removed',",
         "'adversary_note': '<attribute>:adversary = head trained on the detached remainder (confusion adversary); "
         "50% balanced accuracy = attribute removed',")):
    if V5C_ATTRIBUTES.count(_old) != 1:
        raise ValueError(f"V5M_ATTRIBUTES changed: update V5C_ATTRIBUTES ({_old[:40]!r})")
    V5C_ATTRIBUTES = V5C_ATTRIBUTES.replace(_old, _new)
V5C_VARIANTS = [("39_Train_C1V5R2MTC_Confusion_MTL_ImageNet_Protocol_v5_Colab.ipynb", "C1V5R2MTC", ("39",))]
V5C_STABILITY = '''# Stability check per epoch (notebook 38 collapsed at epoch 3-4: gradient norm ~125, negative distance 0.06 -> 0).
# Pre-registered "no collapse" rule at epoch 25: mean in-batch negative distance > 0.5 and Rank-1 >= 250/288.
import pandas as pd
from IPython.display import display
rows = []
for r in history:
    d = r['objective_diagnostics']
    rows.append({'epoch': r['epoch'], 'Rank-1 /288': round(r['validation']['closed_set']['rank1'] * r['validation']['closed_set']['probe_count']),
                 'grad max': round(r['max_gradient_l2_before_clip'] or 0, 1),
                 'pos dist': round(d.get('mean_positive_distance', float('nan')), 3),
                 'neg dist': round(d.get('mean_negative_distance', float('nan')), 3),
                 'SupCon': round(d.get('supcon_loss', float('nan')), 2),
                 'w confusion': round(d.get('mean_confusion_weight', 0.0), 3),
                 **{f'adv {a} acc': round(d.get(f'mean_{a}_adversary_head_accuracy', float('nan')), 2)
                    for a in ('spectacles', 'emotion', 'pose')},
                 **{f'conf {a}': round(d.get(f'mean_{a}_confusion_loss', float('nan')), 3)
                    for a in ('spectacles', 'emotion', 'pose')}})
stability = pd.DataFrame(rows)
display(stability)
last = history[-1]
neg = last['objective_diagnostics'].get('mean_negative_distance', 0.0)
r1 = round(last['validation']['closed_set']['rank1'] * last['validation']['closed_set']['probe_count'])
if last['epoch'] == 25:
    print('Tiêu chí không sụp (epoch 25):', 'ĐẠT' if neg > 0.5 and r1 >= 250 else 'KHÔNG ĐẠT (ghi là sụp)',
          f'| neg dist {neg:.3f}, Rank-1 {r1}/288')
else:
    print(f'Mới tới epoch {last["epoch"]}: neg dist {neg:.3f}, Rank-1 {r1}/288. Chuẩn gradient nên ở cỡ 10-30 và '
          'neg dist tăng dần; nếu neg dist < 0.1 sau epoch 4 thì dừng (đã sụp).')
'''


# Seen on 2026-12-02/03 (NB28): each time faceid.train replaces last.pt/best.pt on the Colab Drive mount (write .tmp,
# rename over the old file), the OLD 1.6 GB file is detached from the run folder and reappears in My Drive root,
# still counting against the quota (~3.2 GB per epoch, enough to fill a 100 GB Drive mid-run).
ORPHAN_JANITOR = '''# Root-orphan janitor: while training runs, a background thread permanently deletes (Drive API, no Trash) the old
# last.pt/best.pt copies that the Colab Drive mount leaves in My Drive root when a checkpoint is replaced.
# It only deletes files that are ALL of: named last.pt/best.pt (also "best (3).pt" or .tmp), owned by this account, > 100 MB,
# modified after this run folder was created, and either directly in My Drive root / without a parent, or already
# in the Trash. Checkpoints inside run folders are never touched.
import threading, datetime, re
ORPHAN_NAME = re.compile(r'^(last|best)( \\(\\d+\\))?\\.pt(\\.tmp)?$')  # last.pt, best (3).pt, last.pt.tmp
ORPHAN_MIN_BYTES = 100 * 2**20
ORPHAN_SWEEP_SECONDS = 120
ORPHAN_LOG = RUN_ROOT / 'logs/orphan_janitor.jsonl'

def _drive_service():
    from googleapiclient.discovery import build
    return build('drive', 'v3', cache_discovery=False)  # one client per thread (httplib2 is not thread-safe)

ORPHAN_SINCE = None
if CLEAN_ROOT_ORPHANS:
    if DRIVE_SERVICE is None:
        from google.colab import auth
        auth.authenticate_user()
    _service = _drive_service()
    ORPHAN_ROOT_ID = _service.files().get(fileId='root', fields='id').execute()['id']
    try:  # earliest moment this run could have produced orphans (covers earlier sessions of a resumed run)
        ORPHAN_SINCE = _service.files().get(fileId=drive_file_id(RUN_ROOT), fields='createdTime').execute()['createdTime']
    except Exception as error:
        print('Không lấy được thời điểm tạo thư mục run, dùng 12 giờ trước:', repr(error))
    if ORPHAN_SINCE is None:
        ORPHAN_SINCE = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=12)).strftime('%Y-%m-%dT%H:%M:%SZ')

def sweep_root_orphans(service=None, verbose=True):
    if not CLEAN_ROOT_ORPHANS:
        return []
    service = service or _drive_service()
    query = f"(name contains 'last' or name contains 'best') and 'me' in owners and modifiedTime > '{ORPHAN_SINCE}'"
    found, token = [], None
    while True:
        page = service.files().list(q=query, fields='nextPageToken, files(id, name, parents, size, modifiedTime, trashed)',
                                    pageSize=100, pageToken=token).execute()
        found += page.get('files', [])
        token = page.get('nextPageToken')
        if not token:
            break
    deleted = []
    for item in found:
        parents = item.get('parents') or []
        orphan = item.get('trashed') or not parents or parents == [ORPHAN_ROOT_ID]
        if not orphan or not ORPHAN_NAME.match(item['name']) or int(item.get('size') or 0) < ORPHAN_MIN_BYTES:
            continue
        service.files().delete(fileId=item['id']).execute()
        record = {'time': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), 'id': item['id'],
                  'name': item['name'], 'gb': round(int(item['size']) / 2**30, 2), 'modified': item['modifiedTime'],
                  'where': 'trash' if item.get('trashed') else ('root' if parents else 'no_parent')}
        with ORPHAN_LOG.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\\n')
        deleted.append(record)
    if verbose and deleted:
        print(f"[janitor] xóa vĩnh viễn {len(deleted)} checkpoint mồ côi, {sum(r['gb'] for r in deleted):.1f} GB", flush=True)
    return deleted

def start_orphan_janitor():
    if not CLEAN_ROOT_ORPHANS:
        return None
    stop = threading.Event()
    def loop():
        service = _drive_service()
        while not stop.wait(ORPHAN_SWEEP_SECONDS):
            try:
                sweep_root_orphans(service)
            except Exception as error:  # never let the janitor break training; retry next sweep
                print('[janitor] lỗi, thử lại sau:', repr(error), flush=True)
    thread = threading.Thread(target=loop, name='orphan-janitor', daemon=True)
    thread.start()
    return stop, thread

def stop_orphan_janitor(janitor):
    if janitor is not None:
        janitor[0].set()
        janitor[1].join(timeout=60)

if CLEAN_ROOT_ORPHANS:
    print('Dọn checkpoint mồ côi ở gốc My Drive: bật, từ', ORPHAN_SINCE)
    sweep_root_orphans()  # leftovers from an earlier, interrupted session of this run
else:
    print('Dọn checkpoint mồ côi: TẮT, cần tự xóa last (n).pt / best (n).pt ở gốc My Drive và dọn Thùng rác')
'''
V4_TRAIN_CALL = "    run_logged(command, RUN_ROOT / 'logs/train.log', cwd=TRAINING_ROOT)\n"
V4_TRAIN_GUARDED = """    janitor = start_orphan_janitor()  # deletes the old checkpoints the Drive mount leaves in My Drive root
    try:
        run_logged(command, RUN_ROOT / 'logs/train.log', cwd=TRAINING_ROOT)
    finally:
        stop_orphan_janitor(janitor)
        try:
            sweep_root_orphans()
        except Exception as error:  # the cleanup cell sweeps again
            print('[janitor] lỗi khi dọn lần cuối:', repr(error))
"""
V4_CLEANUP_SWEEP = """
# The last checkpoint replacement may reach Drive after training ended: sweep the root once more.
if CLEAN_ROOT_ORPHANS:
    late = sweep_root_orphans()
    print('Checkpoint mồ côi còn sót đã xóa:', len(late))
"""


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of: {old[:80]}")
    return text.replace(old, new)


def loss_comparison_cells() -> list[str]:
    from tools import build_validation_report_notebook as v11
    protocols = v11.build().cells[2].source  # embedded v2/v3 validation manifests
    compare = "\n".join([LOSS_REPORT, v11.LOAD, v11.METRICS, v11.RUN, v11.TABLE, v11.SEEDS, LOSS_MCNEMAR,
                         v11.PLOT.replace("11_validation_all_models", "15_loss_ablation_vs_C1"),
                         v11.SAVE.replace("11_validation_all_models", "15_loss_ablation_vs_C1")])
    return [protocols, compare]


def build_notebook(bundle: dict, run_id: str = "C1B", name: str = NOTEBOOK_NAME, ablation=None):
    intro = INTRO
    if ablation is not None:
        catalog = json.loads((CONFIGS / "catalog.json").read_text(encoding="utf-8"))
        run_dir = next(e["run_dir"] for e in catalog["experiments"] if e["experiment_id"] == run_id)
        if run_id.startswith("C7"):
            intro = C7_INTRO.format(key=ablation[0], run_id=run_id, seed_note=ablation[1], run_dir=run_dir)
        elif run_id in FR_RUNS:
            intro = FR_INTRO
        elif run_id in PRETRAIN_RUNS:
            intro = PRETRAIN_INTRO
        elif run_id in V5S_RUNS:
            intro = V5S_INTRO
        elif run_id in V5M_RUNS:
            intro = V5M_INTRO
        elif run_id in V5C_RUNS:
            intro = V5C_INTRO
        elif run_id in V5_RUNS:
            intro = V5_INTRO
        elif run_id in V4_RUNS:
            intro = (V4E_INTRO if run_id == "C1V4E" else V4R_INTRO if run_id in V4R_RUNS
                     else V4B_INTRO if run_id in V4B_RUNS else V4P_INTRO if run_id in V4P_RUNS else V4_INTRO)
        elif run_id in DUP_RUNS:
            intro = DUP_INTRO.format(key=ablation[0], run_id=run_id, title=ablation[1], old=DUP_PAIRS[run_id],
                                     detail=DUP_DETAIL[run_id], run_dir=run_dir)
        elif run_id in LOSS_RUNS:
            intro = LOSS_INTRO.format(key=ablation[0], run_id=run_id, title=ablation[1], detail=ablation[2], run_dir=run_dir)
        else:
            intro = ABLATION_INTRO.format(key=ablation[0], run_id=run_id, branch=ablation[1], run_dir=run_dir)
    params = [("RUN_ID", repr(run_id), "'C1'..'C6', 'C1B' (seed B), 'C1A'/'C1N' (một nhánh), 'C7'/'C7B' (che mắt/miệng + chuẩn hóa albedo), 'C1O'/'C1T'/'C1S'/'C1P' (người một ảnh chỉ làm negative, đổi hàm mất mát), 'C1TD'/'C1SD'/'C1PD' (như C1T/C1S/C1P, người một ảnh làm positive)"),
              ("RESUME", "'auto'", "'auto' = tự resume từ last.pt nếu có; False = run mới"),
              ("STOP_AFTER_EPOCHS", "1", "None để chạy hết 25 epoch"),
              ("NUM_WORKERS", "2", "không đổi kết quả (seed theo mẫu)"),
              ("BANK_BATCH_SIZE", "32", ""),
              ("TEACHER_PATH", TEACHER_DRIVE, "file thầy FR (chỉ C2/C4/C5/C6), kiểm SHA256")]
    if run_id in FR_RUNS:
        params[-1:] = [("FR_ONNX", FR_ONNX_DRIVE, "w600k_r50.onnx của notebook 02, kiểm SHA256")]
    if run_id in PRETRAIN_RUNS:
        params[0] = ("RUN_ID", repr(run_id), "'C1P2D' (cả hai nhánh từ DigiFace) hoặc 'C1P2DA' (chỉ nhánh albedo)")
        params[-1:] = [("BACKBONE_INIT", BACKBONE_INIT_DRIVE, "backbone_init.pt của notebook 25, kiểm SHA256")]
    if run_id in V5_RUNS:
        params[0] = ("RUN_ID", repr(run_id), V5S_PARAM_NOTE if run_id in V5S_RUNS
                     else V5M_PARAM_NOTE if run_id in V5M_RUNS else V5C_PARAM_NOTE if run_id in V5C_RUNS
                     else V5_PARAM_NOTE)
        params.pop()  # no FR teacher
        params.append(("PLACEHOLDER", "None", ""))
    if run_id in V4_RUNS:
        params[0] = ("RUN_ID", repr(run_id), "C1V4 + đầu đối kháng biểu cảm (gradient reversal)" if run_id == "C1V4E"
                     else V4R_PARAM_NOTE if run_id in V4R_RUNS
                     else "C1V4 với seed B = 20261023 (mốc thứ hai)" if run_id in V4B_RUNS
                     else V4P_PARAM_NOTE if run_id in V4P_RUNS
                     else "C1 huấn luyện lại trên train protocol v4")
        params.pop()  # no FR teacher
        params.append(("PLACEHOLDER", "None", ""))  # replaced below with the deletion switches
    if run_id in LOSS_RUNS or run_id in FR_RUNS or run_id in DUP_RUNS or run_id in PRETRAIN_RUNS or run_id in V4_RUNS + V5_RUNS:
        params[-1:-1] = [("DELETE_LAST_AFTER", "True", "xóa last.pt khi run đã xong để tiết kiệm Drive"),
                         ("DELETE_BEST_AFTER", "False", "True = xóa cả best.pt sau khi bank đã kiểm tra (mất khả năng đóng gói run đó)"),
                         ("PERMANENT_DELETE", "True", "xóa vĩnh viễn qua Drive API, không vào Thùng rác")]
    if run_id in V4_RUNS + V5_RUNS:
        params.append(("CLEAN_ROOT_ORPHANS", "True",
                       "xóa vĩnh viễn last.pt/best.pt cũ mà Drive để lại ở gốc My Drive khi ghi đè checkpoint"))
    if run_id in V4P_RUNS + V5_RUNS and run_id not in V5_NO_INIT_RUNS:
        params.append(("BACKBONE_INIT", BACKBONE_INIT_DRIVE, "backbone_init.pt của notebook 25 (DigiFace), kiểm SHA256"))
    params = [p for p in params if p[0] != "PLACEHOLDER"]
    cells = final.base_cells(bundle, params, "required")
    config_cell, bank_cell = CONFIG, BANK_EVAL
    if run_id in V4_RUNS + V5_RUNS:  # no test split: test manifests stay unset, banks hold train + validation only
        config_cell = _replace_once(CONFIG, "    config[field] = str(MANIFESTS[split])",
                                    "    config[field] = str(MANIFESTS[split]) if split in MANIFESTS else None")
        if run_id in V5_RUNS:  # binary attribute labels (spectacles, emotion) ship with protocol v5
            config_cell = _replace_once(config_cell, "    config['attribute_labels_path'] = str(FINAL_ASSETS / 'attribute_labels.csv')",
                                        "    config['attribute_labels_path'] = str(V5_LABELS)")
        bank_cell = _replace_once(BANK_EVAL, "reusable, reason = fs.bank_status(bank_path, best_sha, need_flip=True)\n    if not reusable and",
                                  "reusable, reason = fs.bank_status(bank_path, best_sha, splits=SPLITS, need_flip=True)\n    if not reusable and")
        bank_cell = _replace_once(bank_cell, "        reusable, reason = fs.bank_status(bank_path, best_sha, need_flip=True)",
                                  "        reusable, reason = fs.bank_status(bank_path, best_sha, splits=SPLITS, need_flip=True)")
        if run_id in V4P_RUNS + V5_RUNS and run_id not in V5_NO_INIT_RUNS:  # DigiFace backbone init, checked against notebook 25's pretrain_report.json
            config_cell = _replace_once(config_cell, "RUN_ROOT.mkdir(parents=True, exist_ok=True)\n",
                                        PRETRAIN_CONFIG + "RUN_ROOT.mkdir(parents=True, exist_ok=True)\n")
        bank_cell = _replace_once(bank_cell, """    print(f"Tốt nhất ({best_row['variant']}): khác ngày {xd['correct']}/178, toàn bộ {cs['correct']}/215")
    print('MỤC TIÊU 95%:', 'ĐẠT' if xd['correct'] >= 170 and cs['correct'] >= 205 else
          f"chưa đạt (cần ≥170/178 và ≥205/215; M0 = 164/178)")""",
                                  """    print(f"Tốt nhất ({best_row['variant']}): khác ngày {xd['text']} ({xd['rank1']:.2%}), toàn bộ {cs['text']} ({cs['rank1']:.2%})")
    print('MỤC TIÊU 95% khác ngày:', 'ĐẠT' if xd['rank1'] >= 0.95 else 'chưa đạt')""")
    parts = [("md", intro), *[("code", c) for c in cells],
             ("md", "## Cấu hình run (từ catalog contrastive, kiểm SHA)\n"), ("code", f"TEACHER_SHA256 = {bundle['teacher_sha256']!r}\n" + (
                 f"FR_ONNX_SHA256 = {FR_ONNX_SHA256!r}\n" + CONFIG.replace(
                     "RUN_ROOT.mkdir(parents=True, exist_ok=True)\n", FR_CONFIG + "RUN_ROOT.mkdir(parents=True, exist_ok=True)\n")
                 if run_id in FR_RUNS else
                 CONFIG.replace("RUN_ROOT.mkdir(parents=True, exist_ok=True)\n",
                                PRETRAIN_CONFIG + "RUN_ROOT.mkdir(parents=True, exist_ok=True)\n")
                 if run_id in PRETRAIN_RUNS else config_cell)),
             ("md", "## Kiểm tra augmentation (view dùng làm positive)\n\nMỗi cặp hàng: normal (đỏ = phải, xanh lá = lên) và albedo.\n"),
             # Show the fused 6-channel view: single-branch ablations augment exactly this tensor before slicing.
             ("code", final.AUGMENT_CHECK.replace("run_config['modality']", "'normal_albedo'")),
             ("md", "## Kiểm tra sampler P×K\n\nMột epoch: số người/phiên được duyệt, tỉ lệ nhóm có positive khác ngày, tỉ lệ nhóm dùng view augmentation.\n"),
             ("code", SAMPLER_CHECK + V4R_SAMPLER_EXTRA if run_id in CAPTURE_SHIFT_RUNS + V5_RUNS else SAMPLER_CHECK),
             ("md", "## Train\n\nLần đầu 1 epoch để kiểm tra VRAM/tốc độ; sau đó chạy hết với `STOP_AFTER_EPOCHS=None`.\n"),
             ("code", _replace_once(TRAIN, V4_TRAIN_CALL, V4_TRAIN_GUARDED) if run_id in V4_RUNS + V5_RUNS else TRAIN),
             ("md", "## Đường học\n\nTriplet phải còn active (khác với M1/M4 trước đây về 0 từ epoch 5).\n"),
             ("code", CURVES), *([("md", "## Kiểm tra ổn định theo epoch\n"), ("code", V5C_STABILITY)]
                                 if run_id in V5C_RUNS else []),
             ("md", "## Bank của best.pt và đánh giá validation\n"), ("code", bank_cell)]
    if run_id in CAPTURE_SHIFT_RUNS + V5_RUNS:
        index = next(i for i, part in enumerate(parts) if part[1].startswith("## Kiểm tra sampler"))
        parts[index:index] = [
            ("md", "## Kiểm tra khung normal theo đợt chụp\n\nGóc giữa pháp tuyến trung bình của hai đợt (≤ 120 ảnh train "
                   "mỗi đợt) trước và sau `face_mean_frame`; phải giảm từ ~29° xuống vài độ, nếu không notebook dừng.\n"),
            ("code", V4R_FRAME_CHECK if run_id in V4R_RUNS else _replace_once(
                V4R_FRAME_CHECK, "f'30_{RUN_ID}_normal_frame.json'",
                f"f'{'36' if run_id in V5S_RUNS else '38' if run_id in V5M_RUNS else '39' if run_id in V5C_RUNS else '34'}_{{RUN_ID}}_normal_frame.json'" if run_id in V5_RUNS else "f'32_{RUN_ID}_normal_frame.json'"))]
    if run_id in FR_RUNS:
        index = next(i for i, part in enumerate(parts) if part[1] == SAMPLER_CHECK)
        parts[index - 1:index - 1] = [("md", "## Kiểm tra epoch 0: từng nhánh FR phải bằng FR gốc\n"), ("code", FR_CHECK)]
    if run_id in V4_RUNS + V5_RUNS:
        index = next(i for i, part in enumerate(parts) if part[1].startswith("## Train\n"))
        parts[index:index] = [
            ("md", "## Dọn checkpoint mồ côi ở gốc My Drive\n\nKhi `faceid.train` ghi đè `last.pt`/`best.pt` trên Drive "
                   "mount của Colab, bản cũ (1,6 GB) bị tách khỏi thư mục run và hiện ra ở gốc My Drive (thấy trên máy "
                   "là `last (1).pt`, `best (2).pt`…), vẫn tính vào dung lượng: khoảng 3,2 GB mỗi epoch. Ô này định nghĩa "
                   "luồng dọn chạy song song với ô Train, cứ 2 phút xóa vĩnh viễn các bản đó qua Drive API. Nhật ký ở "
                   "`logs/orphan_janitor.jsonl` của run.\n"),
            ("code", ORPHAN_JANITOR)]
        parts[1 + len(cells):1 + len(cells)] = [
            ("md", "## Protocol v4: đổi manifest (train 320 người, validation 100 người, không có test)\n"),
            ("code", f"PROTOCOL_V4_SUMMARY_SHA256 = {final.digest((PROTOCOL_V4 / 'summary.json').read_bytes())!r}\n" + V4_PROTOCOL)
        ] if run_id in V4_RUNS else [
            ("md", "## Protocol v5 (train 352 người, test 68 người, không có validation)\n"),
            ("code", f"PROTOCOL_V5_SUMMARY_SHA256 = {final.digest((PROTOCOL_V5 / 'summary.json').read_bytes())!r}\n" + V5_PROTOCOL)]
    if run_id in LOSS_RUNS or run_id in FR_RUNS or run_id in DUP_RUNS or run_id in PRETRAIN_RUNS or run_id in V4_RUNS + V5_RUNS:
        parts[1 + len(cells):1 + len(cells)] = [
            ("md", "## Xóa checkpoint vĩnh viễn (không qua Thùng rác)\n\nÔ này hỏi quyền Drive một lần: chấp nhận trước khi rời máy.\n"),
            ("code", DELETE_HELPERS)]
        if run_id in V5_RUNS:  # both need last.pt/best.pt: before the cleanup cell
            parts += [("md", "## Bank epoch 25 (kết quả chính của v5)\n\nKhông có validation nên không chọn epoch: lấy epoch cuối, "
                             "cố định trước khi chạy.\n"), ("code", V5_LAST_BANK),
                      ("md", "## Đầu thuộc tính trên test v5 (chỉ run đa nhiệm)\n\nĐộ chính xác cân bằng của đầu kính và đầu "
                             "cảm xúc trên 356 phiên test (50% = đoán ngẫu nhiên).\n"),
                      ("code", _replace_once(_replace_once(V5_ATTRIBUTES, "f'34_{RUN_ID}_attributes.json'", "f'36_{RUN_ID}_attributes.json'"),
                                             "(chỉ C1V5MT/C1V5MTD)", "(chỉ C1V5MT/C1V5MTD/C1V5MTS)")
                       if run_id in V5S_RUNS else V5M_ATTRIBUTES if run_id in V5M_RUNS else V5C_ATTRIBUTES if run_id in V5C_RUNS else V5_ATTRIBUTES)]
        parts += [("md", "## Dọn checkpoint\n"), ("code", CLEANUP + V4_CLEANUP_SWEEP if run_id in V4_RUNS + V5_RUNS else CLEANUP)]
        if run_id in LOSS_RUNS:
            parts += [("md", "## So sánh với C1 trên validation v2 và v3\n"), *[("code", c) for c in loss_comparison_cells()]]
        elif run_id in DUP_RUNS:
            protocols, compare, allpairs = dup_comparison_cells()
            parts += [("md", "## So sánh với C1 và các run cũ (C1O/C1T/C1S/C1P) trên validation v2 và v3\n"),
                      ("code", protocols), ("code", compare),
                      ("md", "## Validation 2 (mọi tổ hợp gallery/probe)\n"), ("code", allpairs)]
        elif run_id in V5_RUNS:
            parts += [("md", "## Tổng hợp protocol v5: các run và InsightFace\n\nEpoch 25 là kết quả chính; dòng "
                             "\"tốt nhất trên test\" chọn epoch trên chính test nên lạc quan. McNemar chính xác trên "
                             "288 probe và 157 probe khác ngày, các cặp cố định trước khi chạy.\n"),
                      ("code", V5S_SUMMARY if run_id in V5S_RUNS else V5M_SUMMARY if run_id in V5M_RUNS else V5C_SUMMARY if run_id in V5C_RUNS else V5_SUMMARY)]
        elif run_id in PRETRAIN_RUNS:
            parts += [("md", "## So sánh với C1/C1B trên validation 2 (mọi tổ hợp gallery/probe)\n"),
                      ("code", PRETRAIN_ALLPAIRS)]
        elif run_id in V4_RUNS:
            subsets = V4_SUBSETS if run_id == "C1V4" else _replace_once(
                V4_SUBSETS, "f'28_{RUN_ID}_subsets.json'", f"f'{'30' if run_id in V4R_RUNS else '31' if run_id in V4B_RUNS else '32' if run_id in V4P_RUNS else '29'}_{{RUN_ID}}_subsets.json'")
            parts += [("md", "## Tách validation: 35 người cũ và 65 người mới\n\n"
                             "Nhóm 35 người cũ chấm như validation v2 (cùng gallery, cùng probe), so được với C1 = 174/178.\n"),
                      ("code", subsets)]
            if run_id == "C1V4E":
                parts += [("md", "## So sánh với C1V4 (cùng validation v4)\n\nRank-1, McNemar chính xác trên từng probe khác "
                                 "ngày, lỗi theo biểu cảm giống/khác ảnh đăng ký, và mức biểu cảm còn đọc được từ embedding "
                                 "(hồi quy logistic cân bằng, train → validation; 50% = ngẫu nhiên).\n"),
                          ("code", V4E_COMPARE)]
            if run_id in V4R_RUNS:
                parts += [("md", "## So sánh với C1V4 và ensemble R3\n\nRank-1 khác ngày, McNemar chính xác trên từng probe, "
                                 "lỗi theo cùng/khác đợt chụp với ảnh đăng ký và theo khoảng cách ngày. R3 = trung bình "
                                 "cosine của C1V4R2 và C1V4R2B (trọng số bằng nhau), chỉ chấm khi có đủ hai bank.\n"),
                          ("code", V4R_COMPARE)]
            if run_id in V4B_RUNS:
                parts += [("md", "## So sánh hai seed mỗi công thức\n\nChính (cố định trước): ensemble mốc C1V4 + C1V4B so với "
                                 "R3 = C1V4R2 + C1V4R2B. Thêm trung bình ± độ lệch hai seed, trung bình epoch 21–25 và các cặp "
                                 "cùng seed.\n"),
                          ("code", V4B_COMPARE)]
            if run_id in V4P_RUNS:
                parts += [("md", "## So sánh khởi tạo DigiFace với các run v4 trước\n\nChính (cố định trước): C1V4P2D so với "
                                 "C1V4 (chỉ khác khởi tạo backbone). Thêm C1V4R2P2D so với C1V4R2 và C1V4P2D, ensemble P2D "
                                 "(C1V4P2D + C1V4R2P2D) so với R3, lỗi khác đợt, lỗi hạng 2–3, lỗi \"cứng\" được sửa và "
                                 "trung bình epoch 21–25.\n"),
                          ("code", V4P_COMPARE)]
        else:
            parts += [("md", "## So sánh trên validation 2 (mọi tổ hợp gallery/probe)\n"), ("code", FR_ALLPAIRS)]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else final.code_cell(source)
        cell["id"] = f"contrastive{name[:2]}-{index:02d}"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": name, "provenance": []},
                         "experiment_series": "contrastive", "protocol_version": 5 if run_id in V5_RUNS else 4 if run_id in V4_RUNS else 2,
                         "accelerator": "GPU"}
    nbformat.validate(notebook)
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    for index, source in enumerate(code):
        compile(final.strip_magics(source), f"06_cell_{index}", "exec")
    hits = [token for source in code for token in final.TEST_SCORING_TOKENS if token in source]
    if hits:
        raise ValueError(f"Test scoring tokens in the contrastive notebook: {hits}")
    if sum(bundle["sha256"] in source for source in code) != 1:
        raise ValueError("Expected exactly one embedded runtime cell")
    return notebook


QUEUE_INTRO = """# 12 — Hàng đợi cải tiến chạy qua đêm: E1/E1B (từ C1) và E2/E2B (từ C7)

**Mục đích.** Thử hai cải tiến nhắm vào lỗi còn lại (probe có biểu cảm so với gallery trung tính; một phương thức bị
suy giảm như albedo rất tối), áp lên cả hai hướng C1 và C7, mỗi hướng hai seed:

1. **Positive khác biểu cảm.** Điểm biểu cảm của 2.371 phiên train tính sẵn từ landmark (độ mở môi trong, độ rộng
   miệng; `artifacts/final_selection/expression_scores.csv`). Với 91 người có cả ảnh trung tính lẫn ảnh biểu cảm,
   sampler luôn đặt một phiên trung tính và một phiên biểu cảm vào cùng nhóm positive. Tỉ lệ nhóm có cặp
   trung tính–biểu cảm tăng từ 14,2% (C1) lên 20,3%.
2. **Dropout phương thức** (xác suất 0,15): xóa toàn bộ nhánh pháp tuyến hoặc albedo của một view, buộc mỗi nhánh
   tự mang thông tin danh tính và giữ positive giữa view đủ và view thiếu một phương thức.

| Run | Gốc | Seed |
|---|---|---|
| E1 | C1 | 20261022 |
| E2 | C7 (che mắt/miệng + chuẩn hóa albedo) | 20261022 |
| E1B | C1B | 20261023 |
| E2B | C7B | 20261023 |

Mỗi run chỉ khác run gốc ở hai khóa trên. Chỉ validation; test niêm phong.

**Thời gian.** ~2–2,2 giờ mỗi run trên A100, cả hàng đợi ~9 giờ. Trên L4/T4 chậm hơn 1,5–3 lần: giữ
`RUN_IDS = ['E1', 'E2']`. Run được chạy **tuần tự** (không song song) để Drive không bị nghẽn khi ghi checkpoint.

**Gián đoạn.** Nếu Colab ngắt, mở lại và *Run all*: run đã xong được bỏ qua, run dở tự resume từ `last.pt`.
`DELETE_LAST_AFTER = True` xóa `last.pt` của run đã xong; `DELETE_BEST_AFTER = True` xóa thêm `best.pt` sau khi bank
của run đã được kiểm tra (khi đó không thể trích lại bank hay đóng gói run đó). Với `PERMANENT_DELETE = True`, tệp bị xóa
**vĩnh viễn qua Google Drive API, không vào Thùng rác** (Colab sẽ hỏi quyền truy cập Drive một lần ở ô kế tiếp: hãy
chấp nhận trước khi rời máy). Nếu API lỗi, notebook lùi về xóa thường (vào Thùng rác) và ghi lại. Cần ~3,2 GB trống
cho run đang chạy.

**Đầu ra.** `DATN/final/runs/<run>/`, bank `DATN/final/banks/<RUN_ID>_best.npz`, nhật ký hàng đợi
`DATN/final/reports/12_overnight_queue.json`, so sánh v2/v3 `DATN/final/reports/12_overnight_vs_C1_C7.{json,csv,md,png}`.
"""

DELETE_HELPERS = '''# Permanent deletion: os.remove/unlink on the Colab Drive mount only moves files to the Drive Trash
# (which still counts against the quota); the Drive API files().delete removes them without the Trash.
DRIVE_SERVICE = None
if PERMANENT_DELETE and (DELETE_LAST_AFTER or DELETE_BEST_AFTER):
    from google.colab import auth
    auth.authenticate_user()  # one consent prompt now, before the long queue starts
    from googleapiclient.discovery import build
    DRIVE_SERVICE = build('drive', 'v3', cache_discovery=False)
MY_DRIVE = Path('/content/drive/MyDrive')

def drive_file_id(path):
    path = Path(path)
    for _ in range(40):  # the Colab Drive mount exposes the file id as an extended attribute
        try:
            file_id = os.getxattr(str(path), 'user.drive.id').decode()
        except (OSError, AttributeError):
            break
        if not file_id.startswith('local-'):
            return file_id
        time.sleep(15)  # 'local-N' = upload still pending (the API does not know it); wait up to 10 minutes
    print('Chưa có ID Drive thật cho', path, '- tìm theo đường dẫn')
    parent = 'root'
    for part in path.relative_to(MY_DRIVE).parts:
        query = f"name = '{part}' and '{parent}' in parents and trashed = false"
        found = DRIVE_SERVICE.files().list(q=query, fields='files(id)', pageSize=2).execute()['files']
        if len(found) != 1:
            raise FileNotFoundError(f'Không xác định duy nhất "{part}" trên Drive ({len(found)} kết quả)')
        parent = found[0]['id']
    return parent

def remove_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        return 'absent'
    size_gb = round(path.stat().st_size / 2**30, 2)
    if DRIVE_SERVICE is not None:
        try:
            DRIVE_SERVICE.files().delete(fileId=drive_file_id(path)).execute()
            print(f'Đã xóa vĩnh viễn {path} ({size_gb} GB, không qua Thùng rác)')
            return 'deleted_permanently'
        except Exception as error:
            print('Xóa vĩnh viễn thất bại, chuyển sang xóa thường (vào Thùng rác):', repr(error))
    path.unlink()
    print(f'Đã xóa {path} ({size_gb} GB) — tệp nằm trong Thùng rác Drive')
    return 'moved_to_trash'
print('Xóa vĩnh viễn qua Drive API:', DRIVE_SERVICE is not None)
'''

QUEUE = '''import time, traceback
QUEUE_LOG = REPORTS / '12_overnight_queue.json'
queue_status = json.loads(QUEUE_LOG.read_text(encoding='utf-8')) if QUEUE_LOG.is_file() else {}
for RUN_ID in RUN_IDS:
    started = time.time()
    print('=' * 30, RUN_ID, '=' * 30, flush=True)
    previous = queue_status.get(RUN_ID, {})
    if previous.get('ok') and previous.get('training_complete') and (BANKS / f'{RUN_ID}_best.npz').is_file():
        # Finished earlier (its checkpoints may already be deleted): never retrain it.
        print('Đã xong ở lần chạy trước; bỏ qua.')
        continue
    try:
        exec(CONFIG_SRC)
        exec(TRAIN_SRC)
        exec(BANK_SRC)
        removed = {}
        if TRAINING_DONE and DELETE_LAST_AFTER:
            removed['last.pt'] = remove_checkpoint(last_path)
        if TRAINING_DONE and DELETE_BEST_AFTER:
            # Only after the bank of this exact best.pt is complete.
            if fs.bank_status(BANKS / f'{RUN_ID}_best.npz', best_sha, need_flip=True)[0]:
                removed['best.pt'] = remove_checkpoint(best_path)
        queue_status[RUN_ID] = {'ok': True, 'training_complete': TRAINING_DONE, 'selected_epoch': run_report.get('selected_epoch'),
                                'minutes_this_session': round((time.time() - started) / 60, 1), 'removed': removed}
    except Exception as error:
        traceback.print_exc()
        queue_status[RUN_ID] = {'ok': False, 'error': repr(error), 'minutes_this_session': round((time.time() - started) / 60, 1)}
    QUEUE_LOG.write_text(json.dumps(queue_status, indent=1, ensure_ascii=False), encoding='utf-8')
print(json.dumps(queue_status, indent=1, ensure_ascii=False))
'''


def build_queue_notebook(bundle: dict):
    from tools import build_validation_report_notebook as v11
    params = [("RUN_IDS", "['E1', 'E2', 'E1B', 'E2B']", "thứ tự chạy; T4/L4: chỉ ['E1', 'E2']"),
              ("RESUME", "'auto'", "tự resume từ last.pt của run dở"),
              ("STOP_AFTER_EPOCHS", "None", "None = chạy hết 25 epoch mỗi run"),
              ("NUM_WORKERS", "2", ""), ("BANK_BATCH_SIZE", "32", ""),
              ("DELETE_LAST_AFTER", "True", "xóa last.pt khi run đã xong để tiết kiệm Drive"),
              ("DELETE_BEST_AFTER", "False", "True = xóa cả best.pt sau khi bank đã kiểm tra (mất khả năng đóng gói run đó)"),
              ("PERMANENT_DELETE", "True", "xóa vĩnh viễn qua Drive API, không vào Thùng rác"),
              ("TEACHER_PATH", TEACHER_DRIVE, "không dùng cho E1/E2 (giữ để dùng chung cell cấu hình)")]
    cells = final.base_cells(bundle, params, "required")
    sources = ("CONFIG_SRC = " + repr(f"TEACHER_SHA256 = {bundle['teacher_sha256']!r}\n" + CONFIG) + "\n"
               + "TRAIN_SRC = " + repr(TRAIN) + "\nBANK_SRC = " + repr(BANK_EVAL) + "\n")
    report = ("BANK_DIR, REPORT_DIR, REFERENCE, DATA_ROOT = BANKS, REPORTS, 'C1_best', None\n"
              "MODELS = ['C1_best', 'C1B_best', 'C7_best', 'C7B_best'] + "
              "[f'{r}_best' for r in RUN_IDS if (BANKS / f'{r}_best.npz').is_file()]\n")
    protocols = v11.build().cells[2].source  # embedded v2/v3 validation manifests
    seeds = v11.SEEDS.replace("pairs = [('C1_best', 'C1B_best'), ('C7_best', 'C7B_best')]",
                              "pairs = [('C1_best', 'C1B_best'), ('C7_best', 'C7B_best'), ('E1_best', 'E1B_best'), ('E2_best', 'E2B_best')]")
    compare = "\n".join([v11.LOAD, v11.METRICS, v11.RUN, v11.TABLE, seeds,
                         v11.PLOT.replace("11_validation_all_models", "12_overnight_vs_C1_C7"),
                         v11.SAVE.replace("11_validation_all_models", "12_overnight_vs_C1_C7")])
    parts = [("md", QUEUE_INTRO), *[("code", c) for c in cells],
             ("md", "## Mã của từng bước (cấu hình, train, bank) cho hàng đợi\n"), ("code", sources),
             ("md", "## Xóa checkpoint vĩnh viễn (không qua Thùng rác)\n\nÔ này hỏi quyền Drive một lần: chấp nhận trước khi rời máy.\n"),
             ("code", DELETE_HELPERS),
             ("md", "## Chạy hàng đợi\n\nMỗi run: cấu hình (kiểm SHA) → train/resume → bank validation → xóa last.pt (tùy chọn).\n"),
             ("code", QUEUE), ("md", "## So sánh với C1/C1B/C7/C7B trên validation v2 và v3\n"),
             ("code", protocols), ("code", report + compare)]
    notebook = nbformat.v4.new_notebook()
    name = "12_Overnight_Queue_E1_E2_Colab.ipynb"
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else final.code_cell(source)
        cell["id"] = f"overnight12-{index:02d}"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": name, "provenance": []},
                         "experiment_series": "contrastive", "protocol_version": 2, "accelerator": "GPU"}
    nbformat.validate(notebook)
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    for index, source in enumerate(code):
        compile(final.strip_magics(source), f"12_cell_{index}", "exec")
    hits = [token for source in code for token in final.TEST_SCORING_TOKENS if token in source]
    if hits:
        raise ValueError(f"Test scoring tokens in the overnight notebook: {hits}")
    return name, notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite-unexecuted", action="store_true")
    parser.add_argument("--fr-contrastive", action="store_true",
                        help="Write only notebook 19 (FRC); executed notebooks stay untouched")
    parser.add_argument("--singles-positive", action="store_true",
                        help="Write only notebooks 20-22 (C1TD/C1SD/C1PD); notebooks 15-18 and their results stay untouched")
    parser.add_argument("--loss-ablations", action="store_true",
                        help="Write only notebooks 15-18; executed notebooks 06-12 stay untouched")
    parser.add_argument("--digiface-init", action="store_true",
                        help="Write only notebook 26 (C1P2D/C1P2DA, DigiFace-initialized backbones)")
    parser.add_argument("--protocol-v4", action="store_true",
                        help="Write only notebook 28 (C1V4: C1 retrained on protocol v4, validation 100 IDs, no test)")
    parser.add_argument("--emotion-adversary", action="store_true",
                        help="Write only notebook 29 (C1V4E: C1V4 + adversarial Emotion head); notebook 28 stays untouched")
    parser.add_argument("--capture-shift", action="store_true",
                        help="Write only notebook 30 (C1V4R1/R2/R2B: capture-period robustness, ensemble R3)")
    parser.add_argument("--baseline-seed-b", action="store_true",
                        help="Write only notebook 31 (C1V4B: C1V4 with seed B, two seeds per recipe)")
    parser.add_argument("--digiface-v4", action="store_true",
                        help="Write only notebook 32 (C1V4P2D/C1V4R2P2D: DigiFace backbone init on protocol v4)")
    parser.add_argument("--protocol-v5-mtl-confusion", action="store_true",
                        help="Write only notebook 39 (protocol v5, ImageNet init + five attribute heads + bounded confusion adversary: C1V5R2MTC)")
    parser.add_argument("--protocol-v5-mtl-reference", action="store_true",
                        help="Write only notebook 38 (protocol v5, ImageNet init + reference multi-task: C1V5R2MTR, C1V5MTR)")
    parser.add_argument("--protocol-v5-scratch", action="store_true",
                        help="Write only notebook 36 (protocol v5, no pretraining: C1V5MTS multi-task, C1V5S reference)")
    parser.add_argument("--protocol-v5", action="store_true",
                        help="Write only notebook 34 (protocol v5 = reference split: C1V5R2P2D, multi-task heads, ablations)")
    args = parser.parse_args()
    if args.protocol_v5_mtl_confusion or args.protocol_v5_mtl_reference or args.protocol_v5_scratch or args.protocol_v5 or args.protocol_v4 or args.emotion_adversary or args.capture_shift or args.baseline_seed_b or args.digiface_v4:
        variants = (V5C_VARIANTS if args.protocol_v5_mtl_confusion else V5M_VARIANTS if args.protocol_v5_mtl_reference else V5S_VARIANTS if args.protocol_v5_scratch else V5_VARIANTS if args.protocol_v5 else V4P_VARIANTS if args.digiface_v4 else V4B_VARIANTS if args.baseline_seed_b
                    else V4R_VARIANTS if args.capture_shift
                    else V4E_VARIANTS if args.emotion_adversary else V4_VARIANTS)
        for name, _, _ in variants:
            if (NOTEBOOKS / name).exists() and final.is_executed(NOTEBOOKS / name):
                raise FileExistsError(f"Preserve executed notebook: {NOTEBOOKS / name}")
        bundle = build_bundle()
        for name, run_id, ablation in variants:
            nbformat.write(build_notebook(bundle, run_id, name, ablation), NOTEBOOKS / name)
            print(name, (NOTEBOOKS / name).stat().st_size, "bytes")
        print("runtime_sha256", bundle["sha256"])
        return
    if args.digiface_init:
        if "C1P2D_best" not in PRETRAIN_ALLPAIRS or "26_digiface_init" not in PRETRAIN_ALLPAIRS:
            raise ValueError("FR_ALLPAIRS changed: update PRETRAIN_ALLPAIRS")
        for name, _, _ in PRETRAIN_VARIANTS:
            if (NOTEBOOKS / name).exists() and final.is_executed(NOTEBOOKS / name):
                raise FileExistsError(f"Preserve executed notebook: {NOTEBOOKS / name}")
        bundle = build_bundle()
        for name, run_id, ablation in PRETRAIN_VARIANTS:
            nbformat.write(build_notebook(bundle, run_id, name, ablation), NOTEBOOKS / name)
            print(name, (NOTEBOOKS / name).stat().st_size, "bytes")
        print("runtime_sha256", bundle["sha256"])
        return
    if args.fr_contrastive:
        for name, _, _ in FR_VARIANTS:
            if (NOTEBOOKS / name).exists() and final.is_executed(NOTEBOOKS / name):
                raise FileExistsError(f"Preserve executed notebook: {NOTEBOOKS / name}")
        bundle = build_bundle()
        for name, run_id, ablation in FR_VARIANTS:
            nbformat.write(build_notebook(bundle, run_id, name, ablation), NOTEBOOKS / name)
            print(name, (NOTEBOOKS / name).stat().st_size, "bytes")
        print("runtime_sha256", bundle["sha256"])
        return
    if args.singles_positive:
        for name, _, _ in DUP_VARIANTS:
            if (NOTEBOOKS / name).exists() and final.is_executed(NOTEBOOKS / name):
                raise FileExistsError(f"Preserve executed notebook: {NOTEBOOKS / name}")
        bundle = build_bundle()
        for name, run_id, ablation in DUP_VARIANTS:
            nbformat.write(build_notebook(bundle, run_id, name, ablation), NOTEBOOKS / name)
            print(name, (NOTEBOOKS / name).stat().st_size, "bytes")
        print("runtime_sha256", bundle["sha256"])
        return
    if args.loss_ablations:
        for name, _, _ in LOSS_VARIANTS:
            if (NOTEBOOKS / name).exists() and final.is_executed(NOTEBOOKS / name):
                raise FileExistsError(f"Preserve executed notebook: {NOTEBOOKS / name}")
        bundle = build_bundle()
        for name, run_id, ablation in LOSS_VARIANTS:
            nbformat.write(build_notebook(bundle, run_id, name, ablation), NOTEBOOKS / name)
            print(name, (NOTEBOOKS / name).stat().st_size, "bytes")
        print("runtime_sha256", bundle["sha256"])
        return
    for name, _, _ in VARIANTS:
        target = NOTEBOOKS / name
        if target.exists():
            if final.is_executed(target):
                raise FileExistsError(f"Preserve executed notebook: {target}")
            if not args.overwrite_unexecuted:
                raise FileExistsError("Use --overwrite-unexecuted only to refresh a clean generated notebook")
    bundle = build_bundle()
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, run_id, ablation in VARIANTS:
        target = NOTEBOOKS / name
        nbformat.write(build_notebook(bundle, run_id, name, ablation), target)
        written[name] = target.stat().st_size
    name, notebook = build_queue_notebook(bundle)
    nbformat.write(notebook, NOTEBOOKS / name)
    written[name] = (NOTEBOOKS / name).stat().st_size
    final.write_json(NOTEBOOKS / "runtime_inventory.json", {k: v for k, v in bundle.items() if k != "payload_b64"})
    print(json.dumps({"notebooks": written, "runtime_sha256": bundle["sha256"], "runtime_files": len(bundle["files"])},
                     indent=2))


if __name__ == "__main__":
    main()
