"""Build notebook 25: pretrain the C1 ConvNeXt Small backbone on DigiFace-1M gray faces (step A, 2D only).

The exported backbone_init.pt is the input of notebook 26 (C1P2D / C1P2DA). Photoface validation is read only as a
zero-shot diagnostic (never for checkpoint selection); test is never read.
"""
from __future__ import annotations

import argparse

import nbformat

from tools import build_contrastive_notebook as contrastive
from tools import build_final_notebooks as final

NAME = "25_Pretrain_DigiFace_ConvNeXt_Colab.ipynb"

INTRO = r"""# 25 — Tiền huấn luyện ConvNeXt Small trên ảnh mặt DigiFace-1M (bước A, chỉ 2D)

**Vì sao.** C1 khởi tạo backbone từ ImageNet (ảnh đồ vật, động vật) rồi học nhận dạng mặt chỉ từ 317 người của Photoface.
FR (InsightFace) học từ khoảng 600 nghìn người nên đạt gần 100%. Bước A cho backbone học nhận dạng mặt trước trên một
tập ảnh 2D lớn, tải tự do, rồi notebook 26 dùng backbone đó làm điểm khởi đầu cho đúng công thức C1.

**Dữ liệu.** [DigiFace-1M](https://github.com/microsoft/DigiFace1M) (Microsoft, WACV 2023): người **tổng hợp** (render
từ mô hình 3D), không có ảnh người thật nên không vướng quyền riêng tư. Giấy phép *Research Use of Data Agreement v1.0*:
chỉ nghiên cứu phi thương mại. Mặc định dùng gói 1 của phần 72 ảnh/người: **2.000 người × 72 ảnh = 144.000 ảnh**
(2,9 GB). Thêm gói 2 (`subjects_2000-3999_72_imgs`) để có 4.000 người.

**Đưa ảnh về dạng albedo của C1** (`faceid.digiface`):
1. Ảnh màu 112×112 (đã căn theo khung ArcFace 5 điểm) → **ảnh xám** (độ sáng BT.601), 3 kênh giống nhau như albedo Photoface.
2. Cùng phép căn của C1 (`landmark_align_v1`): hai mắt ở x = 0,35 / 0,65, y = 0,40 của khung 224×224; ngoài ảnh gốc = 0.
3. Nhân độ sáng để trung vị vùng mặt bằng 0,3776 (trung vị albedo tập train Photoface).

**Huấn luyện.** ArcFace (s = 64, m = 0,5, margin tăng dần trong epoch đầu) trên 1.800 người; 200 người giữ lại để đo.
AdamW, LR backbone 2e-4 / đầu 2e-3, warmup 1 epoch rồi cosine, AMP, batch 64 (T4/L4) hoặc 128 (A100), 10 epoch. Tăng cường như C1 (cắt,
dịch 8 px, xoay ±10°, lật, gain/gamma/nhiễu, xóa vùng) **cộng thêm làm mờ và giảm độ phân giải** (notebook 24: C1
sụp khi probe mờ). Biến đổi ảnh chạy trên GPU vì Colab chỉ có 2 lõi CPU.

**Theo dõi (không dùng để chọn).** Mỗi epoch: Rank-1 trên 200 người DigiFace giữ lại, và **Photoface zero-shot**:
chỉ nhánh albedo, chưa học Photoface, Rank-1 khác ngày trên validation v2 (/178), cả embedding lẫn đặc trưng backbone.
Dòng epoch −1 là backbone ImageNet trước khi học (mốc so sánh). Backbone xuất ra là của **epoch cuối**.

**Cách chạy.** Lượt đầu `STOP_AFTER_EPOCHS=1` để xem tốc độ (ảnh/giây) và VRAM, sau đó `None` và chạy lại toàn bộ
(tự tiếp tục từ `last.pt`). Ước tính: T4 khoảng 2–3 giờ cho 10 epoch, A100 nhanh hơn 3–4 lần (con số thật in ở log).
Không đổi `EPOCHS`, `BATCH_SIZE`, `DIGIFACE_PARTS` hay loại GPU (batch tự chọn theo VRAM) giữa các lượt của cùng một
run: resume sẽ từ chối. Nếu báo hết VRAM (`CUDA out of memory`), đặt `BATCH_SIZE = 32`, xóa `last.pt` (nếu có) và chạy lại.

**Đầu ra.** `DATN/final/pretrain/digiface_convnext_small/`: `backbone_init.pt` (~200 MB, đầu vào notebook 26),
`pretrain_report.json`, `pretrain_log.jsonl`, `last.pt` (~0,6 GB, xóa được khi xong), `curves.png`;
báo cáo `DATN/final/reports/25_digiface_pretrain.json`.
"""

PARAMS = [
    ("DIGIFACE_PARTS", "['subjects_0-1999_72_imgs']", "thêm 'subjects_2000-3999_72_imgs' để có 4.000 người"),
    ("DIGIFACE_ZIP_CACHE", "None", "vd. FINAL_ROOT / 'digiface_zips' để giữ zip trên Drive (2,9 GB/gói), None = tải lại mỗi phiên"),
    ("EPOCHS", "10", ""),
    ("BATCH_SIZE", "'auto'", "'auto' = 64 trên GPU < 30 GB (T4/L4), 128 trên A100; không đổi GPU giữa các lượt"),
    ("STOP_AFTER_EPOCHS", "1", "None để chạy hết"),
    ("PHOTOFACE_DIAGNOSTIC", "True", "Photoface zero-shot mỗi epoch (validation, chỉ theo dõi)"),
    ("DELETE_LAST_AFTER", "False", "True = xóa last.pt (0,6 GB) khi đã xuất backbone_init.pt"),
]

DOWNLOAD = r"""# 1. DigiFace-1M parts: download (resumable), check size, extract to the Colab disk, count images.
DIGIFACE_URL = 'https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023/{}.zip'
DIGIFACE_DIR = Path('/content/digiface')
DIGIFACE_DIR.mkdir(parents=True, exist_ok=True)
import urllib.request
DIGIFACE_PARTS_INFO = {}
for part in DIGIFACE_PARTS:
    target = DIGIFACE_DIR / part
    marker = target / '.extracted.json'
    if marker.is_file():
        DIGIFACE_PARTS_INFO[part] = json.loads(marker.read_text())
        print(part, 'đã giải nén:', DIGIFACE_PARTS_INFO[part]); continue
    url = DIGIFACE_URL.format(part)
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD')) as response:
        expected_bytes = int(response.headers['Content-Length'])
    folder = Path(DIGIFACE_ZIP_CACHE) if DIGIFACE_ZIP_CACHE else DIGIFACE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    zip_path = folder / f'{part}.zip'
    if not zip_path.is_file() or zip_path.stat().st_size != expected_bytes:
        started = time.time()
        subprocess.run(['wget', '-q', '-c', '-O', str(zip_path), url], check=True)
        print(part, f'tải xong {zip_path.stat().st_size / 2**30:.2f} GB trong {time.time() - started:.0f}s')
    if zip_path.stat().st_size != expected_bytes:
        raise IOError(f'{zip_path} có {zip_path.stat().st_size} byte, máy chủ báo {expected_bytes}')
    zip_sha = sha256(zip_path)
    extract_checked(zip_path, target)
    images = sum(1 for _ in target.rglob('*.png'))
    DIGIFACE_PARTS_INFO[part] = {'zip_sha256': zip_sha, 'zip_bytes': expected_bytes, 'images': images}
    marker.write_text(json.dumps(DIGIFACE_PARTS_INFO[part]))
    if not DIGIFACE_ZIP_CACHE:
        zip_path.unlink()
    print(part, DIGIFACE_PARTS_INFO[part])
"""

PREVIEW = r"""# 2. What the backbone sees: DigiFace after conversion (row 1), with training augmentation (row 2),
#    and the Photoface validation albedo that C1 gets (row 3, landmark_align_v1, face_median).
import numpy as np, torch
import matplotlib.pyplot as plt
from faceid import digiface
from faceid.data import FaceDataset
from faceid.landmarks import load_landmarks
from faceid.normal_axes import load_axes
identities = digiface.scan_identities([DIGIFACE_DIR / p for p in DIGIFACE_PARTS])
print(len(identities), 'người,', sum(len(p) for _, p in identities), 'ảnh')
sample = digiface.load_images([identities[i][1][j] for i in range(4) for j in (0, 24, 48)], 4)
torch.manual_seed(0)
rows = [digiface.make_batch(sample, 224, train=False)[:, 0],
        digiface.make_batch(sample, 224, train=True, generator=torch.Generator().manual_seed(1),
                            aug=digiface.DEFAULT_AUGMENTATION)[:, 0]]
photoface = FaceDataset(MANIFESTS['validation_gallery'], DATA_ROOT, 224, 'albedo', preprocess_variant='landmark_align_v1',
                        landmarks=load_landmarks(LANDMARKS_CSV), axes=load_axes(AXES_PATH), albedo_normalization='face_median')
rows.append(torch.stack([photoface[i][0][0] for i in range(0, 35, 3)][:12]))
fig, axs = plt.subplots(3, 12, figsize=(18, 4.8))
for r, row in enumerate(rows):
    for c in range(12):
        axs[r, c].imshow(row[c].numpy(), cmap='gray', vmin=0, vmax=0.8); axs[r, c].axis('off')
for r, label in enumerate(['DigiFace', 'DigiFace + tăng cường', 'Photoface (C1)']):
    axs[r, 0].set_title(label, fontsize=9, loc='left')
plt.tight_layout(); plt.show()
"""

CONFIG = r"""# 3. Pretraining config (written next to the run; resume refuses a changed config).
RUN_ROOT = FINAL_ROOT / 'pretrain' / 'digiface_convnext_small'
RUN_ROOT.mkdir(parents=True, exist_ok=True)
if BATCH_SIZE == 'auto':
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if DEVICE == 'cuda' else 0
    BATCH_SIZE = 128 if gpu_gb >= 30 else 64   # ConvNeXt Small at 224 with AMP: 128 risks OOM on a 16 GB T4
    print(f'GPU {gpu_gb:.0f} GB -> batch {BATCH_SIZE}')
pretrain_config = {'digiface_roots': [str(DIGIFACE_DIR / p) for p in DIGIFACE_PARTS], 'output_dir': str(RUN_ROOT),
                   'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'device': DEVICE, 'decode_threads': 4}
if PHOTOFACE_DIAGNOSTIC:
    pretrain_config['photoface'] = {'data_root': str(DATA_ROOT), 'gallery_manifest': str(MANIFESTS['validation_gallery']),
                                    'probe_manifest': str(MANIFESTS['validation_probe']),
                                    'landmarks_csv': str(LANDMARKS_CSV), 'axes_path': str(AXES_PATH)}
CONFIG_PATH = RUN_ROOT / 'pretrain_config.json'
CONFIG_PATH.write_text(json.dumps(pretrain_config, indent=2))
report_path = RUN_ROOT / 'pretrain_report.json'
PRETRAIN_DONE = report_path.is_file() and json.loads(report_path.read_text()).get('complete') and (RUN_ROOT / 'backbone_init.pt').is_file()
print(json.dumps({**pretrain_config, 'done': bool(PRETRAIN_DONE)}, indent=1))
"""

TRAIN = r"""# 4. Train (resumes from last.pt automatically).
from faceid.runtime import run_logged
if PRETRAIN_DONE:
    print('Đã tiền huấn luyện xong; bỏ qua. Xóa pretrain_report.json chỉ khi cố ý chạy lại.')
else:
    command = [sys.executable, '-u', '-m', 'faceid.digiface', '--config', str(CONFIG_PATH)]
    if STOP_AFTER_EPOCHS is not None:
        command += ['--stop-after-epochs', str(STOP_AFTER_EPOCHS)]
    run_logged(command, RUN_ROOT / 'logs' / 'pretrain.log', cwd=TRAINING_ROOT)
pretrain_report = json.loads(report_path.read_text())
PRETRAIN_DONE = bool(pretrain_report.get('complete'))
print({k: pretrain_report.get(k) for k in ('complete', 'epochs_completed', 'train_identities', 'train_images',
                                           'backbone_init_sha256')})
"""

CURVES = r"""# 5. Curves and the zero-shot Photoface diagnostic (epoch -1 = ImageNet backbone before pretraining).
log = [json.loads(line) for line in (RUN_ROOT / 'pretrain_log.jsonl').read_text().splitlines() if line.strip()]
epochs = [r for r in log if r['event'] == 'epoch']
baseline = [r for r in log if r['event'] == 'photoface_zero_shot']
fig, axs = plt.subplots(1, 3, figsize=(17, 4))
axs[0].plot([r['epoch'] for r in epochs], [r['loss'] for r in epochs], marker='o'); axs[0].set_title('Loss ArcFace (train)')
axs[1].plot([r['epoch'] for r in epochs], [r['train_accuracy'] for r in epochs], marker='o', label='train (không margin)')
axs[1].plot([r['epoch'] for r in epochs], [r['holdout_rank1'] for r in epochs], marker='o', label='200 người giữ lại, Rank-1')
axs[1].set_title('DigiFace'); axs[1].legend()
for kind, label in (('embedding', 'embedding'), ('backbone', 'đặc trưng backbone')):
    points = [(r['epoch'], r[kind]) for r in baseline] + [(r['epoch'], r['photoface_zero_shot'][kind]) for r in epochs
                                                          if 'photoface_zero_shot' in r]
    if points:
        axs[2].plot([e for e, _ in points], [v['cross_day_correct'] for _, v in points], marker='o', label=label)
axs[2].axhline(174, color='gray', linestyle='--', label='C1 đã huấn luyện (174)')
axs[2].set_title('Photoface v2 khác ngày /178, zero-shot chỉ albedo'); axs[2].legend()
for ax in axs:
    ax.set_xlabel('epoch'); ax.grid(alpha=0.3)
plt.tight_layout(); fig.savefig(RUN_ROOT / 'curves.png', dpi=150); plt.show()
for r in baseline + epochs:
    z = r.get('photoface_zero_shot', r)
    if 'embedding' in z:
        print(f"epoch {r['epoch']:>2}: Photoface khác ngày embedding {z['embedding']['cross_day_correct']}/178, "
              f"backbone {z['backbone']['cross_day_correct']}/178" + (f", DigiFace giữ lại {r['holdout_rank1']:.3f}" if 'holdout_rank1' in r else ''))
"""

SAVE = r"""# 6. Report; optionally free last.pt once backbone_init.pt is exported and verified.
if PRETRAIN_DONE:
    init_path = RUN_ROOT / 'backbone_init.pt'
    if sha256(init_path) != pretrain_report['backbone_init_sha256']:
        raise ValueError('backbone_init.pt khác SHA256 trong pretrain_report.json')
    payload = {'split': 'validation (zero-shot diagnostic only)', 'test_read': False, 'digiface_parts': DIGIFACE_PARTS_INFO,
               'backbone_init': str(init_path), 'backbone_init_sha256': pretrain_report['backbone_init_sha256'],
               'history': pretrain_report['history'], 'photoface_before_pretraining': baseline}
    (REPORTS / '25_digiface_pretrain.json').write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding='utf-8')
    print('Đã lưu', REPORTS / '25_digiface_pretrain.json', '| notebook 26 dùng', init_path)
    if DELETE_LAST_AFTER and (RUN_ROOT / 'last.pt').is_file():
        (RUN_ROOT / 'last.pt').unlink(); print('Đã xóa last.pt (vào Thùng rác Drive)')
else:
    print('Chưa xong: đặt STOP_AFTER_EPOCHS=None rồi chạy lại toàn bộ notebook.')
"""


def build() -> nbformat.NotebookNode:
    bundle = contrastive.build_bundle()
    if "training/faceid/digiface.py" not in bundle["files"]:
        raise FileNotFoundError("Runtime lacks faceid/digiface.py")
    cells = final.base_cells(bundle, PARAMS, "required")
    parts = [("md", INTRO), *[("code", c) for c in cells],
             ("md", "## 1. Tải DigiFace-1M\n"), ("code", DOWNLOAD),
             ("md", "## 2. Kiểm tra ảnh đầu vào\n"), ("code", PREVIEW),
             ("md", "## 3. Cấu hình\n"), ("code", CONFIG),
             ("md", "## 4. Tiền huấn luyện\n\nLượt đầu 1 epoch: xem `images_per_second` trong log để ước thời gian.\n"),
             ("code", TRAIN),
             ("md", "## 5. Đường học và Photoface zero-shot\n"), ("code", CURVES),
             ("md", "## 6. Lưu báo cáo\n"), ("code", SAVE)]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else final.code_cell(source)
        cell["id"] = f"digiface25-{index:02d}"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": NAME, "provenance": []},
                         "experiment_series": "contrastive", "protocol_version": 2, "accelerator": "GPU"}
    nbformat.validate(notebook)
    code = [c.source for c in notebook.cells if c.cell_type == "code"]
    for index, source in enumerate(code):
        compile(final.strip_magics(source), f"25_cell_{index}", "exec")
    hits = [t for s in code for t in final.TEST_SCORING_TOKENS if t in s]
    if hits:
        raise ValueError(f"Test scoring tokens in notebook 25: {hits}")
    return notebook


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    target = contrastive.NOTEBOOKS / NAME
    if target.exists() and final.is_executed(target):
        raise FileExistsError(f"Preserve executed notebook: {target}")
    nbformat.write(build(), target)
    print(target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
