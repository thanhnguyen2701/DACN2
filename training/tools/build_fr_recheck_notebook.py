"""Build notebook 23: independent re-run of the three FR models (FR albedo, FR normal, FRC) on
validation v2, v3 and validation 2 (every gallery/probe assignment). Validation only; test is never read.

The scoring code lives inside the notebook (plain numpy cosine Rank-1), separate from faceid.evaluate and
tools.allpairs_validation, so the notebook is a cross-check of the earlier notebooks 02, 14 and 19.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat

from tools import build_contrastive_notebook as contrastive
from tools import build_final_notebooks as final

NAME = "23_FR_Recheck_v2_v3_Validation2_Colab.ipynb"
OFFICIAL_ZIP_SHA = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
OFFICIAL_ONNX_SHA = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"

INTRO = r"""# 23 — Chạy lại ba mô hình FR trên validation v2, v3 và validation 2

**Mục đích.** Kiểm tra độc lập kết quả gần 100% của ba mô hình dùng FR (notebook 02, 14, 19):
1. Tải mô hình FR **từ nguồn chính thức** (GitHub InsightFace), không dùng bản trên Drive, và so SHA-256.
2. Tính lại embedding của 250 phiên validation cho cả ba mô hình.
3. Chấm Rank-1 bằng **mã viết riêng trong notebook này** (numpy, cosine, argmax), không dùng `faceid.evaluate`
   hay `tools.allpairs_validation` đã tạo ra kết quả cũ.
4. So với kết quả đã báo cáo, xem các ca sai bằng ảnh, và chạy một phép đối chứng: xáo nhãn gallery thì
   Rank-1 phải rơi về mức ngẫu nhiên.

Chỉ dùng **validation** (35 người, 250 phiên). Test không được đọc. Không huấn luyện gì; thời gian khoảng 5–10 phút
(GPU hoặc CPU đều chạy được; FRC nhanh hơn trên GPU).

## Ba mô hình

Cả ba đều dựa trên **InsightFace `w600k_r50`**: mạng iResNet-50 huấn luyện bằng hàm mất mát ArcFace trên
WebFace600K (ảnh khuôn mặt 2D lấy từ web, khoảng 600 nghìn người), phát hành trong gói `buffalo_l` v0.7.
Mạng nhận ảnh 112×112×3 đã căn chỉnh và trả về vector 512 chiều.

| | FR albedo | FR normal | FRC |
|---|---|---|---|
| Notebook gốc | 02 | 14 (epoch 0) | 19 |
| Huấn luyện thêm | Không | Không (fine-tune chọn epoch 0) | Có: công thức C1, chọn epoch 1 |
| Đầu vào | Albedo xám | Bản đồ pháp tuyến | Cả hai, mỗi loại một nhánh |
| Engine trong notebook này | onnxruntime | onnxruntime | PyTorch, nạp `best.pt` |
| Embedding | 512 chiều | 512 chiều | 256 chiều |

### Tiền xử lý chung: căn chỉnh theo mẫu ArcFace
- **5 điểm** lấy từ landmark MediaPipe có sẵn trong dữ liệu: tâm mắt trái ảnh (trung bình điểm 33 và 133), tâm mắt
  phải ảnh (362 và 263), chóp mũi (1), hai khóe miệng (61 và 291). Bảng điểm: `artifacts/final_selection/landmarks_5pt.csv`.
- Một phép đồng dạng (xoay, co giãn, tịnh tiến) đưa 5 điểm về **mẫu ArcFace 112×112** chuẩn của InsightFace
  (mắt ở khoảng (38,3; 51,7) và (73,5; 51,5), mũi (56,0; 71,7), miệng (41,5; 92,4) và (70,7; 92,2)).
- Phiên không có landmark thì cắt vuông ở giữa (80% cạnh ngắn); trên validation không có phiên nào như vậy.

### FR albedo (notebook 02)
1. Albedo màu lưu trong `albedo_map_new_crop.exr.npy` → ảnh xám = trung bình 3 kênh.
2. Chia cho **phân vị 99** của các điểm có pháp tuyến hợp lệ, cắt về [0, 1], nhân 255, làm tròn thành uint8,
   nhân bản thành 3 kênh.
3. Căn chỉnh bằng `cv2.warpAffine` (nội suy song tuyến tính, nền 0) về 112×112.
4. Chuẩn hóa như InsightFace: đổi BGR→RGB (không ảnh hưởng vì ảnh xám), `(x − 127,5) / 127,5`, NCHW.
5. Embedding 512 chiều, chuẩn hóa L2. **Không huấn luyện lại.**

### FR normal (notebook 14, epoch 0)
1. Pháp tuyến lưu dạng (n+1)/2 → giải mã n = 2x − 1. Điểm hợp lệ khi độ dài vector trong [0,98; 1,02].
2. Căn chỉnh bằng cùng phép đồng dạng, nội suy **có mặt nạ** (chỉ điểm hợp lệ tham gia), chuẩn hóa lại độ dài 1, và
   **xoay thành phần ngang/dọc của vector** theo góc của phép căn chỉnh (quy ước trục đo được trong `normal_axes.json`).
3. Ba thành phần (đã nằm trong [−1, 1]) đưa thẳng vào mạng như ảnh 3 kênh, theo thứ tự kênh lưu trong NPY. FR
   chưa từng thấy pháp tuyến khi huấn luyện; cách gán kênh này là một lựa chọn thiết kế.
4. Embedding 512 chiều, chuẩn hóa L2. Notebook 14 fine-tune FR trên pháp tuyến (LR 1e-5, kiểm định chéo 4 phần trên
   317 người train) nhưng epoch được chọn là 0, tức FR gốc, nên ở đây dùng FR gốc.

### FRC (notebook 19)
- **Kiến trúc** (`faceid.models.FaceEncoder`, `model = fr_w600k_r50`): hai bản sao FR, một cho pháp tuyến, một cho
  albedo, khởi tạo từ `w600k_r50` (mạng ONNX được dựng lại bằng PyTorch, BatchNorm giữ thống kê gốc). Đặc trưng
  512 + 512 (chưa chuẩn hóa) được nối thành 1.024 → Linear → 256 → LayerNorm → chuẩn hóa L2.
- **Đầu vào** (`preprocess_variant = arcface112_v1`): tensor 6×112×112 = 3 kênh pháp tuyến như FR normal + 3 kênh albedo
  xám/p99 trong [0, 1]; nhánh albedo đổi sang [−1, 1] bằng 2x − 1 bên trong mô hình. Khác FR albedo ở chỗ albedo
  không làm tròn uint8 và căn chỉnh bằng nội suy có mặt nạ (sai khác cosine ≈ 0,002).
- **Huấn luyện** (cấu hình `configs/contrastive/FRC_fr_r50_dualbranch_contrastive_arcface112.json`, khối `contrastive`
  quyết định sampler và loss):
  - Batch 32 = 8 người × 4 ảnh, ưu tiên positive khác ngày; người một phiên được lặp với tăng cường khác nhau.
  - Hàm mất mát: triplet batch-hard (lề 0,2) + SupCon (nhiệt độ 0,1); bộ nhớ XBM 2.048 embedding từ epoch 4.
  - Tăng cường: cắt 85–100%, dịch ±4 px, lật ngang 0,5 (đổi dấu kênh ngang), xoay ±10°, sáng/gamma/nhiễu albedo,
    xóa vùng 0,25.
  - Tối ưu: đóng băng backbone 2 epoch, warmup 1 epoch, LR backbone 3e-5, lớp chiếu 3e-4, weight decay 0,01, AMP,
    EMA 0,999, 25 epoch, seed 20261022.
  - Chọn checkpoint: Rank-1 khác ngày trên validation v2, hòa thì chọn epoch sớm nhất → **epoch 1** (mọi epoch đều
    178/178), khi backbone còn đóng băng và chỉ lớp chiếu đã học. Embedding dùng trọng số EMA.

## Ba cách đánh giá (đều là nhận diện 1:N, probe so với gallery mỗi người một ảnh)
- **v2**: gallery = phiên sớm nhất của mỗi người (35 ảnh); 215 probe, trong đó 178 probe khác ngày.
- **v3**: như v2 nhưng thay 10/35 ảnh đăng ký bằng phiên đạt chuẩn chất lượng; vẫn 215 probe, 178 khác ngày.
- **Validation 2**: mọi phiên lần lượt làm ảnh đăng ký của người đó; ảnh đăng ký của 34 người còn lại có thể là bất kỳ
  phiên nào (≈1,7×10²⁵ cấu hình). 2.468 phép thử (người, gallery, probe), 2.116 phép thử khác ngày. Báo cáo:
  - *đúng với mọi cấu hình*: cosine cùng người > cosine cao nhất với mọi phiên của mọi người khác;
  - *trung bình chính xác theo cấu hình*: Rank-1 trung bình trên mọi cấu hình gallery (công thức đóng);
  - *phân vị 5–95*: trên 2.000 cấu hình gallery lấy ngẫu nhiên.

**Đầu ra.** `DATN/final/reports/23_fr_recheck.json` và `.md`.
"""

PARAMS = [
    ("FR_ZIP_URL", "'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip'", "nguồn chính thức"),
    ("FR_DRIVE_ONNX", "Path('/content/drive/MyDrive/DATN/final/fr_models/w600k_r50.onnx')", "bản đã dùng ở 02/14/19, chỉ để so SHA"),
    ("FRC_CHECKPOINT", "Path('/content/drive/MyDrive/DATN/final/runs/FRC_fr_r50_dualbranch_contrastive_arcface112/best.pt')", ""),
    ("SAMPLES", "2000", "số cấu hình gallery lấy mẫu cho validation 2"),
    ("SEED", "20261106", "giống tools.allpairs_validation"),
]

DOWNLOAD = r"""# 1. Download the FR model from the official InsightFace release (not from Drive) and check SHA-256.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime', 'onnx'], check=True)
import urllib.request, numpy as np
OFFICIAL_ZIP_SHA = '%s'
OFFICIAL_ONNX_SHA = '%s'
fr_dir = PROJECT_ROOT / 'fr_official'
fr_dir.mkdir(parents=True, exist_ok=True)
zip_path, ONNX = fr_dir / 'buffalo_l.zip', fr_dir / 'w600k_r50.onnx'
if not zip_path.is_file():
    urllib.request.urlretrieve(FR_ZIP_URL, zip_path)
with zipfile.ZipFile(zip_path) as bundle:
    print('Trong buffalo_l.zip:', bundle.namelist())
    ONNX.write_bytes(bundle.read('w600k_r50.onnx'))
checks = {'buffalo_l.zip': (sha256(zip_path), OFFICIAL_ZIP_SHA), 'w600k_r50.onnx (tải về)': (sha256(ONNX), OFFICIAL_ONNX_SHA)}
if FR_DRIVE_ONNX.is_file():
    checks['w600k_r50.onnx (Drive, đã dùng ở 02/14/19)'] = (sha256(FR_DRIVE_ONNX), OFFICIAL_ONNX_SHA)
for name, (got, want) in checks.items():
    print(f'{name}: {got}  {"KHỚP" if got == want else "KHÁC"}')
if sha256(ONNX) != OFFICIAL_ONNX_SHA:
    raise ValueError('ONNX tải về khác SHA-256 đã ghi; dừng lại để kiểm tra.')
""" % (OFFICIAL_ZIP_SHA, OFFICIAL_ONNX_SHA)

PREPARE = r"""# 2. The 250 validation sessions and both alignments (validation only; no test manifest is opened).
import torch
from faceid.data import read_manifest
from faceid.landmarks import load_landmarks
from faceid.normal_axes import load_axes
from faceid.fr_albedo import prepare_session          # notebook 02 pipeline (uint8, cv2.warpAffine)
from faceid.fr_finetune import prepare_pair           # notebook 14/19 pipeline (masked float, rotated normals)
PROTOCOLS = {'v2': PROTOCOL_ROOT, 'v3': RUNTIME_ROOT / 'artifacts/experiments/protocol_v3_val'}
proto = {name: {split: read_manifest(root / f'{split}.csv') for split in ('validation_gallery', 'validation_probe')}
         for name, root in PROTOCOLS.items()}
SESSIONS = sorted({(r['id'], r['session']) for p in proto.values() for rows in p.values() for r in rows})
ROWS = {(r['id'], r['session']): r for p in proto.values() for rows in p.values() for r in rows}
assert len(SESSIONS) == 250, len(SESSIONS)
for name in PROTOCOLS:  # v2 and v3 use the same 250 sessions, only the gallery choice differs
    assert {(r['id'], r['session']) for rows in proto[name].values() for r in rows} == set(SESSIONS)
landmarks, axes = load_landmarks(LANDMARKS_CSV), load_axes(AXES_PATH)
uint8_images, pairs, aligned = [], [], 0
for key in SESSIONS:
    row = ROWS[key]
    normal = np.load(DATA_ROOT / row['normal_path'], allow_pickle=False)
    albedo = np.load(DATA_ROOT / row['albedo_path'], allow_pickle=False)
    image, ok, _ = prepare_session(albedo, normal, landmarks.get(key))
    uint8_images.append(image); aligned += ok
    pairs.append(prepare_pair(normal, albedo, landmarks.get(key), axes)[0])
uint8_images, pairs = np.stack(uint8_images), torch.stack(pairs)
IDS = np.array([k[0] for k in SESSIONS]); DATES = np.array([ROWS[k]['capture_date'] for k in SESSIONS])
print(f'{len(SESSIONS)} phiên, {len(set(IDS))} người; căn chỉnh theo landmark: {aligned}/{len(SESSIONS)}')
print('Ảnh FR albedo:', uint8_images.shape, uint8_images.dtype, '| tensor FRC:', tuple(pairs.shape))

import matplotlib.pyplot as plt
show = [0, 60, 120, 180]
fig, axs = plt.subplots(3, len(show), figsize=(2.6 * len(show), 8))
for c, i in enumerate(show):
    axs[0, c].imshow(uint8_images[i][..., ::-1]); axs[0, c].set_title(f'{SESSIONS[i][0]}\n{SESSIONS[i][1][:10]}', fontsize=8)
    axs[1, c].imshow(pairs[i, 3].numpy(), cmap='gray', vmin=0, vmax=1)
    axs[2, c].imshow(((pairs[i, :3].permute(1, 2, 0).numpy() + 1) / 2).clip(0, 1))
for r, label in enumerate(['FR albedo (uint8)', 'FRC albedo [0,1]', 'FR normal / FRC normal']):
    axs[r, 0].set_ylabel(label, fontsize=9)
for a in axs.flat:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle('Đầu vào 112×112 mà FR nhìn thấy'); plt.tight_layout(); plt.show()
"""

EMBED = r"""# 3. Embeddings of the three models (unit vectors, rows ordered like SESSIONS).
import onnxruntime as ort
providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
options = ort.SessionOptions()
options.log_severity_level = 3  # the InsightFace export declares a static batch of 1; batched runs only warn
session = ort.InferenceSession(str(ONNX), options, providers=providers)
input_name = session.get_inputs()[0].name

def run_onnx(batch):
    out = []
    for s in range(0, len(batch), 32):
        out.append(session.run(None, {input_name: np.ascontiguousarray(batch[s:s + 32], np.float32)})[0])
    out = np.concatenate(out).astype(np.float64)
    return out / np.linalg.norm(out, axis=1, keepdims=True)

EMB = {}
# FR albedo: InsightFace preprocessing written out here (BGR->RGB, (x-127.5)/127.5, NCHW).
rgb = uint8_images[..., ::-1].astype(np.float32)
EMB['FR albedo'] = run_onnx(((rgb - 127.5) / 127.5).transpose(0, 3, 1, 2))
# FR normal: the three normal components in [-1, 1], fed as they are.
EMB['FR normal'] = run_onnx(pairs[:, :3].numpy())

# FRC: rebuild the model from best.pt; the graph comes from the official ONNX, the weights from the checkpoint.
from faceid.models import build_model
checkpoint = torch.load(FRC_CHECKPOINT, map_location='cpu', weights_only=True)
frc_config = dict(checkpoint['config'], fr_onnx_path=str(ONNX))
frc = build_model(frc_config, len(checkpoint['class_map']), reload_weights=True)
frc.load_state_dict(checkpoint['model_state'], strict=True)
frc.to(DEVICE).eval()
print('FRC best.pt: epoch', checkpoint['epoch'] + 1, '| chọn epoch', checkpoint.get('selected_epoch'),
      '| tham số', sum(p.numel() for p in frc.parameters()))
with torch.inference_mode():
    out = torch.cat([frc.embed(pairs[s:s + 32].to(DEVICE)).float().cpu() for s in range(0, len(pairs), 32)])
EMB['FRC'] = out.double().numpy() / np.linalg.norm(out.double().numpy(), axis=1, keepdims=True)
del frc; torch.cuda.empty_cache() if DEVICE == 'cuda' else None
for name, e in EMB.items():
    assert np.isfinite(e).all() and e.shape[0] == 250
    print(name, e.shape)
"""

COMPARE = r"""# 4. Are these the same embeddings as the ones behind the earlier reports?
def stored(path, arrays):
    if not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return arrays(z)

def bank_arrays(z):
    out = {}
    for split in ('validation_gallery', 'validation_probe'):  # test arrays are never touched
        for i, s, e in zip(z[f'{split}_ids'].astype(str), z[f'{split}_sessions'].astype(str), z[f'{split}_emb']):
            out[(i, s)] = e / np.linalg.norm(e)
    return out

REFERENCES = {
    'FR albedo': ('banks/fr_w600k_r50.npz (notebook 02)', stored(BANKS / 'fr_w600k_r50.npz', bank_arrays)),
    'FR normal': ('fr_finetune/validation_embeddings.npz (notebook 14)',
                  stored(FINAL_ROOT / 'fr_finetune/validation_embeddings.npz',
                         lambda z: {(str(k[0]), str(k[1])): e / np.linalg.norm(e) for k, e in zip(z['keys'], z['normal'])})),
    'FRC': ('banks/FRC_best.npz (notebook 19)', stored(BANKS / 'FRC_best.npz', bank_arrays)),
}
for name, (label, ref) in REFERENCES.items():
    if ref is None:
        print(f'{name}: không tìm thấy {label}'); continue
    cos = np.array([EMB[name][i] @ ref[k] for i, k in enumerate(SESSIONS)])
    print(f'{name} so với {label}: cos nhỏ nhất {cos.min():.4f}, trung vị {np.median(cos):.4f}')
"""

SCORE = r"""# 5. Scoring written from scratch: cosine similarity, argmax over the gallery, nothing else.
def fixed_gallery(emb, protocol):
    # protocol v2/v3: one gallery image per person; every probe compared with all 35 gallery images
    index = {k: i for i, k in enumerate(SESSIONS)}
    gallery, probes = proto[protocol]['validation_gallery'], proto[protocol]['validation_probe']
    G = np.stack([emb[index[(r['id'], r['session'])]] for r in gallery]); gids = np.array([r['id'] for r in gallery])
    gdate = {r['id']: r['capture_date'] for r in gallery}
    res = {'cross_day': [0, 0], 'all': [0, 0], 'errors': []}
    for r in probes:
        scores = G @ emb[index[(r['id'], r['session'])]]
        ok = gids[int(np.argmax(scores))] == r['id']
        cross = r['capture_date'] != gdate[r['id']]
        res['all'][0] += ok; res['all'][1] += 1
        if cross:
            res['cross_day'][0] += ok; res['cross_day'][1] += 1
        if not ok:
            res['errors'].append({'id': r['id'], 'session': r['session'], 'cross_day': bool(cross),
                                  'predicted': str(gids[int(np.argmax(scores))]),
                                  'true_score': float(scores[gids == r['id']][0]), 'top_score': float(scores.max())})
    return res

PEOPLE = sorted(set(IDS)); MEMBERS = {p: np.flatnonzero(IDS == p) for p in PEOPLE}; N = {p: len(MEMBERS[p]) for p in PEOPLE}
TRIALS = [(i, g, p) for i in PEOPLE for g in MEMBERS[i] for p in MEMBERS[i] if g != p]
CROSS = np.array([DATES[g] != DATES[p] for _, g, p in TRIALS])

def validation2(emb, samples=SAMPLES, seed=SEED):
    S = emb @ emb.T
    strict, expected = np.zeros(len(TRIALS), bool), np.zeros(len(TRIALS))
    for t, (i, g, p) in enumerate(TRIALS):
        s, frac, worst = S[p, g], 1.0, -np.inf
        for j in PEOPLE:
            if j == i:
                continue
            others = S[p, MEMBERS[j]]
            worst = max(worst, others.max())
            frac *= (others < s).sum() / N[j]     # share of j's possible gallery images that score below s
        strict[t], expected[t] = s > worst, frac
    w = np.array([1.0 / N[i] for i, _, _ in TRIALS])  # each gallery choice of person i has probability 1/n_i
    exact_cross = float((w * expected * CROSS).sum() / (w * CROSS).sum())
    rng = np.random.default_rng(seed); acc = []
    for _ in range(samples):
        gallery = np.array([rng.choice(MEMBERS[p]) for p in PEOPLE])
        pred = np.array(PEOPLE)[np.argmax(S[:, gallery], axis=1)]
        is_gallery = np.zeros(len(SESSIONS), bool); is_gallery[gallery] = True
        gdate = dict(zip(PEOPLE, DATES[gallery]))
        probe = ~is_gallery & np.array([DATES[k] != gdate[IDS[k]] for k in range(len(SESSIONS))])
        acc.append((pred[probe] == IDS[probe]).mean())
    acc = np.array(acc)
    failures = [(TRIALS[t], float(S[TRIALS[t][2], TRIALS[t][1]])) for t in np.flatnonzero(~strict & CROSS)]
    return {'strict_cross_day': int(strict[CROSS].sum()), 'cross_day_trials': int(CROSS.sum()),
            'strict_all': int(strict.sum()), 'all_trials': len(TRIALS), 'exact_mean_cross_day': exact_cross,
            'sampled_cross_day': {'mean': float(acc.mean()), 'p5': float(np.percentile(acc, 5)),
                                  'p95': float(np.percentile(acc, 95)), 'min': float(acc.min()), 'max': float(acc.max())},
            'failures': failures}

RESULTS = {}
for name, emb in EMB.items():
    RESULTS[name] = {'v2': fixed_gallery(emb, 'v2'), 'v3': fixed_gallery(emb, 'v3'), 'validation2': validation2(emb)}
    print(name, 'xong')
fmt = lambda c: f'{c[0]}/{c[1]}'
lines = ['| Mô hình | v2 khác ngày | v2 toàn bộ | v3 khác ngày | v3 toàn bộ | Val 2: đúng mọi cấu hình (khác ngày) | Val 2: trung bình | Val 2: p5–p95 | Val 2: thấp nhất |',
         '|---|---|---|---|---|---|---|---|---|']
for name, r in RESULTS.items():
    v = r['validation2']; d = v['sampled_cross_day']
    lines.append(f"| {name} | {fmt(r['v2']['cross_day'])} | {fmt(r['v2']['all'])} | {fmt(r['v3']['cross_day'])} | "
                 f"{fmt(r['v3']['all'])} | {v['strict_cross_day']}/{v['cross_day_trials']} | {100 * v['exact_mean_cross_day']:.2f}% | "
                 f"{100 * d['p5']:.1f}–{100 * d['p95']:.1f}% | {100 * d['min']:.1f}% |")
TABLE = '\n'.join(lines)
from IPython.display import Markdown, display
display(Markdown(TABLE))
"""

REPORTED = r"""# 6. Compare with the numbers reported earlier (report v10, Bảng 4.15/4.16) and run a label-shuffle control.
REPORTED = {'FR albedo': {'v2': 178, 'v3': 178, 'strict': 2116, 'mean': 100.00},
            'FR normal': {'v2': 178, 'v3': 178, 'strict': 2113, 'mean': 99.96},
            'FRC': {'v2': 178, 'v3': 178, 'strict': 2113, 'mean': 99.96}}
for name, want in REPORTED.items():
    r = RESULTS[name]
    got = {'v2': r['v2']['cross_day'][0], 'v3': r['v3']['cross_day'][0], 'strict': r['validation2']['strict_cross_day'],
           'mean': round(100 * r['validation2']['exact_mean_cross_day'], 2)}
    print(name, {k: (got[k], want[k], 'OK' if abs(got[k] - want[k]) < 0.01 else 'KHÁC') for k in want})

# Control: shuffled gallery identities must fall to chance (178/35 ≈ 5 correct cross-day probes).
rng = np.random.default_rng(0)
index = {k: i for i, k in enumerate(SESSIONS)}
gallery, probes = proto['v2']['validation_gallery'], proto['v2']['validation_probe']
gdate = {r['id']: r['capture_date'] for r in gallery}
cross_probes = [r for r in probes if r['capture_date'] != gdate[r['id']]]
for name, emb in EMB.items():
    G = np.stack([emb[index[(r['id'], r['session'])]] for r in gallery])
    P = np.stack([emb[index[(r['id'], r['session'])]] for r in cross_probes]); truth = np.array([r['id'] for r in cross_probes])
    shuffled = [(rng.permutation([r['id'] for r in gallery])[np.argmax(P @ G.T, 1)] == truth).sum() for _ in range(50)]
    print(f'{name}: nhãn gallery bị xáo trộn → trung bình {np.mean(shuffled):.1f}/178 đúng (ngẫu nhiên ≈ {178 / 35:.1f})')
"""

FAILURES = r"""# 7. Every failure, with images: v2/v3 probe errors and validation-2 cross-day trials that fail for some gallery.
def panel(key, title, ax):
    i = SESSIONS.index(key)
    ax.imshow(np.concatenate([uint8_images[i][..., ::-1] / 255.0,
                              ((pairs[i, :3].permute(1, 2, 0).numpy() + 1) / 2).clip(0, 1)], axis=1))
    ax.set_title(title, fontsize=7); ax.set_xticks([]); ax.set_yticks([])

for name in EMB:
    errs = [(p, e) for p in ('v2', 'v3') for e in RESULTS[name][p]['errors']]
    fails = RESULTS[name]['validation2']['failures']
    print(f'{name}: lỗi v2/v3 = {len(errs)}, phép thử khác ngày của validation 2 sai ở ít nhất một cấu hình = {len(fails)}')
    for p, e in errs:
        print('  ', p, e)
    S = EMB[name] @ EMB[name].T
    for (i, g, p), s in fails[:6]:
        others = [k for k in range(len(SESSIONS)) if IDS[k] != i]
        j = max(others, key=lambda k: S[p, k])
        print(f'   người {i}: gallery {SESSIONS[g][1]}, probe {SESSIONS[p][1]}, cosine {s:.3f} < '
              f'{S[p, j]:.3f} với {SESSIONS[j][0]}/{SESSIONS[j][1]}')
        fig, axs = plt.subplots(1, 3, figsize=(10, 2.4))
        panel(SESSIONS[g], f'gallery {SESSIONS[g][0]}/{SESSIONS[g][1]}', axs[0])
        panel(SESSIONS[p], f'probe {SESSIONS[p][0]}/{SESSIONS[p][1]}', axs[1])
        panel(SESSIONS[j], f'nhầm với {SESSIONS[j][0]}/{SESSIONS[j][1]}', axs[2])
        fig.suptitle(f'{name}: albedo (trái) và pháp tuyến (phải) của mỗi phiên', fontsize=9); plt.tight_layout(); plt.show()
"""

SAVE = r"""# 8. Save (validation only).
payload = {'split': 'validation', 'test_read': False, 'onnx_sha256': sha256(ONNX), 'onnx_source': FR_ZIP_URL,
           'frc_checkpoint': str(FRC_CHECKPOINT), 'frc_checkpoint_sha256': sha256(FRC_CHECKPOINT),
           'samples': SAMPLES, 'seed': SEED,
           'results': {name: {'v2': {k: r['v2'][k] for k in ('cross_day', 'all', 'errors')},
                              'v3': {k: r['v3'][k] for k in ('cross_day', 'all', 'errors')},
                              'validation2': {k: v for k, v in r['validation2'].items() if k != 'failures'} |
                                             {'failures': [{'id': str(i), 'gallery': SESSIONS[g][1], 'probe': SESSIONS[p][1], 'cosine': s}
                                                           for (i, g, p), s in r['validation2']['failures']]}}
                       for name, r in RESULTS.items()}}
(REPORTS / '23_fr_recheck.json').write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=int), encoding='utf-8')
(REPORTS / '23_fr_recheck.md').write_text('# Chạy lại ba mô hình FR (validation)\n\n' + TABLE + '\n', encoding='utf-8')
print('Đã lưu', REPORTS / '23_fr_recheck.json')
"""


def build() -> nbformat.NotebookNode:
    bundle = contrastive.build_bundle()
    cells = final.base_cells(bundle, PARAMS, "optional")
    parts = [("md", INTRO), *[("code", c) for c in cells],
             ("md", "## 1. Tải mô hình FR từ nguồn chính thức\n"), ("code", DOWNLOAD),
             ("md", "## 2. Dữ liệu validation và hai cách căn chỉnh\n"), ("code", PREPARE),
             ("md", "## 3. Embedding của ba mô hình\n"), ("code", EMBED),
             ("md", "## 4. So với embedding đã dùng trong các báo cáo trước\n\ncos ≈ 1 nghĩa là notebook 02/14/19 đã tính đúng "
                    "embedding mà notebook này tính lại độc lập.\n"), ("code", COMPARE),
             ("md", "## 5. Chấm lại trên v2, v3 và validation 2\n"), ("code", SCORE),
             ("md", "## 6. Đối chiếu với số đã báo cáo và phép xáo nhãn\n"), ("code", REPORTED),
             ("md", "## 7. Các ca sai\n"), ("code", FAILURES),
             ("md", "## 8. Lưu kết quả\n"), ("code", SAVE)]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else final.code_cell(source)
        cell["id"] = f"frrecheck-{index:02d}"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": NAME, "provenance": []},
                         "experiment_series": "contrastive", "protocol_version": 2}
    nbformat.validate(notebook)
    code = [c.source for c in notebook.cells if c.cell_type == "code"]
    for index, source in enumerate(code):
        compile(final.strip_magics(source), f"23_cell_{index}", "exec")
    hits = [t for s in code for t in final.TEST_SCORING_TOKENS if t in s]
    if hits:
        raise ValueError(f"Test scoring tokens in notebook 23: {hits}")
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
