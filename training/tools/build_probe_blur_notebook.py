"""Build notebook 24: probe blur robustness of FR (albedo, normal) and C1. Validation only; test is never read.

Gallery sessions stay clean; the raw NPY maps of the probe are Gaussian-blurred (faceid.probe_blur) before
each model's own, unchanged preprocessing. sigma = level x inter-ocular distance.
"""
from __future__ import annotations

import argparse

import nbformat

from tools import build_contrastive_notebook as contrastive
from tools import build_final_notebooks as final

NAME = "24_Probe_Blur_FR_C1_Colab.ipynb"
OFFICIAL_ONNX_SHA = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"

INTRO = r"""# 24 — Làm mờ ảnh probe: FR và C1

**Câu hỏi.** Khi ảnh probe bị mờ (lấy nét sai, rung tay, độ phân giải thấp) còn ảnh đăng ký vẫn nét, Rank-1 của
FR và C1 giảm thế nào?

**Cách làm.**
- Chỉ dùng **validation** (35 người, 250 phiên). Test không được đọc. Không huấn luyện gì.
- Ảnh **gallery giữ nguyên**; chỉ **probe** bị làm mờ. Làm mờ trên **NPY gốc** (trước mọi bước tiền xử lý), nên mỗi
  mô hình vẫn dùng đúng pipeline của nó:
  - albedo: lọc Gaussian có mặt nạ (chỉ trộn các điểm có pháp tuyến hợp lệ, nền 0 không làm tối viền mặt);
  - pháp tuyến: giải mã n = 2x − 1, lọc Gaussian từng thành phần trên điểm hợp lệ, chuẩn hóa lại độ dài 1, mã hóa lại.
    Mặt nạ hợp lệ không đổi nên phép căn chỉnh không đổi.
- Độ mờ: **σ = k × khoảng cách hai mắt (IOD)** của phiên đó (IOD ≈ 130 px trên NPY gốc, ≈ 35 px ở khung FR 112,
  67,2 px ở khung C1 224). k ∈ {0; 0,01; 0,02; 0,04; 0,06; 0,08; 0,12; 0,16; 0,24}. k = 0 là kết quả gốc.
- Điều kiện: **cả hai bản đồ** của probe bị mờ (như ảnh chụp mờ). Với C1 (dùng cả hai nhánh) chạy thêm **chỉ albedo mờ**
  và **chỉ pháp tuyến mờ** để biết nhánh nào nhạy với mờ.

**Mô hình.**
- **FR albedo**: InsightFace `w600k_r50` (không huấn luyện lại), albedo xám uint8 như notebook 02.
- **FR normal**: cùng mạng, đầu vào là bản đồ pháp tuyến như notebook 14 (epoch 0).
- **C1**: mô hình chính đã khóa (ConvNeXt Small hai nhánh, triplet + SupCon), `best.pt` trên Drive, căn chỉnh
  `landmark_align_v1`, 224×224, embedding 256 chiều, không flip-TTA (như khi chọn mô hình).

**Chấm điểm** (cosine, argmax; ma trận S[p, x] = cos(probe mờ p, phiên sạch x)):
- **v2 / v3**: gallery cố định mỗi người một ảnh, 178 probe khác ngày.
- **Validation 2**: mọi phiên lần lượt làm ảnh đăng ký; *đúng với mọi cấu hình* (2.116 phép thử khác ngày) và
  *trung bình chính xác theo cấu hình*. Kèm cosine trung bình cùng người và cosine kẻ mạo danh cao nhất.

**Đầu ra.** `DATN/final/reports/24_probe_blur.json`, `.md`, `.png`.
"""

PARAMS = [
    ("FR_ONNX", "Path('/content/drive/MyDrive/DATN/final/fr_models/w600k_r50.onnx')", "bản đã dùng ở 02/14/19/23"),
    ("C1_CHECKPOINT", "Path('/content/drive/MyDrive/DATN/final/runs/C1_small_contrastive_align/best.pt')", "mô hình đã khóa"),
    ("LEVELS", "[0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.24]", "σ / khoảng cách hai mắt"),
    ("C1_CONDITIONS", "['both', 'albedo', 'normal']", "bản đồ probe bị làm mờ (FR chỉ chạy 'both')"),
]

PREPARE = r"""# 1. The 250 validation sessions (raw maps kept in memory) and the blur examples.
import numpy as np, torch
import matplotlib.pyplot as plt
from faceid import probe_blur as pb
from faceid.data import read_manifest
from faceid.landmarks import load_landmarks
from faceid.normal_axes import load_axes
PROTOCOLS = {'v2': PROTOCOL_ROOT, 'v3': RUNTIME_ROOT / 'artifacts/experiments/protocol_v3_val'}
proto = {name: {split: read_manifest(root / f'{split}.csv') for split in ('validation_gallery', 'validation_probe')}
         for name, root in PROTOCOLS.items()}
ROWS = {(r['id'], r['session']): r for p in proto.values() for rows in p.values() for r in rows}
SESSIONS = sorted(ROWS)
assert len(SESSIONS) == 250, len(SESSIONS)
IDS = np.array([k[0] for k in SESSIONS]); DATES = np.array([ROWS[k]['capture_date'] for k in SESSIONS])
landmarks, axes = load_landmarks(LANDMARKS_CSV), load_axes(AXES_PATH)
RAW = [(np.load(DATA_ROOT / ROWS[k]['normal_path'], allow_pickle=False),
        np.load(DATA_ROOT / ROWS[k]['albedo_path'], allow_pickle=False)) for k in SESSIONS]
IOD = np.array([pb.inter_ocular(landmarks[k]) for k in SESSIONS])
print(f'{len(SESSIONS)} phiên, {len(set(IDS))} người; IOD trung vị {np.median(IOD):.1f} px (min {IOD.min():.0f}, max {IOD.max():.0f})')

example = 0
fig, axs = plt.subplots(2, len(LEVELS), figsize=(1.9 * len(LEVELS), 4.2))
for c, k in enumerate(LEVELS):
    n, a = pb.blur_maps(*RAW[example], k * IOD[example], 'both')
    axs[0, c].imshow((a / np.quantile(a, 0.99)).clip(0, 1)); axs[0, c].set_title(f'k = {k:g}\nσ = {k * IOD[example]:.1f} px', fontsize=8)
    axs[1, c].imshow(n.clip(0, 1))
for a_ in axs.flat:
    a_.set_xticks([]); a_.set_yticks([])
axs[0, 0].set_ylabel('albedo'); axs[1, 0].set_ylabel('pháp tuyến')
fig.suptitle(f'Probe {SESSIONS[example][0]}/{SESSIONS[example][1]} ở các mức mờ (NPY gốc)'); plt.tight_layout(); plt.show()
"""

FR = r"""# 2. FR model (onnxruntime) and its two input pipelines (notebook 02 albedo, notebook 14 normal).
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime-gpu' if DEVICE == 'cuda' else 'onnxruntime'], check=True)
import onnxruntime as ort, time
from faceid.fr_albedo import prepare_session
from faceid.fr_finetune import prepare_pair
if sha256(FR_ONNX) != '%s':
    raise ValueError('w600k_r50.onnx trên Drive khác SHA-256 chính thức')
options = ort.SessionOptions(); options.log_severity_level = 3
providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
fr = ort.InferenceSession(str(FR_ONNX), options, providers=providers); fr_input = fr.get_inputs()[0].name

def run_fr(batch):
    out = np.concatenate([fr.run(None, {fr_input: np.ascontiguousarray(batch[s:s + 32], np.float32)})[0]
                          for s in range(0, len(batch), 32)]).astype(np.float64)
    return out / np.linalg.norm(out, axis=1, keepdims=True)

def fr_inputs(key, n, a):
    image, _, _ = prepare_session(a, n, landmarks.get(key))
    rgb = image[..., ::-1].astype(np.float32)
    return ((rgb - 127.5) / 127.5).transpose(2, 0, 1), prepare_pair(n, a, landmarks.get(key), axes)[0][:3].numpy()
print('FR sẵn sàng:', providers)
""" % OFFICIAL_ONNX_SHA

C1 = r"""# 3. C1 model: same checkpoint loader and preprocessing as evaluation (landmark_align_v1, no flip-TTA).
from faceid.evaluate import load_checkpoint
from faceid.data import dataset_options, axes_geometry, preprocess_arrays, apply_albedo_normalization
print('C1 best.pt sha256:', sha256(C1_CHECKPOINT))
checkpoint, c1 = load_checkpoint(C1_CHECKPOINT, DEVICE)
config = checkpoint['config']
c1_options = dataset_options(config, axes=checkpoint.get('normal_axes'), landmarks_csv=LANDMARKS_CSV, axes_path=AXES_PATH)
c1_axes = axes_geometry(c1_options['axes'])
assert config['modality'] == 'normal_albedo' and c1_options['preprocess_variant'] == 'landmark_align_v1'
print('C1:', config['model'], config['image_size'], '| epoch chọn', checkpoint.get('selected_epoch'),
      '| albedo_normalization', c1_options['albedo_normalization'])

def c1_input(normal, albedo, key):
    eyes = np.asarray(landmarks[key]['points'], np.float64)[:2]
    x = preprocess_arrays(normal, albedo, config['image_size'], 'normal_albedo', eyes=eyes, axes=c1_axes)
    return apply_albedo_normalization(x, 'normal_albedo', c1_options['albedo_normalization'])

@torch.inference_mode()
def run_c1(inputs):
    out = torch.cat([c1.embed(torch.stack(inputs[s:s + 32]).to(DEVICE)).float().cpu() for s in range(0, len(inputs), 32)])
    e = out.double().numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)
"""

EMBED = r"""# 4. Each blur level is computed once per session and fed to FR albedo, FR normal and C1 (condition 'both');
#    the albedo-only / normal-only conditions are run for C1 only.
CLEAN, BLUR = {}, {}   # CLEAN[model] = 250 x d (k = 0); BLUR[(model, condition, level)] = 250 x d
started = time.time()
for condition in C1_CONDITIONS:
    for level in LEVELS:
        if level == 0 and condition != 'both':
            BLUR[('C1', condition, 0.0)] = CLEAN['C1']   # k = 0 is the clean probe in every condition
            continue
        fr_a, fr_n, c1_in = [], [], []
        for i, key in enumerate(SESSIONS):
            n, a = pb.blur_maps(*RAW[i], level * IOD[i], condition)
            c1_in.append(c1_input(n, a, key))
            if condition == 'both':
                x_a, x_n = fr_inputs(key, n, a); fr_a.append(x_a); fr_n.append(x_n)
        embs = {'C1': run_c1(c1_in)}
        if condition == 'both':
            embs |= {'FR albedo': run_fr(np.stack(fr_a)), 'FR normal': run_fr(np.stack(fr_n))}
        for model, e in embs.items():
            if level == 0:
                CLEAN[model] = e
            BLUR[(model, condition, level)] = e
        print(f'{condition} k={level:g} xong ({time.time() - started:.0f}s)', flush=True)
del c1; torch.cuda.empty_cache() if DEVICE == 'cuda' else None
"""

SCORE = r"""# 5. Score: blurred probe x clean gallery. Level 0 must reproduce the reported numbers.
RESULTS = {}
for (model, condition, level), emb in BLUR.items():
    RESULTS[(model, condition, level)] = pb.score_all(emb @ CLEAN[model].T, SESSIONS, IDS, DATES, proto)
REPORTED_V2 = {'FR albedo': 178, 'FR normal': 178, 'C1': 174}
for model, want in REPORTED_V2.items():
    got = RESULTS[(model, 'both', 0.0)]['v2']['cross_day'][0]
    print(f'{model}: k=0 v2 khác ngày {got}/178 (đã báo cáo {want}) {"OK" if got == want else "KHÁC"}')

rows = ['| Mô hình | k = σ/IOD | σ ở khung mô hình (px) | v2 khác ngày | v3 khác ngày | Val 2 đúng mọi cấu hình | Val 2 trung bình | cos cùng người | cos mạo danh cao nhất |',
        '|---|---|---|---|---|---|---|---|---|']
FRAME_IOD = {'FR albedo': 35.2, 'FR normal': 35.2, 'C1': 67.2}
SUFFIX = {'both': '', 'albedo': ' (chỉ albedo mờ)', 'normal': ' (chỉ pháp tuyến mờ)'}
for (model, condition, level), r in RESULTS.items():
    v = r['validation2']
    rows.append(f"| {model}{SUFFIX[condition]} | {level:g} | {level * FRAME_IOD[model]:.1f} | {r['v2']['cross_day'][0]}/178 | "
                f"{r['v3']['cross_day'][0]}/178 | {v['strict_cross_day']}/{v['cross_day_trials']} | "
                f"{100 * v['exact_mean_cross_day']:.2f}% | {v['mean_genuine_cos_cross_day']:.3f} | {v['mean_best_impostor_cos_cross_day']:.3f} |")
TABLE = '\n'.join(rows)
from IPython.display import Markdown, display
display(Markdown(TABLE))
"""

PLOT = r"""# 6. Curves.
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
curves = [('FR albedo', 'both'), ('FR normal', 'both'), ('C1', 'both'), ('C1', 'albedo'), ('C1', 'normal')]
for model, condition in curves:
    rs = [RESULTS[(model, condition, k)] for k in LEVELS]
    style = '-' if condition == 'both' else '--'
    label = model if condition == 'both' else f'C1, chỉ {"albedo" if condition == "albedo" else "pháp tuyến"} mờ'
    axs[0].plot(LEVELS, [100 * r['v2']['cross_day'][0] / 178 for r in rs], style, marker='o', label=label)
    axs[1].plot(LEVELS, [100 * r['validation2']['exact_mean_cross_day'] for r in rs], style, marker='o', label=label)
    axs[2].plot(LEVELS, [r['validation2']['mean_genuine_cos_cross_day'] - r['validation2']['mean_best_impostor_cos_cross_day']
                         for r in rs], style, marker='o', label=label)
for ax, title in zip(axs, ['v2: Rank-1 khác ngày (%)', 'Validation 2: trung bình theo cấu hình (%)',
                           'cos cùng người − cos mạo danh cao nhất']):
    ax.set_title(title); ax.set_xlabel('k = σ / khoảng cách hai mắt'); ax.grid(alpha=0.3)
axs[0].legend(fontsize=8); plt.tight_layout()
fig.savefig(REPORTS / '24_probe_blur.png', dpi=150); plt.show()
"""

SAVE = r"""# 7. Save (validation only).
payload = {'split': 'validation', 'test_read': False, 'onnx_sha256': sha256(FR_ONNX),
           'c1_checkpoint': str(C1_CHECKPOINT), 'c1_checkpoint_sha256': sha256(C1_CHECKPOINT),
           'blur': 'probe only; masked Gaussian on raw NPY maps; sigma = level x inter-ocular distance',
           'median_iod_px': float(np.median(IOD)), 'levels': LEVELS,
           'results': [{'model': m, 'condition': c, 'level': k, **r} for (m, c, k), r in RESULTS.items()]}
(REPORTS / '24_probe_blur.json').write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=int), encoding='utf-8')
(REPORTS / '24_probe_blur.md').write_text('# Làm mờ ảnh probe: FR và C1 (validation)\n\n' + TABLE + '\n', encoding='utf-8')
print('Đã lưu', REPORTS / '24_probe_blur.json')
"""


def build() -> nbformat.NotebookNode:
    bundle = contrastive.build_bundle()
    cells = final.base_cells(bundle, PARAMS, "optional")
    parts = [("md", INTRO), *[("code", c) for c in cells],
             ("md", "## 1. Dữ liệu validation và ví dụ các mức mờ\n"), ("code", PREPARE),
             ("md", "## 2. Nạp FR\n"), ("code", FR),
             ("md", "## 3. Nạp C1\n"), ("code", C1),
             ("md", "## 4. Embedding ở mọi mức mờ\n\nBước làm mờ chạy trên CPU và chậm nhất (ước tính 1–1,5 giờ).\n"),
             ("code", EMBED),
             ("md", "## 5. Kết quả\n"), ("code", SCORE),
             ("md", "## 6. Đồ thị\n"), ("code", PLOT),
             ("md", "## 7. Lưu kết quả\n"), ("code", SAVE)]
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else final.code_cell(source)
        cell["id"] = f"probeblur-{index:02d}"
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "colab": {"name": NAME, "provenance": []},
                         "experiment_series": "contrastive", "protocol_version": 2}
    nbformat.validate(notebook)
    code = [c.source for c in notebook.cells if c.cell_type == "code"]
    for index, source in enumerate(code):
        compile(final.strip_magics(source), f"24_cell_{index}", "exec")
    hits = [t for s in code for t in final.TEST_SCORING_TOKENS if t in s]
    if hits:
        raise ValueError(f"Test scoring tokens in notebook 24: {hits}")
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
