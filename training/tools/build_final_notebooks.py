"""Build the final-selection Colab notebooks 01–05 and their README (no Colab execution).

All notebooks embed ONE deterministic runtime ZIP (faceid/*.py, the needed tools,
configs/final, protocol v2 and the measured axes/landmark assets) and reuse the
bootstrap, data-staging and hash-verification cells of the earlier builders.
Executed notebooks (any code cell with outputs or an execution count) are never
overwritten. Only notebook 05 may score test splits, and only after a selection
lock exists (faceid.final_selection.evaluate_locked_test_once).
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import re
import stat
import zipfile
from pathlib import Path

import nbformat

from tools import build_metric_improvement_notebooks as metric
from tools.build_experiment_notebooks import embedded_bootstrap_source, validate_notebook
from tools.build_improvement_notebooks import digest, write_json
from tools.build_notebook import make_notebook

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = ROOT / "training/notebooks/final"
FINAL_CONFIGS = ROOT / "training/configs/final"
FINAL_ASSETS = ROOT / "artifacts/final_selection"
PROTOCOL = ROOT / "artifacts/experiments/protocol_v2"
RUNTIME_NAME = "faceid_final_runtime.zip"
EXTRA_TOOLS = ("profile_gpu.py", "compare_experiments.py", "extract_embedding_bank.py", "package_release.py",
               "enroll_identify.py", "export_landmarks.py", "fr_zero_shot.py", "measure_normal_axes.py")
ASSET_FILES = ("normal_axes.json", "landmarks_5pt.csv", "landmarks_summary.json")
REQUIRED_MEMBERS = {f"training/faceid/{name}.py" for name in (
    "data", "models", "train", "evaluate", "augment", "normal_axes", "landmarks", "fr_albedo", "embedding_bank",
    "fusion", "pipeline", "final_selection", "metric_preflight", "runtime")}
TEST_SCORING_TOKENS = ("evaluate_test_once", "evaluate_locked_test_once", "_allow_test", "'--split', 'test'",
                       '"--split", "test"', "test_metrics", "EVALUATE_TEST", "split_prefix='test'", "'test')")
SEALED_CALLS = ("evaluate_test_once", "evaluate_locked_test_once", "_allow_test")
NOTEBOOK_NAMES = {"01": "01_Embeddings_Ensemble_TTA_Colab.ipynb", "02": "02_FR_Albedo_Fusion_Colab.ipynb",
                  "03": "03_Train_F1_Augment_EMA_Colab.ipynb", "04": "04_Train_F2_Aligned_Colab.ipynb",
                  "05": "05_Final_Select_Test_Package_Colab.ipynb"}


# ----------------------------------------------------------------------- runtime
def build_bundle() -> dict:
    """Metric-improvement runtime plus the final-selection code, configs and measured assets."""
    base = metric.build_bundle()
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(base["payload_b64"]))) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    paths = list((ROOT / "training/faceid").glob("*.py")) + list(FINAL_CONFIGS.glob("*.json"))
    paths += [ROOT / "training/tools" / name for name in EXTRA_TOOLS]
    paths += [path for path in PROTOCOL.iterdir() if path.suffix in {".csv", ".json"}]
    paths += [FINAL_ASSETS / name for name in ASSET_FILES]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Runtime source missing: {path}")
        members[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    missing = REQUIRED_MEMBERS - set(members)
    if missing:
        raise FileNotFoundError(f"Runtime lacks {sorted(missing)}")
    catalog = json.loads(members["training/configs/final/catalog.json"])
    for entry in catalog["experiments"]:
        if digest(members["training/configs/final/" + entry["config"]]) != entry["config_sha256"]:
            raise ValueError(f"Final catalog/config sha256 mismatch: {entry['config']}")
    if digest(members["artifacts/experiments/protocol_v2/summary.json"]) != catalog["protocol_summary_sha256"]:
        raise ValueError("Protocol v2 summary differs from the final catalog")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    payload = buffer.getvalue()
    inventory = copy.deepcopy(base["inventory"])
    inventory["code"] = {"path": RUNTIME_NAME, "sha256": digest(payload), "bytes": len(payload), "files": len(members)}
    return {"payload_b64": base64.b64encode(payload).decode("ascii"), "sha256": digest(payload),
            "inventory": inventory, "files": {name: digest(value) for name, value in sorted(members.items())}}


# ------------------------------------------------------------------ shared cells
def params_cell(entries: list[tuple[str, str, str]]) -> str:
    lines = ["from pathlib import Path", "import json, os, sys, subprocess, hashlib, zipfile, stat, time, csv",
             "from google.colab import drive", "drive.mount('/content/drive')", "",
             "# ---- Tham số (chỉ sửa ô này) ----"]
    for name, expression, comment in entries:
        lines.append(f"{name} = {expression}" + (f"  # {comment}" if comment else ""))
    return "\n".join(lines) + "\n"


COMMON_PARAMS = [
    ("CLOUD_FILES", "Path('/content/drive/MyDrive/cloud')", "6 data shard + bundle_inventory.json"),
    ("PROJECT_ROOT", "Path('/content/faceid_final')", "mã và dữ liệu giải nén trên đĩa Colab"),
    ("FINAL_ROOT", "Path('/content/drive/MyDrive/DATN/final')", "mọi kết quả của bộ notebook final"),
    ("EXISTING_DATA_ROOT", "None", "thư mục Photometric_DB_Full đã có sẵn trên Colab"),
    ("ORIGINAL_ARCHIVES_ROOT", "None", "hoặc thư mục 42 ZIP gốc"),
    ("VERIFY_SAMPLE_HASHES", "True", "kiểm tra SHA256 từng NPY (một lần, có marker)"),
]

FINAL_SETUP = '''
DATA_PROTOCOL_ROOT = PROTOCOL_ROOT  # week1 manifests drive the staging of the data shards
PROTOCOL_ROOT = RUNTIME_ROOT / 'artifacts/experiments/protocol_v2'
FINAL_ASSETS = RUNTIME_ROOT / 'artifacts/final_selection'
AXES_PATH, LANDMARKS_CSV = FINAL_ASSETS / 'normal_axes.json', FINAL_ASSETS / 'landmarks_5pt.csv'
FINAL_CATALOG = TRAINING_ROOT / 'configs/final/catalog.json'
final_catalog = json.loads(FINAL_CATALOG.read_text(encoding='utf-8'))
if sha256(PROTOCOL_ROOT / 'summary.json') != final_catalog['protocol_summary_sha256']:
    raise ValueError('Protocol v2 summary khác catalog final; mở lại notebook đã đồng bộ.')
for entry in final_catalog['experiments']:
    if sha256(FINAL_CATALOG.parent / entry['config']) != entry['config_sha256']:
        raise ValueError('Config final sai SHA256: ' + entry['config'])
BANKS, REPORTS, LOGS = FINAL_ROOT / 'banks', FINAL_ROOT / 'reports', FINAL_ROOT / 'logs'
SELECTION, REGISTRY = FINAL_ROOT / 'selection', FINAL_ROOT / 'banks/sources.json'
for folder in (BANKS, REPORTS, LOGS, SELECTION):
    folder.mkdir(parents=True, exist_ok=True)
from faceid import final_selection as fs
from faceid.embedding_bank import SPLITS, load_bank
MANIFESTS = {split: PROTOCOL_ROOT / f'{split}.csv' for split in SPLITS}
print('FINAL_ROOT:', FINAL_ROOT)
'''

VERIFY_V2 = '''# Every protocol-v2 session (all 5 manifests) must exist; NPY SHA256 checked once per data signature.
protocol_v2 = json.loads((PROTOCOL_ROOT / 'summary.json').read_text(encoding='utf-8'))
for name, expected in protocol_v2['manifest_sha256'].items():
    if sha256(PROTOCOL_ROOT / name) != expected:
        raise ValueError(f'Protocol v2 manifest changed: {name}')
verify_marker = DATA_ROOT.parent / 'protocol_v2_verified.json'
verify_key = {'summary_sha256': final_catalog['protocol_summary_sha256'], 'data_root': str(DATA_ROOT)}
already = verify_marker.is_file() and json.loads(verify_marker.read_text()) == verify_key
checked = 0
for split, manifest in MANIFESTS.items():
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            for field in ('normal', 'albedo'):
                sample = (DATA_ROOT / row[field + '_path']).resolve()
                if not sample.is_relative_to(DATA_ROOT.resolve()) or not sample.is_file():
                    raise FileNotFoundError(f'Thiếu {sample}; kiểm tra data shard/EXISTING_DATA_ROOT.')
                if VERIFY_SAMPLE_HASHES and not already:
                    if sha256(sample) != row[field + '_sha256']:
                        raise ValueError(f'NPY đã thay đổi: {sample}')
                    checked += 1
if VERIFY_SAMPLE_HASHES and not already:
    verify_marker.write_text(json.dumps(verify_key))
print('Protocol v2 OK; hashed now:', checked, '| previously verified:', already)
'''


def env_cell(gpu: str) -> str:
    if gpu == "required":
        head = ("if not torch.cuda.is_available():\n"
                "    raise RuntimeError('Chọn Runtime > Change runtime type > GPU rồi chạy lại notebook')\n")
    else:
        head = ("if not torch.cuda.is_available():\n"
                "    print('Không có GPU: notebook vẫn chạy được trên CPU nhưng chậm hơn.')\n")
    return ("import torch, torchvision, numpy, PIL\n" + head +
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "print({'python': sys.version.split()[0], 'torch': torch.__version__, 'torchvision': torchvision.__version__,\n"
            "       'device': DEVICE, 'GPU': torch.cuda.get_device_name(0) if DEVICE == 'cuda' else None})\n")


def base_cells(bundle: dict, params: list[tuple[str, str, str]], gpu: str) -> list[str]:
    """Code sources: params, embedded bootstrap, environment, staging (reused), protocol-v2 verification."""
    template = make_notebook()
    staging = template.cells[4].source.replace("PROTOCOL_ROOT", "DATA_PROTOCOL_ROOT")
    if "extract_checked(shard, data_destination)" not in staging:
        raise ValueError("Unexpected staging cell in tools.build_notebook")
    return [params_cell(COMMON_PARAMS + params), embedded_bootstrap_source(bundle, comparison=True) + FINAL_SETUP,
            env_cell(gpu), staging, VERIFY_V2]


# ---------------------------------------------------------------- notebook 01
NB01_MD = '''# 01 — Bank embedding M0–M5, flip-TTA và ensemble (Tầng 0, chỉ validation)

**Mục đích.** Trích embedding một lần cho mọi split (train, validation, test) từ `best.pt` của M0–M5
(tùy chọn `last.pt`, B1), kèm bản lật ngang đúng vật lý (đổi dấu kênh ngang đã đo). Sau đó chỉ
báo cáo **validation**: từng nguồn (gốc / flip-TTA / trừ trung bình train / T-norm), ensemble
trọng số đều M0–M5 dưới 8 tổ hợp tùy chọn, và best+last.

**Đầu vào.** Checkpoint trên Drive `DATN/runs/...` (chỉ đọc; SHA256 phải khớp `validation_metrics.json`
bên cạnh), 6 data shard trong `cloud`. **Đầu ra.** `DATN/final/banks/<nguồn>.npz`, `banks/sources.json`,
`reports/01_validation.json`, `reports/01_axes_remeasured.json`, log trong `DATN/final/logs`.

**Thời gian.** T4: khoảng 5–8 phút mỗi checkpoint (2.977 phiên × 2 lượt), ~40–60 phút cho M0–M5.
Chạy lại an toàn: bank đã đủ split và đúng SHA thì bỏ qua.

**Niêm phong test.** Bank có chứa embedding test nhưng notebook này **không chấm test**; các hàm
`fs.*` từ chối split test. Test chỉ được chấm trong notebook 05 sau khi có `selection_lock.json`.

**GATE G1(a).** Nếu nguồn/ensemble tốt nhất đạt validation khác ngày ≥ 170/178 và toàn bộ ≥ 205/215
thì Tầng 0 đã là ứng viên chính. **Tiếp theo:** chạy 02 (FR trên albedo). 03/04 là tùy chọn.
'''

NB01_AXES = '''from faceid.normal_axes import AXES_KEYS, load_axes, measure_axes
# Re-measure on the staged data: training must not depend on an axis convention that differs here.
bundled_axes = load_axes(AXES_PATH)
with MANIFESTS['train'].open(encoding='utf-8-sig', newline='') as stream:
    train_rows = [{k: (v or '').strip() for k, v in row.items()} for row in csv.DictReader(stream)]
measured_axes = measure_axes(train_rows, DATA_ROOT, AXES_SESSIONS)
mismatch = {key: [measured_axes[key], bundled_axes[key]] for key in AXES_KEYS
            if int(measured_axes[key]) != int(bundled_axes[key])}
fs.write_json(REPORTS / '01_axes_remeasured.json', {
    'measured': {k: measured_axes[k] for k in (*AXES_KEYS, 'sessions_measured', 'identities_measured', 'agreement')},
    'bundled': {k: bundled_axes[k] for k in AXES_KEYS}, 'mismatch': mismatch,
    'evidence': {k: v for k, v in measured_axes['evidence'].items() if k != 'sessions'}})
print({k: measured_axes[k] for k in (*AXES_KEYS, 'sessions_measured', 'agreement')})
if measured_axes['sessions_measured'] < 60 or measured_axes['agreement'] < 0.9 or mismatch:
    raise ValueError(f'Trục normal đo lại không khớp normal_axes.json: {mismatch}; dừng, không dùng flip-TTA.')
print('Trục normal khớp normal_axes.json (kênh ngang', bundled_axes['horizontal_channel'], ').')
'''

NB01_EXTRACT = '''# Checkpoints are read from Drive and never modified; banks go to FINAL_ROOT/banks.
run_ids = list(RUN_IDS) + (['B1'] if INCLUDE_B1 else [])
extracted, excluded = [], {}
for run_id in run_ids:
    run_dir = DRIVE_RUNS / (fs.M_RUNS.get(run_id) or fs.OPTIONAL_RUNS[run_id])
    for checkpoint_name in ['best.pt'] + (['last.pt'] if INCLUDE_LAST else []):
        name = f"{run_id}_{Path(checkpoint_name).stem}"
        checkpoint = run_dir / checkpoint_name
        reference = fs.reference_checkpoint(run_dir, checkpoint_name)
        expected = reference['sha256'] or fs.verify_checkpoint(checkpoint, None)  # last.pt: no metrics reference
        bank_path = BANKS / f'{name}.npz'
        reusable, reason = fs.bank_status(bank_path, expected, need_flip=FLIP_TTA)
        if reusable:
            print(f'{name}: dùng lại bank ({reason})')
        else:
            print(f'{name}: trích bank ({reason})')
            if reference['sha256']:
                fs.verify_checkpoint(checkpoint, reference['sha256'])
            command = [sys.executable, '-u', '-m', 'tools.extract_embedding_bank', '--checkpoint', str(checkpoint),
                       '--output', str(bank_path), '--manifest-dir', str(PROTOCOL_ROOT), '--data-root', str(DATA_ROOT),
                       '--splits', *SPLITS, '--device', DEVICE, '--batch-size', str(BATCH_SIZE),
                       '--source-name', name, '--progress-every', '512', '--overwrite']
            if FLIP_TTA:
                command += ['--axes', str(AXES_PATH)]
            try:
                run_logged(command, LOGS / f'01_{name}.log', cwd=TRAINING_ROOT)
            except RuntimeError as error:
                if run_id in fs.OPTIONAL_RUNS:  # B1 (protocol v1) overlaps v2 validation identities
                    excluded[name] = str(error).splitlines()[-1][:300]
                    print(f'{name}: loại khỏi ensemble ->', excluded[name])
                    continue
                raise
            reusable, reason = fs.bank_status(bank_path, expected, need_flip=FLIP_TTA)
            if not reusable:
                raise RuntimeError(f'{name}: bank chưa hoàn chỉnh ({reason})')
        meta = load_bank(bank_path)['meta']
        fs.update_registry(REGISTRY, name, {'kind': 'checkpoint', 'model_path': str(checkpoint), 'sha256': expected,
            'sha256_reference': reference['reference'], 'epoch': meta.get('epoch'), 'bank': str(bank_path),
            'bank_sha256': sha256(bank_path), 'preprocess_version': meta.get('preprocess_version'),
            'preprocess_variant': meta.get('preprocess_variant'), 'flip_tta_arrays': FLIP_TTA, 'family': run_id})
        extracted.append(name)
print('Banks:', extracted, '| excluded:', excluded)
'''

NB01_REPORT = '''# VALIDATION ONLY: fs.* helpers refuse test splits; test arrays in the banks stay unscored here.
banks = {name: load_bank(BANKS / f'{name}.npz') for name in extracted}
single_rows = [row for name in extracted for row in fs.source_option_rows(banks, name)]
for row in single_rows:
    row['label'] = row['source'] + ' / ' + row['variant']
print('\\n'.join(fs.table_lines(single_rows, 'label')))
best_names = [f'{r}_best' for r in RUN_IDS if f'{r}_best' in banks]
ensemble_rows = fs.ensemble_option_rows(banks, best_names, 'M0-M5 best') if len(best_names) > 1 else []
for row in ensemble_rows:
    row['label'] = 'ensemble ' + json.dumps(row['options'], sort_keys=True)
print('\\nEnsemble trọng số đều', best_names)
print('\\n'.join(fs.table_lines(ensemble_rows, 'label')))
recommended = fs.recommend_options(ensemble_rows) if ensemble_rows else {
    'options': fs.TRAINED_OPTION_ORDER[0], 'members': best_names, 'rule': 'single source: plain'}
pair_rows = []
for run_id in RUN_IDS:
    if f'{run_id}_best' in banks and f'{run_id}_last' in banks:
        options = {k: v for k, v in recommended['options'].items()}
        spec = {'sources': [{'name': f'{run_id}_{kind}', **options} for kind in ('best', 'last')], 'weights': [.5, .5]}
        pair_rows.append({'label': f'{run_id} best+last {json.dumps(options, sort_keys=True)}', **fs.score_spec(banks, spec)})
if pair_rows:
    print('\\nbest+last'); print('\\n'.join(fs.table_lines(pair_rows, 'label')))
everything = single_rows + ensemble_rows + pair_rows
top = max(everything, key=lambda r: (r['cross_day_closed_set']['correct'], r['closed_set']['correct']))
report = {'split': 'validation', 'test_scored': False, 'runtime_sha256': RUNTIME_BUNDLE_SHA256,
          'axes': {k: bundled_axes[k] for k in AXES_KEYS}, 'banks': {n: str(BANKS / f'{n}.npz') for n in extracted},
          'excluded': excluded, 'single_sources': single_rows, 'ensembles': ensemble_rows, 'best_plus_last': pair_rows,
          'recommended_trained_options': recommended,
          'top': {'label': top['label'], 'cross_day': top['cross_day_closed_set']['text'],
                  'closed_set': top['closed_set']['text'], 'targets': top['targets']}}
fs.write_json(REPORTS / '01_validation.json', report)
print('\\nĐã lưu', REPORTS / '01_validation.json')
print('Tùy chọn khuyến nghị cho nhánh đã train (quy tắc cố định):', recommended)
print('GATE G1(a):', 'ĐẠT' if all(top['targets'].values()) else 'chưa đạt',
      f"— tốt nhất {top['label']}: khác ngày {top['cross_day_closed_set']['text']}, toàn bộ {top['closed_set']['text']}"
      ' (mốc 170/178 và 205/215).')
print('Tiếp theo: chạy 02_FR_Albedo_Fusion_Colab.ipynb. 03/04 chỉ chạy khi còn GPU hoặc cần so sánh với phương án ghép có huấn luyện.')
'''


def notebook_01(bundle: dict):
    params = [("DRIVE_RUNS", "Path('/content/drive/MyDrive/DATN/runs')", "checkpoint cũ, chỉ đọc"),
              ("RUN_IDS", "['M0', 'M1', 'M2', 'M3', 'M4', 'M5']", ""),
              ("INCLUDE_LAST", "False", "thêm last.pt để thử best+last"),
              ("INCLUDE_B1", "False", "B1 thuộc protocol v1, dự kiến bị loại vì trùng ID validation v2"),
              ("FLIP_TTA", "True", "lưu thêm embedding ảnh lật (cần normal_axes.json)"),
              ("BATCH_SIZE", "32", ""), ("AXES_SESSIONS", "80", "số phiên train để đo lại trục normal")]
    cells = base_cells(bundle, params, "required")
    return assemble("01", [("md", NB01_MD), *[("code", c) for c in cells],
                           ("md", "## Đo lại trục normal trên dữ liệu đã giải nén\n\nPhải khớp `normal_axes.json` (≥ 60 phiên, đồng thuận ≥ 0,9); nếu không thì dừng.\n"),
                           ("code", NB01_AXES),
                           ("md", "## Trích bank embedding (mọi split, có flip-TTA)\n\nKiểm SHA256 checkpoint với `validation_metrics.json` trên Drive trước khi trích. Bank đúng SHA và đủ split thì bỏ qua.\n"),
                           ("code", NB01_EXTRACT),
                           ("md", "## Báo cáo validation (không chấm test)\n\nBảng k/n micro, macro, và lề điểm tối thiểu (đơn vị độ lệch chuẩn của điểm impostor).\n"),
                           ("code", NB01_REPORT)], "GPU")


# ---------------------------------------------------------------- notebook 02
NB02_MD = '''# 02 — Nhận diện zero-shot trên albedo (InsightFace) và ghép điểm với nhánh normal

**Mục đích.** Căn chỉnh albedo về khung ArcFace 112×112 bằng 5 điểm MediaPipe, trích embedding
bằng `w600k_r50` (buffalo_l; tùy chọn `glintr100`) cho mọi split, báo cáo **validation**, rồi ghép
điểm FR với ensemble M0–M5 từ notebook 01 (lưới trọng số bước 0,05 trên validation khác ngày).

**Đầu vào.** `DATN/final/banks/*` của 01 (cho phần ghép), 6 data shard. **Đầu ra.**
`DATN/final/fr_models/*.onnx` (+ `*_download.json` có SHA256), `banks/fr_*.npz`,
`reports/02_fr_zero_shot_*.json`, `reports/02_validation.json`, `selection/fusion_candidates.json`.

**Thời gian.** Tải mô hình ~1–3 phút; trích FR ~5–10 phút trên T4 (CPU: ~25 phút). Chạy lại thì dùng lại bank.

**Lưu ý validation bão hòa.** Bản cục bộ đạt 178/178; vì vậy ngoài Rank-1 còn báo lề điểm
(genuine − impostor tốt nhất, min/median) và Rank-1 khác ngày leave-one-out trên train (chỉ nguồn zero-shot).

**GATE G1.** FR zero-shot (bản gốc) validation khác ngày ≥ 85% → hướng FR đáng làm (đi FAST PATH sang 05);
< 80% → bỏ FR, dồn sức cho 03/04. Giấy phép InsightFace: **chỉ phi thương mại**.
'''

NB02_ORT = '''import importlib
def onnxruntime_providers():
    try:
        import onnxruntime as ort
        return ort.__version__, ort.get_available_providers()
    except ImportError:
        return None, []
ort_version, ort_providers = onnxruntime_providers()
if 'CUDAExecutionProvider' not in ort_providers:
    result = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'onnxruntime-gpu=={ORT_GPU_VERSION}'],
                            capture_output=True, text=True)
    print(result.stdout[-1500:], result.stderr[-1500:])
    if result.returncode != 0:  # fall back to the CPU wheel; extraction still works, only slower
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'onnxruntime=={ORT_CPU_VERSION}'], check=True)
    for module_name in [m for m in sys.modules if m.startswith('onnxruntime')]:
        sys.modules.pop(module_name)
    importlib.invalidate_caches()
    ort_version, ort_providers = onnxruntime_providers()
if ort_version is None:
    raise RuntimeError('Không cài được onnxruntime; Runtime > Restart session rồi chạy lại từ đầu.')
ORT_PROVIDERS = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort_providers \\
    else ['CPUExecutionProvider']
print({'onnxruntime': ort_version, 'providers': ort_providers, 'using': ORT_PROVIDERS})
'''

NB02_DOWNLOAD = '''from faceid.fr_albedo import FRModel, download_model
FR_DIR = FINAL_ROOT / 'fr_models'
FR_SOURCES = {'buffalo_l': ('fr_w600k_r50', 'w600k_r50.onnx'), 'antelopev2': ('fr_glintr100', 'glintr100.onnx')}
downloads = {}
for model_name in FR_MODELS:
    try:
        downloads[model_name] = download_model(model_name, FR_DIR)
        print(model_name, downloads[model_name]['onnx_sha256'])
    except Exception as error:
        if model_name == 'buffalo_l':
            raise
        print(model_name, 'lỗi tải (tùy chọn, bỏ qua):', repr(error))
probe_model = FRModel(FR_DIR / FR_SOURCES['buffalo_l'][1], ORT_PROVIDERS)
print('ONNX Runtime đang dùng:', probe_model.providers)  # CUDA may silently fall back to CPU
if 'CUDAExecutionProvider' not in probe_model.providers:
    ORT_PROVIDERS = ['CPUExecutionProvider']
del probe_model
'''

NB02_EXTRACT = '''fr_names = []
for model_name, record in downloads.items():
    name, onnx_file = FR_SOURCES[model_name]
    onnx_path, bank_path = FR_DIR / onnx_file, BANKS / f'{name}.npz'
    reusable, reason = fs.bank_status(bank_path, record['onnx_sha256'], need_flip=True)
    if reusable:
        print(f'{name}: dùng lại bank ({reason})')
    else:
        print(f'{name}: trích bank ({reason}); test chỉ được lưu, không chấm.')
        run_logged([sys.executable, '-u', '-m', 'tools.fr_zero_shot', 'extract', '--manifest-dir', str(PROTOCOL_ROOT),
                    '--data-root', str(DATA_ROOT), '--landmarks', str(LANDMARKS_CSV), '--onnx', str(onnx_path),
                    '--splits', ','.join(SPLITS), '--include-test', '--providers', ','.join(ORT_PROVIDERS),
                    '--batch-size', str(FR_BATCH), '--source-name', name, '--output', str(bank_path)],
                   LOGS / f'02_{name}.log', cwd=TRAINING_ROOT)
        reusable, reason = fs.bank_status(bank_path, record['onnx_sha256'], need_flip=True)
        if not reusable:
            raise RuntimeError(f'{name}: bank chưa hoàn chỉnh ({reason})')
    meta = load_bank(bank_path)['meta']
    print(name, 'landmark fallback:', meta.get('landmark_fallback_counts'))
    fs.update_registry(REGISTRY, name, {'kind': 'fr_onnx', 'model_path': str(onnx_path), 'sha256': record['onnx_sha256'],
        'bank': str(bank_path), 'bank_sha256': sha256(bank_path), 'preprocess_version': meta.get('preprocess_version'),
        'landmark_fallback_counts': meta.get('landmark_fallback_counts'),
        'license': 'InsightFace pretrained models: non-commercial research use only'})
    # E1 tool: validation-only report (it refuses to score test).
    run_logged([sys.executable, '-u', '-m', 'tools.fr_zero_shot', 'evaluate', '--bank', str(bank_path),
                '--output', str(REPORTS / f'02_fr_zero_shot_{name}.json')], LOGS / f'02_{name}_validation.log',
               cwd=TRAINING_ROOT)
    fr_names.append(name)
'''

NB02_ANALYSIS = '''# VALIDATION + TRAIN only. Margins and train leave-one-out break ties when validation saturates.
registry = json.loads(REGISTRY.read_text(encoding='utf-8'))['sources']
banks = {name: load_bank(BANKS / f'{name}.npz') for name in fr_names}
fr_rows = [row for name in fr_names for row in fs.source_option_rows(banks, name)]
for row in fr_rows:
    row['label'] = row['source'] + ' / ' + row['variant']
    variant_spec = {'sources': [{'name': row['source'], 'flip_tta': row['variant'] == 'flip_tta'}]}
    row['train_loo'] = fs.train_loo_cross_day(banks, variant_spec) if row['variant'] in ('plain', 'flip_tta') else None
print('\\n'.join(fs.table_lines(fr_rows, 'label')))
for row in fr_rows:
    m = row['margins']
    loo = row['train_loo'] or {}
    print(f"{row['label']:34s} genuine min/median {m['genuine_min']:.3f}/{m['genuine_median']:.3f} "
          f"impostor max/median {m['best_impostor_max']:.3f}/{m['best_impostor_median']:.3f} "
          f"margin min/median {m['all']['min']:.3f}/{m['all']['median']:.3f}"
          + (f" | train LOO khác ngày {loo['rank1_correct']}/{loo['probe_count']}" if loo.get('defined') else ''))
main_fr = next(r for r in fr_rows if r['source'] == 'fr_w600k_r50' and r['variant'] == 'plain')
fr_cross = main_fr['cross_day_closed_set']['rank1']
gate_g1 = ('FR đáng làm: đi FAST PATH 02 → 05 (01 cho nhánh normal/ablation)' if fr_cross >= .85 else
           'Bỏ hướng FR: dồn vào 03/04 (R1/R2)' if fr_cross < .80 else 'Vùng xám 80–85%: giữ FR như một nguồn ghép, ưu tiên 03')
print(f"\\nGATE G1: FR zero-shot khác ngày {main_fr['cross_day_closed_set']['text']} = {fr_cross:.2%} → {gate_g1}")
'''

NB02_FUSION = '''trained = [n for n, e in sorted(registry.items()) if e.get('kind') == 'checkpoint' and n.endswith('_best')
           and e.get('family') in fs.M_RUNS and (BANKS / f'{n}.npz').is_file()]
options = fs.TRAINED_OPTION_ORDER[0]
if (REPORTS / '01_validation.json').is_file():
    options = json.loads((REPORTS / '01_validation.json').read_text(encoding='utf-8'))['recommended_trained_options']['options']
fusion_rows, fusion_candidates = [], {'fr_only': {'sources': [{'name': 'fr_w600k_r50', 'flip_tta': True}], 'weights': [1.0]}}
if trained:
    banks.update({name: load_bank(BANKS / f'{name}.npz') for name in trained})
    trained_sources = [{'name': n, 'flip_tta': options['flip_tta'], 'center': options['center'], 'normalization': 'tnorm'}
                       for n in trained]
    candidate = {'name': 'fr_plus_trained', 'procedure': 'grid_first_vs_mean_rest',
                 'sources': [{'name': 'fr_w600k_r50', 'flip_tta': True, 'normalization': 'tnorm'}] + trained_sources}
    spec = fs.resolve_candidate(banks, candidate, FUSION_STEP)
    fusion_candidates['fr_plus_trained'] = spec
    fusion_candidates['trained_ensemble'] = {'sources': [{'name': n, **options} for n in trained],
                                             'weights': [1 / len(trained)] * len(trained)}
    for label, spec_ in fusion_candidates.items():
        fusion_rows.append({'label': label, **fs.score_spec(banks, spec_), 'train_loo': fs.train_loo_cross_day(banks, spec_)})
    grid = spec['grid']
    print(f"Lưới w_FR (bước {FUSION_STEP}): w={grid['weights'][0]:.2f}, khác ngày {grid['value']:.4f}, "
          f"{grid['tied_at_best']} điểm lưới hòa → chọn gần trọng số đều nhất")
    print('\\n'.join(fs.table_lines(fusion_rows, 'label')))
else:
    print('Chưa có bank M*_best từ 01: bỏ qua phần ghép, chỉ báo FR.')
report = {'split': 'validation', 'test_scored': False, 'runtime_sha256': RUNTIME_BUNDLE_SHA256,
          'fr_sources': fr_rows, 'fusion': fusion_rows, 'trained_members': trained, 'trained_options': options,
          'gate_g1': {'fr_cross_day': main_fr['cross_day_closed_set']['text'], 'decision': gate_g1}}
fs.write_json(REPORTS / '02_validation.json', report)
fs.write_json(SELECTION / 'fusion_candidates.json', {'note': 'validation-only; notebook 05 recomputes from banks',
                                                     'candidates': fusion_candidates})
print('Đã lưu', REPORTS / '02_validation.json')
print('Tiếp theo: FAST PATH → 05_Final_Select_Test_Package_Colab.ipynb (03/04 tùy chọn).')
'''


def notebook_02(bundle: dict):
    params = [("FR_MODELS", "['buffalo_l']", "thêm 'antelopev2' nếu muốn so glintr100 (tùy chọn)"),
              ("ORT_GPU_VERSION", "'1.20.1'", "onnxruntime-gpu cho CUDA 12 / cuDNN 9 của Colab"),
              ("ORT_CPU_VERSION", "'1.20.1'", "dự phòng khi không cài được bản GPU"),
              ("FR_BATCH", "64", ""), ("FUSION_STEP", "0.05", "bước lưới trọng số FR")]
    cells = base_cells(bundle, params, "optional")
    return assemble("02", [("md", NB02_MD), *[("code", c) for c in cells],
                           ("md", "## Cài ONNX Runtime và tải mô hình\n\nThử `onnxruntime-gpu`; lỗi thì dùng bản CPU (chậm hơn, kết quả như nhau).\n"),
                           ("code", NB02_ORT), ("code", NB02_DOWNLOAD),
                           ("md", "## Trích bank FR (mọi split; test chỉ lưu)\n"), ("code", NB02_EXTRACT),
                           ("md", "## Validation, lề điểm, train leave-one-out và GATE G1\n"), ("code", NB02_ANALYSIS),
                           ("md", "## Ghép điểm FR + ensemble M (validation)\n\nMỗi nguồn T-norm theo cohort train; quét w_FR bước 0,05 trên Rank-1 micro khác ngày; hòa thì chọn gần trọng số đều.\n"),
                           ("code", NB02_FUSION)], "GPU")


# ------------------------------------------------------------ notebooks 03 / 04
TRAIN_CONFIG = '''experiments = [e for e in final_catalog['experiments'] if e['experiment_id'] == FAMILY + SEED_TAG]
if len(experiments) != 1 or SEED_TAG not in ('A', 'B'):
    raise ValueError("SEED_TAG phải là 'A' hoặc 'B'")
experiment = experiments[0]
source_config = FINAL_CATALOG.parent / experiment['config']
config = json.loads(source_config.read_text(encoding='utf-8'))
RUN_ROOT = FINAL_ROOT / 'runs' / experiment['run_dir']
config.update(data_root=str(DATA_ROOT), output_dir=str(RUN_ROOT), workers=NUM_WORKERS, device='cuda',
              normal_axes_path=str(AXES_PATH))
if config.get('landmarks_csv'):
    config['landmarks_csv'] = str(LANDMARKS_CSV)
for field, split in [('train_manifest', 'train'), ('validation_gallery_manifest', 'validation_gallery'),
                     ('validation_probe_manifest', 'validation_probe'), ('test_gallery_manifest', 'test_gallery'),
                     ('test_probe_manifest', 'test_probe')]:
    config[field] = str(MANIFESTS[split])
if config['monitor_test'] is not False:
    raise ValueError('Run final phải tắt monitor_test (test niêm phong)')
with MANIFESTS['train'].open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
if (len(rows), len({r['id'] for r in rows})) != (experiment['train_session_count'], experiment['train_id_count']):
    raise ValueError('Unexpected training counts')
RUN_ROOT.mkdir(parents=True, exist_ok=True)
report_path, last_path, best_path = RUN_ROOT / 'run_report.json', RUN_ROOT / 'last.pt', RUN_ROOT / 'best.pt'
TRAINING_DONE = report_path.is_file() and best_path.is_file() and bool(
    json.loads(report_path.read_text(encoding='utf-8')).get('training_complete'))
if RESUME == 'auto':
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
print(json.dumps({'experiment': experiment['experiment_id'], 'run_root': str(RUN_ROOT), 'resume': str(RESUME_CHECKPOINT),
                  'training_done': TRAINING_DONE, 'variant': config.get('preprocess_variant', 'resize_pad_v1'),
                  'config_sha256': experiment['config_sha256']}, indent=2))
'''

NORMAL_RENDER = '''import matplotlib.pyplot as plt
import numpy as np
import torch
from faceid.data import FaceDataset, dataset_options
from faceid.normal_axes import load_axes
from faceid.train import load_config
run_config = load_config(CONFIG_PATH)
axes_report = load_axes(AXES_PATH)

def normal_rgb(x):
    """Red = image-right, green = image-up, blue = towards camera (measured channels and signs)."""
    n = x[:3].float()
    rgb = torch.stack([axes_report['horizontal_sign'] * n[axes_report['horizontal_channel']],
                       axes_report['vertical_sign'] * n[axes_report['vertical_channel']], n[axes_report['depth_channel']]])
    valid = n.abs().sum(0) > 0
    return torch.where(valid, (rgb + 1) / 2, torch.zeros_like(rgb)).permute(1, 2, 0).clamp(0, 1).numpy()

def albedo_gray(x):
    a = x[3].float()
    valid = a > 0
    scale = torch.quantile(a[valid], .99).item() if valid.any() else 1.0
    return (a / max(scale, 1e-6)).clamp(0, 1).numpy()
'''

AUGMENT_CHECK = NORMAL_RENDER + '''
plain = FaceDataset(run_config['train_manifest'], DATA_ROOT, run_config['image_size'], run_config['modality'],
                    **dataset_options(run_config, train=False))
augmented = FaceDataset(run_config['train_manifest'], DATA_ROOT, run_config['image_size'], run_config['modality'],
                        **dataset_options(run_config, train=True))
picks, seeds = [0, len(plain) // 3, 2 * len(plain) // 3], [11, 22, 33]
fig, grid = plt.subplots(len(picks) * 2, 1 + len(seeds), figsize=(3 * (1 + len(seeds)), 6 * len(picks)))
worst = 0.0
for row, index in enumerate(picks):
    original = plain[index][0]
    views = [('gốc', original)] + [(f'seed {s}', augmented[(index, s)][0]) for s in seeds]
    for col, (title, x) in enumerate(views):
        lengths = x[:3].norm(dim=0)
        valid = lengths > .5
        worst = max(worst, float((lengths[valid] - 1).abs().max()) if valid.any() else 0.0)
        grid[2 * row, col].imshow(normal_rgb(x)); grid[2 * row, col].set_title(f'normal {title}', fontsize=8)
        grid[2 * row + 1, col].imshow(albedo_gray(x), cmap='gray'); grid[2 * row + 1, col].set_title(f'albedo {title}', fontsize=8)
for axis in grid.flat:
    axis.axis('off')
fig.suptitle('Augmentation: R = phải, G = lên, B = về camera (cùng màu ở vùng tương ứng sau khi lật/xoay)')
fig.tight_layout()
fig.savefig(RUN_ROOT / 'augmentation_check.png', dpi=110)
plt.show()
print('Max |‖n‖−1| trên pixel hợp lệ sau augmentation:', worst)
if worst > 1e-3:
    raise ValueError('Vector normal sau augmentation không còn đơn vị; dừng trước khi train.')
'''

ALIGN_CHECK = NORMAL_RENDER + '''from faceid.data import ALIGN_EYE_X, ALIGN_EYE_Y
alignment = {}
for split, key in [('train', 'train_manifest'), ('validation_gallery', 'validation_gallery_manifest'),
                   ('validation_probe', 'validation_probe_manifest')]:
    dataset = FaceDataset(run_config[key], DATA_ROOT, run_config['image_size'], run_config['modality'],
                          **dataset_options(run_config, train=False))
    alignment[split] = dataset.alignment_summary
    if split == 'validation_probe':
        sample_set = dataset
fs.write_json(RUN_ROOT / 'alignment_summary.json', alignment)
print(json.dumps(alignment, indent=2))
print('Số phiên fallback resize_pad:', {k: v['fallback_resize_pad'] for k, v in alignment.items()})
size = run_config['image_size']
eyes = [(ALIGN_EYE_X[0] * size, ALIGN_EYE_Y * size), (ALIGN_EYE_X[1] * size, ALIGN_EYE_Y * size)]
picks = [int(i) for i in np.linspace(0, len(sample_set) - 1, 6)]
fig, grid = plt.subplots(2, len(picks), figsize=(3 * len(picks), 6))
for col, index in enumerate(picks):
    x = sample_set[index][0]
    grid[0, col].imshow(albedo_gray(x), cmap='gray')
    grid[1, col].imshow(normal_rgb(x))
    for axis in grid[:, col]:
        axis.plot(*zip(*eyes), 'r+', markersize=12, mew=2)
        axis.axis('off')
    grid[0, col].set_title(sample_set.rows[index]['id'] + ' ' + sample_set.rows[index]['session'][:10], fontsize=8)
fig.suptitle('landmark_align_v1: dấu + đỏ là vị trí tâm mắt cố định (0,35W/0,65W, 0,40H)')
fig.tight_layout()
fig.savefig(RUN_ROOT / 'alignment_check.png', dpi=110)
plt.show()
'''

PREFLIGHT_SKIP = '''preflight_path = RUN_ROOT / 'preflight.json'
preflight_ok = preflight_path.is_file() and (lambda p: p.get('status') == 'passed' and p['config_sha256'] == sha256(CONFIG_PATH))(
    json.loads(preflight_path.read_text()))
if TRAINING_DONE or preflight_ok:
    print('Bỏ qua preflight:', 'đã train xong' if TRAINING_DONE else 'preflight.json khớp cấu hình')
else:
''' + "".join("    " + line + "\n" for line in metric.PREFLIGHT.strip().splitlines())

PROFILE = '''if TRAINING_DONE or RESUME_CHECKPOINT is not None or (RUN_ROOT / 'gpu_profile.json').is_file():
    print('Bỏ qua profile GPU (đã có hoặc đang resume)')
else:
''' + "".join("    " + line + "\n" for line in (metric.GUARD + '''run_logged([sys.executable, "-u", "-m", "tools.profile_gpu", "--config", str(CONFIG_PATH),
            "--steps", "5", "--output", str(RUN_ROOT / "gpu_profile.json")],
           RUN_ROOT / "logs/profile.log", cwd=TRAINING_ROOT)
print(json.loads((RUN_ROOT / "gpu_profile.json").read_text()))''').strip().splitlines())

TRAIN = '''if TRAINING_DONE:
    print('Đã train xong 20 epoch; bỏ qua. Xóa run_report.json chỉ khi cố ý train lại.')
else:
''' + "".join("    " + line + "\n" for line in (metric.GUARD + '''command = [sys.executable, "-u", "-m", "faceid.train", "--config", str(CONFIG_PATH)]
if RESUME_CHECKPOINT is not None:
    command += ["--resume", str(RESUME_CHECKPOINT)]
if STOP_AFTER_EPOCHS is not None:
    command += ["--stop-after-epochs", str(STOP_AFTER_EPOCHS)]
run_logged(command, RUN_ROOT / "logs/train.log", cwd=TRAINING_ROOT)''').strip().splitlines()) + '''run_report = json.loads((RUN_ROOT / 'run_report.json').read_text())
TRAINING_DONE = bool(run_report.get('training_complete'))
print({k: run_report.get(k) for k in ('epochs_completed', 'training_complete', 'selected_epoch', 'best_selection_score',
                                      'test_used', 'preprocess_version')})
'''

BANK_EVAL = '''# Validation evaluation of best.pt through its bank (variant-aware preprocessing; test never scored).
if not TRAINING_DONE:
    print('Run chưa xong mọi epoch: đặt STOP_AFTER_EPOCHS=None, RESUME="auto" rồi chạy lại các cell train.')
else:
    best_sha = sha256(best_path)
    name = f"{experiment['experiment_id']}_best"
    bank_path = BANKS / f'{name}.npz'
    reusable, reason = fs.bank_status(bank_path, best_sha, need_flip=True)
    if not reusable:
        command = [sys.executable, '-u', '-m', 'tools.extract_embedding_bank', '--checkpoint', str(best_path),
                   '--output', str(bank_path), '--manifest-dir', str(PROTOCOL_ROOT), '--data-root', str(DATA_ROOT),
                   '--splits', *SPLITS, '--device', DEVICE, '--batch-size', str(BANK_BATCH_SIZE), '--axes', str(AXES_PATH),
                   '--source-name', name, '--progress-every', '512', '--overwrite']
        if config.get('landmarks_csv'):
            command += ['--landmarks-csv', str(LANDMARKS_CSV)]
        run_logged(command, LOGS / f'{name}_bank.log', cwd=TRAINING_ROOT)
        reusable, reason = fs.bank_status(bank_path, best_sha, need_flip=True)
        if not reusable:
            raise RuntimeError(f'Bank chưa hoàn chỉnh: {reason}')
    bank = load_bank(bank_path)
    rows = fs.source_option_rows({name: bank}, name)
    for row in rows:
        row['label'] = name + ' / ' + row['variant']
    print('\\n'.join(fs.table_lines(rows, 'label')))
    run_report = json.loads(report_path.read_text())
    plain = rows[0]['cross_day_closed_set']
    print('Lúc train (EMA, có thể AMP) chọn epoch', run_report.get('selected_epoch'), 'điểm', run_report.get('best_selection_score'),
          '| bank fp32:', plain['rank1'], '(chênh nhỏ do AMP là bình thường)')
    fs.update_registry(REGISTRY, name, {'kind': 'checkpoint', 'model_path': str(best_path), 'sha256': best_sha,
        'sha256_reference': str(report_path), 'epoch': bank['meta'].get('epoch'), 'bank': str(bank_path),
        'bank_sha256': sha256(bank_path), 'preprocess_version': bank['meta'].get('preprocess_version'),
        'preprocess_variant': bank['meta'].get('preprocess_variant'), 'flip_tta_arrays': True,
        'family': experiment['experiment_id'], 'alignment': bank['meta']['timing'].get('validation_probe', {}).get('alignment')})
    fs.write_json(REPORTS / f"03_04_{name}_validation.json", {'split': 'validation', 'test_scored': False, 'rows': rows,
                                                              'run_report_selected_epoch': run_report.get('selected_epoch')})
    # GATE G2: mean of two seeds versus M0 (from notebook 01 when available).
    m0 = 164
    if (REPORTS / '01_validation.json').is_file():
        report01 = json.loads((REPORTS / '01_validation.json').read_text(encoding='utf-8'))
        m0 = next((r['cross_day_closed_set']['correct'] for r in report01['single_sources']
                   if r['source'] == 'M0_best' and r['variant'] == 'plain'), m0)
    seeds = {}
    for tag in ('A', 'B'):
        path = REPORTS / f"03_04_{FAMILY}{tag}_best_validation.json"
        if path.is_file():
            seeds[tag] = json.loads(path.read_text(encoding='utf-8'))['rows'][0]['cross_day_closed_set']['correct']
    if len(seeds) == 2:
        mean = sum(seeds.values()) / 2
        print(f'GATE G2 ({FAMILY}): trung bình 2 seed {mean:.1f}/178 so với M0 {m0}/178 →',
              'ĐẠT (+≥3 probe)' if mean >= m0 + 3 else 'chưa đạt: xem lại từng thành phần hoặc dùng ensemble M + FR')
    else:
        print('GATE G2 cần cả hai seed; hiện có:', seeds)
'''


def training_notebook(family: str, bundle: dict):
    key = "03" if family == "F1" else "04"
    catalog = json.loads((FINAL_CONFIGS / "catalog.json").read_text(encoding="utf-8"))
    entries = [e for e in catalog["experiments"] if e["experiment_id"].startswith(family)]
    aligned = family == "F2"
    title = ("F2 — R1 + căn chỉnh theo landmark (landmark_align_v1)" if aligned else
             "F1 — ArcFace s=30, augmentation đúng vật lý, EMA, warmup")
    intro = f'''# {key} — Train {title}  (TÙY CHỌN)

**Mục đích.** Train lại ConvNeXt Small hai nhánh theo `configs/final/{entries[0]['config']}` (seed A) hoặc
`{entries[1]['config']}` (seed B): ArcFace s=30, margin 0,5; augmentation chỉ cho train (crop/tịnh tiến, lật
và xoay ±10° có xoay vector normal theo trục đo được, gain/gamma/nhiễu albedo, xóa ngẫu nhiên); EMA 0,999;
warmup 1 epoch sau khi mở đóng băng; chọn `best.pt` theo **Rank-1 micro validation khác ngày**{'; căn chỉnh tâm hai mắt về (0,35W/0,65W, 0,40H)' if aligned else ''}.
Test **không** được theo dõi (`monitor_test=false`).

**Khi nào chạy.** Chỉ khi còn GPU (A100 khuyến nghị; T4 ~3 giờ/seed) hoặc cần so sánh với phương án ghép có huấn luyện.
{'Chạy sau G2 (F1 hơn M0).' if aligned else 'Đường chính là 01 → 02 → 05.'}

**Đầu ra.** `DATN/final/runs/<run>/` (best.pt, last.pt ~1,6 GB mỗi file do lưu cả trọng số EMA + raw),
`learning_curves.*`, `{'alignment_check.png, alignment_summary.json' if aligned else 'augmentation_check.png'}`,
bank `DATN/final/banks/{family}<A|B>_best.npz` để 05 ghép.

**Cách chạy.** Lần đầu: `STOP_AFTER_EPOCHS=1` (thử 1 epoch). Sau đó đặt `STOP_AFTER_EPOCHS=None`,
giữ `RESUME='auto'` và chạy lại toàn bộ notebook: các bước đã xong được bỏ qua.

**GATE G2.** Trung bình 2 seed F1 phải hơn M0 ít nhất 3 probe khác ngày; nếu không, dùng ensemble M + FR.
'''
    params = [("SEED_TAG", "'A'", "'A' (seed 20261022) hoặc 'B' (seed 20261023)"),
              ("FAMILY", repr(family), "cố định cho notebook này"),
              ("RESUME", "'auto'", "'auto' = tự resume từ last.pt nếu có; False = run mới"),
              ("STOP_AFTER_EPOCHS", "1", "None để chạy hết 20 epoch"),
              ("NUM_WORKERS", "2", "không đổi kết quả (seed theo mẫu); giảm thời gian augmentation"),
              ("BANK_BATCH_SIZE", "32", "")]
    cells = base_cells(bundle, params, "required")
    check = ALIGN_CHECK if aligned else AUGMENT_CHECK
    check_md = ("## Kiểm tra căn chỉnh và số phiên fallback\n\nẢnh validation sau căn chỉnh; mắt phải nằm trên dấu +. "
                "Màu normal: đỏ = phải, xanh lá = lên, xanh dương = về camera.\n" if aligned else
                "## Kiểm tra trực quan augmentation\n\nMỗi cặp hàng: normal (đỏ = phải, xanh lá = lên) và albedo. "
                "Sau khi lật, má bên phải ảnh vẫn phải đỏ; sau khi xoay, màu xoay theo khuôn mặt.\n")
    parts = [("md", intro), *[("code", c) for c in cells], ("md", "## Cấu hình run (từ catalog final, kiểm SHA)\n"),
             ("code", TRAIN_CONFIG), ("md", check_md), ("code", check),
             ("md", "## Preflight, profile GPU và train\n\nPreflight kiểm tra sampler/gradient; profile đo VRAM. "
                    "Cả hai được bỏ qua khi đã có kết quả khớp cấu hình.\n"),
             ("code", PREFLIGHT_SKIP), ("code", PROFILE), ("code", TRAIN),
             ("md", "## Đường học (validation)\n"), ("code", metric.plotting_cell()),
             ("md", "## Bank của best.pt và đánh giá validation\n\nTrích bank (mọi split, flip-TTA) để 05 ghép; "
                    "chỉ in số validation. GATE G2 khi đủ hai seed.\n"),
             ("code", BANK_EVAL)]
    return assemble(key, parts, "GPU")


# ---------------------------------------------------------------- notebook 05
NB05_MD = '''# 05 — Đăng ký trước, chọn cấu hình, test MỘT lần, ngưỡng và đóng gói v1.0

**Mục đích.** (1) Ghi `selection/preregistration.json` (danh sách ứng viên + quy tắc) **trước khi so**;
(2) chấm các ứng viên trên **validation**; (3) khóa lựa chọn `selection_lock.json` (SHA256 của mọi thành phần);
(4) hiệu chỉnh ngưỡng trên validation (EER/TAR@FAR, leave-one-identity-out FPIR/FNIR);
(5) chấm **test đúng một lần**; (6) đóng gói `DATN/final/release/v1.0`; (7) chạy thử FusionPipeline; (8) viết tóm tắt kết quả.

**Ứng viên.** `fr_only` (w600k_r50, flip-TTA) · `fr_plus_trained` (FR + ensemble đã train, T-norm, lưới w_FR) ·
`trained_ensemble` (M0–M5 best + các F*_best nếu có). **Quy tắc:** max khác ngày (micro) → train-LOO
khác ngày cao hơn (chỉ nguồn zero-shot) → lề tối thiểu chuẩn hóa lớn hơn → ít nguồn hơn. Mốc 205/215 và
170/178 là cờ G3, không phải bộ lọc.

**Thời gian.** CPU được: chọn + test vài phút; đóng gói ~5–15 phút (đọc checkpoint từ Drive); smoke ~5 phút.

**Niêm phong.** Test chỉ chạy qua `fs.evaluate_locked_test_once` (cần lock; từ chối nếu `test_report.json`
đã có, trừ khi `FORCE_RETEST=True` kèm lý do được ghi log). Không đổi định nghĩa chỉ số sau khi xem test.
Lưu ý: test M0–M5 đã từng được xem; bằng chứng độc lập là thử nghiệm tháng 11.
'''

NB05_PREREG = '''SELECTION = FINAL_ROOT / SELECTION_NAME  # each preregistration round keeps its own immutable folder
SELECTION.mkdir(parents=True, exist_ok=True)
print('Thư mục lựa chọn:', SELECTION)
registry = json.loads(REGISTRY.read_text(encoding='utf-8'))['sources']
def bank_file(name):
    entry = registry[name]
    path = BANKS / f'{name}.npz'
    reusable, reason = fs.bank_status(path, entry['sha256'])  # every split incl. test must be present
    if not reusable or sha256(path) != entry['bank_sha256']:
        raise ValueError(f'{name}: bank không khớp sources.json ({reason}); chạy lại notebook tạo bank.')
    return path
if FR_SOURCE not in registry:
    raise FileNotFoundError('Chưa có bank FR: chạy 02 trước.')
contrastive_runs = [n for n, e in sorted(registry.items()) if e.get('kind') == 'checkpoint'
                    and n.endswith('_best') and str(e.get('family', '')).startswith('C')]
# Default: every contrastive C*_best run when any exists (the current main line), else M0-M5 + F*.
trained = TRAINED_SOURCES or contrastive_runs or [n for n, e in sorted(registry.items()) if e.get('kind') == 'checkpoint'
                              and n.endswith('_best') and (e.get('family') in fs.M_RUNS or str(e.get('family', '')).startswith('F'))]
missing_sources = [n for n in trained if n not in registry]
if missing_sources:
    raise ValueError(f'TRAINED_SOURCES chưa có bank trong sources.json: {missing_sources}')
print('Nguồn đã train được đưa vào ứng viên:', trained)
options = fs.TRAINED_OPTION_ORDER[0]
if (REPORTS / '01_validation.json').is_file():
    options = json.loads((REPORTS / '01_validation.json').read_text(encoding='utf-8'))['recommended_trained_options']['options']
with_sha = lambda name, **extra: {'name': name, 'sha256': registry[name]['sha256'], **extra}
candidates = [{'name': 'fr_only', 'procedure': 'fixed', 'description': 'FR zero-shot albedo, flip-TTA',
               'sources': [with_sha(FR_SOURCE, flip_tta=True)]}]
if trained:
    candidates.append({'name': 'fr_plus_trained', 'procedure': 'grid_first_vs_mean_rest',
                       'description': 'FR + mean of trained sources; T-norm; w_FR grid 0.05 on validation cross-day',
                       'sources': [with_sha(FR_SOURCE, flip_tta=True, normalization='tnorm')]
                       + [with_sha(n, flip_tta=options['flip_tta'], center=options['center'], normalization='tnorm')
                          for n in trained]})
    candidates.append({'name': 'trained_ensemble', 'procedure': 'fixed', 'description': 'equal-weight trained ensemble',
                       'sources': [with_sha(n, **options) for n in trained]})
    if len(trained) > 1:
        for n in trained:
            for flip in (False, True):
                candidates.append({'name': n + ('_flip' if flip else ''), 'procedure': 'fixed',
                                   'description': 'single trained model' + (', flip-TTA' if flip else ''),
                                   'sources': [with_sha(n, flip_tta=flip, center=False, normalization='none')]})
if INCLUDE_GLINTR100_CANDIDATE and 'fr_glintr100' in registry:
    candidates.append({'name': 'fr_glintr100_only', 'procedure': 'fixed', 'description': 'antelopev2 glintr100, flip-TTA',
                       'sources': [with_sha('fr_glintr100', flip_tta=True)]})
if SELECTION_POOL not in ('trained_only', 'all'):
    raise ValueError("SELECTION_POOL phải là 'trained_only' hoặc 'all'")
for c in candidates:
    c['reference_only'] = SELECTION_POOL == 'trained_only' and any(
        registry[s['name']].get('kind') != 'checkpoint' for s in c['sources'])
names = sorted({s['name'] for c in candidates for s in c['sources']})
bank_paths = {name: bank_file(name) for name in names}
context = {'runtime_sha256': RUNTIME_BUNDLE_SHA256, 'protocol_summary_sha256': final_catalog['protocol_summary_sha256'],
           'axes_sha256': sha256(AXES_PATH), 'landmarks_sha256': sha256(LANDMARKS_CSV),
           'bank_sha256': {n: registry[n]['bank_sha256'] for n in names},
           'reports_sha256': {p.name: sha256(p) for p in sorted(REPORTS.glob('0[12]_validation.json'))},
           'trained_options_source': '01_validation.json recommended_trained_options' if trained else None}
PREREG = SELECTION / 'preregistration.json'
preregistration = fs.preregister(PREREG, candidates, context)
print('Đăng ký trước:', PREREG, preregistration['body_sha256'])
for c in preregistration['body']['candidates']:
    print('-', c['name'], [s['name'] for s in c['sources']], '(chỉ tham chiếu)' if c['reference_only'] else '')
'''

NB05_SELECT = '''# Comparison happens only now, after the preregistration file exists. VALIDATION ONLY.
banks = {name: load_bank(path) for name, path in bank_paths.items()}
results = fs.evaluate_candidates(banks, preregistration['body']['candidates'], FUSION_STEP)
selection = fs.select_candidate(results)
for r in results:
    v, loo = r['validation'], r['train_loo']
    print(f"{r['name']:20s} khác ngày {v['cross_day_closed_set']['text']:>8s} toàn bộ {v['closed_set']['text']:>8s} "
          f"macro {v['cross_day_closed_set']['macro_rank1']:.3f} | train-LOO "
          f"{(str(loo['rank1_correct']) + '/' + str(loo['probe_count'])) if loo.get('defined') else '—':>10s} | "
          f"lề min(std) {v['margins']['all']['min_standardized']:.3f} | nguồn {r['source_count']} | cờ G3 {v['targets']}"
          + (' | CHỈ THAM CHIẾU' if r['reference_only'] else ''))
print('Thứ tự theo quy tắc:', selection['ranking'], '→ CHỌN', selection['selected'])
fs.write_json(SELECTION / 'validation_candidates.json', {'split': 'validation', 'test_scored': False,
              'preregistration_sha256': preregistration['body_sha256'], 'results': results, 'selection': selection})
'''

NB05_LOCK = '''from faceid import fusion
LOCK = SELECTION / 'selection_lock.json'
chosen = next(r for r in results if r['name'] == selection['selected'])
if LOCK.is_file():
    lock = fusion.read_selection_lock(LOCK)
    if lock['spec'].get('candidate_name') != selection['selected'] or \\
            [s['name'] for s in lock['spec']['sources']] != [s['name'] for s in chosen['spec']['sources']]:
        raise ValueError('selection_lock.json đã có và khác lựa chọn hiện tại; lock bất biến, không ghi đè.')
    print('Dùng lock đã có:', lock['spec_sha256'])
else:
    components = {name: {'model_sha256': registry[name]['sha256'], 'model_path': registry[name]['model_path'],
                         'bank_file': str(bank_paths[name]), 'bank_sha256': sha256(bank_paths[name]),
                         'kind': registry[name]['kind'], 'epoch': registry[name].get('epoch')} for name in names}
    spec = {'sources': chosen['spec']['sources'], 'weights': chosen['spec']['weights'],
            'candidate_name': chosen['name'], 'procedure': chosen['spec']['procedure'], 'grid': chosen['spec'].get('grid'),
            'validation': {k: chosen['validation'][k] for k in ('closed_set', 'cross_day_closed_set', 'targets')},
            'train_loo': chosen['train_loo'], 'selection': selection,
            'preregistration_sha256': sha256(PREREG), 'preregistration_body_sha256': preregistration['body_sha256'],
            'components': components, 'runtime_sha256': RUNTIME_BUNDLE_SHA256,
            'axes_sha256': sha256(AXES_PATH), 'landmarks_sha256': sha256(LANDMARKS_CSV),
            'protocol_summary_sha256': final_catalog['protocol_summary_sha256'],
            'ablation_candidates': {r['name']: {'sources': r['spec']['sources'], 'weights': r['spec']['weights']}
                                    for r in results if r['name'] != chosen['name']}}
    lock = fusion.write_selection_lock(LOCK, spec)
    print('Đã khóa:', LOCK, lock['spec_sha256'])
LOCKED_SPEC = lock['spec']
'''

NB05_CALIBRATE = '''# Threshold calibration on VALIDATION fused scores (locked spec).
scored = fusion.score_sources(banks, LOCKED_SPEC['sources'], 'validation_gallery', 'validation_probe')
fused = fusion.fuse_scores([scored['per_source'][s['name']] for s in LOCKED_SPEC['sources']], LOCKED_SPEC['weights'])
verification = fusion.verification_from_scores(fused, scored['identities'], scored['probe_ids'])
verification.pop('roc', None)
open_set = fusion.leave_one_identity_out_open_set(fused, scored['identities'], scored['probe_ids'],
                                                  scored['probe_dates'], scored['gallery_dates'], FPIR_TARGETS)
OPEN_SET = fs.write_json(SELECTION / 'open_set_validation.json', open_set)
fs.write_json(SELECTION / 'verification_validation.json', verification)
selected_validation = fusion.evaluate_spec(banks, {'sources': LOCKED_SPEC['sources'], 'weights': LOCKED_SPEC['weights']},
                                           'validation')
SELECTED_VALIDATION = fs.write_json(SELECTION / 'selected_validation.json', selected_validation)
print('EER (validation, probe × identity):', round(verification['eer_interpolated'], 4))
for far, point in verification['tar_at_far'].items():
    print(f"  TAR@FAR={far}: {point['tar']:.4f} (ngưỡng {point['threshold']:.4f}, phân giải {point['far_resolution']:.2e})")
for target, point in open_set['operating_points'].items():
    print(f"  FPIR mục tiêu {target}: ngưỡng {point['threshold']:.4f}, FPIR {point['fpir']:.4f}, FNIR {point['fnir']:.4f}"
          + ('' if point['target_resolved'] else f" (dưới độ phân giải {point['fpir_resolution']:.4f})"))
if str(FPIR_TARGET) not in open_set['operating_points']:
    raise ValueError('FPIR_TARGET phải nằm trong FPIR_TARGETS')
'''

NB05_TEST = '''# THE ONLY TEST EVALUATION IN THE FINAL NOTEBOOKS: requires the lock, runs once.
TEST_REPORT = FINAL_ROOT / 'test/test_report.json'
test_report = None
if not RUN_TEST:
    print('RUN_TEST=False: test giữ niêm phong (tháng 10 chỉ validation). Bỏ qua bước này; đóng gói và tóm tắt vẫn chạy.')
elif TEST_REPORT.is_file() and not FORCE_RETEST:
    test_report = json.loads(TEST_REPORT.read_text(encoding='utf-8'))
    print('Test đã được chấm lúc', test_report['created_utc'], '— chỉ hiển thị lại, không chấm lần hai.')
else:
    if FORCE_RETEST and not RETEST_REASON.strip():
        raise ValueError('FORCE_RETEST cần RETEST_REASON (được ghi vào test_access_log.jsonl)')
    test_report = fs.evaluate_locked_test_once(LOCK, TEST_REPORT, bank_paths, FORCE_RETEST, RETEST_REASON or None)
if test_report is not None:
    head = test_report['headline']
    def line(label, block):
        low, high = block['ci95_wilson']
        return f"{label}: {block['correct']}/{block['n']} = {block['rank1']:.2%}  (Wilson 95% CI {low:.2%}–{high:.2%})"
    print('Cấu hình khóa:', test_report['headline_candidate'])
    print(line('1) Test khác ngày Rank-1 micro (mục tiêu 95%)', head['cross_day_micro_rank1']))
    print(f"2) Test khác ngày Rank-1 macro: {head['cross_day_macro_rank1']:.2%}")
    print(line('3) Test toàn bộ Rank-1 micro', head['closed_set_micro_rank1']))
    print('4) CMC khác ngày:', ', '.join(f"R{k} {v['correct']}/{v['n']}" for k, v in head['cmc_cross_day'].items()),
          '| CMC toàn bộ:', ', '.join(f"R{k} {v['correct']}/{v['n']}" for k, v in head['cmc_closed_set'].items()))
    print('\\nAblation (cùng lần chấm niêm phong):')
    for name, block in {**{test_report['headline_candidate'] + ' (chọn)': {
            'closed_set': fs._test_block(test_report['closed_set']), 'cross_day_closed_set': fs._test_block(test_report['cross_day_closed_set'])}},
            **test_report.get('candidate_ablation', {})}.items():
        print(f"  {name:28s} khác ngày {block['cross_day_closed_set']['correct']}/{block['cross_day_closed_set']['n']}"
              f"  toàn bộ {block['closed_set']['correct']}/{block['closed_set']['n']}")
    for name, block in (test_report.get('ablation') or {}).items():
        print(f"  nguồn {name:22s} khác ngày {block['cross_day_closed_set']['rank1_correct']}/{block['cross_day_closed_set']['probe_count']}"
              f"  toàn bộ {block['closed_set']['rank1_correct']}/{block['closed_set']['probe_count']}")
'''

NB05_PACKAGE = '''from faceid.pipeline import verify_release
RELEASE = FINAL_ROOT / 'release' / RELEASE_VERSION
if (RELEASE / 'fusion.json').is_file():
    verify_release(RELEASE)
    packaged = json.loads((RELEASE / 'fusion.json').read_text(encoding='utf-8'))
    if packaged['lock_spec_sha256'] != lock['spec_sha256']:
        raise ValueError(f'{RELEASE} thuộc lock khác; đổi RELEASE_VERSION thay vì ghi đè.')
    print('Release đã có và khớp lock; bỏ qua đóng gói.')
else:
    command = [sys.executable, '-u', '-m', 'tools.package_release', '--lock', str(LOCK), '--out', str(RELEASE),
               '--open-set', str(OPEN_SET), '--fpir-target', str(FPIR_TARGET), '--axes', str(AXES_PATH),
               '--validation-report', str(SELECTED_VALIDATION), '--version', RELEASE_VERSION]
    for source in LOCKED_SPEC['sources']:
        command += ['--source', f"{source['name']}={registry[source['name']]['model_path']}",
                    '--bank', f"{source['name']}={bank_paths[source['name']]}"]
    run_logged(command, LOGS / '05_package_release.log', cwd=TRAINING_ROOT)
    packaged = json.loads((RELEASE / 'fusion.json').read_text(encoding='utf-8'))
card = (RELEASE / 'MODEL_CARD.md').read_text(encoding='utf-8')
if any(s['kind'] == 'fr_onnx' for s in packaged['sources']) and 'phi thương mại' not in card:
    raise ValueError('MODEL_CARD phải ghi giấy phép InsightFace phi thương mại')
print({'release': str(RELEASE), 'sources': [s['name'] for s in packaged['sources']], 'weights': packaged['weights'],
       'threshold': packaged['threshold'], 'files': len(json.loads((RELEASE / 'checksums.json').read_text()))})
'''

NB05_SMOKE = '''# Inference smoke: enroll the validation gallery from raw files, identify 2 validation probes.
import numpy as np
from faceid.data import read_manifest, resolve_sample_path
from faceid.landmarks import load_landmarks
from faceid.pipeline import FusionPipeline
pipeline = FusionPipeline.load(RELEASE, DEVICE)
landmark_table = load_landmarks(LANDMARKS_CSV)
def sample(row):
    record = landmark_table.get((row['id'], row['session']))
    return {'normal': resolve_sample_path(DATA_ROOT, row['normal_path']), 'albedo': resolve_sample_path(DATA_ROOT, row['albedo_path']),
            'landmarks': record['points'] if record and record['status'] == 'ok' else None}
for row in read_manifest(MANIFESTS['validation_gallery']):
    pipeline.enroll(row['id'], [sample(row)])
probe_rows = read_manifest(MANIFESTS['validation_probe'])
smoke = []
for index in (0, len(probe_rows) // 2):
    row = probe_rows[index]
    result = pipeline.identify(sample(row), top_k=5)
    position = list(zip(scored['probe_ids'], scored['probe_sessions'])).index((row['id'], row['session']))
    expected = fused[position, scored['identities'].index(result['top1'])]
    smoke.append({'id': row['id'], 'session': row['session'], 'top1': result['top1'], 'accepted': result['accepted'],
                  'score': result['ranked'][0]['score'], 'validation_score': float(expected),
                  'abs_diff': abs(result['ranked'][0]['score'] - float(expected)), 'flags': result['flags']})
    print(smoke[-1])
if max(item['abs_diff'] for item in smoke) > 1e-3:
    raise ValueError('Điểm runtime khác điểm validation > 1e-3; kiểm tra tiền xử lý của release.')
pipeline.save_gallery(SELECTION / 'smoke_validation_gallery.npz')
fs.write_json(SELECTION / 'smoke_inference.json', smoke)
'''

NB05_SUMMARY = '''from IPython.display import Markdown, display
v = LOCKED_SPEC['validation']
pct = lambda b: f"{b['correct']}/{b['n']} = {b['rank1']:.2%} (CI 95% {b['ci95_wilson'][0]:.2%}–{b['ci95_wilson'][1]:.2%})"
threshold = packaged.get('threshold') or {}
validation_lines = '\\n'.join(
    f"| {r['name']}{' (chọn)' if r['name'] == LOCKED_SPEC['candidate_name'] else ''}"
    f"{' — chỉ tham chiếu' if r.get('reference_only') else ''} | "
    f"{r['validation']['cross_day_closed_set']['text']} | {r['validation']['closed_set']['text']} |" for r in results)
if test_report is None:
    test_section = ("## Test\\n\\nChưa mở: theo quyết định tháng 10 chỉ đánh giá trên validation (`RUN_TEST=False`). "
                    "Bằng chứng độc lập là thử nghiệm tháng 11.\\n")
else:
    h = test_report['headline']
    selected_row = {LOCKED_SPEC['candidate_name'] + ' (chọn)': {'closed_set': fs._test_block(test_report['closed_set']),
                    'cross_day_closed_set': fs._test_block(test_report['cross_day_closed_set'])}}
    ablation_lines = '\\n'.join(f"| {n} | {b['cross_day_closed_set']['correct']}/{b['cross_day_closed_set']['n']} | "
                               f"{b['closed_set']['correct']}/{b['closed_set']['n']} |"
                               for n, b in {**selected_row, **test_report.get('candidate_ablation', {})}.items())
    test_section = f"""## Test (chấm một lần, sau khi khóa)

1. Rank-1 micro khác ngày (mục tiêu 95%): **{pct(h['cross_day_micro_rank1'])}**
2. Rank-1 macro khác ngày: {h['cross_day_macro_rank1']:.2%}
3. Rank-1 micro toàn bộ: {pct(h['closed_set_micro_rank1'])}
4. CMC khác ngày: {', '.join(f"R{k} {b['correct']}/{b['n']}" for k, b in h['cmc_cross_day'].items())}

### Ablation trên test (cùng lần chấm)

| Ứng viên | Khác ngày | Toàn bộ |
|---|---|---|
{ablation_lines}
"""
summary = f"""# Tóm tắt kết quả cuối (protocol v2)

**Cấu hình đã khóa:** `{LOCKED_SPEC['candidate_name']}` — nguồn {', '.join(s['name'] for s in LOCKED_SPEC['sources'])};
trọng số {', '.join(f'{w:.3f}' for w in LOCKED_SPEC['weights'])}. Chọn **chỉ trên validation** theo quy tắc đăng ký trước
(`{SELECTION.name}/preregistration.json`, sha `{preregistration['body_sha256'][:12]}…`), lock `{lock['spec_sha256'][:12]}…`.

**Validation lúc khóa:** khác ngày {pct(v['cross_day_closed_set'])}; toàn bộ {pct(v['closed_set'])} (cờ G3: {v['targets']}).

## Các ứng viên trên validation

| Ứng viên | Khác ngày | Toàn bộ |
|---|---|---|
{validation_lines}

{test_section}
## Ngưỡng và đóng gói

- Ngưỡng người lạ (validation, leave-one-identity-out, FPIR {threshold.get('fpir_target')}): {threshold.get('value')}
  (FPIR val {threshold.get('validation_fpir')}, FNIR val {threshold.get('validation_fnir')}).
- Release: `{RELEASE}` (MODEL_CARD.md, fusion.json, checksums.json).

## Lưu ý

- Test của M0–M5 đã từng được xem trước đây; bằng chứng độc lập là thử nghiệm tháng 11 (người mới, nhiều template, khác ngày).
- Validation chỉ có 178 probe khác ngày của 30 người; chênh lệch 1–2 probe giữa các ứng viên không có ý nghĩa thống kê.
- FR (InsightFace, chỉ nghiên cứu phi thương mại) chỉ là mốc tham chiếu{' và không được chọn' if SELECTION_POOL == 'trained_only' else ''}.
"""
SUMMARY = REPORTS / f'05_tom_tat_ket_qua_{SELECTION.name}.md'
SUMMARY.write_text(summary, encoding='utf-8')
display(Markdown(summary))
print('Đã lưu', SUMMARY)
'''


def notebook_05(bundle: dict):
    params = [("FR_SOURCE", "'fr_w600k_r50'", "nguồn FR chính (từ 02)"),
              ("TRAINED_SOURCES", "None", "None = mọi C*_best đã có bank (nếu chưa có C thì M0–M5 + F*); hoặc liệt kê rõ"),
              ("SELECTION_NAME", "'selection_v3'", "vòng mới; selection (v1: C5/C6), selection_v2 (M0–M5) giữ làm lịch sử"),
              ("SELECTION_POOL", "'trained_only'", "'trained_only' = FR chỉ tham chiếu, không được chọn; 'all' = cho phép chọn FR"),
              ("INCLUDE_GLINTR100_CANDIDATE", "False", "thêm ứng viên glintr100 (phải quyết TRƯỚC khi đăng ký)"),
              ("FUSION_STEP", "0.05", ""), ("FPIR_TARGETS", "(0.01, 0.02, 0.05, 0.1)", ""),
              ("FPIR_TARGET", "0.01", "ngưỡng người lạ ghi vào release"),
              ("RUN_TEST", "False", "tháng 10 chỉ validation: giữ False; True chỉ khi được phép mở test"),
              ("FORCE_RETEST", "False", "chỉ khi có lý do chính đáng"), ("RETEST_REASON", "''", "bắt buộc nếu FORCE_RETEST"),
              ("RELEASE_VERSION", "'v1.1'", "v1.0 (M0, vòng v2) giữ làm lịch sử; mỗi lock một version")]
    cells = base_cells(bundle, params, "optional")
    return assemble("05", [("md", NB05_MD), *[("code", c) for c in cells],
                           ("md", "## 1. Đăng ký trước ứng viên và quy tắc (trước mọi so sánh)\n"), ("code", NB05_PREREG),
                           ("md", "## 2. Chấm ứng viên trên validation và áp quy tắc\n"), ("code", NB05_SELECT),
                           ("md", "## 3. Khóa lựa chọn\n\nLock bất biến, ghi SHA256 của checkpoint/ONNX, bank, trục, landmark, protocol và runtime.\n"),
                           ("code", NB05_LOCK),
                           ("md", "## 4. Hiệu chỉnh ngưỡng trên validation\n"), ("code", NB05_CALIBRATE),
                           ("md", "## 5. Test — MỘT lần duy nhất\n\nBốn số kèm k/n và Wilson 95% CI; bảng ablation các ứng viên. Tiêu đề là lựa chọn đã đăng ký trước.\n"),
                           ("code", NB05_TEST),
                           ("md", "## 6. Đóng gói release v1.0\n"), ("code", NB05_PACKAGE),
                           ("md", "## 7. Chạy thử FusionPipeline trên 2 probe validation\n"), ("code", NB05_SMOKE),
                           ("md", "## 8. Tóm tắt kết quả\n"), ("code", NB05_SUMMARY)], None)


# ---------------------------------------------------------------------- README
README = '''# Bộ notebook cuối (final selection) — protocol v2

Mọi notebook nhúng **cùng một** gói mã `{runtime}` (SHA256 `{sha}`), gồm `training/faceid`, các tool cần thiết,
`configs/final`, manifest protocol v2 và `artifacts/final_selection/{{normal_axes.json, landmarks_5pt.csv, landmarks_summary.json}}`.
Dữ liệu lấy từ 6 data shard trong `MyDrive/cloud` như các notebook trước. Kết quả nằm ở `MyDrive/DATN/final/`.

## Thứ tự chạy

| # | Notebook | Bắt buộc? | GPU | Thời gian ước tính |
|---|---|---|---|---|
| 01 | `01_Embeddings_Ensemble_TTA_Colab.ipynb` | **Lõi** | T4 đủ | 40–60 phút (M0–M5) |
| 02 | `02_FR_Albedo_Fusion_Colab.ipynb` | **Lõi** | T4 đủ (CPU được) | 10–20 phút |
| 03 | `03_Train_F1_Augment_EMA_Colab.ipynb` | Tùy chọn | A100 khuyến nghị | ~1–1,5 giờ A100 / ~3 giờ T4 mỗi seed |
| 04 | `04_Train_F2_Aligned_Colab.ipynb` | Tùy chọn | A100 khuyến nghị | như 03 |
| 05 | `05_Final_Select_Test_Package_Colab.ipynb` | **Lõi** | CPU được | 15–30 phút |

**FAST PATH (khuyến nghị):** `02 → 05`, với `01` để có bank nhánh normal cho phần ghép và ablation
(thực tế: 01 → 02 → 05). FR zero-shot trên albedo đạt 178/178 validation khác ngày (máy cục bộ), nên
**03/04 chỉ chạy khi còn thời gian/GPU hoặc cần so sánh với phương án ghép có huấn luyện** (ghép có huấn luyện).
Nếu chạy 03/04, chạy chúng **trước** 05 để bank `F*_best` được đưa vào danh sách ứng viên khi đăng ký.

## Quy tắc niêm phong test

- 01–04 **không chấm test**. Bank có chứa embedding test (để 05 dùng), nhưng các hàm `faceid.final_selection`
  và `faceid.fusion` từ chối split test.
- 05 ghi `selection/preregistration.json` **trước khi so** ứng viên, rồi `selection_lock.json` (bất biến), rồi mới gọi
  `fs.evaluate_locked_test_once` — chạy một lần; có `test/test_report.json` thì từ chối, trừ `FORCE_RETEST=True` kèm
  lý do (ghi vào `test/test_access_log.jsonl`).
- Quy tắc chọn (đăng ký trước): max Rank-1 micro khác ngày validation → train leave-one-out khác ngày cao hơn
  (chỉ tính nguồn zero-shot; nguồn đã train thấy người train) → lề tối thiểu chuẩn hóa lớn hơn → ít nguồn hơn.
  Mốc 205/215 (toàn bộ) và 170/178 (khác ngày) là cờ G3, không phải bộ lọc.

## Gate

- **G1 (02):** FR zero-shot khác ngày ≥ 85% → FAST PATH; < 80% → bỏ FR, dồn vào 03/04. G1(a) (01): Tầng 0 ≥ 170/178 và ≥ 205/215.
- **G2 (03):** trung bình 2 seed F1 hơn M0 ≥ 3 probe khác ngày; nếu không, dùng ensemble M + FR.
- **G3 (05):** cờ mốc trên validation của cấu hình khóa; dù chưa đạt vẫn khóa cấu hình tốt nhất trên validation.

## Cấu trúc trên Drive

```
DATN/final/
  banks/<nguồn>.npz, banks/sources.json     # M*_best, (M*_last), fr_w600k_r50, (fr_glintr100), F*_best
  fr_models/*.onnx, *_download.json          # InsightFace, có SHA256
  runs/<F run>/                              # 03/04: best.pt, last.pt, metrics.jsonl, *.png
  reports/01_validation.json, 02_validation.json, 05_tom_tat_ket_qua_<selection>.md, ...
  selection/preregistration.json, validation_candidates.json, selection_lock.json, open_set_validation.json
  test/test_report.json, test_access_log.jsonl
  release/v1.0/{{models,fr,stats,fusion.json,MODEL_CARD.md,checksums.json}}
  logs/
```

## Chạy lại an toàn

Mỗi notebook bỏ qua phần đã xong khi kết quả có SHA khớp (bank đúng model và đủ split, preflight khớp config,
run đã `training_complete`, release khớp lock). Checkpoint cũ trên `DATN/runs` chỉ được đọc.
03/04 đặt `NUM_WORKERS = 2` lúc chạy (key runtime, không nằm trong SHA của config): augmentation dùng seed theo
từng mẫu nên kết quả giống hệt `workers=0` (đã test), chỉ nhanh hơn.

## Vấn đề dữ liệu đã biết (giữ nguyên, không loại)

| Phiên (split train) | Vấn đề | Ảnh hưởng |
|---|---|---|
| `2175/2007-12-04_13-53-02` | Không có khuôn mặt; MediaPipe đặt landmark lên vật nền nhưng `status` vẫn là `ok` | Mẫu nhiễu nhãn khi train; căn chỉnh F2/FR của phiên này vô nghĩa |
| `1220/2007-12-05_13-45-12` | Tay che mặt | Mẫu khó |
| `2184/2007-12-04_12-17-45` | Mặt quay nghiêng mạnh | Mẫu khó |

Các phiên này thuộc **train**, không ảnh hưởng validation/test. Chúng được giữ để protocol v2 (và SHA của manifest)
không đổi; nếu muốn loại thì phải tạo protocol mới và ghi rõ trong báo cáo.

## Giấy phép

Mô hình InsightFace (`buffalo_l`/w600k_r50, `antelopev2`/glintr100) **chỉ dùng cho nghiên cứu phi thương mại**;
MODEL_CARD.md của release ghi rõ điều này.

## Tạo lại notebook

```
cd training
.venv/Scripts/python.exe -m tools.build_final_notebooks           # lần đầu
.venv/Scripts/python.exe -m tools.build_final_notebooks --overwrite-unexecuted
```
Builder từ chối ghi đè notebook đã chạy (có output).
'''


# ------------------------------------------------------------------- assembly
RUNTIME_TITLE = "# @title Nạp mã nhúng (ẩn để Colab không giật — chỉ cần chạy, không cần mở)\n"


def code_cell(source: str):
    """Collapse the multi-megabyte embedded-runtime cell into a Colab form so the editor stays responsive."""
    if "RUNTIME_BUNDLE_B64" not in source:
        return nbformat.v4.new_code_cell(source)
    cell = nbformat.v4.new_code_cell(RUNTIME_TITLE + source)
    cell.metadata["cellView"] = "form"
    return cell


def assemble(key: str, parts: list[tuple[str, str]], accelerator: str | None):
    notebook = nbformat.v4.new_notebook()
    for index, (kind, source) in enumerate(parts):
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else code_cell(source)
        cell["id"] = f"final{key}-{index:02d}"  # deterministic ids keep rebuilds byte-identical
        notebook.cells.append(cell)
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "colab": {"name": NOTEBOOK_NAMES[key], "provenance": []},
                         "experiment_series": "final_selection", "protocol_version": 2}
    if accelerator:
        notebook.metadata["accelerator"] = accelerator
    return notebook


def strip_magics(source: str) -> str:
    return "\n".join("" if line.lstrip().startswith(("!", "%")) else line for line in source.splitlines())


def check_notebook(key: str, notebook, runtime_sha: str):
    nbformat.validate(notebook)
    validate_notebook(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(strip_magics(cell.source), f"{key}_cell_{index}", "exec")
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    if sum(runtime_sha in source for source in code) != 1:
        raise ValueError(f"{key}: expected exactly one embedded runtime cell")
    hits = [(i, token) for i, source in enumerate(code) for token in TEST_SCORING_TOKENS if token in source]
    if key != "05" and hits:
        raise ValueError(f"{key}: test scoring tokens outside notebook 05: {hits}")
    if key == "05":
        sealed = sorted({i for i, token in hits if token in SEALED_CALLS})
        if len(sealed) != 1 or "fs.evaluate_locked_test_once(LOCK" not in code[sealed[0]]:
            raise ValueError(f"05: test scoring must live in exactly one sealed cell, found {hits}")
        prereg = next(i for i, s in enumerate(code) if "fs.preregister(" in s)
        compare = next(i for i, s in enumerate(code) if "fs.evaluate_candidates(" in s)
        lock = next(i for i, s in enumerate(code) if "write_selection_lock(" in s)
        if not prereg < compare < lock < sealed[0]:
            raise ValueError("05: order must be preregister -> compare -> lock -> test")


def is_executed(path: Path) -> bool:
    notebook = nbformat.read(path, as_version=4)
    return any(c.get("outputs") or c.get("execution_count") is not None for c in notebook.cells if c.cell_type == "code")


def build_all(bundle: dict) -> dict:
    notebooks = {"01": notebook_01(bundle), "02": notebook_02(bundle), "03": training_notebook("F1", bundle),
                 "04": training_notebook("F2", bundle), "05": notebook_05(bundle)}
    for key, notebook in notebooks.items():
        check_notebook(key, notebook, bundle["sha256"])
    return notebooks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite-unexecuted", action="store_true")
    parser.add_argument("--output", default=str(NOTEBOOKS))
    args = parser.parse_args()
    output = Path(args.output)
    existing = sorted(output.glob("*.ipynb")) if output.is_dir() else []
    for path in existing:
        if is_executed(path):
            raise FileExistsError(f"Preserve executed notebook: {path}")
    if existing and not args.overwrite_unexecuted:
        raise FileExistsError("Use --overwrite-unexecuted only to refresh clean generated notebooks")
    bundle = build_bundle()
    notebooks = build_all(bundle)
    output.mkdir(parents=True, exist_ok=True)
    for key, notebook in notebooks.items():
        nbformat.write(notebook, output / NOTEBOOK_NAMES[key])
    (output / "README.md").write_text(README.format(runtime=RUNTIME_NAME, sha=bundle["sha256"]), encoding="utf-8")
    write_json(output / "runtime_inventory.json", {key: value for key, value in bundle.items() if key != "payload_b64"})
    manifest = {name: digest((output / name).read_bytes()) for name in [*NOTEBOOK_NAMES.values(), "README.md"]}
    print(json.dumps({"notebooks": str(output), "runtime_sha256": bundle["sha256"], "runtime_files": len(bundle["files"]),
                      "sha256": manifest}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
