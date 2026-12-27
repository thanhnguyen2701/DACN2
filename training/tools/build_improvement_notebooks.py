"""Prepare isolated protocol-v2 controls and self-contained Colab notebooks.

Executed v1 notebooks, their configs, data ZIPs and run directories are never
rewritten. This command prepares artifacts; it does not launch GPU training.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import io
import json
import math
import stat
import zipfile
from pathlib import Path

import nbformat

from tools.build_notebook import make_notebook
from tools.build_experiment_notebooks import embedded_bootstrap_source, validate_notebook
from tools.runtime_bundle import build_runtime_bundle

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "training/configs/improvements"
NOTEBOOKS = ROOT / "training/notebooks/improvements"
PROTOCOL = ROOT / "artifacts/experiments/protocol_v2"
DELIVERY = ROOT / "artifacts/improvements/2026-10-16"
METRIC = "validation.cross_day_closed_set.macro_rank1"


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def prepare_configs() -> dict:
    summary = json.loads((PROTOCOL / "summary.json").read_text(encoding="utf-8"))
    import csv
    with (PROTOCOL / "train.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    base = json.loads((ROOT / "training/configs/experiments/B1_small_arcface_full.json").read_text())
    for key, filename in [("train_manifest", "train.csv"), ("validation_gallery_manifest", "validation_gallery.csv"),
                          ("validation_probe_manifest", "validation_probe.csv"), ("test_gallery_manifest", "test_gallery.csv"),
                          ("test_probe_manifest", "test_probe.csv")]:
        base[key] = "../../../artifacts/experiments/protocol_v2/" + filename
    base.update(selection_metric=METRIC, monitor_test=False, train_group="FULL317_V2",
                identity_balance_capture_dates=False, pk_prefer_cross_day=False)
    # Each step changes a declared factor. LR and weight decay values are pilot
    # hypotheses motivated by the v1 overfitting audit, not measured winners.
    variants = [
        ("U0", "small_arcface_reference", None, {}, "Đối chứng B1 huấn luyện mới trên protocol v2"),
        ("U1", "small_arcface_balanced", "U0", {"sampler_type": "identity_balanced",
                                                   "batches_per_epoch": math.ceil(len(rows) / base["batch_size"])},
         "Cân bằng danh tính, giữ cả người một phiên"),
        ("U2", "small_arcface_low_lr", "U1", {"backbone_lr": 1e-5, "head_lr": 1e-4},
         "Giảm đồng thời LR backbone/head xuống một phần ba, giữ tỷ lệ hai nhóm"),
        ("U3", "small_arcface_weight_decay", "U2", {"weight_decay": .05},
         "Thử weight decay cao hơn để kiểm tra generalization; ưu tiên sau U0–U2"),
    ]
    configs = {}
    catalog = {"version": 2, "protocol": "paired-identity-protocol-v2", "client_date": "2026-10-16",
               "selection_metric": METRIC, "target_metric": "test.cross_day_closed_set.rank1",
               "target_value": .95, "target_is_measured": False, "max_prepared_configs": 4,
               "test_manifest_sha256": {"test_gallery_manifest": summary["manifest_sha256"]["test_gallery.csv"],
                                         "test_probe_manifest": summary["manifest_sha256"]["test_probe.csv"]},
               "test_policy": "Not monitored during tuning; evaluate locked best checkpoint explicitly.",
               "protocol_summary_sha256": digest((PROTOCOL / "summary.json").read_bytes()), "experiments": []}
    for eid, suffix, reference, changes, purpose in variants:
        config = copy.deepcopy(configs[reference] if reference else base)
        config.update(changes)
        stem = f"{eid}_{suffix}"
        config.update(experiment_id=eid, output_dir=f"../../../artifacts/improvements/runs/{stem}")
        path = CONFIGS / f"{stem}.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise FileExistsError(f"Existing v2 config differs; create a deliberate new variant: {path}")
        write_json(path, config)
        configs[eid] = config
        catalog["experiments"].append({"experiment_id": eid, "group": "FULL317_V2", "model": config["model"],
             "loss_type": config["loss_type"], "comparison_id": reference, "planned_changes": sorted(changes),
             "purpose": purpose, "config": path.name, "config_sha256": digest(path.read_bytes()),
             "run_dir": stem, "notebook": stem + "_Colab.ipynb", "train_id_count": len({r["id"] for r in rows}),
             "train_session_count": len(rows), "priority": "optional" if eid == "U3" else "normal"})
    write_json(CONFIGS / "catalog.json", catalog)
    return catalog


def build_bundle() -> dict:
    """Extend the locked legacy delivery with v2 assets, without changing v1."""
    base = build_runtime_bundle()
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(base["payload_b64"]))) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    additions = list(CONFIGS.glob("*.json")) + list(PROTOCOL.glob("*.csv")) + list(PROTOCOL.glob("*.json"))
    additions += [ROOT / "training/tools/compare_improvements.py"]
    for path in additions:
        members[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    payload = buffer.getvalue()
    inventory = copy.deepcopy(base["inventory"])
    inventory["code"] = {"path": "faceid_improvements_runtime.zip", "sha256": digest(payload),
                         "bytes": len(payload), "files": len(members)}
    return {"payload_b64": base64.b64encode(payload).decode("ascii"), "sha256": digest(payload),
            "inventory": inventory, "files": {name: digest(content) for name, content in sorted(members.items())}}


CONFIG_CELL = '''CATALOG_PATH = TRAINING_ROOT / "configs/improvements/catalog.json"
catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
experiment = next(item for item in catalog["experiments"] if item["experiment_id"] == EXPERIMENT_ID)
source_config = CATALOG_PATH.parent / experiment["config"]
if sha256(source_config) != experiment["config_sha256"]:
    raise ValueError("Config/hash mismatch: open the synchronized v2 notebook")
if sha256(PROTOCOL_ROOT / 'summary.json') != catalog['protocol_summary_sha256']:
    raise ValueError('Protocol v2 summary changed')
locked_protocol = json.loads((PROTOCOL_ROOT / 'summary.json').read_text(encoding='utf-8'))
for name, expected in locked_protocol['manifest_sha256'].items():
    if sha256(PROTOCOL_ROOT / name) != expected:
        raise ValueError(f'Protocol v2 manifest changed: {name}')
config = json.loads(source_config.read_text(encoding='utf-8'))
config.update(data_root=str(DATA_ROOT), output_dir=str(RUN_ROOT), workers=NUM_WORKERS, device='cuda')
for field, name in [('train_manifest', 'train.csv'), ('validation_gallery_manifest', 'validation_gallery.csv'),
                    ('validation_probe_manifest', 'validation_probe.csv'), ('test_gallery_manifest', 'test_gallery.csv'),
                    ('test_probe_manifest', 'test_probe.csv')]:
    config[field] = str(PROTOCOL_ROOT / name)
with Path(config['train_manifest']).open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
if (len(rows), len({r['id'] for r in rows})) != (experiment['train_session_count'], experiment['train_id_count']):
    raise ValueError('Unexpected training counts')
RUN_ROOT.mkdir(parents=True, exist_ok=True)
if (RUN_ROOT / 'last.pt').exists() and RESUME_CHECKPOINT is None:
    raise ValueError("Run has last.pt; resume this run or choose a new RUN_ROOT")
if RESUME_CHECKPOINT is not None:
    if not Path(RESUME_CHECKPOINT).is_file() or not Path(RESUME_CHECKPOINT).with_name('best.pt').is_file():
        raise FileNotFoundError('Resume requires both last.pt and best.pt from THIS v2 run')
CONFIG_PATH = RUN_ROOT / 'runtime_config.json'
CONFIG_PATH.write_text(json.dumps(config, indent=2))
print(json.dumps(config, indent=2))
'''

PLOTS = '''import matplotlib.pyplot as plt
from tools.compare_experiments import read_history, selected_metric_score
history, notes = read_history(RUN_ROOT / 'metrics.jsonl')
if not history:
    raise FileNotFoundError('No completed epoch in metrics.jsonl')
# Keep complete epoch-1 evidence visible even after a resumed training cell.
for row in history:
    print(json.dumps(row, allow_nan=False))
best = max(history, key=lambda row: selected_metric_score(row, config['selection_metric']))
print('Selected epoch:', best['epoch'], 'metric:', config['selection_metric'],
      'score:', selected_metric_score(best, config['selection_metric']))
print('Cross-day MICRO Rank-1 target remains 95%; macro is a separate selection measure.')
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
epochs = [r['epoch'] for r in history]
axes[0].plot(epochs, [r['train_loss'] for r in history], label='Train ArcFace objective')
axes[0].set_title('Train loss')
axes[1].plot(epochs, [r['validation']['loss'] for r in history], label='Validation gallery diagnostic')
axes[1].set_title('Gallery loss (different objective)')
for kind in ['closed_set', 'cross_day_closed_set']:
    for measure in ['rank1', 'macro_rank1']:
        axes[2].plot(epochs, [r['validation'][kind][measure] for r in history], label=kind + '/' + measure)
axes[2].set_title('Validation retrieval')
for ax in axes:
    ax.set_xlabel('Epoch'); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(RUN_ROOT / ('learning_curves.' + ext), dpi=150, bbox_inches='tight')
plt.show()
'''


def training_notebook(entry: dict, bundle: dict):
    notebook = make_notebook()
    notebook.cells[0].source = f'''# {entry['experiment_id']} — ConvNeXt Small + ArcFace / protocol v2

{entry['purpose']}. Train từ ImageNet, cùng 20 epoch / batch 4 / seed 20261005.
Chọn best.pt bằng **macro Rank-1 validation khác ngày**, mỗi người trọng số bằng nhau.
Mục tiêu **micro Rank-1 test khác ngày >95%** vẫn được báo riêng; chưa có kết quả mới chứng minh đạt mốc đó.

Protocol v2 thay nhóm ID train/validation và giữ test cũ. Phải khởi tạo run mới;
checkpoint A1–B2 đã thấy một số ID validation v2 nên không được resume hoặc fine-tune chúng.
Dùng lại sáu ZIP dữ liệu đã có. Test không được theo dõi khi chọn cấu hình.
Sau khi khóa cấu hình, bật EVALUATE_TEST để đánh giá checkpoint validation đã chọn.
'''
    notebook.cells[1].source = f'''from pathlib import Path
import json, os, sys, subprocess, hashlib, zipfile, stat, time, csv
from google.colab import drive
drive.mount('/content/drive')
EXPERIMENT_ID = {entry['experiment_id']!r}
CLOUD_FILES = Path('/content/drive/MyDrive/cloud')
PROJECT_ROOT = Path('/content/faceid_october')
RUN_ROOT = Path('/content/drive/MyDrive/DATN/runs/improvements/{entry['run_dir']}')
EXISTING_DATA_ROOT = None
ORIGINAL_ARCHIVES_ROOT = None
RESUME_CHECKPOINT = None
STOP_AFTER_EPOCHS = 1
NUM_WORKERS = 0
VERIFY_SAMPLE_HASHES = True
EVALUATE_TEST = False
'''
    # Reuse the robust embedded-code/data staging machinery. The original
    # catalog is validated with comparison=True; the v2 config is verified below.
    notebook.cells[2].source = embedded_bootstrap_source(bundle, comparison=True) + '''
DATA_PROTOCOL_ROOT = PROTOCOL_ROOT
PROTOCOL_ROOT = RUNTIME_ROOT / 'artifacts/experiments/protocol_v2'
'''
    for index in (4, 5):
        notebook.cells[index].source = notebook.cells[index].source.replace('PROTOCOL_ROOT', 'DATA_PROTOCOL_ROOT')
    notebook.cells[6].source = CONFIG_CELL
    notebook.cells[7].source = '''## Profile và thử một epoch

Giữ nguyên cấu hình đã khóa. Profile là model dùng một lần, sau đó chạy thử một epoch.
Khi thành công, đặt RESUME_CHECKPOINT=RUN_ROOT/'last.pt', STOP_AFTER_EPOCHS=None;
chạy lại cell cấu hình và train để tiếp tục đến 20 epoch. Giữ cả last.pt và best.pt.
'''
    notebook.cells[10].source = '''## Đánh giá checkpoint validation đã chọn

Mặc định chỉ validation. Chỉ bật EVALUATE_TEST sau khi khóa lựa chọn cấu hình;
test cũ đã từng được theo dõi nên không trở thành blind test mới khi đổi protocol.
Rank-1 theo phiên (micro) và theo người (macro) là hai số riêng biệt.
'''
    notebook.cells[11].source = '''splits = ['validation'] + (['test'] if EVALUATE_TEST else [])
for split in splits:
    output = RUN_ROOT / f'{split}_metrics.json'
    run_logged([sys.executable, '-u', '-m', 'faceid.evaluate', '--checkpoint', str(RUN_ROOT / 'best.pt'),
                '--split', split, '--gallery', str(PROTOCOL_ROOT / f'{split}_gallery.csv'),
                '--probe', str(PROTOCOL_ROOT / f'{split}_probe.csv'), '--data-root', str(DATA_ROOT),
                '--device', 'cuda', '--output', str(output)], RUN_ROOT / f'logs/{split}.log', cwd=TRAINING_ROOT)
    report = json.loads(output.read_text())
    print({'split': split, 'loss': report['loss'], 'loss_type': report['loss_type'],
           'rank1': report['closed_set']['rank1'], 'rank5': report['closed_set']['rank5'],
           'cross_day_rank1': report['cross_day_closed_set']['rank1'],
           'macro_rank1': report['closed_set']['macro_rank1'],
           'cross_day_macro_rank1': report['cross_day_closed_set']['macro_rank1']})
'''
    notebook.cells[12].source = PLOTS
    notebook.cells[13].source = '''## Đối chiếu các lượt v2

Chạy U0 → U1 → U2; U3 là bước weight-decay tùy chọn, vẫn giữ cùng protocol và ngân sách epoch.
Mỗi lượt có thư mục riêng. Không sửa batch/LR/sampler/metric giữa lúc resume.
Mở 00_Compare_Improvements.ipynb để đọc log trên Drive; các lượt chưa chạy hiển thị pending.
Các số A1–B2 thuộc protocol v1, không phải đối chứng huấn luyện trực tiếp cho protocol v2.
'''
    notebook.metadata.update(experiment_id=entry['experiment_id'], protocol_version=2,
                             faceid_runtime_sha256=bundle['sha256'])
    notebook.metadata['colab']['name'] = entry['notebook']
    validate_notebook(notebook)
    return notebook


def comparison_notebook(bundle):
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    notebook = nbformat.v4.new_notebook(cells=[
        md('# Tổng hợp U0–U3 / protocol v2\n\nChọn checkpoint bằng macro Rank-1 validation khác ngày. Micro Rank-1 mục tiêu 95% được báo riêng. Chỉ đọc kết quả, không huấn luyện.'),
        code("from pathlib import Path\nimport json, os, sys, subprocess, hashlib, zipfile, stat, csv\nfrom google.colab import drive\ndrive.mount('/content/drive')\nCLOUD_FILES=Path('/content/drive/MyDrive/cloud')\nPROJECT_ROOT=Path('/content/faceid_improvements_summary')\nRUNS_ROOT=Path('/content/drive/MyDrive/DATN/runs/improvements')\nSUMMARY_ROOT=Path('/content/drive/MyDrive/DATN/improvements_summary')\n"),
        code(embedded_bootstrap_source(bundle, comparison=True)),
        code("run_logged([sys.executable, '-u', '-m', 'tools.compare_improvements', '--catalog', str(TRAINING_ROOT/'configs/improvements/catalog.json'), '--runs-root', str(RUNS_ROOT), '--output', str(SUMMARY_ROOT)], SUMMARY_ROOT/'logs/comparison.log', cwd=TRAINING_ROOT)\nfrom IPython.display import display, Markdown\ndisplay(Markdown((SUMMARY_ROOT/'comparison.md').read_text()))\n"),
    ], metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'colab': {'name': '00_Compare_Improvements.ipynb', 'provenance': []},
                  'protocol_version': 2, 'faceid_runtime_sha256': bundle['sha256']})
    validate_notebook(notebook)
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite-unexecuted', action='store_true')
    args = parser.parse_args()
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    existing = list(NOTEBOOKS.glob('*.ipynb'))
    for path in existing:
        notebook = nbformat.read(path, as_version=4)
        if any(c.get('outputs') or c.get('execution_count') is not None for c in notebook.cells if c.cell_type == 'code'):
            raise FileExistsError(f'Preserve executed v2 notebook: {path}')
    if existing and not args.overwrite_unexecuted:
        raise FileExistsError('Use --overwrite-unexecuted only to refresh clean generated notebooks')
    catalog = prepare_configs()
    bundle = build_bundle()
    for entry in catalog['experiments']:
        nbformat.write(training_notebook(entry, bundle), NOTEBOOKS / entry['notebook'])
    nbformat.write(comparison_notebook(bundle), NOTEBOOKS / '00_Compare_Improvements.ipynb')
    DELIVERY.mkdir(parents=True, exist_ok=True)
    (DELIVERY / 'faceid_improvements_runtime.zip').write_bytes(base64.b64decode(bundle['payload_b64']))
    write_json(DELIVERY / 'runtime_inventory.json', {key: value for key, value in bundle.items() if key != 'payload_b64'})
    write_json(DELIVERY / 'delivery_manifest.json', {'client_date': '2026-10-16', 'training_performed': False,
        'runtime_sha256': bundle['sha256'], 'protocol_summary_sha256': catalog['protocol_summary_sha256'],
        'notebooks': {p.name: digest(p.read_bytes()) for p in sorted(NOTEBOOKS.glob('*.ipynb'))}})
    print(json.dumps({'notebooks': str(NOTEBOOKS), 'configs': str(CONFIGS), 'runtime_sha256': bundle['sha256'],
                      'training_performed': False}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
