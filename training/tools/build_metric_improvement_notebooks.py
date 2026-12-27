"""Prepare six matched hybrid-loss runs without rewriting executed notebooks."""
from __future__ import annotations

import argparse
import base64
import copy
import csv
import io
import json
import math
from pathlib import Path
import stat
import zipfile

import nbformat

from tools import build_improvement_notebooks as previous
from tools.build_experiment_notebooks import validate_notebook

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / 'training/configs/metric_improvements'
NOTEBOOKS = ROOT / 'training/notebooks/metric_improvements'
DELIVERY = ROOT / 'artifacts/metric_improvements/2026-10-17'
PROTOCOL = ROOT / 'artifacts/experiments/protocol_v2'
digest = previous.digest
write_json = previous.write_json


def prepare_configs():
    rows = list(csv.DictReader((PROTOCOL / 'train.csv').open(encoding='utf-8-sig', newline='')))
    base = json.loads((ROOT / 'training/configs/improvements/U0_small_arcface_reference.json').read_text())
    base.update(sampler_type='coverage_pairs', coverage_batch_size=2, pair_identities=1,
                mixed_prefer_cross_day=True, metric_cross_day_only=True, metric_loss_weight=.1,
                batches_per_epoch=math.ceil(len(rows) / 2), train_group='FULL317_V2_METRIC',
                monitor_test=False)
    specs = [
        ('M0', 'small_arcface_pairs_b4', None, {}, 'Đối chứng ArcFace với batch 4, phủ đủ phiên và bổ sung cặp khác ngày'),
        ('M1', 'small_arcface_triplet_b4', 'M0', {'loss_type': 'arcface_triplet'}, 'ArcFace + 0.1 × Triplet khác ngày; đối chứng M0'),
        ('M2', 'small_arcface_supcon_b4', 'M0', {'loss_type': 'arcface_supcon'}, 'ArcFace + 0.1 × SupCon khác ngày; đối chứng M0'),
        ('M3', 'small_arcface_pairs_b8', None, {'batch_size': 8, 'coverage_batch_size': 4,
            'pair_identities': 2, 'batches_per_epoch': math.ceil(len(rows) / 4)}, 'Đối chứng batch 8 tùy chọn, chỉ chạy khi profile đủ VRAM'),
        ('M4', 'small_arcface_triplet_b8', 'M3', {'loss_type': 'arcface_triplet'}, 'Triplet khác ngày batch 8; đối chứng M3'),
        ('M5', 'small_arcface_supcon_b8', 'M3', {'loss_type': 'arcface_supcon'}, 'SupCon khác ngày batch 8; đối chứng M3'),
    ]
    catalog = {'version': 2, 'series': 'metric_improvements', 'client_date': '2026-10-17',
        'protocol': 'paired-identity-protocol-v2', 'selection_metric': previous.METRIC,
        'target_metric': 'test.cross_day_closed_set.rank1', 'target_value': .95,
        'target_is_measured': False, 'test_policy': 'Disabled while tuning; evaluate a locked checkpoint explicitly.',
        'protocol_summary_sha256': digest((PROTOCOL / 'summary.json').read_bytes()),
        'test_manifest_sha256': {key: digest((PROTOCOL / name).read_bytes()) for key, name in
            [('test_gallery_manifest', 'test_gallery.csv'), ('test_probe_manifest', 'test_probe.csv')]},
        'experiments': []}
    configs = {}
    for eid, suffix, reference, changes, purpose in specs:
        config = copy.deepcopy(configs[reference] if reference else base)
        config.update(changes)
        stem = eid + '_' + suffix
        config.update(experiment_id=eid, output_dir='../../../artifacts/metric_improvements/runs/' + stem)
        path = CONFIGS / (stem + '.json')
        if path.exists() and json.loads(path.read_text()) != config:
            raise FileExistsError(f'Create a new variant instead of changing a locked config: {path}')
        write_json(path, config)
        configs[eid] = config
        catalog['experiments'].append({'experiment_id': eid, 'model': config['model'],
            'loss_type': config['loss_type'], 'group': config['train_group'], 'comparison_id': reference,
            'planned_changes': sorted(changes), 'purpose': purpose, 'config': path.name,
            'config_sha256': digest(path.read_bytes()), 'run_dir': stem, 'notebook': stem + '_Colab.ipynb',
            'train_session_count': len(rows), 'train_id_count': len({r['id'] for r in rows}),
            'priority': 'primary' if eid in {'M0', 'M1', 'M2'} else 'optional_gpu_profile_required'})
    write_json(CONFIGS / 'catalog.json', catalog)
    return catalog


def build_bundle():
    base = previous.build_bundle()
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(base['payload_b64']))) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    for path in CONFIGS.glob('*.json'):
        members[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    if 'training/faceid/metric_preflight.py' not in members:
        raise FileNotFoundError('Metric preflight missing from runtime')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    payload = buffer.getvalue()
    inventory = copy.deepcopy(base['inventory'])
    inventory['code'] = {'path': 'faceid_metric_improvements_runtime.zip', 'sha256': digest(payload),
                         'bytes': len(payload), 'files': len(members)}
    return {'payload_b64': base64.b64encode(payload).decode('ascii'), 'sha256': digest(payload),
            'inventory': inventory, 'files': {name: digest(value) for name, value in sorted(members.items())}}


PREFLIGHT = '''run_logged([sys.executable, '-u', '-m', 'faceid.metric_preflight', '--config', str(CONFIG_PATH),
            '--output', str(RUN_ROOT / 'preflight.json'), '--epochs', '2', '--check-gradients'],
           RUN_ROOT / 'logs/preflight.log', cwd=TRAINING_ROOT)
print(json.loads((RUN_ROOT / 'preflight.json').read_text()))
'''

GUARD = '''preflight = json.loads((RUN_ROOT / 'preflight.json').read_text())
if preflight.get('status') != 'passed' or preflight['config_sha256'] != sha256(CONFIG_PATH):
    raise ValueError('Run preflight again for this exact configuration')
for field, key in [('train_manifest_sha256', 'train_manifest'),
                   ('validation_gallery_sha256', 'validation_gallery_manifest'),
                   ('validation_probe_sha256', 'validation_probe_manifest')]:
    if preflight[field] != sha256(config[key]):
        raise ValueError('Manifest changed after preflight')
'''


def plotting_cell():
    """Restore plotting metadata after an evaluation-only Colab restart."""
    restore = '''from pathlib import Path
import json
# Read the run that produced these metrics; no training/configuration cell needed.
plot_config = {}
for saved_name in ['resolved_config.json', 'runtime_config.json', 'run_report.json']:
    saved_path = Path(RUN_ROOT) / saved_name
    if saved_path.is_file():
        saved = json.loads(saved_path.read_text(encoding='utf-8-sig'))
        candidate = saved.get('config', {}) if saved_name == 'run_report.json' else saved
        if candidate.get('selection_metric'):
            plot_config = candidate
            print('Plot configuration:', saved_path)
            break
if not plot_config:
    raise FileNotFoundError('Missing saved selection_metric: restore resolved_config.json, runtime_config.json or run_report.json from this run. No retraining is required.')
'''
    curves = previous.PLOTS.replace('Train ArcFace objective', 'Train total objective').replace(
        "config['selection_metric']", "plot_config['selection_metric']")
    components = '''
fig, ax = plt.subplots(figsize=(8, 4))
for key in ['mean_classification_loss', 'mean_metric_loss', 'mean_weighted_metric_loss']:
    values = [r.get('objective_diagnostics', {}).get(key) for r in history]
    if any(v is not None for v in values): ax.plot(epochs, values, label=key)
ax.set(xlabel='Epoch', ylabel='Loss', title='Hybrid objective components')
ax.grid(alpha=.3)
if ax.lines: ax.legend()
fig.tight_layout()
fig.savefig(RUN_ROOT/'loss_components.png', dpi=150)
plt.show()
'''
    return restore + curves + components


def training_notebook(entry, bundle):
    nb = previous.training_notebook(entry, bundle)
    config = json.loads((CONFIGS / entry['config']).read_text())
    nb.cells[0].source = f'''# {entry['experiment_id']} — {entry['purpose']}

ConvNeXt Small, normal + albedo, protocol v2 đầy đủ 317 người / 2.371 phiên.
Loss: **{entry['loss_type']}**, batch **{config['batch_size']}**. Huấn luyện mới từ ImageNet.
Mỗi batch gồm {config['coverage_batch_size']} phiên thuộc luồng phủ dữ liệu và
{config['pair_identities']} cặp cùng người khác ngày; không lặp phiên trong batch.
ArcFace áp dụng cho mọi mẫu, loss bổ sung chỉ dùng anchor có positive hợp lệ.
Chọn checkpoint bằng macro Rank-1 validation khác ngày; báo micro riêng.
Chưa có kết quả accuracy mới. Test mặc định tắt. Không resume từ U0–U3/A1–B2.
'''
    nb.cells[1].source = nb.cells[1].source.replace('/runs/improvements/', '/runs/metric_improvements/').replace(
        "Path('/content/faceid_october')", "Path('/content/faceid_metric_improvements')")
    nb.cells[6].source = previous.CONFIG_CELL.replace('configs/improvements/catalog.json', 'configs/metric_improvements/catalog.json')
    nb.cells[7].source = '''## Kiểm tra dữ liệu, cặp khác ngày và gradient

Preflight kiểm tra đủ toàn bộ phiên mỗi epoch, singleton, không trùng phiên,
cặp khác ngày và gradient với model CPU nhỏ. Sau đó profile đúng ConvNeXt trên GPU.
Chỉ tiếp tục nếu hai bước thành công; không tự đổi batch khi OOM.
Mặc định train một epoch. Kiểm tra log rồi đặt RESUME_CHECKPOINT=RUN_ROOT/'last.pt',
STOP_AFTER_EPOCHS=None; chạy lại cấu hình, preflight và train để hoàn tất 20 epoch.
Giữ cả last.pt và best.pt. Không đổi loss, batch, sampler hoặc LR khi resume.
'''
    nb.cells[8].source = GUARD + nb.cells[8].source
    nb.cells[9].source = GUARD + nb.cells[9].source
    nb.cells[12].source = plotting_cell()
    nb.cells[13].source = '''## So sánh có đối chứng

Chạy M0 → M1 → M2 trước. M3 → M4 → M5 là nhóm batch 8 tùy chọn.
Mỗi nhóm phải cùng GPU nếu so thời gian; so loss trên cùng batch-sequence hash.
Hai nhóm có số optimizer steps/epoch khác nhau nên hiệu ứng batch gồm thay đổi lịch cập nhật.
M0 không phải đối chứng chỉ đổi loss so với U0: sampler và ngân sách đã đổi.
Mở 99_Compare_Metric_Improvements.ipynb. Chỉ đánh giá test sau khi khóa cấu hình.
'''
    nb.cells.insert(8, nbformat.v4.new_code_cell(PREFLIGHT))
    nb.metadata['experiment_series'] = 'metric_improvements'
    validate_notebook(nb)
    return nb


def validation_notebook(catalog, bundle):
    first = training_notebook(catalog['experiments'][0], bundle)
    nb = copy.deepcopy(first)
    nb.cells = nb.cells[:6]
    nb.cells[0].source = '''# Kiểm tra tính hợp lệ của sáu experiment metric learning

Không huấn luyện ConvNeXt và không đánh giá test. Tái dùng các bước nạp mã/dữ liệu.
Kiểm tra 20 epoch sampler cho cả sáu cấu hình, gradient CPU nhỏ và batch hashes
giữa các đối chứng. Thành công không thay thế profile GPU hay đo accuracy.
'''
    nb.cells[1].source += "\nAUDIT_ROOT = Path('/content/drive/MyDrive/DATN/metric_improvements_preflight')\n"
    nb.cells[3].source = "import torch, torchvision\nprint({'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(), 'purpose': 'CPU pipeline validation; GPU optional'})\n"
    nb.cells.append(nbformat.v4.new_code_cell('''catalog_path = TRAINING_ROOT/'configs/metric_improvements/catalog.json'
catalog = json.loads(catalog_path.read_text())
locked = json.loads((PROTOCOL_ROOT/'summary.json').read_text())
if sha256(PROTOCOL_ROOT/'summary.json') != catalog['protocol_summary_sha256']:
    raise ValueError('Protocol summary changed')
for name, expected in locked['manifest_sha256'].items():
    if sha256(PROTOCOL_ROOT/name) != expected: raise ValueError('Manifest changed: '+name)
AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
reports = {}
for entry in catalog['experiments']:
    source = catalog_path.parent/entry['config']
    if sha256(source) != entry['config_sha256']: raise ValueError('Config hash mismatch')
    cfg = json.loads(source.read_text())
    cfg.update(data_root=str(DATA_ROOT), output_dir=str(AUDIT_ROOT/entry['run_dir']), device='cpu')
    for key, name in [('train_manifest','train.csv'),('validation_gallery_manifest','validation_gallery.csv'),
                      ('validation_probe_manifest','validation_probe.csv'),('test_gallery_manifest','test_gallery.csv'),
                      ('test_probe_manifest','test_probe.csv')]: cfg[key] = str(PROTOCOL_ROOT/name)
    target = AUDIT_ROOT/(entry['experiment_id']+'_config.json')
    target.write_text(json.dumps(cfg, indent=2))
    output = AUDIT_ROOT/(entry['experiment_id']+'_preflight.json')
    run_logged([sys.executable, '-u', '-m', 'faceid.metric_preflight', '--config', str(target),
                '--output', str(output), '--epochs', '20', '--check-gradients'],
               AUDIT_ROOT/'logs'/(entry['experiment_id']+'.log'), cwd=TRAINING_ROOT)
    reports[entry['experiment_id']] = json.loads(output.read_text())
for group in [('M0','M1','M2'),('M3','M4','M5')]:
    sequences = [[r['batch_sequence_sha256'] for r in reports[eid]['epochs_checked']] for eid in group]
    if any(seq != sequences[0] for seq in sequences[1:]): raise ValueError('Unmatched batch sequences')
print('PASS: six configurations, full coverage, genuine cross-day pairs, matched batches and CPU gradients.')
'''))
    nb.metadata.pop('accelerator', None)
    nb.metadata['colab']['name'] = '00_Validate_Metric_Learning.ipynb'
    nb.metadata.pop('experiment_id', None)
    validate_notebook(nb)
    return nb


def comparison_notebook(bundle):
    nb = previous.comparison_notebook(bundle)
    for cell in nb.cells:
        cell.source = cell.source.replace('U0–U3', 'M0–M5').replace('configs/improvements/', 'configs/metric_improvements/').replace(
            '/runs/improvements', '/runs/metric_improvements').replace('/DATN/improvements_summary', '/DATN/metric_improvements_summary')
    nb.metadata['colab']['name'] = '99_Compare_Metric_Improvements.ipynb'
    validate_notebook(nb)
    return nb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite-unexecuted', action='store_true')
    args = parser.parse_args()
    existing = list(NOTEBOOKS.glob('*.ipynb'))
    for path in existing:
        nb = nbformat.read(path, as_version=4)
        if any(c.get('outputs') or c.get('execution_count') is not None for c in nb.cells if c.cell_type == 'code'):
            raise FileExistsError(f'Preserve executed notebook: {path}')
    if existing and not args.overwrite_unexecuted:
        raise FileExistsError('Use --overwrite-unexecuted only for clean generated notebooks')
    catalog = prepare_configs()
    bundle = build_bundle()
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    for entry in catalog['experiments']:
        nbformat.write(training_notebook(entry, bundle), NOTEBOOKS / entry['notebook'])
    nbformat.write(validation_notebook(catalog, bundle), NOTEBOOKS / '00_Validate_Metric_Learning.ipynb')
    nbformat.write(comparison_notebook(bundle), NOTEBOOKS / '99_Compare_Metric_Improvements.ipynb')
    DELIVERY.mkdir(parents=True, exist_ok=True)
    (DELIVERY / 'faceid_metric_improvements_runtime.zip').write_bytes(base64.b64decode(bundle['payload_b64']))
    write_json(DELIVERY / 'runtime_inventory.json', {k: v for k, v in bundle.items() if k != 'payload_b64'})
    write_json(DELIVERY / 'delivery_manifest.json', {'client_date': '2026-10-17', 'gpu_training_performed': False,
        'runtime_sha256': bundle['sha256'], 'notebooks': {p.name: digest(p.read_bytes()) for p in sorted(NOTEBOOKS.glob('*.ipynb'))}})
    print(json.dumps({'notebooks': str(NOTEBOOKS), 'count': 8, 'runtime_sha256': bundle['sha256']}, indent=2))


if __name__ == '__main__':
    main()
