"""Run sampler audits and a tiny real-data resume check; never train a GPU model."""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import csv
import json
from pathlib import Path

import torch

from faceid.metric_preflight import audit
from faceid.train import train
from faceid.evaluate import load_checkpoint, evaluate_model
from faceid.data import FaceDataset, sha256_file
from tools.build_metric_improvement_notebooks import ROOT, CONFIGS, DELIVERY, write_json
from tools.compare_improvements import compare


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    DELIVERY.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((CONFIGS/'catalog.json').read_text(encoding='utf-8'))
    reports = {}
    for entry in catalog['experiments']:
        eid = entry['experiment_id']
        reports[eid] = audit(CONFIGS/entry['config'], epochs=20, check_gradients=True)
        write_json(DELIVERY/'preflight'/(eid+'.json'), reports[eid])
        print(eid, '20 epochs sampler + CPU gradient PASS', flush=True)
    for group in [('M0','M1','M2'),('M3','M4','M5')]:
        seq = [[r['batch_sequence_sha256'] for r in reports[eid]['epochs_checked']] for eid in group]
        if any(s != seq[0] for s in seq[1:]): raise RuntimeError('Different sampler batches between loss controls')
    # Real original NPY inputs with a deliberately small train fixture. Keep all
    # sessions for each selected ID, and preserve a real singleton. Not an eval.
    protocol = ROOT/'artifacts/experiments/protocol_v2'
    rows = list(csv.DictReader((protocol/'train.csv').open(encoding='utf-8-sig')))
    groups = {}
    for row in rows: groups.setdefault(row['id'],[]).append(row)
    multi = sorted([i for i,g in groups.items() if len({r['capture_date'] for r in g}) >= 2],
                   key=lambda i: (len(groups[i]),i))[:4]
    singleton = next(i for i,g in groups.items() if len(g)==1)
    ids = sorted(multi+[singleton])
    selected = [{**r,'label':str(ids.index(r['id']))} for i in ids for r in groups[i]]
    smoke = DELIVERY/'real_data_smoke'
    smoke.mkdir(exist_ok=True)
    write_rows(smoke/'train.csv', selected)
    base = json.loads((CONFIGS/catalog['experiments'][1]['config']).read_text())
    base.update(model='tiny_conv', pretrained=False, image_size=32, embedding_dim=16,
        device='cpu', amp=False, epochs=3, freeze_epochs=1, batches_per_epoch=None,
        train_manifest=str(smoke/'train.csv'), data_root=str(ROOT/'datasets/Photometric_DB_Full'),
        progress_every_batches=100)
    for key,name in [('validation_gallery_manifest','validation_gallery.csv'),('validation_probe_manifest','validation_probe.csv'),
                     ('test_gallery_manifest','test_gallery.csv'),('test_probe_manifest','test_probe.csv')]:
        base[key] = str(protocol/name)
    smoke_reports = {}
    for objective in ['arcface_triplet','arcface_supcon']:
        cfg = {**base,'loss_type':objective,'output_dir':str(smoke/objective)}
        config_path = smoke/(objective+'.json')
        write_json(config_path,cfg)
        with (smoke/(objective+'.log')).open('w',encoding='utf-8') as log, redirect_stdout(log):
            first = train(config_path, stop_after_epochs=1)
            final = train(config_path, resume=str(smoke/objective/'last.pt'))
            checkpoint, model = load_checkpoint(smoke/objective/'best.pt')
            validation,_,_ = evaluate_model(model,
                FaceDataset(cfg['validation_gallery_manifest'],cfg['data_root'],32,cfg['modality']),
                FaceDataset(cfg['validation_probe_manifest'],cfg['data_root'],32,cfg['modality']),
                'cpu',4,0)
        selected_epoch = checkpoint['epoch']+1
        recorded = checkpoint['history'][selected_epoch-1]['validation']
        if validation != recorded: raise RuntimeError('Standalone validation differs from selected checkpoint')
        if final['test_used'] or not final['training_complete']: raise RuntimeError('Invalid smoke completion')
        if any(r['unique_train_sessions_seen'] != len(selected) for r in checkpoint['history']):
            raise RuntimeError('Incomplete real-data coverage')
        smoke_reports[objective] = {'pipeline_only':True,'initial_epochs':first['epochs_completed'],
            'resumed_epochs':final['epochs_completed'],'original_sessions':len(selected),'original_identities':len(ids),
            'real_singleton_included':True,'standalone_validation_matches_selected_epoch':True,
            'test_evaluated':False,'finite_applied_gradients':True}
        print(objective, 'real NPY freeze/resume/standalone validation PASS',flush=True)
    comparison = compare(CONFIGS/'catalog.json', ROOT/'artifacts/metric_improvements/runs', DELIVERY/'comparison')
    preserved = json.loads((DELIVERY/'preserved_source_sha256.json').read_text())
    unchanged = all(sha256_file(ROOT/name)==expected for name,expected in preserved.items())
    if not unchanged: raise RuntimeError('An original notebook/config/protocol changed')
    write_json(DELIVERY/'validation_summary.json', {'status':'passed','client_date':'2026-10-17',
        'sampler_epochs_checked':120,'matched_loss_group_batches':True,'all_original_sources_unchanged':True,
        'original_sources_checked':len(preserved),'cpu_smoke':smoke_reports,
        'gpu_training_performed':False,'test_evaluated':False,
        'notebook_runs':{r['experiment_id']:r['run_status'] for r in comparison['rows']}})
    print('Delivery validation complete; no accuracy claim.',flush=True)


if __name__ == '__main__': main()
