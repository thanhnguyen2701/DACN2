"""Audit full training coverage and genuine cross-day metric pairs before training."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from .data import FaceDataset, read_manifest, sha256_file
from .models import build_model
from .losses import batch_hard_triplet_loss, supervised_contrastive_loss
from .train import (load_config, make_training_loader, protocol_class_map,
                    batch_capture_dates, training_objective, seed_everything)


def gradient_check(config, rows, batch):
    """A small CPU model checks the actual objective, not ConvNeXt accuracy/VRAM."""
    seed_everything(config['seed'], 2)
    small = {**config, 'model': 'tiny_conv', 'pretrained': False, 'embedding_dim': 16}
    identities = {identity: i for i, identity in enumerate(sorted({r['id'] for r in rows}))}
    model = build_model(small, len(identities))
    channels = 6 if config['modality'] == 'normal_albedo' else 3
    inputs = torch.randn(len(batch), channels, 32, 32)
    labels = torch.tensor([identities[rows[i]['id']] for i in batch], dtype=torch.long)
    dates = batch_capture_dates(rows, batch, 'cpu')
    embeddings = model.embed(inputs)
    loss, _, diagnostics = training_objective(model, embeddings, labels, small, dates)
    component_gradients = {}
    if config['loss_type'].startswith('arcface_'):
        ce = torch.nn.functional.cross_entropy(model.classification_logits(embeddings, labels), labels)
        mask = (dates[:, None] != dates[None, :]) if config['metric_cross_day_only'] else None
        if config['loss_type'] == 'arcface_triplet':
            metric, _ = batch_hard_triplet_loss(embeddings, labels, config['triplet_margin'], positive_mask=mask, allow_empty=True)
        else:
            metric, _ = supervised_contrastive_loss(embeddings, labels, config['supcon_temperature'], positive_mask=mask, allow_empty=True)
        for name, component in [('classification', ce), ('metric', metric), ('weighted_metric', metric * config['metric_loss_weight'])]:
            gradient = torch.autograd.grad(component, embeddings, retain_graph=True)[0]
            if not bool(torch.isfinite(gradient).all()): raise FloatingPointError('Nonfinite component gradient')
            component_gradients[name] = float(gradient.norm())
    loss.backward()
    norms = {}
    for name, module in [('backbones', model.backbones), ('projection', model.projection), ('classifier', model.classifier)]:
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
            raise FloatingPointError(f'Missing/nonfinite {name} gradient')
        norms[name] = float(torch.stack([g.float().square().sum() for g in gradients]).sum().sqrt())
        if norms[name] == 0:
            raise RuntimeError(f'No {name} learning signal')
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite synthetic hybrid objective')
    if config['loss_type'].startswith('arcface_'):
        expected = diagnostics['mean_classification_loss'] + diagnostics['mean_weighted_metric_loss']
        if abs(float(loss.detach()) - expected) > 1e-4:
            raise RuntimeError('Hybrid total does not match its logged components')
    return {'pipeline_only': True, 'model': 'tiny_conv', 'device': 'cpu',
            'loss': float(loss.detach()), 'gradient_l2': norms, 'embedding_component_gradient_l2': component_gradients,
            'objective_diagnostics': diagnostics,
            'limitation': 'Synthetic CPU inputs; GPU profile and real-data one-epoch pilot remain required.'}


def audit(config_path, epochs=2, check_gradients=False):
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError('epochs must be positive')
    config = load_config(config_path)
    if config['sampler_type'] != 'coverage_pairs':
        raise ValueError('This preflight requires coverage_pairs')
    if config['monitor_test']:
        raise ValueError('Metric improvement tuning must leave test monitoring disabled')
    torch.set_num_threads(2)
    datasets = [FaceDataset(config[k], config['data_root'], config['image_size'], config['modality'])
                for k in ('train_manifest', 'validation_gallery_manifest', 'validation_probe_manifest')]
    class_map = protocol_class_map(*datasets)
    data = datasets[0]
    rows = data.rows
    dates = batch_capture_dates(rows, range(len(rows)), 'cpu')
    labels = torch.tensor([class_map[r['id']] for r in rows])
    by_id = Counter(r['id'] for r in rows)
    singleton_ids = {i for i, n in by_id.items() if n == 1}
    date_sets = {i: {r['capture_date'] for r in rows if r['id'] == i} for i in by_id}
    loader = make_training_loader(data, config, device='cpu')
    sampler = loader.batch_sampler
    epoch_reports, first_batch = [], None
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        seen, coverage_seen = set(), set()
        digest = hashlib.sha256()
        min_valid, min_negative = config['batch_size'], config['batch_size']
        cross_day_pairs = same_day_pairs = presentations = singleton_presentations = 0
        for batch in sampler:
            if first_batch is None:
                first_batch = batch
            if len(batch) != config['batch_size'] or len(set(batch)) != len(batch):
                raise RuntimeError('Invalid batch size or duplicated original session')
            seen.update(batch)
            coverage_seen.update(batch[:config['coverage_batch_size']])
            digest.update((json.dumps(batch, separators=(',', ':')) + '\n').encode())
            b_labels, b_dates = labels[batch], dates[batch]
            same = b_labels[:, None] == b_labels[None, :]
            positives = same & (b_dates[:, None] != b_dates[None, :])
            negatives = ~same
            valid = positives.any(1) & negatives.any(1)
            min_valid = min(min_valid, int(valid.sum()))
            min_negative = min(min_negative, int(negatives.sum(1).min()))
            for offset in range(config['coverage_batch_size'], len(batch), 2):
                a, b = batch[offset:offset + 2]
                if rows[a]['id'] != rows[b]['id']:
                    raise RuntimeError('Metric pair has different identities')
                if rows[a]['capture_date'] != rows[b]['capture_date']:
                    cross_day_pairs += 1
                else:
                    same_day_pairs += 1
            presentations += len(batch)
            singleton_presentations += sum(rows[i]['id'] in singleton_ids for i in batch)
        if len(seen) != len(rows) or len(coverage_seen) != len(rows):
            raise RuntimeError('Training coverage is incomplete')
        if config['metric_cross_day_only'] and (min_valid < 2 or same_day_pairs):
            raise ValueError('Cross-day-only experiment needs genuine different-day pairs in EVERY batch')
        epoch_reports.append({'epoch': epoch + 1, 'batches': len(sampler),
            'batch_sequence_sha256': digest.hexdigest(), 'unique_original_sessions': len(seen),
            'coverage_original_sessions': len(coverage_seen), 'coverage_fraction': len(coverage_seen) / len(rows),
            'unique_identities': len({rows[i]['id'] for i in seen}), 'sample_presentations': presentations,
            'singleton_presentations': singleton_presentations,
            'singleton_presentation_fraction': singleton_presentations / presentations,
            'cross_day_appended_pairs': cross_day_pairs, 'same_day_appended_pairs': same_day_pairs,
            'minimum_cross_day_valid_anchors_per_batch': min_valid, 'minimum_negatives_per_anchor': min_negative})
    result = {'status': 'passed', 'config_sha256': sha256_file(config_path),
        'experiment_id': config.get('experiment_id'), 'loss_type': config['loss_type'],
        'train_sessions': len(rows), 'train_identities': len(by_id), 'singleton_identities': len(singleton_ids),
        'multisession_identities': sum(n >= 2 for n in by_id.values()),
        'multiday_identities': sum(len(days) >= 2 for days in date_sets.values()),
        'test_evaluated': False, 'epochs_checked': epoch_reports,
        'train_manifest_sha256': sha256_file(config['train_manifest']),
        'validation_gallery_sha256': sha256_file(config['validation_gallery_manifest']),
        'validation_probe_sha256': sha256_file(config['validation_probe_manifest'])}
    if check_gradients:
        result['gradient_check'] = gradient_check(config, rows, first_batch)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--check-gradients', action='store_true')
    args = parser.parse_args()
    result = audit(args.config, args.epochs, args.check_gradients)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
