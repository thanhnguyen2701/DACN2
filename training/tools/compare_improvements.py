"""Summarize only protocol-v2 runs using their declared validation metric."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tools.compare_experiments import summarize_run, read_json, CONTROL_KEYS, CONTROL_DEFAULTS


def standalone_test_issue(test, validation, row, expected_hashes):
    """Require test evidence from the selected weights and the locked protocol."""
    if test.get('split') != 'test':
        return 'standalone file is not a test evaluation'
    if test.get('checkpoint_epoch') != row['best_epoch']:
        return 'standalone test is not tied to selected epoch'
    if test.get('selection_metric') != row['selection_metric']:
        return 'standalone test selection metric differs'
    for field, config_key in [('gallery_manifest_sha256', 'test_gallery_manifest'),
                               ('probe_manifest_sha256', 'test_probe_manifest')]:
        expected = expected_hashes.get(config_key)
        if not expected or test.get(field) != expected:
            return 'standalone test manifest hash differs: ' + config_key
    if (validation.get('split') != 'validation' or validation.get('checkpoint_epoch') != row['best_epoch']
            or validation.get('selection_metric') != row['selection_metric']):
        return 'evaluate validation on the selected checkpoint before test'
    if not test.get('checkpoint_sha256') or test['checkpoint_sha256'] != validation.get('checkpoint_sha256'):
        return 'standalone validation and test use different checkpoint weights'
    return None


def compare(catalog_path, runs_root, output):
    catalog_path, runs_root, output = map(lambda p: Path(p).resolve(), (catalog_path, runs_root, output))
    catalog = read_json(catalog_path)
    runs = [summarize_run(entry, runs_root) for entry in catalog['experiments']]
    by_id = {run['row']['experiment_id']: run for run in runs}
    for entry, run in zip(catalog['experiments'], runs):
        row = run['row']
        row['purpose'] = entry['purpose']
        row['planned_changes'] = ', '.join(entry['planned_changes'])
        row['unexpected_control_changes'] = []
        if catalog.get('series') == 'metric_improvements':
            row['matched_batch_sequences'] = None
            row['metric_loss_weight'] = run['config'].get('metric_loss_weight')
        reference = by_id.get(entry['comparison_id'])
        if reference and run['history'] and reference['history']:
            differences = [key for key in CONTROL_KEYS if run['config'].get(key, CONTROL_DEFAULTS.get(key)) !=
                           reference['config'].get(key, CONTROL_DEFAULTS.get(key))]
            row['unexpected_control_changes'] = sorted(set(differences) - set(entry['planned_changes']))
            for key in ('train_manifest', 'validation_gallery_manifest', 'validation_probe_manifest'):
                if run['report'].get('manifest_sha256', {}).get(key) != reference['report'].get('manifest_sha256', {}).get(key):
                    row['unexpected_control_changes'].append('manifest hash: ' + key)
            if catalog.get('series') == 'metric_improvements':
                if (run['config'].get('loss_type') != reference['config'].get('loss_type')
                        and 'loss_type' not in entry['planned_changes']):
                    row['unexpected_control_changes'].append('loss_type')
                pairs = list(zip(run['history'], reference['history']))
                if all(a.get('batch_sequence_sha256') and b.get('batch_sequence_sha256') for a,b in pairs):
                    row['matched_batch_sequences'] = all(a['batch_sequence_sha256'] == b['batch_sequence_sha256'] for a,b in pairs)
                    if not row['matched_batch_sequences']:
                        row['unexpected_control_changes'].append('batch_sequence_sha256')
                else:
                    row['notes'] += '; batch sequence evidence missing'
        # Test is evaluated once outside the training loop. Only accept evidence
        # explicitly tied to the same best checkpoint epoch and selection rule.
        test = read_json(Path(row['run_dir']) / 'test_metrics.json')
        if test:
            validation = read_json(Path(row['run_dir']) / 'validation_metrics.json')
            issue = standalone_test_issue(test, validation, row, catalog.get('test_manifest_sha256', {}))
            if issue:
                row['notes'] += '; ' + issue + '; omitted'
            else:
                row['test_rank1'] = test['closed_set']['rank1']
                row['test_macro_rank1'] = test['closed_set'].get('macro_rank1')
                row['test_cross_day_rank1'] = test['cross_day_closed_set'].get('rank1')
                row['test_cross_day_macro_rank1'] = test['cross_day_closed_set'].get('macro_rank1')
    output.mkdir(parents=True, exist_ok=True)
    rows = [run['row'] for run in runs]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    result = {'protocol_version': 2, 'selection_metric': catalog['selection_metric'],
              'target_metric': catalog['target_metric'], 'target_value': catalog['target_value'],
              'rows': rows, 'notes': ['Scores are pending until measured; no projected gains.',
                 'Select by validation cross-day macro Rank-1, report micro target separately.',
                 'Compare each loss with its declared control; v1 runs are historical references.',
                 'Historical test identities were already observed during previous development.']}
    (output / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    run_names = ', '.join(entry['experiment_id'] for entry in catalog['experiments'])
    lines = ['# Protocol v2: ' + run_names, '', 'Checkpoint chọn bằng macro Rank-1 validation khác ngày. Mục tiêu micro Rank-1 khác ngày 95% được báo riêng.', '',
             '| Run | Trạng thái | Epoch chọn | Val khác ngày micro | Val khác ngày macro | Test khác ngày micro |',
             '|---|---|---:|---:|---:|---:|']
    for row in rows:
        score = lambda k: f"{row[k]:.2%}" if row.get(k) is not None else '—'
        lines.append(f"| {row['experiment_id']} | {row['run_status']} | {row['best_epoch'] or '—'} | {score('val_cross_day_rank1')} | {score('val_cross_day_macro_rank1')} | {score('test_cross_day_rank1')} |")
        if row['unexpected_control_changes']:
            lines.append('\nCảnh báo '+row['experiment_id']+': '+', '.join(row['unexpected_control_changes'])+'\n')
    (output / 'comparison.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--runs-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.catalog, args.runs_root, args.output)
    print(json.dumps({r['experiment_id']: r['run_status'] for r in result['rows']}, indent=2))


if __name__ == '__main__':
    main()
