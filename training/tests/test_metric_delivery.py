"""Self-contained metric notebooks must retain frozen protocols and preflight gates."""
import base64
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import nbformat

from tools import build_metric_improvement_notebooks as builder
from faceid.train import load_config


class MetricDeliveryTests(unittest.TestCase):
    def test_runtime_matches_sources_and_every_training_notebook_is_gated(self):
        bundle = builder.build_bundle()
        payload = base64.b64decode(bundle['payload_b64'])
        self.assertEqual(hashlib.sha256(payload).hexdigest(), bundle['sha256'])
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for name in archive.namelist():
                self.assertEqual(archive.read(name), (builder.ROOT/name).read_bytes())
        catalog = json.loads((builder.CONFIGS/'catalog.json').read_text(encoding='utf-8'))
        for entry in catalog['experiments']:
            cfg = load_config(builder.CONFIGS/entry['config'])
            self.assertFalse(cfg['monitor_test'])
            self.assertEqual(cfg['batch_size'], cfg['coverage_batch_size'] + 2*cfg['pair_identities'])
            nb = builder.training_notebook(entry, bundle)
            sources = [c.source for c in nb.cells if c.cell_type == 'code']
            check_index = next(i for i,s in enumerate(sources) if '-m' in s and 'faceid.metric_preflight' in s)
            train_index = next(i for i,s in enumerate(sources) if 'faceid.train' in s)
            self.assertLess(check_index, train_index)
            self.assertIn('config_sha256', sources[train_index])
            self.assertIn('EVALUATE_TEST = False', sources[0])
            for cell in nb.cells:
                if cell.cell_type == 'code': compile(cell.source, entry['notebook'], 'exec')

    def test_preflight_gate_rejects_changed_config_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = root/'config.json'
            cfg.write_text('{}')
            manifest = root/'train.csv'
            manifest.write_text('original')
            sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            state = {'RUN_ROOT':root,'CONFIG_PATH':cfg,'config':dict.fromkeys(
                ['train_manifest','validation_gallery_manifest','validation_probe_manifest'],str(manifest)),
                'sha256':sha,'json':json}
            report = {'status':'passed','config_sha256':sha(cfg),'train_manifest_sha256':sha(manifest),
                      'validation_gallery_sha256':sha(manifest),'validation_probe_sha256':sha(manifest)}
            (root/'preflight.json').write_text(json.dumps(report))
            exec(builder.GUARD, state)
            cfg.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'exact configuration'): exec(builder.GUARD, state)
            cfg.write_text('{}')
            manifest.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Manifest changed'): exec(builder.GUARD, state)

    def test_builder_refuses_to_overwrite_executed_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('1', execution_count=1)])
            path = root/'executed.ipynb'
            nbformat.write(nb, path)
            before = path.read_bytes()
            with mock.patch.object(builder,'NOTEBOOKS',root), mock.patch('sys.argv',['builder','--overwrite-unexecuted']):
                with self.assertRaisesRegex(FileExistsError,'Preserve executed'): builder.main()
            self.assertEqual(before,path.read_bytes())

    def test_validation_notebook_runs_without_a_gpu_and_audits_all_controls(self):
        catalog = json.loads((builder.CONFIGS/'catalog.json').read_text(encoding='utf-8'))
        nb = builder.validation_notebook(catalog, builder.build_bundle())
        self.assertNotIn('accelerator', nb.metadata)
        self.assertNotIn('raise RuntimeError', nb.cells[3].source)
        self.assertIn("'20'", nb.cells[-1].source)
        self.assertIn("('M0','M1','M2')", nb.cells[-1].source)
        for cell in nb.cells:
            if cell.cell_type == 'code': compile(cell.source,'validation_notebook','exec')

    def test_plotting_after_restart_loads_saved_macro_metric_without_config_global(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        metric = 'validation.cross_day_closed_set.macro_rank1'
        history = []
        for epoch, micro, macro in [(1, .95, .8), (2, .9, .91)]:
            scores = {'rank1':micro, 'macro_rank1':macro}
            history.append({'epoch':epoch, 'train_loss':1./epoch,
                'validation':{'loss':2./epoch, 'closed_set':scores, 'cross_day_closed_set':scores}})
        for name in ['resolved_config.json','runtime_config.json','run_report.json']:
            with self.subTest(saved=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                config = {'selection_metric':metric}
                (root/name).write_text(json.dumps({'config':config} if name=='run_report.json' else config))
                (root/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in history))
                state = {'RUN_ROOT':root}
                with redirect_stdout(io.StringIO()), mock.patch.object(plt,'show'):
                    exec(compile(builder.plotting_cell(),'restart_plot_cell','exec'),state)
                self.assertNotIn('config',state)
                self.assertEqual(state['best']['epoch'],2)
                self.assertTrue((root/'learning_curves.png').is_file())
                self.assertTrue((root/'learning_curves.pdf').is_file())
                self.assertTrue((root/'loss_components.png').is_file())
                plt.close('all')


if __name__ == '__main__': unittest.main()
