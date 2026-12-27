"""Cross-day objectives, original-session coverage and resumable hybrid training."""
from __future__ import annotations

import copy
import csv
import io
import json
import math
from contextlib import redirect_stdout
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from faceid.losses import batch_hard_triplet_loss, supervised_contrastive_loss, hybrid_identity_loss
from faceid.models import build_model
from faceid.sampling import CoveragePairBatchSampler
from faceid.train import train, load_config
from faceid.evaluate import load_checkpoint
from faceid.metric_preflight import audit
from tests import test_metric_learning as legacy_fixture


class CrossDayLossTests(unittest.TestCase):
    def test_cross_day_supcon_neutral_same_day_and_analytical_value(self):
        vectors = torch.tensor([[1., .2], [.6, .8], [1., .1], [-1., .3]], requires_grad=True)
        labels = torch.tensor([0, 0, 0, 1])
        dates = torch.tensor([1, 2, 1, 1])
        mask = dates[:, None] != dates[None, :]
        actual, stats = supervised_contrastive_loss(vectors, labels, 1., positive_mask=mask)
        scores = F.normalize(vectors, dim=1) @ F.normalize(vectors, dim=1).T
        terms = []
        for i in range(3):
            positives = [j for j in range(4) if labels[j] == labels[i] and dates[j] != dates[i]]
            candidates = positives + [j for j in range(4) if labels[j] != labels[i]]
            terms.append(torch.logsumexp(scores[i, candidates], 0) - scores[i, positives].mean())
        torch.testing.assert_close(actual, torch.stack(terms).mean())
        self.assertEqual(stats['valid_anchor_count'], 3)
        self.assertEqual(stats['positive_pair_count'], 4)
        actual.backward()
        self.assertTrue(torch.isfinite(vectors.grad).all())

    def test_empty_pairs_are_differentiable_zero_and_legacy_still_raises(self):
        for fn in (batch_hard_triplet_loss, supervised_contrastive_loss):
            vectors = torch.eye(3, requires_grad=True)
            labels = torch.arange(3)
            with self.assertRaises(ValueError): fn(vectors, labels)
            loss, stats = fn(vectors, labels, allow_empty=True)
            self.assertEqual(float(loss.detach()), 0)
            self.assertEqual(stats['valid_anchor_count'], 0)
            loss.backward()
            torch.testing.assert_close(vectors.grad, torch.zeros_like(vectors))

    def test_singleton_keeps_classification_gradient_and_components_match(self):
        vectors = torch.tensor([[1., .2], [.6, .8], [-.2, 1.]], requires_grad=True)
        labels = torch.tensor([0, 0, 1])
        weights = torch.randn(2, 2, requires_grad=True)
        logits = vectors @ weights.T
        loss, stats = hybrid_identity_loss(vectors, labels, logits, metric_type='supcon', weight=.1)
        self.assertAlmostEqual(float(loss.detach()), stats['mean_classification_loss'] + stats['mean_weighted_metric_loss'], places=6)
        loss.backward()
        self.assertGreater(float(vectors.grad[2].norm()), 0)
        self.assertGreater(float(weights.grad.norm()), 0)
        self.assertEqual(stats['valid_anchor_count'], 2)

    def test_zero_weight_exact_classification_and_matched_initialization(self):
        logits = torch.randn(4, 3, requires_grad=True)
        vectors = torch.randn(4, 8, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 2])
        loss, _ = hybrid_identity_loss(vectors, labels, logits, metric_type='triplet', weight=0)
        self.assertTrue(torch.equal(loss, F.cross_entropy(logits, labels)))
        states = []
        for objective in ['arcface', 'arcface_triplet', 'arcface_supcon']:
            torch.manual_seed(17)
            model = build_model({'model':'tiny_conv','modality':'normal_albedo','embedding_dim':8,
                                 'pretrained':False,'loss_type':objective}, 3)
            states.append(copy.deepcopy(model.state_dict()))
        for state in states[1:]:
            self.assertEqual(state.keys(), states[0].keys())
            for key in state: torch.testing.assert_close(state[key], states[0][key], rtol=0, atol=0)


class CoverageSamplerTests(unittest.TestCase):
    @staticmethod
    def rows():
        return [{'id':str(i), 'session':str(j), 'capture_date':f'2020-01-0{j+1}'}
                for i in range(7) for j in range(2)] + [
                {'id':'single', 'session':'0', 'capture_date':'2020-01-01'}]

    def test_full_original_coverage_singletons_dates_and_reproducibility(self):
        rows = self.rows()
        sampler = CoveragePairBatchSampler(rows, 4, 2, None, 17)
        state = torch.get_rng_state().clone()
        batches = list(sampler)
        torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)
        self.assertEqual(batches, list(sampler))
        self.assertEqual(set(i for batch in batches for i in batch[:4]), set(range(len(rows))))
        for batch in batches:
            self.assertEqual(len(set(batch)), 8)
            coverage_ids = {rows[i]['id'] for i in batch[:4]}
            for a, b in (batch[4:6], batch[6:8]):
                self.assertEqual(rows[a]['id'], rows[b]['id'])
                self.assertNotIn(rows[a]['id'], coverage_ids)
                self.assertNotEqual(rows[a]['capture_date'], rows[b]['capture_date'])
        sampler.set_epoch(1)
        self.assertNotEqual(batches, list(sampler))
        restored = CoveragePairBatchSampler(rows, 4, 2, None, 17)
        restored.set_epoch(1)
        self.assertEqual(list(sampler), list(restored))

    def test_invalid_coverage_and_duplicate_sessions_fail(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, 'preserve full coverage'):
            CoveragePairBatchSampler(rows, 2, 1, 1, 0)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            CoveragePairBatchSampler(rows + [rows[0]], 2, 1, None, 0)
        with self.assertRaises(ValueError): CoveragePairBatchSampler(rows, True, 1, None, 0)


class HybridPipelineTests(legacy_fixture.MetricPipelineTests):
    # Reuse the real NPY fixture, without inheriting/re-running legacy test cases.
    test_matched_batches_no_fake_accuracy_and_exact_metric_resume = None
    test_metric_heads_and_initialization_match_arcface = None
    test_bad_sampler_config_rejected = None

    def setUp(self):
        super().setUp()
        normal = np.broadcast_to([.5,.5,1.], (8,8,3)).astype(np.float32).copy()
        np.save(self.root/'singleton_n.npy', normal)
        np.save(self.root/'singleton_a.npy', np.ones_like(normal)*.4)
        with (self.root/'train.csv').open('a', newline='', encoding='utf-8') as stream:
            csv.writer(stream).writerow(['9','2020-01-01',4,'singleton_n.npy','singleton_a.npy'])
        self.config.update(sampler_type='coverage_pairs', coverage_batch_size=2, pair_identities=1,
            batches_per_epoch=7, mixed_prefer_cross_day=True, metric_cross_day_only=True,
            metric_loss_weight=.1, monitor_test=False,
            selection_metric='validation.cross_day_closed_set.macro_rank1')

    def test_full_training_components_preflight_and_exact_resume(self):
        _, reference, _ = self.run_objective('arcface', 'reference')
        for objective in ['arcface_triplet', 'arcface_supcon']:
            report, whole, _ = self.run_objective(objective, objective)
            self.assertTrue(report['training_complete'])
            self.assertFalse(report['test_used'])
            self.assertEqual([r['batch_sequence_sha256'] for r in reference['history']],
                             [r['batch_sequence_sha256'] for r in whole['history']])
            for row in whole['history']:
                self.assertEqual(row['unique_train_sessions_seen'], 13)
                self.assertEqual(row['unique_train_identities_seen'], 5)
                self.assertIsNotNone(row['train_accuracy'])
                stats = row['objective_diagnostics']
                self.assertAlmostEqual(row['train_loss'], stats['mean_classification_loss'] + stats['mean_weighted_metric_loss'], places=5)
            self.run_objective(objective, objective+'_resume', stop_after_epochs=1)
            _, split, _ = self.run_objective(objective, objective+'_resume',
                resume=str(self.root/(objective+'_resume')/'last.pt'))
            for key in whole['model_state']:
                torch.testing.assert_close(whole['model_state'][key], split['model_state'][key], rtol=0, atol=0)
            checked = audit(self.root/(objective+'.json'), epochs=2, check_gradients=True)
            self.assertEqual(checked['status'], 'passed')
            self.assertEqual(checked['singleton_identities'], 1)

    def test_zero_weight_matches_arcface_training_and_resume_rejects_new_weight(self):
        _, reference, _ = self.run_objective('arcface', 'reference')
        self.config['metric_loss_weight'] = 0
        _, hybrid, _ = self.run_objective('arcface_supcon', 'zero')
        for key in reference['model_state']:
            torch.testing.assert_close(reference['model_state'][key], hybrid['model_state'][key], rtol=0, atol=0)
        changed = self.root/'changed.json'
        cfg = json.loads((self.root/'zero.json').read_text())
        cfg['metric_loss_weight'] = .1
        changed.write_text(json.dumps(cfg))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'Resume rejected'):
            train(changed, resume=str(self.root/'zero/last.pt'))


if __name__ == '__main__': unittest.main()
