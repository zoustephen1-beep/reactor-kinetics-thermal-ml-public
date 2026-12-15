import unittest
from pathlib import Path
from unittest.mock import mock_open, patch
import tomllib

import numpy as np

from reactor_ml.audit import case_keys
from reactor_ml.dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from reactor_ml.evaluation import scores
from reactor_ml.surrogate import fit, initial, matrix, predict, split_data

ROOT = Path(__file__).resolve().parents[1]


class SurrogateChecks(unittest.TestCase):
    def setUp(self):
        self.rows = []
        splits = ('train', 'validation', 'test')
        for i, split in enumerate(splits):
            for t in range(4):
                row = dict.fromkeys(FEATURE_COLUMNS, 1.)
                row.update(case_id=split, split=split, time_s=t, random_seed=5,
                           reactivity_amplitude=i, neutron_density=1+t*.001,
                           fuel_temperature_K=1+t*.0001, coolant_temperature_K=1+t*.00001)
                self.rows.append(row)
        self.meta = dict(feature_columns=FEATURE_COLUMNS, target_columns=TARGET_COLUMNS,
                         row_count=len(self.rows), random_seed=5, split_row_counts=dict.fromkeys(splits, 4),
                         split_case_ids={s: [s] for s in splits})

    def test_case_leakage_rejected(self):
        self.rows[0]['split'] = 'validation'
        with self.assertRaisesRegex(ValueError, 'leakage'):
            split_data(self.rows, self.meta)

    def test_duplicate_times_rejected(self):
        self.rows[1]['time_s'] = 0
        with self.assertRaisesRegex(ValueError, 'Duplicate sample'):
            split_data(self.rows, self.meta)

    def test_seed_mismatch_rejected(self):
        self.rows[0]['random_seed'] = 4
        with self.assertRaisesRegex(ValueError, 'Seed mismatch'):
            split_data(self.rows, self.meta)

    def test_case_comparison_uses_parameters(self):
        renamed = [dict(r, case_id='new-'+r['case_id']) for r in self.rows]
        self.assertEqual(case_keys(self.rows), case_keys(renamed))
        with self.assertRaisesRegex(ValueError, 'Duplicate case'):
            case_keys(self.rows + renamed)

    def test_metrics_by_hand(self):
        y = np.array([[0., 0., 0.], [2., 2., 2.]])
        score = scores(y, y/2)['neutron_density']
        self.assertAlmostEqual(score['rmse'], np.sqrt(.5))
        self.assertEqual((score['mae'], score['max_abs_error'], score['r2']), (.5, 1., .5))

    def test_checkpoint_and_inference_without_targets(self):
        cfg = tomllib.loads((ROOT/'configs/training.toml').read_text(encoding='utf-8'))['training']
        cfg.update(max_epochs=5, patience=1, minimum_validation_improvement=100., batch_size=4)
        groups = split_data(self.rows, self.meta)
        test = groups.pop('test')
        with patch.object(Path, 'open', mock_open()):
            bundle, history, info = fit(groups, cfg, ROOT)
        self.assertEqual(info['stop_reason'], 'early_stopping')
        self.assertEqual(len(history), 2)
        self.assertEqual(bundle['best_epoch'], min(history, key=lambda h: h['validation_rmse_scaled'])['epoch'])
        np.testing.assert_allclose(bundle['feature_scaler'].mean_, matrix(groups['train'], FEATURE_COLUMNS).mean(0))
        delta = matrix(groups['train'], TARGET_COLUMNS) - initial(groups['train'])
        np.testing.assert_allclose(bundle['target_scaler'].mean_, delta.mean(0))
        inputs = [{k: row[k] for k in FEATURE_COLUMNS} for row in test]
        np.testing.assert_array_equal(predict(bundle, inputs), predict(bundle, test))
