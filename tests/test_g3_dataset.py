import unittest
from dataclasses import replace
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reactor_ml import load_parameters
from reactor_ml.dataset import DatasetSpec, load_dataset_spec, build_dataset

class G3DatasetChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=load_parameters(ROOT/'configs'/'baseline.toml')
        cls.default_spec=load_dataset_spec(ROOT/'configs'/'dataset.toml')
    def small_spec(self):
        return replace(self.default_spec,case_count=12,sample_count=7,end_time_s=0.1,
                       pulse_start_s=0.02,maximum_step_s=0.005)
    def test_case_split_has_no_trajectory_leakage(self):
        rows=build_dataset(self.model,self.small_spec())
        splits={}
        for row in rows: splits.setdefault(row['case_id'],set()).add(row['split'])
        self.assertEqual(len(splits),12)
        self.assertTrue(all(len(labels)==1 for labels in splits.values()))
        for name in ('train','validation','test'):
            self.assertTrue(any(labels=={name} for labels in splits.values()))
    def test_rows_match_case_count_times_sample_count_and_cover_ranges(self):
        spec=self.small_spec(); rows=build_dataset(self.model,spec)
        self.assertEqual(len(rows),spec.case_count*spec.sample_count)
        for row in rows:
            self.assertGreaterEqual(row['reactivity_amplitude'],spec.reactivity_amplitude_range[0])
            self.assertLessEqual(row['reactivity_amplitude'],spec.reactivity_amplitude_range[1])
            self.assertGreaterEqual(row['pulse_duration_s'],spec.pulse_duration_range_s[0])
            self.assertLessEqual(row['pulse_duration_s'],spec.pulse_duration_range_s[1])
            self.assertGreaterEqual(row['coolant_heat_removal_scale'],spec.coolant_heat_removal_scale_range[0])
            self.assertLessEqual(row['coolant_heat_removal_scale'],spec.coolant_heat_removal_scale_range[1])
            self.assertGreaterEqual(row['inlet_temperature_K'],spec.inlet_temperature_range_K[0])
            self.assertLessEqual(row['inlet_temperature_K'],spec.inlet_temperature_range_K[1])
    def test_seed_reproduces_case_inputs_and_trajectories(self):
        spec=self.small_spec()
        self.assertEqual(build_dataset(self.model,spec),build_dataset(self.model,spec))
    def test_invalid_split_fractions_are_rejected(self):
        with self.assertRaises(ValueError):
            replace(self.default_spec,train_fraction=0.8,validation_fraction=0.15,test_fraction=0.15)

if __name__=='__main__': unittest.main()
