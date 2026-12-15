import math
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reactor_ml import load_parameters, initial_state, coupled_rhs, simulate
from reactor_ml.kinetics import point_kinetics_rhs, steady_precursors
from reactor_ml.thermal import thermal_rhs, thermal_steady_temperatures

class G1PointKineticsChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model=load_parameters(ROOT/'configs'/'baseline.toml')
    def test_six_group_parameters_and_steady_precursors(self):
        k=self.model.kinetics
        self.assertEqual(len(k.beta_i),6); self.assertEqual(len(k.lambda_i_s),6)
        self.assertAlmostEqual(k.beta_total,0.00649,places=7)
        self.assertTrue(all(x>0 for x in k.lambda_i_s))
        self.assertEqual(steady_precursors(1.0,k),initial_state(self.model) [1:7])
    def test_zero_reactivity_is_kinetics_steady_state(self):
        state=initial_state(self.model)
        derivative=point_kinetics_rhs(state[:7],self.model.kinetics,0.0)
        for value in derivative: self.assertAlmostEqual(value,0.0,delta=1e-10)
    def test_zero_reactivity_coupled_state_has_zero_drift(self):
        derivative=coupled_rhs(0.0,initial_state(self.model),self.model,0.0)
        for value in derivative: self.assertAlmostEqual(value,0.0,delta=1e-10)

class G2ThermalFeedbackChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model=load_parameters(ROOT/'configs'/'baseline.toml')
    def test_thermal_equilibrium_balances_both_nodes(self):
        th=self.model.thermal; tf,tc=thermal_steady_temperatures(th)
        self.assertAlmostEqual(tf,th.initial_fuel_temperature_K)
        self.assertAlmostEqual(tc,th.initial_coolant_temperature_K)
        df,dc=thermal_rhs(1.0,tf,tc,th)
        self.assertAlmostEqual(df,0.0,delta=1e-12); self.assertAlmostEqual(dc,0.0,delta=1e-12)
    def test_disabling_feedback_matches_uncoupled_point_kinetics(self):
        state=list(initial_state(self.model)); state[0]=1.03; state[7]+=8.0
        external=1.0e-4
        coupled=coupled_rhs(0.2,state,self.model,external,feedback_enabled=False)
        baseline=point_kinetics_rhs(state[:7],self.model.kinetics,external)
        for actual,expected in zip(coupled[:7],baseline): self.assertEqual(actual,expected)
    def test_temperature_feedback_changes_only_reactivity_coupling(self):
        state=list(initial_state(self.model)); state[7]+=10.0
        off=coupled_rhs(0.0,state,self.model,0.0,feedback_enabled=False)
        on=coupled_rhs(0.0,state,self.model,0.0,feedback_enabled=True)
        self.assertNotEqual(on[0],off[0])
        self.assertEqual(on[7:],off[7:])
    def test_stiff_baseline_integrates_and_remains_steady(self):
        result=simulate(self.model,0.0,0.05,11,maximum_step_s=0.005)
        self.assertEqual(result.state.shape,(11,9))
        for row in result.state:
            self.assertAlmostEqual(row[0],1.0,delta=1e-8)
            self.assertAlmostEqual(row[7],self.model.thermal.initial_fuel_temperature_K,delta=1e-6)
            self.assertAlmostEqual(row[8],self.model.thermal.initial_coolant_temperature_K,delta=1e-6)
    def test_reactivity_step_produces_finite_power_response(self):
        rho=lambda t: 0.0 if t<0.01 else 1.0e-4
        result=simulate(self.model,0.0,0.1,31,external_reactivity=rho,maximum_step_s=0.001)
        self.assertTrue(all(math.isfinite(float(x)) for x in result.state.flat))
        self.assertGreater(result.state[-1,0],result.state[0,0])

if __name__=='__main__': unittest.main()
