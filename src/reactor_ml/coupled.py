"""Coupled point kinetics and lumped thermal feedback integration."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from .kinetics import STATE_SIZE, initial_kinetics_state, point_kinetics_rhs
from .parameters import ModelParameters
from .thermal import thermal_rhs, thermal_steady_temperatures

FULL_STATE_SIZE = 9  # n, six precursors, Tf [K], Tc [K]
ReactivityInput = float | Callable[[float], float]

def initial_state(parameters: ModelParameters, *, thermal_equilibrium: bool = True) -> tuple[float, ...]:
    """Create a rho=0 steady state; alternatively use the configured thermal temperatures."""
    kinetic = initial_kinetics_state(parameters.kinetics)
    if thermal_equilibrium:
        tf, tc = thermal_steady_temperatures(parameters.thermal)
    else:
        tf, tc = (parameters.thermal.initial_fuel_temperature_K,
                  parameters.thermal.initial_coolant_temperature_K)
    return (*kinetic, tf, tc)

def coupled_rhs(time_s: float, state: Sequence[float], parameters: ModelParameters,
                external_reactivity: ReactivityInput = 0.0,
                *, feedback_enabled: bool = True) -> tuple[float, ...]:
    """Evaluate the 9-state ODE; disabling feedback leaves the kinetics block uncoupled."""
    if len(state) != FULL_STATE_SIZE:
        raise ValueError(f"Expected {FULL_STATE_SIZE} coupled state values, got {len(state)}.")
    n, *rest = map(float, state)
    precursors, tf, tc = rest[:6], rest[6], rest[7]
    rho_ext = external_reactivity(time_s) if callable(external_reactivity) else float(external_reactivity)
    rho = rho_ext
    if feedback_enabled:
        th = parameters.thermal
        tf0, tc0 = thermal_steady_temperatures(th)
        rho += th.fuel_feedback_per_K * (tf - tf0)
        rho += th.coolant_feedback_per_K * (tc - tc0)
    kinetic_derivatives = point_kinetics_rhs((n, *precursors), parameters.kinetics, rho)
    thermal_derivatives = thermal_rhs(n, tf, tc, parameters.thermal)
    return (*kinetic_derivatives, *thermal_derivatives)

@dataclass(frozen=True)
class SimulationResult:
    time_s: np.ndarray
    state: np.ndarray  # rows correspond to time; columns n,C1..C6,Tf,Tc
    solver_message: str

def simulate(parameters: ModelParameters, start_time_s: float, end_time_s: float,
             sample_count: int = 401, *, external_reactivity: ReactivityInput = 0.0,
             feedback_enabled: bool = True, solver: str = "Radau",
             relative_tolerance: float = 1e-8, absolute_tolerance: float = 1e-10,
             maximum_step_s: float = 0.01) -> SimulationResult:
    """Integrate a scenario with SciPy solve_ivp and return sampled SI-unit states."""
    if end_time_s <= start_time_s or sample_count < 2:
        raise ValueError("Require end_time > start_time and sample_count >= 2.")
    y0 = np.asarray(initial_state(parameters), dtype=float)
    times = np.linspace(start_time_s, end_time_s, sample_count)
    result = solve_ivp(
        lambda t, y: coupled_rhs(t, y, parameters, external_reactivity,
                                 feedback_enabled=feedback_enabled),
        (start_time_s, end_time_s), y0, method=solver, t_eval=times,
        rtol=relative_tolerance, atol=absolute_tolerance, max_step=maximum_step_s,
    )
    if not result.success:
        raise RuntimeError(f"ODE integration failed: {result.message}")
    return SimulationResult(result.t, result.y.T, result.message)
