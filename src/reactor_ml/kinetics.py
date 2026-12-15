"""Six-group point-kinetics equations in normalized neutron-density form."""
from collections.abc import Sequence
from .parameters import KineticsParameters

STATE_SIZE = 7  # n followed by C_1 ... C_6; all state values are dimensionless here.

def steady_precursors(n: float, parameters: KineticsParameters) -> tuple[float, ...]:
    """Return C_i = beta_i*n/(Lambda*lambda_i), steady for rho=0."""
    lam = parameters.prompt_generation_time_s
    return tuple(beta * n / (lam * decay) for beta, decay in zip(parameters.beta_i, parameters.lambda_i_s))

def initial_kinetics_state(parameters: KineticsParameters) -> tuple[float, ...]:
    n0 = parameters.initial_neutron_density
    return (n0, *steady_precursors(n0, parameters))

def point_kinetics_rhs(
    state: Sequence[float],
    parameters: KineticsParameters,
    reactivity: float = 0.0,
) -> tuple[float, ...]:
    """Evaluate dn/dt and six dC_i/dt values; reactivity is dimensionless Delta-k/k."""
    if len(state) != STATE_SIZE:
        raise ValueError(f"Expected {STATE_SIZE} kinetic state values, got {len(state)}.")
    n = float(state[0])
    precursors = state[1:]
    beta_total = parameters.beta_total
    generation_time = parameters.prompt_generation_time_s
    dn = ((reactivity - beta_total) / generation_time) * n
    dn += sum(lam * ci for lam, ci in zip(parameters.lambda_i_s, precursors))
    dc = tuple(
        beta / generation_time * n - lam * ci
        for beta, lam, ci in zip(parameters.beta_i, parameters.lambda_i_s, precursors)
    )
    return (dn, *dc)
