"""Typed, unit-documented parameters and TOML loading."""
from dataclasses import dataclass
from pathlib import Path
import tomllib
import math

@dataclass(frozen=True)
class KineticsParameters:
    beta_i: tuple[float, ...]  # dimensionless effective delayed neutron fractions
    lambda_i_s: tuple[float, ...]  # precursor decay constants, 1/s
    prompt_generation_time_s: float  # prompt generation time, s
    initial_neutron_density: float = 1.0  # normalized to reference power

    def __post_init__(self):
        if len(self.beta_i) != 6 or len(self.lambda_i_s) != 6:
            raise ValueError("This baseline model requires exactly six precursor groups.")
        if any(b <= 0 for b in self.beta_i) or any(l <= 0 for l in self.lambda_i_s):
            raise ValueError("Group fractions and decay constants must be positive.")
        if self.prompt_generation_time_s <= 0 or self.initial_neutron_density <= 0:
            raise ValueError("Generation time and initial neutron density must be positive.")

    @property
    def beta_total(self) -> float:
        return sum(self.beta_i)

    @property
    def half_life_s(self) -> tuple[float, ...]:
        return tuple(math.log(2.0) / value for value in self.lambda_i_s)

@dataclass(frozen=True)
class ThermalParameters:
    reference_power_W: float  # W, n=1 corresponds to this power
    fuel_heat_capacity_J_K: float  # J/K
    coolant_heat_capacity_J_K: float  # J/K
    fuel_coolant_conductance_W_K: float  # W/K
    coolant_heat_removal_W_K: float  # W/K
    inlet_temperature_K: float  # K
    initial_fuel_temperature_K: float  # K
    initial_coolant_temperature_K: float  # K
    fuel_feedback_per_K: float  # reactivity change per K
    coolant_feedback_per_K: float  # reactivity change per K

    def __post_init__(self):
        positive = (self.reference_power_W, self.fuel_heat_capacity_J_K,
                    self.coolant_heat_capacity_J_K, self.fuel_coolant_conductance_W_K,
                    self.coolant_heat_removal_W_K)
        if any(value <= 0 for value in positive):
            raise ValueError("Power, heat capacities, and conductances must be positive.")
        if self.inlet_temperature_K <= 0:
            raise ValueError("Absolute inlet temperature must be positive in kelvin.")

@dataclass(frozen=True)
class ModelParameters:
    kinetics: KineticsParameters
    thermal: ThermalParameters


def load_parameters(path: str | Path) -> ModelParameters:
    """Load the explicit SI-unit TOML baseline and convert half-lives to lambdas."""
    with Path(path).open("rb") as stream:
        data = tomllib.load(stream)
    k, th = data["kinetics"], data["thermal"]
    half_lives = tuple(float(x) for x in k["half_life_s"])
    kinetics = KineticsParameters(
        beta_i=tuple(float(x) for x in k["beta_i"]),
        lambda_i_s=tuple(math.log(2.0) / value for value in half_lives),
        prompt_generation_time_s=float(k["prompt_generation_time_s"]),
        initial_neutron_density=float(k["initial_neutron_density"]),
    )
    thermal = ThermalParameters(**{key: float(value) for key, value in th.items()})
    return ModelParameters(kinetics=kinetics, thermal=thermal)
