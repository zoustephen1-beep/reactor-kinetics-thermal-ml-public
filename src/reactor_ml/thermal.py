"""Two-node fuel/coolant energy balances."""
from .parameters import ThermalParameters

def thermal_rhs(neutron_density: float, fuel_temperature_K: float,
                coolant_temperature_K: float, parameters: ThermalParameters) -> tuple[float, float]:
    """Return dTf/dt and dTc/dt in K/s for a normalized power n."""
    power_W = parameters.reference_power_W * neutron_density
    fuel_to_coolant_W = parameters.fuel_coolant_conductance_W_K * (fuel_temperature_K - coolant_temperature_K)
    coolant_removed_W = parameters.coolant_heat_removal_W_K * (coolant_temperature_K - parameters.inlet_temperature_K)
    d_fuel = (power_W - fuel_to_coolant_W) / parameters.fuel_heat_capacity_J_K
    d_coolant = (fuel_to_coolant_W - coolant_removed_W) / parameters.coolant_heat_capacity_J_K
    return d_fuel, d_coolant

def thermal_steady_temperatures(parameters: ThermalParameters) -> tuple[float, float]:
    """Return (Tf,Tc) that balance the two nodes at n=1."""
    power = parameters.reference_power_W
    tc = parameters.inlet_temperature_K + power / parameters.coolant_heat_removal_W_K
    tf = tc + power / parameters.fuel_coolant_conductance_W_K
    return tf, tc
