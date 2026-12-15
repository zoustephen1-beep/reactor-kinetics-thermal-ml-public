"""Reproducible, case-level dataset generation for the G1/G2 model."""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
from collections.abc import Mapping
import hashlib
import json
import math
import tomllib
from datetime import datetime, timezone
import numpy as np
from scipy.integrate import solve_ivp
from .coupled import FULL_STATE_SIZE, coupled_rhs, initial_state
from .parameters import ModelParameters, load_parameters
from .thermal import thermal_steady_temperatures

FEATURE_COLUMNS = (
    "reactivity_amplitude", "pulse_start_s", "pulse_duration_s",
    "coolant_heat_removal_scale", "coolant_heat_removal_W_K",
    "inlet_temperature_K", "initial_fuel_temperature_K",
    "initial_coolant_temperature_K", "time_s",
)
TARGET_COLUMNS = ("neutron_density", "fuel_temperature_K", "coolant_temperature_K")
STATE_COLUMNS = ("neutron_density", "precursor_C1", "precursor_C2", "precursor_C3",
                 "precursor_C4", "precursor_C5", "precursor_C6",
                 "fuel_temperature_K", "coolant_temperature_K")
CSV_COLUMNS = ("case_id", "split", "random_seed", *FEATURE_COLUMNS, *TARGET_COLUMNS,
               *STATE_COLUMNS[1:7])

@dataclass(frozen=True)
class DatasetSpec:
    case_count: int
    random_seed: int
    train_fraction: float
    validation_fraction: float
    test_fraction: float
    start_time_s: float
    end_time_s: float
    sample_count: int
    pulse_start_s: float
    solver: str
    relative_tolerance: float
    absolute_tolerance: float
    maximum_step_s: float
    reactivity_amplitude_range: tuple[float, float]
    pulse_duration_range_s: tuple[float, float]
    coolant_heat_removal_scale_range: tuple[float, float]
    inlet_temperature_range_K: tuple[float, float]

    def __post_init__(self):
        if self.case_count < 3:
            raise ValueError("case_count must be at least 3 to populate all splits.")
        if self.sample_count < 2 or self.end_time_s <= self.start_time_s:
            raise ValueError("Require sample_count >= 2 and end_time > start_time.")
        fractions=(self.train_fraction,self.validation_fraction,self.test_fraction)
        if any(x <= 0 for x in fractions) or not math.isclose(sum(fractions),1.0,abs_tol=1e-9):
            raise ValueError("Train, validation, and test fractions must be positive and sum to 1.")
        if not (self.start_time_s <= self.pulse_start_s < self.end_time_s):
            raise ValueError("pulse_start_s must lie within the simulation interval.")
        for name, limits in (("reactivity",self.reactivity_amplitude_range),
                             ("pulse duration",self.pulse_duration_range_s),
                             ("coolant scale",self.coolant_heat_removal_scale_range),
                             ("inlet temperature",self.inlet_temperature_range_K)):
            if len(limits)!=2 or limits[0] >= limits[1]:
                raise ValueError(f"Invalid {name} sampling range: {limits}")
        if self.pulse_duration_range_s[0] <= 0:
            raise ValueError("Pulse duration range must be positive.")
        if self.coolant_heat_removal_scale_range[0] <= 0:
            raise ValueError("Coolant heat-removal scale must be positive.")


def load_dataset_spec(path: str | Path) -> DatasetSpec:
    with Path(path).open("rb") as stream:
        data=tomllib.load(stream)
    ds=data["dataset"]; ranges=data["parameter_ranges"]
    return DatasetSpec(
        case_count=int(ds["case_count"]), random_seed=int(ds["random_seed"]),
        train_fraction=float(ds["train_fraction"]), validation_fraction=float(ds["validation_fraction"]),
        test_fraction=float(ds["test_fraction"]), start_time_s=float(ds["start_time_s"]),
        end_time_s=float(ds["end_time_s"]), sample_count=int(ds["sample_count"]),
        pulse_start_s=float(ds["pulse_start_s"]), solver=str(ds["solver"]),
        relative_tolerance=float(ds["relative_tolerance"]), absolute_tolerance=float(ds["absolute_tolerance"]),
        maximum_step_s=float(ds["maximum_step_s"]),
        reactivity_amplitude_range=tuple(map(float,ranges["reactivity_amplitude"])),
        pulse_duration_range_s=tuple(map(float,ranges["pulse_duration_s"])),
        coolant_heat_removal_scale_range=tuple(map(float,ranges["coolant_heat_removal_scale"])),
        inlet_temperature_range_K=tuple(map(float,ranges["inlet_temperature_K"])),
    )


def _split_case_ids(spec: DatasetSpec) -> dict[str,str]:
    """Shuffle and assign whole case IDs; no trajectory can cross a split."""
    raw=np.array([spec.train_fraction,spec.validation_fraction,spec.test_fraction])*spec.case_count
    counts=np.floor(raw).astype(int)
    for i in np.argsort(-(raw-counts))[:spec.case_count-int(counts.sum())]: counts[i]+=1
    if np.any(counts==0): raise ValueError("Each split must contain at least one case; increase case_count.")
    names=("train","validation","test")
    order=np.random.default_rng(spec.random_seed).permutation(spec.case_count)
    result={}
    offset=0
    for name,count in zip(names,counts):
        for case_index in order[offset:offset+count]: result[f"case-{case_index:05d}"]=name
        offset+=count
    return result


def _draw_cases(spec: DatasetSpec) -> list[dict[str,float|str]]:
    rng=np.random.default_rng(spec.random_seed)
    splits=_split_case_ids(spec)
    # Draw in numeric case order so seed changes affect values and split assignment deterministically.
    cases=[]
    for i in range(spec.case_count):
        case_id=f"case-{i:05d}"
        cases.append({
            "case_id":case_id, "split":splits[case_id],
            "reactivity_amplitude":float(rng.uniform(*spec.reactivity_amplitude_range)),
            "pulse_start_s":spec.pulse_start_s,
            "pulse_duration_s":float(rng.uniform(*spec.pulse_duration_range_s)),
            "coolant_heat_removal_scale":float(rng.uniform(*spec.coolant_heat_removal_scale_range)),
            "inlet_temperature_K":float(rng.uniform(*spec.inlet_temperature_range_K)),
        })
    return cases


def _integrate_case(base: ModelParameters, case: Mapping[str,float|str], spec: DatasetSpec) -> tuple[np.ndarray,np.ndarray,ModelParameters]:
    scale=float(case["coolant_heat_removal_scale"])
    inlet=float(case["inlet_temperature_K"])
    thermal=replace(base.thermal,
                    coolant_heat_removal_W_K=base.thermal.coolant_heat_removal_W_K*scale,
                    inlet_temperature_K=inlet)
    model=ModelParameters(base.kinetics,thermal)
    tf0,tc0=thermal_steady_temperatures(thermal)
    y=initial_state(model)
    times=np.linspace(spec.start_time_s,spec.end_time_s,spec.sample_count)
    start=float(case["pulse_start_s"]); stop=start+float(case["pulse_duration_s"])
    if stop >= spec.end_time_s:
        raise ValueError("Pulse must end before the simulation horizon to include post-pulse response.")
    amp=float(case["reactivity_amplitude"])
    segments=((spec.start_time_s,start,0.0),(start,stop,amp),(stop,spec.end_time_s,0.0))
    states=np.full((spec.sample_count,FULL_STATE_SIZE),np.nan,dtype=float)
    for left,right,rho in segments:
        if right<=left: continue
        result=solve_ivp(
            lambda t,state: coupled_rhs(t,state,model,rho,feedback_enabled=True),
            (left,right),y,method=spec.solver,rtol=spec.relative_tolerance,
            atol=spec.absolute_tolerance,max_step=spec.maximum_step_s,dense_output=True,
        )
        if not result.success or result.sol is None:
            raise RuntimeError(f"Integration failed for {case['case_id']} on [{left}, {right}]: {result.message}")
        mask=(times>=left)&(times<=right)
        states[mask]=result.sol(times[mask]).T
        y=result.y[:,-1]
    if not np.isfinite(states).all(): raise RuntimeError(f"Missing trajectory samples for {case['case_id']}.")
    return times,states,model


def build_dataset(base: ModelParameters, spec: DatasetSpec) -> list[dict[str,object]]:
    """Return deterministic row records with a case-level train/validation/test split."""
    rows=[]
    for case in _draw_cases(spec):
        times,states,model=_integrate_case(base,case,spec)
        tf0,tc0=thermal_steady_temperatures(model.thermal)
        for t,state in zip(times,states):
            row={
                **case,"random_seed":spec.random_seed,"coolant_heat_removal_W_K":model.thermal.coolant_heat_removal_W_K,
                "initial_fuel_temperature_K":tf0,"initial_coolant_temperature_K":tc0,"time_s":float(t),
                "neutron_density":float(state[0]),
                "fuel_temperature_K":float(state[7]),"coolant_temperature_K":float(state[8]),
            }
            for j in range(6): row[f"precursor_C{j+1}"]=float(state[j+1])
            rows.append(row)
    return rows


def write_dataset(rows: list[dict[str,object]], csv_path: str|Path, metadata_path: str|Path,
                  base_config_path: str|Path, dataset_config_path: str|Path,
                  base: ModelParameters, spec: DatasetSpec) -> dict[str,object]:
    csv_path=Path(csv_path); metadata_path=Path(metadata_path)
    csv_path.parent.mkdir(parents=True,exist_ok=True); metadata_path.parent.mkdir(parents=True,exist_ok=True)
    with csv_path.open("w",newline="",encoding="utf-8") as stream:
        import csv
        writer=csv.DictWriter(stream,fieldnames=CSV_COLUMNS,extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key:(format(value,".12g") if isinstance(value,float) else value) for key,value in row.items()})
    split_cases={split:sorted({str(r["case_id"]) for r in rows if r["split"]==split})
                 for split in ("train","validation","test")}
    metadata={
        "schema_version":"1.0","generated_utc":datetime.now(timezone.utc).isoformat(),
        "random_seed":spec.random_seed,"sampling":"independent uniform sampling at case level",
        "split_policy":"whole trajectories assigned to one split before row expansion",
        "case_count":spec.case_count,"row_count":len(rows),
        "split_case_counts":{k:len(v) for k,v in split_cases.items()},
        "split_row_counts":{k:sum(r["split"]==k for r in rows) for k in split_cases},
        "split_case_ids":split_cases,
        "sampling_ranges":{
            "reactivity_amplitude_delta_k_over_k":list(spec.reactivity_amplitude_range),
            "pulse_duration_s":list(spec.pulse_duration_range_s),
            "coolant_heat_removal_scale":list(spec.coolant_heat_removal_scale_range),
            "inlet_temperature_K":list(spec.inlet_temperature_range_K),
        },
        "fixed_conditions":{"pulse_start_s":spec.pulse_start_s,
            "reference_power_W":base.thermal.reference_power_W,
            "feedback_coefficients_per_K":{"fuel":base.thermal.fuel_feedback_per_K,
                                         "coolant":base.thermal.coolant_feedback_per_K}},
        "simulation":{"start_time_s":spec.start_time_s,"end_time_s":spec.end_time_s,
            "sample_count_per_case":spec.sample_count,"solver":spec.solver,
            "rtol":spec.relative_tolerance,"atol":spec.absolute_tolerance,
            "maximum_step_s":spec.maximum_step_s},
        "feature_columns":list(FEATURE_COLUMNS),"target_columns":list(TARGET_COLUMNS),
        "auxiliary_state_columns":list(STATE_COLUMNS[1:7]),
        "units":{"reactivity_amplitude":"dimensionless Delta-k/k","pulse_start_s":"s",
            "pulse_duration_s":"s","coolant_heat_removal_scale":"dimensionless multiplier",
            "coolant_heat_removal_W_K":"W/K","inlet_temperature_K":"K",
            "initial_fuel_temperature_K":"K","initial_coolant_temperature_K":"K",
            "time_s":"s","neutron_density":"dimensionless normalized to n0=1",
            "precursor_Ci":"dimensionless under the stated point-kinetics normalization",
            "fuel_temperature_K":"K","coolant_temperature_K":"K"},
        "parameters":{"delayed_fraction_total":base.kinetics.beta_total,
            "delayed_group_fractions":list(base.kinetics.beta_i),
            "decay_constants_per_s":list(base.kinetics.lambda_i_s),
            "prompt_generation_time_s":base.kinetics.prompt_generation_time_s,
            "base_coolant_heat_removal_W_K":base.thermal.coolant_heat_removal_W_K},
        "config_sha256":{"base":hashlib.sha256(Path(base_config_path).read_bytes()).hexdigest(),
                          "dataset":hashlib.sha256(Path(dataset_config_path).read_bytes()).hexdigest()},
        "limitations":"Synthetic deterministic trajectories from the reduced educational G1/G2 model; not reactor measurements or reactor-specific predictions.",
    }
    metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return metadata


def generate_from_files(base_config_path: str|Path, dataset_config_path: str|Path,
                        csv_path: str|Path, metadata_path: str|Path) -> dict[str,object]:
    base=load_parameters(base_config_path); spec=load_dataset_spec(dataset_config_path)
    rows=build_dataset(base,spec)
    return write_dataset(rows,csv_path,metadata_path,base_config_path,dataset_config_path,base,spec)
