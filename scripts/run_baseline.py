"""Run the configured zero-reactivity baseline and export a CSV trajectory."""
import argparse
import csv
from pathlib import Path
import tomllib
from reactor_ml import load_parameters, simulate

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/baseline.toml')
    parser.add_argument('--output',default='results/baseline.csv')
    args=parser.parse_args()
    config_path=Path(args.config)
    config=tomllib.loads(config_path.read_text(encoding='utf-8-sig'))
    model=load_parameters(config_path)
    sim=config['simulation']
    result=simulate(model,sim['start_time_s'],sim['end_time_s'],sim['sample_count'],
                    solver=sim['solver'],relative_tolerance=sim['relative_tolerance'],
                    absolute_tolerance=sim['absolute_tolerance'],maximum_step_s=sim['maximum_step_s'])
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    headers=['time_s','n','C1','C2','C3','C4','C5','C6','fuel_temperature_K','coolant_temperature_K']
    with output.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream); writer.writerow(headers)
        writer.writerows([[f'{t:.12g}',*(f'{v:.12g}' for v in row)] for t,row in zip(result.time_s,result.state)])
    print(f'Wrote {len(result.time_s)} samples to {output}')
    print(result.solver_message)

if __name__=='__main__': main()
