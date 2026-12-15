"""Reproduce the default experiment from the project root, stopping on failure."""
import os
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    print('>>>', *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    os.chdir(ROOT)
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
    run('-m', 'unittest', 'discover', '-s', 'tests', '-v')
    run('scripts/run_baseline.py')
    run('scripts/generate_dataset.py')
    run('scripts/train_surrogate.py')
    run('scripts/generate_dataset.py', '--dataset-config', 'configs/audit_dataset.toml',
        '--csv', 'data/generated/g5_audit_samples.csv',
        '--metadata', 'data/generated/g5_audit_samples.metadata.json')

    import numpy as np
    from reactor_ml.audit import audit
    from reactor_ml.surrogate import matrix, read_rows

    baseline = read_rows('results/baseline.csv')
    config = tomllib.loads(Path('configs/baseline.toml').read_text(encoding='utf-8'))
    sim, thermal = config['simulation'], config['thermal']
    np.testing.assert_allclose(matrix(baseline, ['time_s']).ravel(),
                               np.linspace(sim['start_time_s'], sim['end_time_s'], sim['sample_count']))
    reference = [1., thermal['initial_fuel_temperature_K'], thermal['initial_coolant_temperature_K']]
    np.testing.assert_allclose(matrix(baseline, ['n', 'fuel_temperature_K', 'coolant_temperature_K']),
                               np.tile(reference, (len(baseline), 1)), rtol=0, atol=1e-8)
    audit()


if __name__ == '__main__':
    main()
