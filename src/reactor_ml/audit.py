"""Check the default G5 run and evaluate a frozen local model on fresh cases."""
import hashlib
import json
from pathlib import Path
import tomllib

import joblib
import numpy as np

from .dataset import CSV_COLUMNS, TARGET_COLUMNS
from .evaluation import evaluate, make_plots, write_report
from .surrogate import initial, matrix, predict, read_rows, split_data


PARAMETERS = ('reactivity_amplitude', 'pulse_duration_s', 'coolant_heat_removal_scale',
              'inlet_temperature_K')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def case_keys(rows):
    """IDs are local to each CSV. Compare the sampled parameters across files."""
    cases = {}
    for row in rows:
        key = tuple(float(row[k]) for k in PARAMETERS)
        check(cases.setdefault(row['case_id'], key) == key, 'Parameters changed within a case')
    keys = set(cases.values())
    check(len(keys) == len(cases), 'Duplicate case parameters')
    return keys


def load_samples(stem, config):
    path = Path('data/generated') / stem
    rows = read_rows(path.with_suffix('.csv'))
    meta = json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
    groups = split_data(rows, meta)
    check(meta['config_sha256'] == {'base': sha('configs/baseline.toml'), 'dataset': sha(config)},
          f'{stem} config mismatch')
    matrix(rows, CSV_COLUMNS[2:])
    sim = meta['simulation']
    grid = np.linspace(sim['start_time_s'], sim['end_time_s'], sim['sample_count_per_case'])
    times = {}
    for row in rows:
        times.setdefault(row['case_id'], []).append(float(row['time_s']))
    check(len(times) == meta['case_count'], 'Incorrect case count')
    for values in times.values():
        np.testing.assert_allclose(sorted(values), grid, rtol=1e-10, atol=1e-14)
    return rows, meta, groups


def audit():
    config = tomllib.loads(Path('configs/training.toml').read_text(encoding='utf-8'))['output']
    root = Path(config['output_dir'])
    out = root / 'audit'
    result = json.loads((root / 'metrics.json').read_text(encoding='utf-8'))
    source, meta, groups = load_samples('g3_transient_samples', 'configs/dataset.toml')
    rows, fresh, _ = load_samples('g5_audit_samples', 'configs/audit_dataset.toml')
    check(meta['random_seed'] != fresh['random_seed'], 'Audit seed reused')
    check(case_keys(source).isdisjoint(case_keys(rows)), 'Audit cases overlap G3')
    for field in ('sampling_ranges', 'fixed_conditions', 'simulation'):
        check(meta[field] == fresh[field], f'Audit domain mismatch: {field}')
    check(sha('data/generated/g3_transient_samples.csv') == result['data']['sha256'], 'G3 CSV changed')
    check(sha('configs/training.toml') == result['training_config_sha256'], 'Training config changed')
    model_path = root / result['artifacts']['model']
    check(sha(model_path) == result['model_sha256'], 'Checkpoint changed since training')
    bundle = joblib.load(model_path)
    history = read_rows(root / 'training_history.csv')
    best = min(history, key=lambda row: float(row['validation_rmse_scaled']))
    check(len(history) == result['training']['epochs_run'], 'Incomplete training history')
    check(int(best['epoch']) == bundle['best_epoch'] == result['training']['best_epoch'],
          'Wrong checkpoint selected')
    previous = read_rows(root / 'test_predictions.csv')
    test = groups['test']
    check([(r['case_id'], r['time_s']) for r in previous] == [(r['case_id'], r['time_s']) for r in test],
          'Test sample order mismatch')
    np.testing.assert_allclose(matrix(previous, ['pred_'+k for k in TARGET_COLUMNS]),
                               predict(bundle, test), rtol=0, atol=1e-12)

    # Every generated row belongs to the external audit regardless of its G3-format split label.
    out.mkdir(parents=True, exist_ok=True)
    truth, base, pred = matrix(rows, TARGET_COLUMNS), initial(rows), predict(bundle, rows)
    metrics, cases = evaluate(rows, truth, pred, base, out / 'test_predictions.csv')
    plots = make_plots(out, [], rows, truth-base, pred-base, cases, config['plot_dpi'])
    part = dict(seed=fresh['random_seed'], case_count=len(cases), row_count=len(rows),
                data_sha256=sha('data/generated/g5_audit_samples.csv'), model_sha256=sha(model_path),
                test_metrics=metrics, test_per_case_rmse=cases,
                artifacts=dict(predictions='test_predictions.csv', plots=plots))
    (out / 'metrics.json').write_text(json.dumps(part, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    write_report({**result, 'audit': part}, root / 'report.md')
    for folder, files in [(root, result['artifacts']['plots']), (out, plots)]:
        for name in files:
            check((folder / name).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'), f'Invalid image: {name}')
    print(f"Audit passed: {len(cases)} new cases, {len(rows)} rows. Report: {root / 'report.md'}")
    return part
