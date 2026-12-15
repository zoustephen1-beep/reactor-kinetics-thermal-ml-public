"""Train a transient increment regressor and select a checkpoint on G3 validation."""
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import tomllib

import joblib
import numpy as np
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .dataset import FEATURE_COLUMNS, TARGET_COLUMNS
from .evaluation import evaluate, make_plots, write_report


def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def split_data(rows, meta):
    if tuple(meta['feature_columns']) != FEATURE_COLUMNS or tuple(meta['target_columns']) != TARGET_COLUMNS:
        raise ValueError('Unexpected G3 feature or target order')
    groups = {key: [] for key in ('train', 'validation', 'test')}
    owners = {}
    timestamps = set()
    if len(rows) != meta['row_count']:
        raise ValueError('Row count mismatch for dataset')
    for row in rows:
        case, split = row['case_id'], row['split']
        if split not in groups or not case:
            raise ValueError('Invalid case ID or split')
        if owners.setdefault(case, split) != split:
            raise ValueError(f'Case leakage across splits: {case}')
        if int(row['random_seed']) != meta['random_seed']:
            raise ValueError('Seed mismatch between CSV and metadata')
        stamp = case, float(row['time_s'])
        if stamp in timestamps:
            raise ValueError(f'Duplicate sample: {stamp}')
        timestamps.add(stamp)
        groups[split].append(row)
    for split, group in groups.items():
        if not group or {r['case_id'] for r in group} != set(meta['split_case_ids'][split]):
            raise ValueError(f'Case list mismatch for {split}')
        if len(group) != meta['split_row_counts'][split]:
            raise ValueError(f'Row count mismatch for {split}')
    return groups


def matrix(rows, columns):
    a = np.array([[float(r[k]) for k in columns] for r in rows])
    if not np.isfinite(a).all():
        raise ValueError('Non-finite values in G3 data')
    return a


def initial(rows):
    temps = matrix(rows, ('initial_fuel_temperature_K', 'initial_coolant_temperature_K'))
    return np.column_stack((np.ones(len(rows)), temps))


def predict(bundle, rows):
    """Reconstruct absolute outputs from input fields only, including the initial state."""
    x = matrix(rows, bundle['feature_columns'])
    z = bundle['model'].predict(bundle['feature_scaler'].transform(x))
    return initial(rows) + bundle['target_scaler'].inverse_transform(z)


def _progress(row, cfg, best_epoch, stale, elapsed):
    epoch, maximum = row['epoch'], cfg['max_epochs']
    last = epoch == maximum or stale >= cfg['patience']
    if epoch != 1 and epoch % max(1, cfg.get('progress_every', 1)) and not last:
        return
    length = int(16 * epoch / maximum)
    line = (f"[{'#'*length}{'-'*(16-length)}] {epoch/maximum:5.1%} {epoch}/{maximum} "
            f"RMSE(z) train={row['train_rmse_scaled']:.5f} val={row['validation_rmse_scaled']:.5f} "
            f"best={row['best_validation_rmse_scaled']:.5f}@{best_epoch} "
            f"wait={stale}/{cfg['patience']} {elapsed:.1f}s")
    interactive = sys.stdout.isatty()
    print(('\r' if interactive else '') + line, end='\n' if last or not interactive else '', flush=True)


def fit(groups, cfg, outdir):
    """Use only train and validation. Stream history so a second process can follow it."""
    x, v = (matrix(groups[s], FEATURE_COLUMNS) for s in ('train', 'validation'))
    y, w = (matrix(groups[s], TARGET_COLUMNS) - initial(groups[s]) for s in ('train', 'validation'))
    sx, sy = StandardScaler().fit(x), StandardScaler().fit(y)
    x, v, y, w = sx.transform(x), sx.transform(v), sy.transform(y), sy.transform(w)
    model = MLPRegressor(
        hidden_layer_sizes=tuple(cfg['hidden_layer_sizes']), activation=cfg['activation'],
        solver=cfg['solver'], alpha=cfg['alpha'], batch_size=cfg['batch_size'],
        learning_rate_init=cfg['learning_rate'], max_iter=1, random_state=cfg['random_seed'],
        shuffle=True, tol=0., early_stopping=False)
    if cfg['max_epochs'] < 1 or cfg['patience'] < 1 or cfg['minimum_validation_improvement'] < 0:
        raise ValueError('Invalid epochs, patience or minimum improvement')
    best = patience_reference = math.inf
    stale, history = 0, []
    started = time.perf_counter()
    with (outdir / 'training_history.csv').open('w', newline='', encoding='utf-8') as stream:
        for epoch in range(1, cfg['max_epochs'] + 1):
            model.partial_fit(x, y)
            train = float(np.mean((model.predict(x) - y)**2))
            val = float(np.mean((model.predict(v) - w)**2))
            if not (math.isfinite(train) and math.isfinite(val)):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}')
            # Retain the true minimum even for tiny improvements below the patience threshold.
            if val < best:
                best, best_epoch, checkpoint = val, epoch, copy.deepcopy(model)
            if val < patience_reference - cfg['minimum_validation_improvement']:
                patience_reference, stale = val, 0
            else:
                stale += 1
            row = dict(epoch=epoch, train_loss_scaled=train, train_rmse_scaled=math.sqrt(train),
                       validation_rmse_scaled=math.sqrt(val), best_validation_rmse_scaled=math.sqrt(best))
            if epoch == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            history.append(row)
            writer.writerow(row)
            stream.flush()
            _progress(row, cfg, best_epoch, stale, time.perf_counter()-started)
            if stale >= cfg['patience']:
                break
    reason = 'early_stopping' if stale >= cfg['patience'] else 'max_epochs'
    bundle = dict(model=checkpoint, feature_scaler=sx, target_scaler=sy,
                  feature_columns=list(FEATURE_COLUMNS), target_columns=list(TARGET_COLUMNS),
                  target_transform='delta_from_initial', best_epoch=best_epoch,
                  random_seed=cfg['random_seed'], sklearn_version=sklearn.__version__)
    info = dict(epochs_run=epoch, best_epoch=best_epoch, stop_reason=reason,
                best_validation_rmse_scaled=math.sqrt(best), elapsed_seconds=time.perf_counter()-started)
    return bundle, history, info


def train_and_evaluate(data_path, data_metadata_path, training_config_path, output_dir):
    config = tomllib.loads(Path(training_config_path).read_text(encoding='utf-8-sig'))
    cfg = config['training']
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(data_metadata_path).read_text(encoding='utf-8-sig'))
    groups = split_data(read_rows(data_path), meta)
    bundle, history, info = fit(groups, cfg, outdir)
    path = outdir / 'surrogate_model.joblib'
    joblib.dump(bundle, path)
    print(f"Training finished ({info['stop_reason']}). Restoring epoch {info['best_epoch']} for evaluation.", flush=True)
    restored = joblib.load(path)
    test = groups['test']
    pred = predict(restored, test)
    truth, base = matrix(test, TARGET_COLUMNS), initial(test)
    metrics, cases = evaluate(test, truth, pred, base, outdir / 'test_predictions.csv')
    plots = make_plots(outdir, history, test, truth-base, pred-base, cases, config['output']['plot_dpi'])
    for key, group in groups.items():
        info[key+'_rows'] = len(group)
        info[key+'_cases'] = len({r['case_id'] for r in group})
    result = dict(model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  training_config_sha256=hashlib.sha256(Path(training_config_path).read_bytes()).hexdigest(),
                  model='MLPRegressor', training={**cfg, **info},
                  architecture=dict(inputs=len(FEATURE_COLUMNS), hidden_layers=cfg['hidden_layer_sizes'],
                                    outputs=len(TARGET_COLUMNS), activation=cfg['activation'], optimizer=cfg['solver']),
                  data=dict(path=str(data_path), sha256=hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
                            seed=meta['random_seed'], features=FEATURE_COLUMNS, targets=TARGET_COLUMNS),
                  test_metrics=metrics, test_per_case_rmse=cases,
                  artifacts=dict(model=path.name, history='training_history.csv', predictions='test_predictions.csv', plots=plots),
                  baseline_comparison='Hold each initial state fixed at all times.',
                  limitations=['G3 test results informed the switch to increment targets.',
                               'Samples within a simulated case are correlated. No experimental validation.'])
    (outdir/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    write_report(result, outdir/'report.md')
    return result
