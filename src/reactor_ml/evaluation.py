"""Metrics and plots for the G4 surrogate. Temperatures are evaluated as increments."""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

from .dataset import TARGET_COLUMNS

LABELS = ('归一化中子密度', '燃料温度 (K)', '冷却剂温度 (K)')


def scores(truth, prediction):
    result = {}
    for name, y, p in zip(TARGET_COLUMNS, truth.T, prediction.T, strict=True):
        error = np.abs(y - p)
        result[name] = dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(error.mean()),
                            max_abs_error=float(error.max()), r2=float(r2_score(y, p)))
    return result


def evaluate(rows, truth, pred, base, csv_path):
    if truth.shape != (len(rows), 3) or pred.shape != truth.shape or base.shape != truth.shape:
        raise ValueError('Expected three outputs per G3 sample')
    if not np.isfinite([truth, pred, base]).all():
        raise ValueError('Non-finite evaluation data')
    metrics = dict(mlp=scores(truth, pred), steady_initial_state_baseline=scores(truth, base),
                   mlp_transient_delta=scores(truth-base, pred-base))
    ids = np.array([r['case_id'] for r in rows])
    cases = []
    for case in np.unique(ids):
        mask = ids == case
        errors = np.sqrt(np.mean((truth[mask] - pred[mask])**2, axis=0))
        baseline_errors = np.sqrt(np.mean((truth[mask] - base[mask])**2, axis=0))
        cases.append(dict(case_id=str(case), rows=int(mask.sum()),
                          **{'baseline_rmse_'+k: float(v) for k, v in zip(TARGET_COLUMNS, baseline_errors)},
                          **{'rmse_'+k: float(v) for k, v in zip(TARGET_COLUMNS, errors)}))
    for k in TARGET_COLUMNS:
        metrics['mlp'][k]['cases_beating_baseline'] = sum(
            r['rmse_'+k] < r['baseline_rmse_'+k] for r in cases)
        metrics['mlp'][k]['mean_case_rmse'] = float(np.mean([r['rmse_'+k] for r in cases]))
    with Path(csv_path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['case_id', 'time_s', *[prefix+k for prefix in ('true_', 'pred_', 'initial_') for k in TARGET_COLUMNS]])
        for row, y, p, b in zip(rows, truth, pred, base, strict=True):
            writer.writerow([row['case_id'], row['time_s'], *y, *p, *b])
    return metrics, cases


def make_plots(outdir, history, rows, actual, estimates, cases, dpi):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC') if f in available), None)
    style = {'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#a4b4be',
             'axes.grid': True, 'grid.alpha': .21, 'axes.axisbelow': True, 'legend.frameon': False,
             'font.family': font or 'DejaVu Sans', 'axes.unicode_minus': False, 'font.size': 10,
             'axes.titlepad': 10, 'text.color': '#183853', 'axes.labelcolor': '#27465c'}
    with plt.rc_context(style):
        return _draw(plt, outdir, history, rows, actual, estimates, cases, dpi, bool(font))


def _draw(plt, outdir, history, rows, actual, estimates, cases, dpi, zh):
    folder = outdir/'plots'
    folder.mkdir(exist_ok=True, parents=True)
    files = []
    def save(fig, name):
        fig.savefig(folder/name, dpi=dpi, bbox_inches='tight', pad_inches=.16)
        files.append('plots/'+name)
        plt.close(fig)

    blue, orange, teal = '#145983', '#d75a26', '#007e79'
    if history:
        fig, ax = plt.subplots(figsize=(8.6, 3.55), layout='constrained')
        epochs = [r['epoch'] for r in history]
        val = [r['validation_rmse_scaled'] for r in history]
        i = int(np.argmin(val))
        ax.plot(epochs, [r['train_rmse_scaled'] for r in history], color=blue, lw=2, label='训练集' if zh else 'Train')
        ax.plot(epochs, val, color=orange, lw=2, label='验证集' if zh else 'Validation')
        ax.axvline(epochs[i], color=teal, ls=':', lw=1.5)
        ax.scatter(epochs[i], val[i], color=teal, s=42, zorder=5,
                   label=f'最佳轮次 {epochs[i]}，验证误差 {val[i]:.4f}' if zh else f'Best epoch {epochs[i]} ({val[i]:.4f})')
        ax.set(xlabel='训练轮次' if zh else 'Epoch', ylabel='标准化增量 RMSE' if zh else 'Scaled increment RMSE')
        ax.set_title('训练与验证误差' if zh else 'Learning curves', loc='left', fontsize=14, weight='bold')
        ax.legend(loc='upper right', ncol=3, facecolor='white', frameon=True, edgecolor='white')
        save(fig, 'training_progress.png')
    # Use readable units for changes much smaller than the case-dependent offsets.
    scales = np.array([100, 1e6, 1e9])
    a, p = actual * scales, estimates * scales
    labels = (('中子密度变化 (%)', '燃料温升 (μK)', '冷却剂温升 (nK)') if zh else
              ('Density change (%)', 'Fuel change (μK)', 'Coolant change (nK)'))
    ids = np.array([r['case_id'] for r in rows])
    times = np.array([float(r['time_s']) for r in rows])
    ordered = sorted(cases, key=lambda c: c['rmse_neutron_density'])
    picks = sorted({0, len(ordered)//2, len(ordered)-1})
    fig, axes = plt.subplots(3, len(picks), figsize=(4.15*len(picks), 7.25), squeeze=False, sharex=True, layout='constrained')
    for col, pos in enumerate(picks):
        case = ordered[pos]['case_id']
        idx = np.flatnonzero(ids == case)
        idx = idx[np.argsort(times[idx])]
        start = float(rows[idx[0]]['pulse_start_s'])
        end = start + float(rows[idx[0]]['pulse_duration_s'])
        for j, ax in enumerate(axes[:, col]):
            ax.plot(times[idx], a[idx,j], color=blue, label='数值解' if zh else 'Simulation', lw=2.1)
            ax.plot(times[idx], p[idx,j], color=orange, ls='--', label='MLP', lw=1.8)
            ax.axvspan(start, end, color=teal, alpha=.11, label='脉冲时段' if zh else 'Pulse')
            if not col:
                ax.set_ylabel(labels[j])
            if j == 2:
                ax.set_xlabel('时间 (s)' if zh else 'Time (s)')
        rank = f'中子密度误差排名 {pos+1}/{len(ordered)}' if zh else f'Density RMSE rank {pos+1}/{len(ordered)}'
        axes[0,col].set_title(f'{case}   {rank}', fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside upper center', ncol=3)
    save(fig, 'test_trajectories.png')
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout='constrained')
    for j, ax in enumerate(axes):
        lo, hi = min(a[:,j].min(), p[:,j].min()), max(a[:,j].max(), p[:,j].max())
        ax.plot([lo, hi], [lo, hi], '--', color='#537181', lw=1)
        ax.scatter(a[:,j], p[:,j], s=9, color=teal, alpha=.4, linewidths=0)
        ax.set_aspect('equal', adjustable='box')
        ax.set(xlabel='数值解' if zh else 'Simulation', ylabel='MLP',
               title=f'{labels[j]}    R² = {r2_score(actual[:,j], estimates[:,j]):.4f}')
    save(fig, 'test_prediction_scatter.png')
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), layout='constrained')
    for j, ax in enumerate(axes):
        ax.hist(p[:,j]-a[:,j], bins=36, color=blue, edgecolor='white', linewidth=.4)
        ax.axvline(0, color=orange, ls='--', lw=1.3)
        ax.set(title=labels[j], xlabel='预测值减数值解' if zh else 'Prediction minus simulation')
    axes[0].set_ylabel('采样点数' if zh else 'Samples')
    save(fig, 'test_residuals.png')
    return files


def write_report(result, path):
    tr = result['training']
    title = 'G4 代理模型评估与 G5 新工况复核' if 'audit' in result else 'G4 瞬态代理模型评估'
    lines = ['# ' + title, '',
             f"训练使用 {tr['train_cases']} 条轨迹，另用 {tr['validation_cases']} 条轨迹选择权重。共训练 {tr['epochs_run']} 轮，第 {tr['best_epoch']} 轮验证集标准化增量 RMSE 最低，为 {tr['best_validation_rmse_scaled']:.5f}。",
             '', '模型以工况和时间为输入，预测归一化中子密度与两个温度相对初值的变化。基线在整个时间窗保持各工况初值。下表的误差采用原量纲，R² 按增量计算。', '',
             '![训练曲线](plots/training_progress.png)', '']
    sets = []
    if 'audit' in result:
        sets.append(('新增工况复核', result['audit'], 'audit/'))
    sets.append(('G3 原测试集', result, ''))
    for title, part, prefix in sets:
        cases = part['test_per_case_rmse']
        m = part['test_metrics']
        lines += [f'## {title}', '', f"{len(cases)} 条轨迹，共 {sum(x['rows'] for x in cases)} 个时间点。", '']
        if prefix:
            lines += [f"固定模型后，用随机种子 {part['seed']} 在相同参数范围内抽取新工况。这些数据未参与训练和选轮。", '']
        else:
            lines += ['初版模型的测试结果促使我们改用增量目标。这组成绩用于开发对照。', '']
        lines += ['| 输出 | RMSE | MAE | 最大绝对误差 | 初值基线 RMSE | RMSE 降幅 | 增量 R² | 优于基线的工况数 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for k, label in zip(TARGET_COLUMNS, LABELS):
            r = m['mlp'][k]
            ref = m['steady_initial_state_baseline'][k]['rmse']
            gain = f"{1-r['rmse']/ref:.1%}" if ref else '无定义'
            lines.append(f"| {label} | {r['rmse']:.5g} | {r['mae']:.5g} | {r['max_abs_error']:.5g} | {ref:.5g} | {gain} | {m['mlp_transient_delta'][k]['r2']:.4f} | {r['cases_beating_baseline']}/{len(cases)} |")
        worst = max(cases, key=lambda c: c['rmse_neutron_density'])
        lines += ['', f"中子密度 RMSE 最大的工况为 `{worst['case_id']}`，误差为 {worst['rmse_neutron_density']:.5g}。轨迹图按中子密度 RMSE 从小到大选取首位、中间和末位工况，阴影表示脉冲时段。", '']
        for name in part['artifacts']['plots']:
            if 'training_progress' not in name:
                lines += [f'![{Path(name).stem}]({prefix}{name})', '']
    lines += ['## 如何解读', '', '各工况初温相差数 K，单条轨迹的温升很小，直接比较绝对温度会掩盖瞬态误差。温度图使用微开尔文和纳开尔文。中子密度图以初值为基准显示百分比，表内以无量纲数值计。', '',
              '同一工况的时间点相互关联。数值解来自简化教学模型，图中精细的温度刻度只反映合成数据的数值差异。模型没有强制满足能量守恒，结果仅适用于此次采样范围内的模拟对比。']
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
