"""ml/nn2/report.py — the files a training / evaluation writes next to the job's outputs (one module, used by train.py and
evaluate.py). Every function returns the list of paths it wrote.

  write_training(out_dir, name, hist, tables)  -> training_curve.csv, training_curve.png, validation_epsilon.csv / .json
  write_evaluation(out_dir, name, tables, records_spec)  -> evaluation_<records>.csv / .json
  write_comparison(out_dir, out, records_spec)  -> comparison_<records>.csv (median epsilon per q band, one row per model)
The epsilon tables are those of train.eps_tables: per q band, family, error mode and history flag (n, median, p90, mean eps^2).
Plots: no text beyond axis labels and a plain-English title (no internal names on the canvas)."""
import os, csv, json

SECTIONS = ('by_q_band', 'by_family', 'by_mode', 'by_history')
SECTION_WORDS = {'overall': 'all records', 'by_q_band': 'exact contraction band', 'by_family': 'equation family',
                 'by_mode': 'error-field mode', 'by_history': 'secant history'}

def _rows(tables):
    rows = [dict(grouping=SECTION_WORDS['overall'], group='all', **tables['overall'])]
    for sec in SECTIONS:
        for k, v in tables.get(sec, {}).items(): rows.append(dict(grouping=SECTION_WORDS[sec], group=k, **v))
    return rows

def _csv(path, rows, keys):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: r.get(k) for k in keys})
    return path

def _tag(records_spec): return records_spec.replace(':', '_').replace(',', '+')

def write_training(out_dir, name, hist, tables):
    os.makedirs(out_dir, exist_ok=True); out = []
    out.append(_csv(os.path.join(out_dir, 'training_curve.csv'),
                    [dict(epoch=e, train_mean_eps2=a, val_mean_eps2=b, lr=lr, seconds=t) for e, a, b, lr, t in hist],
                    ['epoch', 'train_mean_eps2', 'val_mean_eps2', 'lr', 'seconds']))
    out.append(_csv(os.path.join(out_dir, 'validation_epsilon.csv'), _rows(tables), ['grouping', 'group', 'n', 'median', 'p90', 'mean_sq']))
    p = os.path.join(out_dir, 'validation_epsilon.json'); json.dump(dict(model=name, tables=tables), open(p, 'w'), indent=1); out.append(p)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.semilogy([h[0] for h in hist], [h[1] for h in hist], label='training records')
        ax.semilogy([h[0] for h in hist], [h[2] for h in hist], label='validation records')
        ax.set_xlabel('epoch'); ax.set_ylabel(r'mean $\varepsilon^2$,  $\varepsilon = \|c - c^*\| / \|c^*\|$'); ax.legend()
        ax.set_title('Correction network training: mean squared relative error per epoch')
        fig.tight_layout(); p = os.path.join(out_dir, 'training_curve.png'); fig.savefig(p, dpi=120); plt.close(fig); out.append(p)
    except ImportError: pass
    return out

def write_evaluation(out_dir, name, tables, records_spec):
    os.makedirs(out_dir, exist_ok=True); t = _tag(records_spec)
    a = _csv(os.path.join(out_dir, f'evaluation_{t}.csv'), _rows(tables), ['grouping', 'group', 'n', 'median', 'p90', 'mean_sq'])
    b = os.path.join(out_dir, f'evaluation_{t}.json'); json.dump(dict(model=name, records=records_spec, tables=tables), open(b, 'w'), indent=1)
    return [a, b]

def write_comparison(out_dir, out, records_spec):
    os.makedirs(out_dir, exist_ok=True)
    bands = sorted({k for m in out for k in out[m]['tables']['by_q_band']})
    rows = [dict(model=m, design=out[m]['meta']['design'], all_median=out[m]['tables']['overall']['median'],
                 **{f'median_{b}': out[m]['tables']['by_q_band'].get(b, {}).get('median') for b in bands}) for m in out]
    return [_csv(os.path.join(out_dir, f'comparison_{_tag(records_spec)}.csv'), rows, ['model', 'design', 'all_median'] + [f'median_{b}' for b in bands])]
