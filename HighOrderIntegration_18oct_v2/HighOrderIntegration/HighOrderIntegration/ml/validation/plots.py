"""ml/validation/plots.py — figures of the training stage (spec D.6, D.7): training curves, the per-cell evaluation of
evaluate.py, and the D.5 acceptance picture. Every figure writes PNG + PDF, a companion CSV (every plotted number and the
file it came from) and a caption .txt (what is drawn, what was dropped), in the R7 layout (Sanaa 19 Oct):
results/<stage>/<ext>/<name>/<stem>.<ext>, ext in png, pdf, csv, txt (captions), md (tables); stage = training for
curves and accept, validation or testing for eval by the split evaluated (stage_of_split). --out DIR replaces the
results root ($HOI_RESULTS) only; the <stage>/<ext>/ structure is kept.

  python -m HighOrderIntegration.ml.validation.plots curves <model|dir> [<model|dir> ...] [--name N] [--out DIR]
  python -m HighOrderIntegration.ml.validation.plots eval   <eval.csv> [<eval.csv> ...]   [--name N] [--out DIR]
  python -m HighOrderIntegration.ml.validation.plots accept [--dir D] [--lockstep f.json ...] [--name N] [--out DIR]
  python -m HighOrderIntegration.ml.validation.plots all    [--models a,b] [--csv f1,f2] [--dir D] [--lockstep f.json] [--out DIR]

Inputs (formats as written by the trainers today):
  curves  models/<name>/history.json = {'train_val_mse': [[train, val], ...]} (one pair per epoch, 0-based; JAX trainers
          and numpy train_predictor.py), models/<name>/manifest.json: 'best_epoch' (0-based index into the history),
          'kind'. Also tolerated: {'train': [...], 'val': [...]}. A model dir without history.json is skipped and named.
  eval    evaluate.py --out CSV: split, kind, model, family, M, Nt, rms_log, max_log, med_ratio, max_ratio,
          med_quintic_ratio, count, skipped, and the adopted predictor metric (Sanaa R16) tolq_<med|p95|frac_lt1|max_start|
          max_later|n|n_no_eprev|n_excl_00> (+ rat_tolq_* for the rational predictor). Predictor panels draw the adopted
          metric; a CSV without tolq_* columns (written before R16) falls back to the median / max ratio panels, and the
          caption says so. Rows of DROPPED_MODELS (R16: the 18 Oct 'clean' estimator is the same weights as estimator3, and
          its predictor-only arm is not a separate arm) are removed from every figure and table, and counted in the caption.
          (A CSV may hold one kind only; several CSVs are concatenated.)
  accept  D.5 rule (coordinator 19 Oct): numpy-JAX gap <= 1e-12 before the onset epoch; from the onset on, gap <= 10 x
          the one-ulp control gap; plus the 5-seed band (not drawn). Inputs: $HOI_MODELS/D5_fixed_epoch_<net>.csv (epoch,
          numpy_train, jax_train, rel_train, numpy_val, jax_val, rel_val, ctrl_gap_train, ctrl_gap_val) and
          D5_fixed_epoch.json (nets.<net>.curve_rule: onset_epoch, tol, ratio). Names as written by acceptance_jax
          fixed-epoch (trainer commit e9aba3bd, rule R1): CSV rel_gap_<train|val>, ctrl_gap_<train|val>; the bound after
          onset is max(ratio x control gap, tol). Lookups go through CSV_COLS / JSON_KEYS (case-insensitive, first match
          wins; older names kept as fallbacks); a missing column leaves its line out, a missing tol/ratio falls back to
          the rule default, and the caption says which. Optional extra: lockstep_jax.py JSON via --lockstep ({'epochs': [{ep,
          val_np, val_jax, val_ctrl, rel_np_jax, rel_jax_ctrl, ...}]}), drawn dotted on the predictor panel.

Rules (as benchmark/figures.py): math-only labels/titles/legends, no annotations on the canvas, explanations in the
caption .txt; log axes; Nt on a log2 axis; one fixed hue per model across every figure of one call; no markers, an
isolated point is a short horizontal tick (+-12 %); non-finite values are dropped and counted (printed and in the
caption), and a figure with no finite value raises. NO pooled numbers: every (split, family, M, Nt, model) cell is a
point of a figure and a row of the markdown table."""
import os, sys, csv, json, math, collections, numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from ... import paths

STYLE = {'mathtext.fontset': 'cm', 'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 8,
         'axes.linewidth': 0.8, 'savefig.dpi': 300}
PALETTE = ('#1f77b4', '#ff7f0e', '#9467bd', '#2ca02c', '#e377c2', '#8c564b', '#17becf', '#d62728', '#bcbd22', '#555555', '#bc8f00', '#999999')
LW = 1.4
EQ = {'F1': r'u_t=(\kappa_0u^{n}u_x)_x+S\,g(x)\,(1-e^{-t/\tau})', 'F2': r'u_t=(\kappa_0u^{n}u_x)_x,\ u_0=1+A\,g(x)',
      'F3': r'u_t+(\frac{1}{2}u^2)_x=(\kappa_0u^{n}u_x)_x', 'F4': r'u_t+(\frac{1}{2}u^2)_x=(\kappa_0u^{n}u_x)_x+r(u-1)(u-a)(2-u)',
      'F5': r'T_t+u\,T_x=\frac{T}{p_0c_p}[(\kappa_0T^{n}T_x)_x+Q+\dot p_0]', 'F6': r'\theta_t+(a(x,t)\theta)_x=(\kappa_0\theta^{n}\theta_x)_x'}
# evaluate.py columns -> (row label of the panel grid, y-axis label)
EVAL_Y = (('estimator', 'rms_log', r'$\mathrm{rms}\,|\log_{10}\hat e-\log_{10}e|$'),
          ('estimator', 'max_log', r'$\max\,|\log_{10}\hat e-\log_{10}e|$'),
          ('predictor', 'tolq_med', r'$\mathrm{med}\,q,\ q=\|u^{\mathrm{ML}}-u_1\|/(0.1\,e_{\mathrm{prev}})$'),
          ('predictor', 'tolq_p95', r'$p_{95}\,q$'),
          ('predictor', 'tolq_frac_lt1', r'$\mathrm{fraction}\ q<1$'),
          ('predictor', 'tolq_max_later', r'$\max\,q\ (k\geq 3)$'),
          ('predictor', 'tolq_max_start', r'$\max\,q\ (k<3)$'))
# pre-R16 CSVs (no tolq_* column): the ratio panels
EVAL_Y_LEGACY = (('predictor', 'med_ratio', r'$\mathrm{med}\,\|u^{\mathrm{ML}}-u_{n+1}\|/\|u^{\mathrm{rat}}-u_{n+1}\|$'),
                 ('predictor', 'max_ratio', r'$\max\,\|u^{\mathrm{ML}}-u_{n+1}\|/\|u^{\mathrm{rat}}-u_{n+1}\|$'))
LINEAR_Y = ('tolq_frac_lt1',)          # a fraction in [0, 1] (zeros are meaningful): linear axis
# R16 (Sanaa 19 Oct): the 18 Oct 'clean' estimator is bit-identical to estimator3 and SANAA5-ML-clean differs only in its
# predictor: not a separate arm. Dropped from every evaluation figure and table (counted in the caption).
DROPPED_MODELS = ('estimator3_clean', 'predictor3_small_h3_clean')

# ---------------------------------------------------------------- helpers
STAGES = ('training', 'validation', 'testing')
def rdir(stage, ext, *sub, root=None):
    """results/<stage>/<ext>/<sub...> (R7) = paths.results_dir; root (tests, --out) replaces the results root only."""
    return paths.results_dir(stage, ext, *sub, root=root)
def stage_of_split(split):
    """validation for val splits (val, val*, *_val*), training for train splits, testing for everything else (T0..T7 and
    the other test groups). A comma list must be one stage; a mix raises (its outputs would be mixed)."""
    return paths.stage_of_split(split)
def _f(v):
    """float or nan (empty / unparsable / None -> nan)"""
    try: return float(v)
    except (TypeError, ValueError): return float('nan')
def _out(stage, name, stem, ext, root):
    d = rdir(stage, ext, name, root=root); os.makedirs(d, exist_ok=True); return os.path.join(d, f'{stem}.{ext}')
def _save(fig, stage, name, stem, caption, header, rows, root=None):
    """PNG, PDF, companion CSV and caption TXT of one figure, each in its own type folder (R7)"""
    png = _out(stage, name, stem, 'png', root); fig.savefig(png); fig.savefig(_out(stage, name, stem, 'pdf', root)); plt.close(fig)
    with open(_out(stage, name, stem, 'csv', root), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    with open(_out(stage, name, stem, 'txt', root), 'w', encoding='utf-8') as fh: fh.write(caption.strip() + '\n')
    print('wrote', png); return png
def _finite_pos(x, y, what, log_y=True):
    """drawable points: finite x, y (and y > 0 on a log axis). Returns (x, y, n_nonfinite, n_nonpositive) with the
    undrawable points removed; the drops are printed. Use _gapped for lines that must break at a dropped point."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    fin = np.isfinite(x) & np.isfinite(y); nf = int((~fin).sum())
    ok = fin & (y > 0) if log_y else fin; npos = int((fin & ~ok).sum())
    if nf or npos: print(f'  {what}: dropped {nf} non-finite' + (f', {npos} non-positive (log axis)' if npos else ''))
    return x[ok], y[ok], nf, npos
def _gapped(x, y, log_y=True):
    """same points with the undrawable ones set to nan (kept in place, so a line breaks there instead of bridging)"""
    x, y = np.asarray(x, float), np.array(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & ((y > 0) if log_y else True); y[~ok] = np.nan; return x, y
def _series(ax, xs, ys, color, lw=LW, ls='-', tick=1.12):
    """joined line through each run of consecutive drawable points (a nan breaks the line); a run of one point is a
    short horizontal tick (+-12 % in x), never a marker"""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float); ok = np.isfinite(xs) & np.isfinite(ys); k = 0
    while k < len(xs):
        if not ok[k]: k += 1; continue
        j = k
        while j + 1 < len(xs) and ok[j + 1]: j += 1
        if j == k: ax.plot([xs[k] / tick, xs[k] * tick], [ys[k]] * 2, color=color, lw=lw, ls=ls)
        else: ax.plot(xs[k:j + 1], ys[k:j + 1], color=color, lw=lw, ls=ls)
        k = j + 1
def _mtext(s):
    """a free name (model, net) as mathtext roman, special characters escaped"""
    return r'$\mathrm{' + str(s).replace('\\', '').replace('_', r'\_').replace(' ', r'\ ').replace('%', r'\%').replace('#', r'\#').replace('&', r'\&') + '}$'
def _sci(v):
    """mathtext body of a number: 10^{k} for an exact power of ten, else %g"""
    lg = math.log10(v) if v > 0 else float('nan')
    return f'10^{{{int(round(lg))}}}' if math.isfinite(lg) and abs(lg - round(lg)) < 1e-9 else f'{v:g}'
def _hues(names):
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}

# ================================================================ curves
def load_history(src):
    """(name, kind, train[], val[], best_epoch|None, history path). src = a model name under $HOI_MODELS or a directory.
    history.json is looked up in the model dir, then in results/training/json/<name>/ (R7 location)."""
    d = src if os.path.isdir(src) else os.path.join(paths.MODELS, src)
    cands = [os.path.join(d, 'history.json'), os.path.join(rdir('training', 'json', os.path.basename(os.path.normpath(d))), 'history.json')]
    hp = next((c for c in cands if os.path.exists(c)), None)
    if hp is None: raise FileNotFoundError(f'no history.json in {d} nor in the results tree ({cands[1]})')
    with open(hp) as fh: h = json.load(fh)
    if isinstance(h, dict) and 'train_val_mse' in h:
        H = h['train_val_mse']; tr = [_f(p[0]) for p in H]; va = [_f(p[1]) for p in H]
    elif isinstance(h, dict) and 'train' in h and 'val' in h: tr, va = [_f(v) for v in h['train']], [_f(v) for v in h['val']]
    elif isinstance(h, list): tr = [_f(p[0]) for p in h]; va = [_f(p[1]) for p in h]
    else: raise ValueError(f'{hp}: unknown history format (keys {list(h) if isinstance(h, dict) else type(h)})')
    man = {}
    mp = os.path.join(d, 'manifest.json')
    if os.path.exists(mp):
        with open(mp) as fh: man = json.load(fh)
    be = man.get('best_epoch'); be = int(be) if isinstance(be, (int, float)) and not isinstance(be, bool) and be >= 0 else None
    name = man.get('name') or os.path.basename(os.path.normpath(d))
    return dict(name=name, kind=man.get('kind', 'unknown'), train=tr, val=va, best_epoch=be, path=hp)

def _curve_axes(ax, H, color, overlay=False):
    """train and val per epoch (log y) for one model; returns (csv rows, drop notes)"""
    rows, notes = [], []
    ep = np.arange(len(H['train']), dtype=float)
    for key, ls, lw in (('train', ':' if overlay else '-', 1.0 if overlay else LW), ('val', '-', LW)):
        x, y, nf, npos = _finite_pos(ep, H[key], f"{H['name']} {key}")
        if nf or npos: notes.append(f"{H['name']} {key}: {nf} non-finite and {npos} non-positive epochs dropped")
        if overlay or key == 'val': c = color
        else: c = '0.35'
        _series(ax, *_gapped(ep, H[key]), c, lw=lw, ls=ls)
        rows += [(H['name'], H['kind'], key, int(e), v, H['path']) for e, v in zip(x, y)]
    return rows, notes

def fig_curves_one(H, root=None):
    plt.rcParams.update(STYLE); fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    rows, notes = _curve_axes(ax, H, PALETTE[0])
    if not rows: plt.close(fig); raise ValueError(f"{H['name']}: no finite positive loss in {H['path']}")
    h = [Line2D([0], [0], color='0.35', lw=LW), Line2D([0], [0], color=PALETTE[0], lw=LW)]
    lab = [r'$\mathcal{L}_{\mathrm{train}}$', r'$\mathcal{L}_{\mathrm{val}}$']
    if H['best_epoch'] is not None:
        ax.axvline(H['best_epoch'], color='0.55', lw=0.8); h.append(Line2D([0], [0], color='0.55', lw=0.8)); lab.append(rf"$e^{{\star}}={H['best_epoch']}$")
    ax.set_yscale('log'); ax.set_xlabel(r'$e$'); ax.set_ylabel(r'$\mathrm{MSE}$'); ax.set_title(_mtext(H['name']))
    ax.legend(h, lab, frameon=False, loc='upper right')
    be = '' if H['best_epoch'] is None else f" The thin grey vertical line is the best epoch e* = {H['best_epoch']} (manifest best_epoch, 0-based; the weights saved are those of e*)."
    cap = (f"Training curve of {H['name']} (kind {H['kind']}): per-epoch training MSE (grey) and validation MSE (blue) against the "
           f"0-based epoch index e, log y. Source {H['path']}.{be} " + (' '.join(notes) if notes else 'No epoch dropped.'))
    return _save(fig, 'training', H['name'], 'curves', cap, ['model', 'kind', 'loss', 'epoch', 'mse', 'source'], rows, root)

def fig_curves_overlay(Hs, name, root=None):
    plt.rcParams.update(STYLE); fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    hue = _hues([H['name'] for H in Hs]); rows, notes = [], []
    for H in Hs:
        r, n = _curve_axes(ax, H, hue[H['name']], overlay=True); rows += r; notes += n
        if H['best_epoch'] is not None: ax.axvline(H['best_epoch'], color=hue[H['name']], lw=0.6, alpha=0.6)
    if not rows: plt.close(fig); raise ValueError(f'overlay {name}: no finite positive loss in any history')
    ax.set_yscale('log'); ax.set_xlabel(r'$e$'); ax.set_ylabel(r'$\mathrm{MSE}$')
    h = [Line2D([0], [0], color=hue[H['name']], lw=LW) for H in Hs] + [Line2D([0], [0], color='0.3', lw=LW), Line2D([0], [0], color='0.3', lw=1.0, ls=':')]
    ax.legend(h, [_mtext(H['name']) for H in Hs] + [r'$\mathcal{L}_{\mathrm{val}}$', r'$\mathcal{L}_{\mathrm{train}}$'], frameon=False, loc='upper right')
    bes = '; '.join(f"{H['name']} e* = {H['best_epoch']}" for H in Hs)
    cap = (f"Training curves of {len(Hs)} models of kind {Hs[0]['kind']} on one axis: validation MSE solid, training MSE dotted, one hue "
           f"per model; thin vertical lines in the model's hue mark its best epoch ({bes}). Epoch index 0-based, log y. Sources: "
           + ', '.join(H['path'] for H in Hs) + '. ' + (' '.join(notes) if notes else 'No epoch dropped.'))
    return _save(fig, 'training', name, 'curves_overlay', cap, ['model', 'kind', 'loss', 'epoch', 'mse', 'source'], rows, root)

def curves(srcs, name=None, root=None):
    Hs, outs = [], []
    for s in srcs:
        try: Hs.append(load_history(s))
        except FileNotFoundError as e: print('  skipped:', e)
    if not Hs: raise ValueError(f'curves: no history.json among {list(srcs)}')
    for H in Hs: outs.append(fig_curves_one(H, root))
    by_kind = collections.defaultdict(list)
    for H in Hs: by_kind[H['kind']].append(H)
    for kind, hs in sorted(by_kind.items()):
        if len(hs) > 1: outs.append(fig_curves_overlay(hs, name or f'overlay_{kind}', root))
    return outs

# ================================================================ eval
def load_eval(csvs):
    """rows of the CSVs; rows of DROPPED_MODELS are removed and counted (load_eval.dropped)"""
    rows = []; load_eval.dropped = collections.Counter()
    for f in csvs:
        with open(f, newline='') as fh:
            for r in csv.DictReader(fh):
                if r.get('model') in DROPPED_MODELS: load_eval.dropped[r['model']] += 1; continue
                r['_src'] = f; rows.append(r)
    if load_eval.dropped: print('  eval: dropped (R16, not a separate arm):', dict(load_eval.dropped))
    if not rows: raise ValueError(f'eval: no rows in {list(csvs)}')
    return rows
load_eval.dropped = collections.Counter()

def _has(rows, col):
    return any(r.get(col) not in (None, '') for r in rows)

def eval_metrics(rows):
    """the panel rows for these CSV rows: EVAL_Y entries whose kind is present; the predictor rows use the adopted metric
    when its columns are present, else the legacy ratio panels"""
    ys = [y for y in EVAL_Y if any(r.get('kind') == y[0] for r in rows) and (y[0] != 'predictor' or _has(rows, y[1]))]
    if any(r.get('kind') == 'predictor' for r in rows) and not any(y[0] == 'predictor' for y in ys):
        ys += [y for y in EVAL_Y_LEGACY if _has(rows, y[1])]
    return ys

def _cell(r):
    return (r.get('split', ''), r['family'], int(float(r['M'])), int(float(r['Nt'])))

def write_table(rows, path):
    """the full per-cell table: one row per (split, kind, family, M, Nt, model), no aggregate"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    def fmt(v):
        x = _f(v); return '' if v in (None, '') else ('nan' if not math.isfinite(x) else f'{x:.4g}')
    with open(path, 'w', encoding='utf-8') as fh:
        pcols = ('tolq_med', 'tolq_p95', 'tolq_frac_lt1', 'tolq_max_start', 'tolq_max_later', 'tolq_n', 'tolq_n_no_eprev', 'tolq_n_excl_00',
                 'rat_tolq_med', 'rat_tolq_frac_lt1', 'med_ratio', 'max_ratio', 'med_quintic_ratio')
        pcols = tuple(c for c in pcols if _has(rows, c))
        for kind, cols in (('estimator', ('rms_log', 'max_log')), ('predictor', pcols)):
            rs = sorted((r for r in rows if r.get('kind') == kind), key=lambda r: _cell(r) + (r['model'],))
            if not rs: continue
            fh.write(f'## {kind}\n\n| split | family | M | Nt | model | ' + ' | '.join(cols) + ' | count | skipped |\n|' + '---|' * (7 + len(cols)) + '\n')
            for r in rs:
                s, fam, M, Nt = _cell(r)
                fh.write(f"| {s} | {fam} | {M} | {Nt} | {r['model']} | " + ' | '.join(fmt(r.get(c)) for c in cols) + f" | {r.get('count', '')} | {r.get('skipped', '')} |\n")
            fh.write('\n')
        fh.write('Every (split, family, M, Nt, model) cell of the input CSV is a row; no pooled value. nan = no finite record in the cell '
                 '(count 0; skipped = records with a non-finite feature, channel or target). Predictor: tolq = ||u_ML - u_1|| / (0.1 e_prev) '
                 '(R16 predictor error in stop-tolerance units; R19: an accuracy measure, not a pass count): median, p95, fraction < 1, max over start-up records (k < 3) and later records, '
                 'n used, n without e_prev, n excluded as near-0/0 (rational error < max(1e-10 ||u_1||, tol_eff), tol_eff = max(0.1 e_prev, 1e-9 (1 + ||u_1||))); rat_tolq = the same for the '
                 'rational predictor; med/max_ratio = ||u_ML - u_1|| / ||u_rat - u_1|| (kept for reference).'
                 + (f" Dropped (R16, not a separate arm): {dict(load_eval.dropped)}." if load_eval.dropped else '') + '\n')
    print('wrote', path); return path

def fig_eval(rows, name, root=None):
    """one figure per (split, family): rows of panels = metrics present, columns = M; x = Nt (log2), one line per model"""
    plt.rcParams.update(STYLE); outs = []
    models = list(dict.fromkeys(r['model'] for r in rows)); hue = _hues(models)
    groups = collections.defaultdict(list)
    for r in rows: groups[(r.get('split', ''), r['family'])].append(r)
    for (split, fam), rs in sorted(groups.items()):
        ys = eval_metrics(rs)
        Ms = sorted({int(float(r['M'])) for r in rs})
        fig, axes = plt.subplots(len(ys), len(Ms), figsize=(max(3.2 * len(Ms), 5.0), 2.6 * len(ys) + 0.5), squeeze=False, constrained_layout=True)
        csv_rows, notes, present, n_fin = [], [], [], 0
        for i, (kind, col, ylab) in enumerate(ys):
            for j, M in enumerate(Ms):
                ax = axes[i, j]
                Nts = sorted({int(float(r['Nt'])) for r in rs if int(float(r['M'])) == M})
                for m in models:
                    cell = sorted(((int(float(r['Nt'])), _f(r.get(col)), r) for r in rs if r['model'] == m and r.get('kind') == kind and int(float(r['M'])) == M), key=lambda t: t[0])
                    if not cell: continue
                    logy = col not in LINEAR_Y
                    x, y, nf, npos = _finite_pos([c[0] for c in cell], [c[1] for c in cell], f'{split} {fam} M={M} {m} {col}', log_y=logy)
                    if nf or npos: notes.append(f'{m}, M={M}, {col}: {nf} cell(s) without a finite value' + (f', {npos} non-positive' if npos else '') + ' (no point drawn; the table lists them)')
                    csv_rows += [(split, fam, M, Nt, m, kind, col, _f(v), r.get('count', ''), r.get('skipped', ''), r['_src']) for Nt, v, r in cell]
                    if len(x):
                        n_fin += len(x); _series(ax, *_gapped([c[0] for c in cell], [c[1] for c in cell], log_y=logy), hue[m])
                        if m not in present: present.append(m)
                ax.set_xscale('log', base=2)
                if col in LINEAR_Y: ax.set_ylim(-0.03, 1.03)
                else: ax.set_yscale('log')
                if Nts:
                    ax.set_xlim(min(Nts) / 1.4, max(Nts) * 1.4); ax.set_xticks(Nts); ax.set_xticklabels([str(n) for n in Nts])
                    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.tick_params(axis='x', labelsize=7)
                if i == 0: ax.set_title(rf'$M={M}$')
                if i == len(ys) - 1: ax.set_xlabel(r'$N_t$')
                if j == 0: ax.set_ylabel(ylab, fontsize=7.5)
        if n_fin == 0: plt.close(fig); raise ValueError(f'eval {split} {fam}: no finite value in any cell')
        axes[0, -1].legend([Line2D([0], [0], color=hue[m], lw=LW) for m in present], [_mtext(m) for m in present], frameon=False,
                           loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.suptitle('$' + EQ.get(fam, fam) + '$', fontsize=10)
        cap = (f"Per-cell evaluation (evaluate.py) on split {split}, family {fam}. Columns: resolution M; x: number of steps Nt (log2). "
               + ' '.join({'rms_log': 'Estimator rows: rms and max of the log10 error of the estimated local error (min(0, net) - log10(e_sharp/e_bound)).',
                           'tolq_med': 'Predictor rows (R16 predictor error in stop-tolerance units, an accuracy measure, not a pass count, R19): q = |u_ML - u_1| / (0.1 e_prev), e_prev = the estimate the corrector stop rule uses on '
                                       'that step; median, p95, fraction of records with q < 1 (linear axis), max over later records (k >= 3) and over start-up records '
                                       '(k < 3, history holds a ramp-built level); records without e_prev and near-0/0 records (rational error < max(1e-10 |u_1|, '
                                       'tol_eff), tol_eff = max(0.1 e_prev, 1e-9 (1 + |u_1|))) are excluded and counted in the table.',
                           'med_ratio': 'Predictor rows: median and max over records of |u_ML - u_{n+1}| / |u_rational - u_{n+1}| (CSV written before R16: '
                                        'no adopted-metric columns).'}[c] for _, c, _ in ys if c in ('rms_log', 'tolq_med', 'med_ratio'))
               + f" One line per model ({', '.join(models)}), same hue on every figure of this call; an isolated point is a short horizontal tick. "
               "Each point is one (family, M, Nt, model) cell; nothing is pooled. The full table (with the plain quintic's median ratio, "
               "count and skipped) is md/<name>/table.md of the same stage. " + (' '.join(notes) if notes else 'No cell dropped.')
               + (f" Rows dropped (R16, not a separate arm): {dict(load_eval.dropped)}." if load_eval.dropped else ''))
        outs.append(_save(fig, stage_of_split(split), name, f'eval_{split or "split"}_{fam}'.replace(',', '+'), cap,
                          ['split', 'family', 'M', 'Nt', 'model', 'kind', 'metric', 'value', 'count', 'skipped', 'source'], csv_rows, root))
    return outs

def evaluation(csvs, name=None, root=None):
    rows = load_eval(csvs); name = name or os.path.splitext(os.path.basename(csvs[0]))[0]
    by_stage = collections.defaultdict(list)
    for r in rows: by_stage[stage_of_split(r.get('split', ''))].append(r)
    return fig_eval(rows, name, root) + [write_table(rs, _out(st, name, 'table', 'md', root)) for st, rs in sorted(by_stage.items())]

# ================================================================ accept
def _col(header, *cands):
    low = {h.strip().lower(): h for h in header}
    for c in cands:
        if c in low: return low[c]
    return None

# Names of the trainer's D.5 gate outputs (acceptance_jax.fixed_epoch, commit e9aba3bd, rule R1 19 Oct) first; older
# names after them as fallbacks. Every lookup goes through these tuples (first match wins, case-insensitive).
CSV_COLS = dict(epoch=('epoch', 'ep'), numpy_train=('numpy_train', 'train_np', 'np_train'), jax_train=('jax_train', 'train_jax'),
                rel_train=('rel_gap_train', 'rel_train', 'gap_train'), numpy_val=('numpy_val', 'val_np', 'np_val'), jax_val=('jax_val', 'val_jax'),
                rel_val=('rel_gap_val', 'rel_val', 'gap_val'),
                ctrl_gap_train=('ctrl_gap_train', 'control_gap_train', 'rel_ctrl_train', 'ulp_gap_train'),
                ctrl_gap_val=('ctrl_gap_val', 'control_gap_val', 'rel_ctrl_val', 'ulp_gap_val', 'rel_jax_ctrl'),
                ctrl_train=('ctrl_train', 'control_train', 'ulp_train'), ctrl_val=('ctrl_val', 'control_val', 'ulp_val', 'val_ctrl'))
JSON_KEYS = dict(onset=('onset_epoch', 'onset'), pre_tol=('tol', 'pre_onset_tol', 'pre_tol'), factor=('ratio', 'ctrl_factor', 'factor'))
RULE_DEFAULT = dict(pre_tol=1e-12, factor=10.0)       # the D.5 rule (coordinator 19 Oct); used only when the JSON lacks them

def load_fixed_epoch(path):
    """D5_fixed_epoch_<net>.csv -> dict of arrays; missing columns -> None (tolerant). The numpy-JAX relative gap is
    recomputed from the curves when absent; the control gap from a control-arm loss column (ctrl_*) when absent."""
    with open(path, newline='') as fh: rd = csv.DictReader(fh); hdr = rd.fieldnames or []; rs = list(rd)
    if not rs: raise ValueError(f'{path}: no rows')
    out = {}
    for k, cands in CSV_COLS.items():
        c = _col(hdr, *cands); out[k] = None if c is None else np.array([_f(r[c]) for r in rs])
    if out['epoch'] is None: out['epoch'] = np.arange(len(rs), dtype=float)
    for s in ('train', 'val'):
        if out[f'rel_{s}'] is None and out[f'numpy_{s}'] is not None and out[f'jax_{s}'] is not None:
            out[f'rel_{s}'] = np.abs(out[f'numpy_{s}'] - out[f'jax_{s}']) / np.maximum(np.abs(out[f'numpy_{s}']), 1e-300)
        if out[f'ctrl_gap_{s}'] is None and out[f'ctrl_{s}'] is not None and out[f'jax_{s}'] is not None:
            out[f'ctrl_gap_{s}'] = np.abs(out[f'jax_{s}'] - out[f'ctrl_{s}']) / np.maximum(np.abs(out[f'jax_{s}']), 1e-300)
    return out

def load_rule(path, net):
    """onset epoch, tolerance and control ratio of one net from D5_fixed_epoch.json: nets.<net>.curve_rule first, then
    nets.<net>, then the top level. onset_epoch present and null = the control never left round-off (no onset: the tol
    bound holds on every epoch). Returns (rule dict, notes); a missing tol/ratio is the rule default, noted."""
    rule, notes = dict(onset=None, onset_known=False, **RULE_DEFAULT), []
    if not os.path.exists(path):
        return rule, [f"no {os.path.basename(path)}: onset unknown; pre-onset tolerance {RULE_DEFAULT['pre_tol']:g} and factor {RULE_DEFAULT['factor']:g} are the rule defaults"]
    try:
        with open(path) as fh: J = json.load(fh)
    except (OSError, ValueError) as e: return rule, [f'{os.path.basename(path)} unreadable ({e}); rule defaults used, onset unknown']
    N = ((J.get('nets') or {}).get(net) or {}) if isinstance(J, dict) else {}
    srcs = [s for s in ((N.get('curve_rule') if isinstance(N, dict) else None), N, J) if isinstance(s, dict)]
    for k, cands in JSON_KEYS.items():
        hit = next(((s, c) for s in srcs for c in cands if c in s), None)
        v = hit[0][hit[1]] if hit else None
        if k == 'onset' and hit and v is None: rule['onset_known'] = True; continue          # recorded: no onset
        x = _f(v)
        if v is None or not math.isfinite(x): notes.append(f'{k} not recorded in {os.path.basename(path)}' + ('' if k == 'onset' else f', rule default {rule[k]:g} used'))
        else:
            rule[k] = int(x) if k == 'onset' else x
            if k == 'onset': rule['onset_known'] = True
    return rule, notes

def load_lockstep(path):
    """lockstep_jax.py JSON -> per-epoch arrays (val_np, val_jax, val_ctrl, rel_np_jax, rel_jax_ctrl), tolerant"""
    with open(path) as fh: d = json.load(fh)
    E = d.get('epochs', d if isinstance(d, list) else [])
    if not E: raise ValueError(f'{path}: no per-epoch entries')
    g = lambda k, *alt: np.array([_f(next((e[a] for a in (k,) + alt if a in e), None)) for e in E])
    out = dict(epoch=g('ep', 'epoch'), val_np=g('val_np', 'numpy_val'), val_jax=g('val_jax', 'jax_val'), val_ctrl=g('val_ctrl', 'ctrl_val'),
               rel_np_jax=g('rel_np_jax'), rel_jax_ctrl=g('rel_jax_ctrl'))
    if not np.isfinite(out['epoch']).any(): out['epoch'] = np.arange(len(E), dtype=float)
    if not np.isfinite(out['rel_np_jax']).any(): out['rel_np_jax'] = np.abs(out['val_np'] - out['val_jax']) / np.maximum(np.abs(out['val_np']), 1e-300)
    if not np.isfinite(out['rel_jax_ctrl']).any(): out['rel_jax_ctrl'] = np.abs(out['val_jax'] - out['val_ctrl']) / np.maximum(np.abs(out['val_jax']), 1e-300)
    return out

def fig_accept(net, fe, src, lock=None, lock_src=None, rule=None, rule_notes=(), name='D5_acceptance', root=None):
    """(a) numpy vs JAX per-epoch losses; (b) numpy-JAX relative gap and the one-ulp control gap per epoch, with the
    D.5 bound: pre-onset tolerance up to the onset epoch, factor x control gap from the onset on; log y"""
    rule = rule or dict(onset=None, **RULE_DEFAULT)
    plt.rcParams.update(STYLE); fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.8), constrained_layout=True)
    rows, notes, n_fin = [], list(rule_notes), 0
    def draw(ax, x, y, label, color, ls, lw, key, source, count=True):
        nonlocal n_fin
        if y is None: notes.append(f'{key}: column absent in {os.path.basename(source)}'); return None
        xx, yy, nf, npos = _finite_pos(x, y, f'{net} {key}')
        if nf or npos: notes.append(f'{key}: {nf} non-finite' + (f' and {npos} zero (exact agreement, not drawable on log y)' if npos else '') + ' epochs dropped')
        if not len(xx): return None
        if count: n_fin += len(xx)
        _series(ax, *_gapped(x, y), color, lw=lw, ls=ls)
        rows.extend((net, key, int(e), v, source) for e, v in zip(xx, yy)); return (Line2D([0], [0], color=color, lw=lw, ls=ls), label)
    E = np.asarray(fe['epoch'], float); hA, hB = [], []
    for key, lab, c, ls, lw in (('numpy_train', r'$\mathcal{L}^{\mathrm{np}}_{\mathrm{train}}$', PALETTE[0], '-', 2.2),
                                ('jax_train', r'$\mathcal{L}^{\mathrm{jax}}_{\mathrm{train}}$', PALETTE[1], '--', 1.2),
                                ('numpy_val', r'$\mathcal{L}^{\mathrm{np}}_{\mathrm{val}}$', PALETTE[2], '-', 2.2),
                                ('jax_val', r'$\mathcal{L}^{\mathrm{jax}}_{\mathrm{val}}$', PALETTE[3], '--', 1.2)):
        h = draw(a, E, fe[key], lab, c, ls, lw, key, src); hA += [h] if h else []
    GAP = (('rel_train', r'$|\Delta\mathcal{L}_{\mathrm{train}}|/\mathcal{L}_{\mathrm{train}}$', PALETTE[0]),
           ('rel_val', r'$|\Delta\mathcal{L}_{\mathrm{val}}|/\mathcal{L}_{\mathrm{val}}$', PALETTE[2]),
           ('ctrl_gap_train', r'$|\Delta^{\mathrm{ulp}}\mathcal{L}_{\mathrm{train}}|/\mathcal{L}_{\mathrm{train}}$', PALETTE[5]),
           ('ctrl_gap_val', r'$|\Delta^{\mathrm{ulp}}\mathcal{L}_{\mathrm{val}}|/\mathcal{L}_{\mathrm{val}}$', PALETTE[6]))
    for key, lab, c in GAP:
        h = draw(b, E, fe[key], lab, c, '-', LW, key, src); hB += [h] if h else []
    # the D.5 bound: pre_tol on epochs up to the onset (whole run if no onset recorded), factor x control gap from the onset on
    on, tol, fac = rule['onset'], rule['pre_tol'], rule['factor']
    if np.isfinite(E).any():
        e_hi = float(np.nanmax(E)) if on is None else float(on)
        b.hlines(tol, float(np.nanmin(E)), e_hi, color='0.55', lw=0.8)
        lg = math.log10(tol) if tol > 0 else float('nan')
        hB.append((Line2D([0], [0], color='0.55', lw=0.8), rf'$10^{{{int(round(lg))}}}$' if math.isfinite(lg) and abs(lg - round(lg)) < 1e-9 else rf'${tol:g}$'))
        rows.extend((net, 'bound_pre_onset', int(e), tol, 'rule') for e in E[np.isfinite(E) & ((E <= e_hi) if on is None else (E < on))])
    if on is not None:
        post = E >= on
        for key, c in (('ctrl_gap_train', PALETTE[5]), ('ctrl_gap_val', PALETTE[6])):
            if fe[key] is None: continue
            sub = key.rsplit('_', 1)[1]
            lab = rf'$\max({fac:g}\,|\Delta^{{\mathrm{{ulp}}}}\mathcal{{L}}_{{\mathrm{{{sub}}}}}|/\mathcal{{L}}_{{\mathrm{{{sub}}}}},\,{_sci(tol)})$'
            h = draw(b, E[post], np.maximum(fac * fe[key][post], tol), lab, c, '--', 0.9, 'bound_' + key, src, count=False); hB += [h] if h else []
    if lock is not None:                                                    # optional extra: lockstep_jax.py (predictor)
        for key, lab, c in (('rel_np_jax', r'$|\Delta\mathcal{L}_{\mathrm{val}}|/\mathcal{L}_{\mathrm{val}}\ (\mathrm{lockstep})$', PALETTE[7]),
                            ('rel_jax_ctrl', r'$|\Delta^{\mathrm{ulp}}\mathcal{L}_{\mathrm{val}}|/\mathcal{L}_{\mathrm{val}}\ (\mathrm{lockstep})$', PALETTE[8])):
            h = draw(b, lock['epoch'], lock[key], lab, c, ':', LW, 'lockstep_' + key, lock_src); hB += [h] if h else []
    if n_fin == 0: plt.close(fig); raise ValueError(f'accept {net}: no finite positive value in {src}')
    for ax in (a, b): ax.set_yscale('log'); ax.set_xlabel(r'$e$')
    a.set_ylabel(r'$\mathrm{MSE}$'); b.set_ylabel(r'$|\Delta\mathcal{L}|/\mathcal{L}$')
    if hA: a.legend(*zip(*hA), frameon=False, loc='upper right')
    if hB: b.legend(*zip(*hB), frameon=False, loc='upper left', fontsize=7)
    fig.suptitle(_mtext({'est': 'estimator', 'pred': 'predictor'}.get(net, net)), fontsize=10)
    has_ctrl = any(fe[k] is not None for k in ('ctrl_gap_train', 'ctrl_gap_val'))
    cap = (f"D.5 fixed-epoch curve check, net {net}. Left: per-epoch training and validation MSE of the numpy trainer (thick solid) "
           f"and the JAX trainer (thin dashed), same seed, init and batch order, no early stopping (source {src}). Right: the numpy-JAX "
           "relative gap |L_numpy - L_jax| / L_numpy per epoch (train, val) and the CONTROL gap (ulp): JAX against JAX with the init "
           "moved by one ulp (np.nextafter), i.e. the round-off amplification of the training dynamics alone"
           + ('' if has_ctrl else ' (no control column in the curve file: not drawn)') + '. The D.5 bound: the thin grey horizontal line is the '
           f"pre-onset tolerance {tol:g}, drawn " + (f"up to the onset epoch {on} (onset = first epoch the control gap exceeds {tol:g})" if on is not None else
           ('over all epochs (no onset: the control gap never exceeded the tolerance)' if rule.get('onset_known') else 'over all epochs (no onset recorded)'))
           + (f"; from the onset on, the thin dashed lines are max({fac:g} x the control gap, {tol:g}) (train, val, in the control's hue); "
              "the rule asks each numpy-JAX gap to stay below the bound of the same curve" if on is not None else '')
           + '. The rule also requires the 5-seed band (D5_seedspread.json), which is not on this figure'
           + (f'. Dotted lines: lockstep_jax.py val gaps (optional extra, source {lock_src})' if lock is not None else '')
           + '. Epoch 0-based, log y. ' + (' '.join(notes) if notes else 'No epoch dropped.'))
    return _save(fig, 'training', name, f'accept_{net}', cap, ['net', 'series', 'epoch', 'value', 'source'], rows, root)

D5_SUB = 'D5'                                      # R7 location of the D.5 files: results/training/{csv,json}/D5/
def accept(d=None, lockstep=(), name='D5_acceptance', root=None):
    """d given: the curve CSVs and D5_fixed_epoch.json are read from d. Otherwise the R7 location
    (results/training/csv/D5/, results/training/json/D5/) first, then $HOI_MODELS (pre-R7 location)."""
    pairs = [(d, d)] if d else [(rdir('training', 'csv', D5_SUB), rdir('training', 'json', D5_SUB)), (paths.MODELS, paths.MODELS)]
    locks = [(p, load_lockstep(p)) for p in lockstep]; outs = []
    for net in ('est', 'pred'):
        hit = next(((os.path.join(c, f'D5_fixed_epoch_{net}.csv'), os.path.join(j, 'D5_fixed_epoch.json')) for c, j in pairs
                    if os.path.exists(os.path.join(c, f'D5_fixed_epoch_{net}.csv'))), None)
        if hit is None: print(f'  no D5_fixed_epoch_{net}.csv in {[c for c, _ in pairs]}'); continue
        lk = locks[0] if (net == 'pred' and locks) else (None, None); rule, rn = load_rule(hit[1], net)
        outs.append(fig_accept(net, load_fixed_epoch(hit[0]), hit[0], lk[1], lk[0], rule, rn, name, root))
    if not outs: raise FileNotFoundError(f'accept: no D5_fixed_epoch_<est|pred>.csv in {[c for c, _ in pairs]}')
    return outs

# ================================================================ CLI
def main(argv):
    if not argv or argv[0] not in ('curves', 'eval', 'accept', 'all'): raise SystemExit(__doc__)
    cmd, a = argv[0], argv[1:]
    def opt(k, dflt=None):
        return a[a.index(k) + 1] if k in a else dflt
    flags = {'--name', '--out', '--dir', '--lockstep', '--models', '--csv'}
    pos = [x for i, x in enumerate(a) if x not in flags and (i == 0 or a[i - 1] not in flags)]
    root, name = opt('--out'), opt('--name')
    locks = [a[i + 1] for i, x in enumerate(a) if x == '--lockstep']
    if cmd == 'curves': return curves(pos, name, root)
    if cmd == 'eval': return evaluation(pos, name, root)
    if cmd == 'accept': return accept(opt('--dir'), locks, name or 'D5_acceptance', root)
    outs = []
    if opt('--models'): outs += curves(opt('--models').split(','), None, root)
    if opt('--csv'): outs += evaluation(opt('--csv').split(','), None, root)
    try: outs += accept(opt('--dir'), locks, 'D5_acceptance', root)
    except FileNotFoundError as e: print('  accept skipped:', e)
    return outs

if __name__ == '__main__':
    main(sys.argv[1:])
