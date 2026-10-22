"""ml3d/plots3d.py -- the plots of the 3-D lane: training artefacts, network inputs (3-D slices and projections) and the
comparator-style performance plots of the in-loop evaluation.  3-D counterpart of HOI training_artefacts.py (curves, band
table, network inputs) and HOI benchmark/perf_plots.py (error vs cost per scheme, the ML arms in distinct colours).

Binding plot rules (Sanaa): every title is 'Step N: ...' in words with the formula in LaTeX (mathtext); no code names on any
canvas (no file, net, arm or case identifiers: the arms are named in words, e.g. 'pass correction in the loop'); imshow
interpolation='gaussian' ALWAYS; the 'seismic' map only for signed fields (symmetric limits), a sequential map otherwise;
aspect preserved ('equal' on the grid); captions go to md (one captions.md per output folder of PNGs), never on the canvas;
output folders hold PNG only: <out>/<sub>/png/*.png, <out>/<sub>/md/captions.md (sub = training_20261022/<model>,
fields_20261022/<case>, performance_20261022/<case>; V:/PLAN_3D_SAVE_TREE.md).

  python -B -m ml3d.plots3d all --models MODELS --root DATA --eval EVALDIR --out OUT [--names n2,n3,p1] [--split val]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(HERE)
if SI not in sys.path:
    sys.path.insert(0, SI)

STEP_TITLE = {'N2': r'Step 2: pass correction $y=(u^*-u^{(k)}-\delta u_k)/s$',
              'N3': r'Step 3: estimator $\log_{10}(e_{\rm sharp}/e_{\rm bound})$',
              'P1': r'Step 1: predictor $(u_{n+1}-u_Q)/s_Q$'}
FIELD_TEX = (r'\rho', r'\rho u', r'\rho v', r'\rho w', r'E')
ARM_WORDS = {'base': 'three-step scheme, no nets', 'N2': 'pass correction in the loop', 'N3': 'learned estimate',
             'P1': 'learned predictor', 'all': 'all three nets'}
ARM_COLOUR = {'base': 'k', 'N2': 'C0', 'N3': 'C2', 'P1': 'C3', 'all': 'C1'}


TRAINING, FIELDS, PERFORMANCE = 'training_20261022', 'fields_20261022', 'performance_20261022'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


class Captions:
    """one captions.md per PNG folder"""

    def __init__(self, out, sub, md_name='captions.md'):
        """out/<sub>/png + out/<sub>/md (V:/PLAN_3D_SAVE_TREE.md: sub = training_20261022/<model>, fields_20261022/<case>,
        performance_20261022/<case>)"""
        self.png = os.path.join(out, sub, 'png')
        self.md = os.path.join(out, sub, 'md')
        self.md_name = md_name
        os.makedirs(self.png, exist_ok=True)
        os.makedirs(self.md, exist_ok=True)
        self.items = []

    def save(self, fig, stem, caption):
        p = os.path.join(self.png, stem + '.png')
        fig.savefig(p, dpi=130, bbox_inches='tight')
        _plt().close(fig)
        self.items.append((stem, caption))
        return p

    def write(self):
        with open(os.path.join(self.md, self.md_name), 'w', encoding='utf-8') as fh:
            for stem, cap in self.items:
                fh.write('**%s.png**: %s\n\n' % (stem, cap))
        return os.path.join(self.md, self.md_name)


# ------------------------------------------------------------------------------------------------ fields
def _signed(a):
    return float(np.min(a)) < 0.0 < float(np.max(a))


def show(ax, a, signed=None):
    """one 2-D panel: gaussian interpolation, equal aspect, seismic with symmetric limits for a signed field"""
    a = np.asarray(a, dtype=float)
    sg = _signed(a) if signed is None else signed
    if sg:
        m = float(np.max(np.abs(a))) or 1.0
        im = ax.imshow(a.T, origin='lower', cmap='seismic', vmin=-m, vmax=m, interpolation='gaussian', aspect='equal')
    else:
        im = ax.imshow(a.T, origin='lower', cmap='viridis', interpolation='gaussian', aspect='equal')
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def views(a):
    """three mid-plane slices and the three axis means of a (n1, n2, n3) field"""
    n = a.shape
    return ([a[n[0] // 2], a[:, n[1] // 2], a[:, :, n[2] // 2]], [a.mean(0), a.mean(1), a.mean(2)])


def plot_field_views(cap, stem, a, label_tex, title, caption):
    plt = _plt()
    sl, pr = views(np.asarray(a, dtype=float))
    fig, axs = plt.subplots(2, 3, figsize=(9, 6.2))
    names = [r'$x$ mid-plane', r'$y$ mid-plane', r'$z$ mid-plane', r'mean over $x$', r'mean over $y$', r'mean over $z$']
    sg = _signed(a)
    for ax, v, nm in zip(axs.ravel(), sl + pr, names):
        im = show(ax, v, sg)
        ax.set_title(nm, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title + '\n' + label_tex, fontsize=11)
    return cap.save(fig, stem, caption)


def n2_channel_tex(i):
    f = i % 5
    if i < 5:
        return r'$\delta u_k[%s]/s_d$' % FIELD_TEX[f]
    if i < 10:
        return r'$\delta u_{k-1}[%s]/s_d$' % FIELD_TEX[f]
    if i < 15:
        return r'$(u^{(k)}-u_n)[%s]/s_u$' % FIELD_TEX[f]
    return [r'$\kappa/\max\kappa$', r'$(|\mathbf{v}|+c)/\max(|\mathbf{v}|+c)$'][i - 15]


def plot_network_inputs_n2(cap, x, y, tag, channels=(0, 4, 5, 9, 14, 15, 16)):
    """mid-plane slices of the chosen N_2 input channels and of the target (energy field) of one crop"""
    plt = _plt()
    sel = list(channels)
    fig, axs = plt.subplots(1, len(sel) + 1, figsize=(2.3 * (len(sel) + 1), 2.8))
    for ax, i in zip(axs, sel):
        a = np.asarray(x[i])
        im = show(ax, a[:, :, a.shape[2] // 2])
        ax.set_title(n2_channel_tex(i), fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    a = np.asarray(y[4])
    im = show(axs[-1], a[:, :, a.shape[2] // 2])
    axs[-1].set_title(r'target $y[E]$', fontsize=8)
    fig.colorbar(im, ax=axs[-1], fraction=0.046, pad=0.04)
    fig.suptitle(r'Step 2: network inputs on the $z$ mid-plane, $s_d=\max|\delta u_k|$, $s_u=\max|u^{(k)}-u_n|$', fontsize=10)
    return cap.save(fig, 'network_inputs_' + tag,
                    'Inputs of the pass-correction net for one stored crop (z mid-plane): the Picard increment and the '
                    'previous one divided by s_d (the per-field max of |delta u_k| over the full field), the distance to '
                    'u_n divided by s_u, the diffusivity and the speed divided by their maxima; last panel: the target '
                    'y = (u* - u^(k) - delta u_k)/s on the energy field, s = max(q, 1e-3) s_d.')


# ------------------------------------------------------------------------------------------------ training artefacts
def plot_history(cap, meta, stem):
    plt = _plt()
    H = np.asarray(meta['history'], dtype=float)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogy(H[:, 0], H[:, 1], 'C0', label='training')
    ax.semilogy(H[:, 0], H[:, 2], 'C1', label='validation')
    ax.axvline(meta['best_epoch'], color='0.5', lw=0.8)
    ax.set_xlabel('epoch')
    ax.set_ylabel(r'$\mathcal{L}$')
    ax.legend(frameon=False)
    ax.set_title(STEP_TITLE.get(meta['kind'], 'Step: training'), fontsize=10)
    return cap.save(fig, stem, 'Training and validation loss per epoch (%s); the vertical line marks the epoch whose '
                               'weights were kept. Loss: %s.' % (meta.get('schedule', ''), meta.get('loss', 'mse')))


def plot_band_table(cap, meta, stem):
    bt = meta.get('band_table') or {}
    if 'all' not in bt:
        return None
    plt = _plt()
    keys = list(bt['all'])
    ev = [bt['all'][k][0] if bt['all'][k][0] is not None else np.nan for k in keys]
    n = [bt['all'][k][1] for k in keys]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(range(len(keys)), ev, color='C0')
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([r'$q\in[%s)$' % k[2:-1] for k in keys], fontsize=8)
    ax.set_ylabel(r'$1-\overline{|y-\hat y|^2}/\overline{|y|^2}$')
    ax.axhline(0.0, color='k', lw=0.6)
    ax.set_title(r'Step 2: explained variance by contraction rate $q$', fontsize=10)
    return cap.save(fig, stem, 'Explained variance of the pass-correction target on the validation records, per band of '
                               'the contraction rate q; samples per band: %s.' % n)


# ------------------------------------------------------------------------------------------------ performance
def plot_inloop(cap, rows, stem, cost='n_f'):
    """error against the scheme without nets vs cost, one marker per arm and rung, ML arms in distinct colours"""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    seen = set()
    for r in rows:
        e, c = r.get('err_vs_base'), r.get(cost)
        if c is None or e is None:
            continue
        e = max(float(e), 1e-17)
        arm = r['arm']
        ax.loglog([c], [e], 'o', color=ARM_COLOUR.get(arm, 'C7'),
                  label=None if arm in seen else ARM_WORDS.get(arm, 'arm'))
        seen.add(arm)
    ax.set_xlabel({'n_f': r'right-hand-side evaluations $n_f$', 'wall_s': r'wall time [s]'}.get(cost, cost))
    ax.set_ylabel(r'$\|u_{\rm arm}(T)-u_{\rm base}(T)\|_w/\|u_{\rm base}(T)\|_w$')
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(r'Step 4: nets in the loop, deviation from the three-step scheme vs cost', fontsize=10)
    return cap.save(fig, stem, 'Each marker is one run (case, grid, step); the scheme without nets sits at the floor '
                               '1e-17 by construction. Cost on the x axis: %s.' % cost)


def all_plots(models, out, names=None, eval_dir=None, root=None, split=None):
    from ml3d import models3d
    files = []
    for nm in names or sorted(os.listdir(models)):
        d = os.path.join(models, nm)
        if not models3d.is_3d_model(d):
            continue
        cap = Captions(out, os.path.join(TRAINING, nm))
        m = models3d.load_manifest(d)
        if m.get('history'):
            files.append(plot_history(cap, m, 'history'))
        if m['kind'] == 'N2':
            f = plot_band_table(cap, m, 'band_table')
            if f:
                files.append(f)
        cap.write()
    if root and split and names:
        n2 = [nm for nm in names if models3d.is_3d_model(os.path.join(models, nm))
              and models3d.load_manifest(os.path.join(models, nm))['kind'] == 'N2']
        if n2:
            from ml3d.v3 import train as T
            m = models3d.load_manifest(os.path.join(models, n2[0]))
            rows = T.load_passes(split, root, per_run=3)
            X, C, Y, Q, _ = T.build_n2(rows[:12], tuple(np.asarray(c) for c in m['consts']))   # pass 0 and floor rows drop out
            capi = Captions(out, os.path.join(TRAINING, n2[0]), 'captions_network_inputs.md')
            for i in range(min(2, len(X))):
                files.append(plot_network_inputs_n2(capi, X[i], Y[i], str(i)))
            if rows:
                capf = Captions(out, os.path.join(FIELDS, str(rows[0].get('case', 'case'))))
                files.append(plot_field_views(capf, 'dstar_energy', rows[0]['dstar'][4], r'$(u^*-u^{(k)})[E]$',
                                              r'Step 2: distance of a pass iterate to the fixed point',
                                              'Energy field of u* - u^(k) (fixed point minus the pass iterate) on one stored '
                                              'crop: three mid-plane slices (top) and the three axis means (bottom).'))
                capf.write()
            capi.write()
    if eval_dir:
        p = [os.path.join(d, f) for d, _, fs in os.walk(eval_dir) if os.path.basename(d) == 'json'
             for f in fs if f.startswith('inloop_') and f.endswith('.json')]   # <inloop_20261022>/<arm>/<case>/json/
        if p:
            rows = [r for f in sorted(p) for r in json.load(open(f))]
            for case in sorted({r.get('case') for r in rows if r.get('case')}):
                capp = Captions(out, os.path.join(PERFORMANCE, case))
                rc = [r for r in rows if r.get('case') == case]
                files.append(plot_inloop(capp, rc, 'inloop_nf', 'n_f'))
                files.append(plot_inloop(capp, rc, 'inloop_wall', 'wall_s'))
                capp.write()
    return files


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] in ('-h', '--help') or '--help' in a:
        print(__doc__)
        sys.exit(0)

    def opt(k, d, f=str):
        return f(a[a.index(k) + 1]) if k in a else d
    nm = opt('--names', None)
    print('\n'.join(all_plots(opt('--models', None), opt('--out', None), nm.split(',') if nm else None,
                              opt('--eval', None), opt('--root', None), opt('--split', None))))
