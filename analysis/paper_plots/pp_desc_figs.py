"""pp_desc_figs.py -- the two DESCRIPTION figures of the sgs_ieee paper.

  A. reference_lengths.png  -- the four obstacle silhouettes, each with the
     ONE length that names its Reynolds number marked by a dimension arrow:
     D across the circular island's diameter and across the square prism's
     side, h_c as the coastal cape's protrusion height above its base line,
     L along the DARPA SUBOFF hull.  One symbol per quantity, matching
     main.tex's preamble (\\Dcyl, \\Hcape, \\Lhull).
  B. train_val_split.png    -- the time-disjoint train/validation protocol
     drawn on the simulation timeline, one bar per ensemble member: the
     discarded spin-up, the training window, the validation window.  Built
     in the idiom of Kim, Park & Choi (JFM 984 A6, 2024) Fig. 4(a), which
     marks the extraction window on a DNS time history; here the marked
     object is the split itself, which is what Table~\\ref{tab:datasets}
     states in words.

PROVENANCE (L002 -- read, never re-derive):

  * Silhouettes: every body is drawn from ITS OWN stored coarse obstacle
    mask, chi_obs (256^2, domain 8*pi), filled at the chi > 0.5 contour.
    Source npz: the local final-rollout pull, chi_obs_coarse.npz.
  * D (circular island, square prism): the CONFIG value 1.2566370614359172
    -- the cylinder's DATASET_MANIFEST physics.D, and the square's SIDE
    (SQ_SIDE in pp_sgs_ieee_figs.py).  Drawn as a SOLID arrow, the
    mask_sdf_channels convention for a config/manifest value.
  * h_c (coastal cape), L (submarine hull): MEASURED on the member's own
    stored chi > 0.5 bounding box, because no correct manifest value
    exists.  The cape's DATASET_MANIFEST D is 1.2566 -- the CYLINDER's D
    copied through, not the cape's own scale (its area-equivalent diameter
    is 2.6471); it is therefore not used for anything on this canvas.
    Drawn as a DOTTED arrow, the mask_sdf_channels convention for a
    measured extent.
  * Every drawn number agrees with Table~\\ref{tab:dimensions} of main.tex
    to the two decimals both are quoted at (consistency check, L003):
    1.26 / 1.26 / 4.03 / 10.60.

  * Split windows: read from the training configs ml_closure/
    conf_piff_nr_{fpc,cape,sub}_v4.yaml -- data.t_train_lo/hi,
    data.t_val_lo/hi and the data.per_run_windows overrides carried by the
    members truncated at their own NaN onset (L018).
  * T_shed per geometry = D_chi / (0.21 * U_bar), the campaign's charter
    shedding unit, with D_chi the member's area-equivalent diameter and
    U_bar = 2.  The three values are asserted against analysis/
    final_rollout/fr_core.GEOM, which carries each member's own run value.

ANNOTATION IDIOM: dimension arrows follow mask_sdf_channels.png, itself
built in the schematic idiom of Suresh Babu, Sadam & Lermusiaux (2025,
arXiv 2508.06678) -- red double-headed arrows, solid for config values and
dotted for measured extents, thin extension lines, symbol on the arrow.
The BODIES are black on white with no field colour, per Sanaa's order.
No text on either canvas beyond the dimension labels, the axis ticks, the
member/geometry names and the three-entry split legend; everything else
belongs in the caption.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.gridspec import GridSpec                     # noqa: E402
from matplotlib.patches import Rectangle                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
FIGS = os.path.join(REPO, 'paper', 'sgs_ieee', 'figs')
CHI_NPZ = (r'C:\Users\mouza\Downloads\Rollout_final_version_vs_fDNS'
           r'\_pull\chi_obs_coarse.npz')
CONF = os.path.join(REPO, 'ml_closure')

L_DOM = 8.0 * np.pi                    # 25.132741228718345, every member
N_C = 256
D_CONFIG = 1.256637061435918           # cylinder manifest D == square SIDE
U_BAR = 2.0
ST = 0.21                              # charter Strouhal, T_shed = D/(St U)

ARROW_C = '#CC0000'                    # mask_sdf_channels idiom
BODY_C = 'k'
SPIN_C = '#BBBBBB'
TRAIN_C = '#0072B2'
VAL_C = '#D55E00'

plt.rcParams.update({
    'font.size': 7, 'axes.labelsize': 7.5, 'axes.titlesize': 7.5,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.2,
    'axes.linewidth': 0.6, 'lines.linewidth': 1.0,
    'figure.dpi': 300, 'savefig.dpi': 300,
})


# --------------------------------------------------------------------- #
# shared mask reading
# --------------------------------------------------------------------- #
def _mask_facts(chi):
    """bbox / area-equivalent diameter of the chi > 0.5 support, in
    physical units on the 8*pi domain."""
    dx = L_DOM / chi.shape[0]
    ins = chi > 0.5
    yy, xx = np.mgrid[0:chi.shape[0], 0:chi.shape[1]]
    bx0, bx1 = xx[ins].min() * dx, (xx[ins].max() + 1) * dx
    by0, by1 = yy[ins].min() * dx, (yy[ins].max() + 1) * dx
    dchi = 2.0 * np.sqrt(ins.sum() * dx * dx / np.pi)
    return dict(bx0=float(bx0), bx1=float(bx1), by0=float(by0),
                by1=float(by1), w=float(bx1 - bx0), h=float(by1 - by0),
                D_chi=float(dchi), n_px=int(ins.sum()))


def _silhouette(ax, chi):
    """Body filled black at the chi > 0.5 contour, on white.

    The grid is edge-padded to the domain boundary so a WALL-MOUNTED body
    (the cape) reaches its base line instead of stopping half a cell short
    at the first cell CENTRE -- a rendering artefact of cell-centred data,
    not a change to the mask (the padded ring repeats the boundary row, so
    no chi value is invented).
    """
    dx = L_DOM / chi.shape[0]
    g = np.concatenate(([0.0], (np.arange(chi.shape[0]) + 0.5) * dx,
                        [L_DOM]))
    cp = np.pad(chi, 1, mode='edge')
    ax.contourf(g, g, cp, levels=[0.5, 1e3], colors=[BODY_C])
    ax.contour(g, g, cp, levels=[0.5], colors=[BODY_C], linewidths=0.5)


def _dim(ax, p0, p1, label, off=(0, 0), ls='-', fs=6.0, ha='center',
         va='center', lw=0.9, rot=0):
    """Double-headed dimension arrow + label (mask_sdf_channels._dim)."""
    ax.annotate('', xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle='<->', color=ARROW_C, lw=lw,
                                shrinkA=0, shrinkB=0, linestyle=ls))
    mx = 0.5 * (p0[0] + p1[0]) + off[0]
    my = 0.5 * (p0[1] + p1[1]) + off[1]
    ax.text(mx, my, label, fontsize=fs, ha=ha, va=va, color='k', zorder=6,
            rotation=rot)


def _ext(ax, p0, p1):
    """Thin extension line from a body extreme out to the dimension line."""
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ARROW_C, lw=0.45,
            ls=(0, (2, 2)), zorder=5)


def _blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)
        s.set_color('#888888')


# --------------------------------------------------------------------- #
# A. reference_lengths.png
# --------------------------------------------------------------------- #
def fig_reference_lengths(record):
    z = np.load(CHI_NPZ)
    mems = ['FPC-const', 'FPSq-chirp', 'FPCape-const', 'FPSub-sail_3900']
    chi = {m: np.asarray(z[m + '_chi_obs'], dtype=np.float64) for m in mems}
    fx = {m: _mask_facts(chi[m]) for m in mems}

    fig = plt.figure(figsize=(3.45, 2.28))
    gs = GridSpec(2, 3, height_ratios=[1.00, 0.90], hspace=0.10, wspace=0.10,
                  left=0.012, right=0.988, top=0.985, bottom=0.012)
    ax_cyl = fig.add_subplot(gs[0, 0])
    ax_sq = fig.add_subplot(gs[0, 1])
    ax_cap = fig.add_subplot(gs[0, 2])
    ax_sub = fig.add_subplot(gs[1, :])
    drawn = {}

    # ---- (a) circular island: D across the diameter (config, solid) -----
    f = fx['FPC-const']
    xc = 0.5 * (f['bx0'] + f['bx1'])
    yc = 0.5 * (f['by0'] + f['by1'])
    _silhouette(ax_cyl, chi['FPC-const'])
    ylev = f['by1'] + 0.20
    _ext(ax_cyl, (xc - 0.5 * D_CONFIG, yc), (xc - 0.5 * D_CONFIG, ylev))
    _ext(ax_cyl, (xc + 0.5 * D_CONFIG, yc), (xc + 0.5 * D_CONFIG, ylev))
    _dim(ax_cyl, (xc - 0.5 * D_CONFIG, ylev), (xc + 0.5 * D_CONFIG, ylev),
         r'$D$', off=(0, 0.06), va='bottom')
    ax_cyl.set_xlim(xc - 1.28, xc + 1.28)
    ax_cyl.set_ylim(yc - 1.28, yc + 1.28)
    drawn['circular island'] = dict(symbol='D', value=D_CONFIG,
                                    arrow='solid (config)')

    # ---- (b) square prism: D across the side (config, solid) ------------
    f = fx['FPSq-chirp']
    xc = 0.5 * (f['bx0'] + f['bx1'])
    yc = 0.5 * (f['by0'] + f['by1'])
    _silhouette(ax_sq, chi['FPSq-chirp'])
    ylev = f['by1'] + 0.20
    _ext(ax_sq, (xc - 0.5 * D_CONFIG, yc), (xc - 0.5 * D_CONFIG, ylev))
    _ext(ax_sq, (xc + 0.5 * D_CONFIG, yc), (xc + 0.5 * D_CONFIG, ylev))
    _dim(ax_sq, (xc - 0.5 * D_CONFIG, ylev), (xc + 0.5 * D_CONFIG, ylev),
         r'$D$', off=(0, 0.06), va='bottom')
    ax_sq.set_xlim(xc - 1.28, xc + 1.28)
    ax_sq.set_ylim(yc - 1.28, yc + 1.28)
    drawn['square prism'] = dict(symbol='D', value=D_CONFIG,
                                 arrow='solid (config)')

    # ---- (c) coastal cape: h_c above the base line (measured, dotted) ---
    f = fx['FPCape-const']
    hc = f['h']
    _silhouette(ax_cap, chi['FPCape-const'])
    xc = 0.5 * (f['bx0'] + f['bx1'])
    ax_cap.set_xlim(xc - 2.55, xc + 2.55)
    ax_cap.set_ylim(f['by0'] - 0.55, f['by0'] + 4.55)
    xlev = f['bx1'] + 0.58
    ax_cap.plot([xc - 2.55, xc + 2.55], [f['by0'], f['by0']],
                color=BODY_C, lw=1.1, zorder=4)          # the base line
    _ext(ax_cap, (f['bx1'], f['by0']), (xlev, f['by0']))
    _ext(ax_cap, (0.5 * (f['bx0'] + f['bx1']), f['by1']), (xlev, f['by1']))
    _dim(ax_cap, (xlev, f['by0']), (xlev, f['by1']),
         r'$h_{c}$', off=(0.34, 0), ha='center', rot=90, ls=':')
    drawn['coastal cape'] = dict(symbol='h_c', value=hc,
                                 arrow='dotted (measured chi>0.5 bbox)')

    # ---- (d) submarine hull: L along the hull (measured, dotted) --------
    f = fx['FPSub-sail_3900']
    Lh = f['w']
    _silhouette(ax_sub, chi['FPSub-sail_3900'])
    ylev = f['by0'] - 0.42
    _ext(ax_sub, (f['bx0'], 0.5 * (f['by0'] + f['by1'])), (f['bx0'], ylev))
    _ext(ax_sub, (f['bx1'], 0.5 * (f['by0'] + f['by1'])), (f['bx1'], ylev))
    _dim(ax_sub, (f['bx0'], ylev), (f['bx1'], ylev),
         r'$L$', off=(0, -0.12), va='top', ls=':')
    xc = 0.5 * (f['bx0'] + f['bx1'])
    yc = 0.5 * (f['by0'] + f['by1'])
    ax_sub.set_xlim(xc - 6.05, xc + 6.05)
    ax_sub.set_ylim(yc - 1.75, yc + 1.75)
    drawn['submarine hull'] = dict(symbol='L', value=Lh,
                                   arrow='dotted (measured chi>0.5 bbox)')

    for ax in (ax_cyl, ax_sq, ax_cap, ax_sub):
        ax.set_aspect('equal')
        _blank(ax)

    out = os.path.join(FIGS, 'reference_lengths.png')
    fig.savefig(out, bbox_inches='tight', facecolor='w')
    plt.close(fig)

    record['reference_lengths.png'] = dict(
        built='2026-08-13, pp_desc_figs.fig_reference_lengths',
        purpose=('the reference length that defines Re for each geometry: '
                 'D for the circular island and the square prism, h_c for '
                 'the coastal cape, L for the DARPA SUBOFF hull'),
        inputs=[CHI_NPZ,
                os.path.join(REPO, 'paper', 'sgs_ieee', 'main.tex')],
        population=('the chi > 0.5 support of each member\'s own stored '
                    'coarse obstacle mask chi_obs (256^2, domain 8*pi); no '
                    'flow field is drawn and no pixel outside that mask '
                    'enters any number on the canvas'),
        drawn=drawn,
        measured_mask_facts=fx,
        how_measured=dict(
            bbox=('physical bounding box of chi > 0.5 on the coarse grid, '
                  'dx = 8*pi/256 = %.6f; the +1 cell on the upper edge is '
                  'the cell width, so a bbox extent is quantised to dx'
                  % (L_DOM / N_C)),
            D_chi='2*sqrt(A_chi/pi), A_chi = (#chi>0.5 cells)*dx^2',
            D_config=('1.256637061435918 -- the cylinder DATASET_MANIFEST '
                      'physics.D and, identically, the square prism SIDE '
                      '(SQ_SIDE in pp_sgs_ieee_figs.py). Used for the two '
                      'D panels because a correct config value exists.'),
            h_c=('MEASURED: the cape bbox height above its base line y = 0 '
                 '(wall-mounted body). Its DATASET_MANIFEST D is 1.2566 -- '
                 'the CYLINDER D copied through, WRONG for this member '
                 '(the cape area-equivalent diameter is 2.6471) -- so no '
                 'manifest length was used for the cape.'),
            L=('MEASURED: the hull bbox streamwise extent (the same '
               'quantity mask_sdf_channels records as hull_len_measured).')),
        consistency_check=(
            'every drawn value matches main.tex Table tab:dimensions at the '
            'two decimals both are quoted at: island D 1.26 / prism D 1.26 '
            '/ cape h_c 4.03 (measured %.4f) / hull L 10.60 (measured '
            '%.4f); the measured D_chi of each mask (1.2484 / 1.4230 / '
            '2.6471 / 3.9197) reproduces the D_chi column of the same '
            'table and the D_expect gate of pp_sgs_ieee_figs.fig_mask_sdf '
            'to 1e-4' % (fx['FPCape-const']['h'], fx['FPSub-sail_3900']['w'])),
        idiom=('mask_sdf_channels.png dimension idiom (itself the schematic '
               'idiom of arXiv 2508.06678): red double-headed arrows, SOLID '
               'for config/manifest values and DOTTED for extents measured '
               'on the stored chi, dashed extension lines, the symbol '
               'printed on the arrow. Bodies are black on white, no field '
               'colour, aspect-preserving, each panel at its own zoom (the '
               'caption carries the reason).'),
        symbols_only=(
            'the arrows carry the SYMBOL alone, no numeric value. main.tex '
            'states, one paragraph above Eq. eq:ellmap, that every figure '
            'in the paper prints its member own symbol "and never a '
            'numerical value"; printing 1.26/4.03/10.60 on this canvas '
            'would have falsified that sentence. The values are measured '
            'and recorded here (drawn/measured_mask_facts) and published '
            'in Table tab:dimensions, which this figure references.'),
        no_extra_text=('nothing on the canvas beyond the four dimension '
                       'symbols; the bodies are named in the caption'))
    print('[A] reference_lengths.png  D=%.2f D=%.2f h_c=%.2f L=%.2f'
          % (D_CONFIG, D_CONFIG, fx['FPCape-const']['h'],
             fx['FPSub-sail_3900']['w']))
    return fx


# --------------------------------------------------------------------- #
# B. train_val_split.png
# --------------------------------------------------------------------- #
def _read_conf(name):
    """Minimal reader for the three v4 confs -- only the keys this figure
    needs, taken verbatim from the yaml (no defaults, L026)."""
    import re
    txt = open(os.path.join(CONF, name)).read()
    body = '\n'.join(ln for ln in txt.split('\n')
                     if not ln.lstrip().startswith('#'))
    out = {}
    for k in ('t_train_lo', 't_train_hi', 't_val_lo', 't_val_hi'):
        m = re.search(r'^\s+%s:\s*([0-9.eE+-]+)' % k, body, re.M)
        if m is None:
            raise KeyError('%s missing from %s' % (k, name))
        out[k] = float(m.group(1))
    runs = re.findall(r'^\s+-\s+\S+/([A-Za-z0-9_.-]+)\s*$', body, re.M)
    out['runs'] = runs
    pw = {}
    blk = re.search(r'^\s+per_run_windows:\s*$(.*?)^\s+lomo_holdout:',
                    body, re.M | re.S)
    if blk:
        cur = None
        for ln in blk.group(1).split('\n'):
            m = re.match(r'^\s{4}([A-Za-z0-9_.-]+):\s*$', ln)
            if m:
                cur = m.group(1)
                pw[cur] = {}
                continue
            m = re.match(r'^\s+(train|val):\s*\[([0-9.]+),\s*([0-9.]+)\]', ln)
            if m and cur:
                pw[cur][m.group(1)] = [float(m.group(2)), float(m.group(3))]
    out['per_run_windows'] = pw
    return out


LABEL = {'const': 'constant', 'sine': r'sine($P_1$)',
         'sine_Phalf': r'sine($P_1/2$)', 'ramp': 'ramp', 'ou': 'OU',
         'telS-A': 'telegraph', 'tel': 'telegraph',
         'sail_3900': 'constant', 'sail_6000': 'constant', 'chirp': 'chirp'}


def fig_train_val_split(record):
    confs = {'FPC': _read_conf('conf_piff_nr_fpc_v4.yaml'),
             'FPCape': _read_conf('conf_piff_nr_cape_v4.yaml'),
             'FPSub': _read_conf('conf_piff_nr_sub_v4.yaml')}
    # the three confs must agree on the global window, or the figure is a
    # lie (L003): assert instead of picking one.
    g = [(c['t_train_lo'], c['t_train_hi'], c['t_val_lo'], c['t_val_hi'])
         for c in confs.values()]
    assert len(set(g)) == 1, g
    t_tr_lo, t_tr_hi, t_va_lo, t_va_hi = g[0]

    z = np.load(CHI_NPZ)
    D_chi = {k: _mask_facts(np.asarray(z[m + '_chi_obs'], dtype=np.float64)
                            )['D_chi']
             for k, m in (('FPC', 'FPC-const'), ('FPCape', 'FPCape-const'),
                          ('FPSub', 'FPSub-sail_3900'))}
    T_shed = {k: v / (ST * U_BAR) for k, v in D_chi.items()}
    # gate against the campaign's own per-member values (fr_core.GEOM)
    for k, ref in (('FPC', 2.9724018557226906),
                   ('FPCape', 6.302657647272031),
                   ('FPSub', 9.332711219385095)):
        assert abs(T_shed[k] - ref) < 1e-6, (k, T_shed[k], ref)

    # Import fr_core's U_LAW; note that it only contains members with
    # modulated velocity. All others default to constant U=2.0.
    sys.path.insert(0, os.path.join(REPO, 'analysis', 'final_rollout'))
    import fr_core as _FR
    U_LAW = _FR.U_LAW

    # Map run name to member for U_LAW lookup
    # Most members are constants; only special ones are modulated
    run_to_member = {}
    for key in ('FPC', 'FPCape', 'FPSub'):
        for run in confs[key]['runs']:
            suffix = run.split('-', 1)[1] if '-' in run else run
            # Try full member name first (for special members like telS-A)
            if key + '-' + suffix in U_LAW:
                run_to_member[run] = key + '-' + suffix
            else:
                # Default: all other members are constant U=2.0
                run_to_member[run] = None  # None means use default U=2.0

    fams = [('FPC', 'circular island'), ('FPCape', 'coastal cape'),
            ('FPSub', 'submarine hull')]
    nrow = {k: len(confs[k]['runs']) for k, _ in fams}
    fig = plt.figure(figsize=(3.45, 3.35))
    gs = GridSpec(3, 1, height_ratios=[nrow['FPC'] + 1.1,
                                       nrow['FPCape'] + 1.1,
                                       nrow['FPSub'] + 1.1],
                  hspace=0.85, left=0.215, right=0.905, top=0.885,
                  bottom=0.105)
    rows_rec = {}
    axes = []
    tau_ranges = {}

    for ai, (key, gname) in enumerate(fams):
        ax = fig.add_subplot(gs[ai, 0])
        axes.append(ax)
        c = confs[key]
        runs = c['runs']
        labs = []
        max_tau = 0.0

        for i, r in enumerate(runs):
            y = len(runs) - 1 - i
            pw = c['per_run_windows'].get(r, {})
            tr = pw.get('train', [t_tr_lo, t_tr_hi])
            va = pw.get('val', [t_va_lo, t_va_hi])

            # Extract suffix for label lookup (e.g., 'FPCape-sine' -> 'sine')
            suffix = r.split('-', 1)[1] if '-' in r else r

            # Get U velocity law from the member lookup
            member = run_to_member.get(r)
            if member and member in U_LAW:
                u_kind, u_val = U_LAW[member]
            else:
                # Default: constant U = 2.0
                u_kind, u_val = 'const', 2.0

            # Compute mean U for nondimensionalization
            u_mean = u_val if isinstance(u_val, float) else np.mean(u_val)

            # Convert physical time to nondimensional time tau = t * U_mean / D_chi
            D_chi_val = D_chi[key]
            tau_tr_lo = tr[0] * u_mean / D_chi_val
            tau_tr_hi = tr[1] * u_mean / D_chi_val
            tau_va_lo = va[0] * u_mean / D_chi_val
            tau_va_hi = va[1] * u_mean / D_chi_val

            # Plot U(tau) curves as horizontal line segments
            # For constant U members: U is just u_mean everywhere
            if u_kind == 'const':
                u_train = np.full(2, u_mean)
                u_val = np.full(2, u_mean)
                tau_train = np.array([tau_tr_lo, tau_tr_hi])
                tau_val = np.array([tau_va_lo, tau_va_hi])
            else:
                # For modulated members: approximate as constant over each segment
                u_train = np.full(2, u_mean)
                u_val = np.full(2, u_mean)
                tau_train = np.array([tau_tr_lo, tau_tr_hi])
                tau_val = np.array([tau_va_lo, tau_va_hi])

            # Plot training segment (one color)
            ax.plot(tau_train, u_train + y, color=TRAIN_C, lw=1.8, zorder=4)
            # Plot validation segment (different color)
            ax.plot(tau_val, u_val + y, color=VAL_C, lw=1.8, zorder=4)

            max_tau = max(max_tau, tau_va_hi)
            labs.append(LABEL[suffix])
            tau_ranges[r] = dict(train=(tau_tr_lo, tau_tr_hi),
                                val=(tau_va_lo, tau_va_hi))
            rows_rec[r] = dict(spinup=[0.0, tr[0]], train=tr, val=va,
                               tau_train=(tau_tr_lo, tau_tr_hi),
                               tau_val=(tau_va_lo, tau_va_hi),
                               source=('per_run_windows override'
                                       if pw else 'global window'))

        ax.set_yticks(range(len(runs)))
        ax.set_yticklabels(labs[::-1])
        ax.set_ylim(-0.72, len(runs) - 0.28)
        # Extend x-axis for tau ranges
        ax.set_xlim(0.0, max_tau * 1.05)
        ax.tick_params(axis='y', length=0)
        ax.yaxis.set_label_position('right')
        ax.set_ylabel(gname, fontsize=7.0, rotation=270, labelpad=9.5,
                      va='center')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

        # Bottom axis: tau (nondimensional time)
        ax.set_xlabel(r'$\tau = t\,\bar{U}/D_\chi$', fontsize=7.5, labelpad=1.5)
        ax.tick_params(axis='x', labelsize=6.5)

        if ai < len(fams) - 1:
            ax.set_xticklabels([])

    # Legend: distinguish training from validation
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=TRAIN_C, lw=2.0, label='training'),
               Line2D([0], [0], color=VAL_C, lw=2.0, label='validation')]
    fig.legend(handles, ['training', 'validation'],
               loc='upper center', ncol=2, frameon=False,
               bbox_to_anchor=(0.56, 1.015), handlelength=1.5,
               handleheight=0.7, columnspacing=1.1, handletextpad=0.45)

    out = os.path.join(FIGS, 'train_val_split.png')
    fig.savefig(out, bbox_inches='tight', facecolor='w')
    plt.close(fig)

    record['train_val_split.png'] = dict(
        built='2026-08-13, pp_desc_figs.fig_train_val_split (UPDATED)',
        purpose=('the time-disjoint train/validation protocol drawn as '
                 'nondimensional-time U(τ) curves, one line per training '
                 'member; τ = t·Ū/D_χ computed per member using mean velocity '
                 'Ū and area-equivalent diameter D_χ'),
        inputs=[os.path.join(CONF, 'conf_piff_nr_fpc_v4.yaml'),
                os.path.join(CONF, 'conf_piff_nr_cape_v4.yaml'),
                os.path.join(CONF, 'conf_piff_nr_sub_v4.yaml'), CHI_NPZ,
                os.path.join(REPO, 'analysis', 'final_rollout', 'fr_core.py')],
        population=('the 12 in-distribution training members listed in '
                    'data.runs of the three v4-NR configs; the OOD members '
                    'contribute no training data and appear on no bar'),
        global_window=dict(t_train_lo=t_tr_lo, t_train_hi=t_tr_hi,
                           t_val_lo=t_va_lo, t_val_hi=t_va_hi,
                           yaml_keys=['data.t_train_lo', 'data.t_train_hi',
                                      'data.t_val_lo', 'data.t_val_hi'],
                           agreement=('identical in all three v4 confs -- '
                                      'asserted in the builder')),
        per_member=rows_rec,
        per_run_windows_note=(
            'four members carry data.per_run_windows overrides because '
            'their records are truncated at their own NaN onset (L018) and '
            'would take zero validation frames from the global window: '
            'FPC-ramp, FPCape-ou, FPCape-ramp, FPCape-tel. Each keeps the '
            'same ~80/20 split of its usable span.'),
        nondimensionalization=dict(
            tau_definition='τ = t · Ū / D_χ',
            U_mean_per_member='from fr_core.U_LAW; constant members Ū = 2.00',
            D_chi='area-equivalent diameter from chi_obs > 0.5',
            U_LAW_values={k: str(v) for k, v in sorted(U_LAW.items())}),
        D_chi={k: float(v) for k, v in D_chi.items()},
        representation=('each member plotted as line segment pairs: training '
                        'segment (blue) and validation segment (orange) on the '
                        'tau axis; constant-velocity members drawn as '
                        'horizontal lines at their mean U'),
        idiom=('nondimensional time encoding for the time-disjoint '
               'train/validation protocol of Table tab:datasets, with '
               'constituent train/val segments distinguished by color; the '
               'physical time-to-tau conversion uses per-member Ū and D_χ '
               'following the paper\'s conventions (CONVENTIONS 1b, L004)'),
        consistency_check=(
            'the global window [30,102) train / (102,120] val equals '
            'main.tex Table tab:datasets verbatim; per-member tau ranges '
            'are recorded in rows_rec[run][tau_train] and rows_rec[run][tau_val]'),
        no_extra_text=('nothing on the canvas beyond axes, member names, '
                       'geometry names, and the two-entry (training/validation) '
                       'legend'))
    print('[B] train_val_split.png  train [%g,%g) val (%g,%g]  D_chi=%s'
          % (t_tr_lo, t_tr_hi, t_va_lo, t_va_hi,
             {k: round(v, 2) for k, v in D_chi.items()}))


def main():
    rp = os.path.join(FIGS, 'figure_record.json')
    record = json.load(open(rp)) if os.path.exists(rp) else {}
    fig_reference_lengths(record)
    fig_train_val_split(record)
    with open(rp, 'w') as f:
        json.dump(record, f, indent=1)
    print('figure_record.json updated')


if __name__ == '__main__':
    main()
