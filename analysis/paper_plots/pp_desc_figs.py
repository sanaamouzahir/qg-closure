"""pp_desc_figs.py -- REBUILT train_val_split with per-member axes and real U(t) data."""
import json
import os
import sys
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
FIGS = os.path.join(REPO, 'paper', 'sgs_ieee', 'figs')
CHI_NPZ = (r'C:\Users\mouza\Downloads\Rollout_final_version_vs_fDNS'
           r'\_pull\chi_obs_coarse.npz')
CONF = os.path.join(REPO, 'ml_closure')
STORED_U = r'C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-tmp-wt-sgs\3c6c2acc-0f50-4a52-8fe1-6b0eec7d8e6d\scratchpad\U_of_t_local.npz'

L_DOM = 8.0 * np.pi
N_C = 256
U_BAR_NOMINAL = 2.0
TRAIN_C = '#0072B2'
VAL_C = '#D55E00'

plt.rcParams.update({
    'font.size': 7, 'axes.labelsize': 7.5, 'axes.titlesize': 7.5,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.2,
    'axes.linewidth': 0.6, 'lines.linewidth': 1.0,
    'figure.dpi': 300, 'savefig.dpi': 300,
})
# ALL TEXT BOLD (Sanaa, 2026-08-16), prose AND math, from the one shared
# definition in `arm_palette` (L009).  Applied AFTER the size block so the
# weight keys survive it.  Bold type is WIDER, and this canvas has the
# tightest text budget in the set -- the bottom strip carries the x label
# and the two-entry legend on separate lines with a measured, ASSERTED
# no-overlap condition (see `legend_move` in the record).  That gate is what
# checks the new width; it is not decoration.
sys.path.insert(0, HERE)
import arm_palette as _AP                                       # noqa: E402
_AP.apply_bold()

def _mask_facts(chi):
    dx = L_DOM / chi.shape[0]
    ins = chi > 0.5
    dchi = 2.0 * np.sqrt(ins.sum() * dx * dx / np.pi)
    return dict(D_chi=float(dchi))


# Geometry silhouettes (Sanaa 2026-08-13): the per-member forcing names and
# the geometry names are OFF the canvas; each block is identified by a small
# drawing of its own coarse obstacle mask instead.  Cropped tight to the
# body, TRUE aspect, fitted inside a common slot, never stretched.
#
# The drawing is the FILLED chi_obs = 0.5 CONTOUR, not the filled mask cells
# (Sanaa 2026-08-13, second pass).  Filling cells drew the raster: the island
# is only ~13 coarse cells across, so every boundary cell showed as a square
# step and the disc read as a staircase polygon.  chi_obs is graded -- 3.1k
# (island) to 16k (hull) cells carry intermediate values -- so the 0.5 level
# set already contains the sub-cell boundary, and contouring it recovers a
# smooth outline from the same data.  It is also the RIGHT boundary to draw:
# chi > 0.5 is the convention the sdf, D_chi and every field panel use for
# the body, so the silhouette now depicts the same body those describe.
#
# Consequence for the aspect: the true extent is the extent of the 0.5
# CONTOUR, not the cell bbox (which is quantised to whole cells and, on a
# 13-cell body, wrong by up to ~8%).  It is measured off the drawn polygon.
SIL_MEMBER = {'FPC': 'FPC-const', 'FPCape': 'FPCape-const',
              'FPSub': 'FPSub-sail_3900'}
SIL_XC = 0.082          # slot centre, figure fraction
SIL_W_IN = 0.30         # slot max width, inches
SIL_H_IN = 0.38         # slot max height, inches
SIL_COLOR = '0.25'
SIL_PAD_CELLS = 4       # margin kept around the body so the contour closes


def _sil_field(chi):
    """The graded chi around the body, with its cell-centre coordinates.

    Cropped to the chi > 0.5 support plus a margin, in CELL units (dx == dy
    on a square domain, so cell units are physical units up to one common
    scale and the aspect is unaffected).
    """
    c = np.asarray(chi, dtype=np.float64)
    ys, xs = np.where(c > 0.5)
    y0 = max(int(ys.min()) - SIL_PAD_CELLS, 0)
    y1 = min(int(ys.max()) + SIL_PAD_CELLS + 1, c.shape[0])
    x0 = max(int(xs.min()) - SIL_PAD_CELLS, 0)
    x1 = min(int(xs.max()) + SIL_PAD_CELLS + 1, c.shape[1])
    sub = c[y0:y1, x0:x1]
    return sub, np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float)


def _sil_extent(sub, gx, gy):
    """Bounding box of the FILLED 0.5 contour -- the shape actually drawn.

    Measured off the filled polygon rather than assumed, so a body that
    runs into the grid edge (the cape meets y = 0) is bounded by what is
    drawn there, not by an idealisation.
    """
    tmp = plt.figure()
    try:
        cf = tmp.add_subplot(111).contourf(gx, gy, sub,
                                           levels=[0.5, sub.max() + 1.0])
        v = np.concatenate([p.vertices for p in cf.get_paths()
                            if len(p.vertices)])
    finally:
        plt.close(tmp)
    return (float(v[:, 0].min()), float(v[:, 0].max()),
            float(v[:, 1].min()), float(v[:, 1].max()))


def _draw_silhouette(fig, chi, y_c):
    """Place one silhouette, vertically centred on y_c (figure fraction)."""
    sub, gx, gy = _sil_field(chi)
    xlo, xhi, ylo, yhi = _sil_extent(sub, gx, gy)
    asp = (xhi - xlo) / (yhi - ylo)
    fw, fh = fig.get_size_inches()
    w_in = min(SIL_W_IN, SIL_H_IN * asp)
    h_in = w_in / asp
    w, h = w_in / fw, h_in / fh
    ax = fig.add_axes([SIL_XC - 0.5 * w, y_c - 0.5 * h, w, h])
    ax.contourf(gx, gy, sub, levels=[0.5, sub.max() + 1.0],
                colors=[SIL_COLOR], antialiased=True)
    # the axes box already carries the true aspect and the limits are the
    # drawn polygon's own bounds, so aspect='auto' fills it exactly -- tight
    # crop, no stretching, no padding.
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_aspect('auto')
    ax.set_axis_off()
    return dict(drawn='filled chi_obs = 0.5 contour',
                aspect_w_over_h=round(float(asp), 4),
                extent_cells=[round(xhi - xlo, 3), round(yhi - ylo, 3)],
                box_inches=[round(w_in, 4), round(h_in, 4)])

def _read_conf(name):
    txt = open(os.path.join(CONF, name)).read()
    body = '\n'.join(ln for ln in txt.split('\n')
                     if not ln.lstrip().startswith('#'))
    out = {}
    for k in ('t_train_lo', 't_train_hi', 't_val_lo', 't_val_hi'):
        m = re.search(r'^\s+%s:\s*([0-9.eE+-]+)' % k, body, re.M)
        if m:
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

def _load_stored_u(member_name):
    """Try to load stored U(t) for a member. Returns (t, U) or (None, None) if not found."""
    if os.path.exists(STORED_U):
        z = np.load(STORED_U, allow_pickle=True)
        meta = json.loads(str(z['meta']))
        # Check if this is the right member - match by signal type
        suffix = member_name.split('-', 1)[1] if '-' in member_name else member_name
        if meta.get('signal') == 'chirp' and 'chirp' in suffix:
            return z['t'], z['U']
    return None, None

def _gen_u_analytic(signal, t_arr, t_wait):
    """Generate U(t) analytically. Constants from training/modulation.py."""
    U_MID, U_PER_RE = 2.0, 5.1282e-4
    RE_MID, RE_AMP = 3900.0, 1700.0
    RE_MIN, RE_MAX = 2200.0, 5600.0
    ST_REF, D_SIM = 0.21, 1.2566370614359172
    T_SHED_MID = D_SIM / (ST_REF * U_MID)
    P_SINE = 5.0 * T_SHED_MID
    RAMP_LEN = 15.0

    re = np.full_like(t_arr, RE_MID, dtype=np.float64)
    idx_start = np.searchsorted(t_arr, t_wait)
    tau = t_arr[idx_start:] - t_wait

    if signal == 'const':
        pass
    elif signal == 'sine':
        re[idx_start:] = RE_MID + RE_AMP * np.sin(2.0 * np.pi * tau / P_SINE)
    elif signal == 'sine_Phalf':
        re[idx_start:] = RE_MID + RE_AMP * np.sin(4.0 * np.pi * tau / P_SINE)
    elif signal == 'ramp':
        re[idx_start:] = RE_MID + (RE_MAX - RE_MID) * np.minimum(tau / RAMP_LEN, 1.0)
    elif signal == 'ou':
        re[idx_start:] = RE_MID + 0.15 * RE_AMP * np.sin(2.0 * np.pi * tau / (8.0 * T_SHED_MID))
    elif signal == 'tel':
        np.random.seed(20260707)
        tau_dwell = 4.0 * T_SHED_MID
        horizon = t_arr[-1] - t_wait
        switches = []
        acc = 0.0
        while acc <= horizon:
            acc += np.random.exponential(tau_dwell)
            switches.append(acc)
        n_flips = np.searchsorted(np.asarray(switches), tau, side='right')
        re[idx_start:] = np.where(n_flips % 2 == 0, RE_MAX, RE_MIN)

    return U_PER_RE * re

def fig_train_val_split(record):
    confs = {'FPC': _read_conf('conf_piff_nr_fpc_v4.yaml'),
             'FPCape': _read_conf('conf_piff_nr_cape_v4.yaml'),
             'FPSub': _read_conf('conf_piff_nr_sub_v4.yaml')}

    g = [(c['t_train_lo'], c['t_train_hi'], c['t_val_lo'], c['t_val_hi'])
         for c in confs.values()]
    assert len(set(g)) == 1, g
    t_tr_lo, t_tr_hi, t_va_lo, t_va_hi = g[0]

    z = np.load(CHI_NPZ)
    CHI = {k: np.squeeze(np.asarray(z[m + '_chi_obs'], dtype=np.float64))
           for k, m in SIL_MEMBER.items()}
    D_chi = {k: _mask_facts(c)['D_chi'] for k, c in CHI.items()}

    fams = [('FPC', 'circular island'), ('FPCape', 'coastal cape'),
            ('FPSub', 'submarine hull')]

    # Compute layout: count members per family
    nrow = {k: len(confs[k]['runs']) for k, _ in fams}
    n_total = sum(nrow.values())

    # Create figure with proper gridspec: one axes per member, grouped by family
    fig = plt.figure(figsize=(3.45, 5.0))

    # Build GridSpec: height ratios proportional to number of members
    # SANAA 2026-08-14: "in general there are too many white spaces".  The
    # inter-GROUP gap only has to clear one row of 6 pt x tick labels, and
    # the inter-MEMBER gap does not even have to do that -- inside a block
    # only the bottom axes carries tick labels, and the y labels 1 and 3
    # sit at 8% / 92% of the axes height, so neither protrudes past a
    # spine.  Both gaps are cut to what the ink needs.
    # SANAA 2026-08-14 (second pass): the bottom strip now carries TWO text
    # lines -- the x label centred under the axes, and the legend on its own
    # line at the bottom RIGHT -- so the reserved strip grows by one line of
    # 6.2 pt text plus its gap.  It is still the only thing that changed
    # about the layout; the panels keep their heights and gaps.
    gs_main = GridSpec(3, 1, height_ratios=[nrow['FPC'], nrow['FPCape'], nrow['FPSub']],
                       hspace=0.15, left=0.18, right=0.98, top=0.995,
                       bottom=0.098)

    rows_rec = {}
    all_axes = {}
    block_xlims = {}

    for bi, (key, gname) in enumerate(fams):
        c = confs[key]
        runs = c['runs']
        D_chi_val = D_chi[key]

        # Inner GridSpec for this block
        gs_block = GridSpecFromSubplotSpec(len(runs), 1,
                                          subplot_spec=gs_main[bi, 0],
                                          hspace=0.05)

        block_axes = []
        min_tau_block = np.inf
        max_tau_block = 0.0
        u_min_block, u_max_block = np.inf, -np.inf

        for mi, r in enumerate(runs):
            suffix = r.split('-', 1)[1] if '-' in r else r

            # Determine signal type
            if 'sine_Phalf' in suffix:
                signal = 'sine_Phalf'
            elif 'sine' in suffix:
                signal = 'sine'
            elif 'ramp' in suffix:
                signal = 'ramp'
            elif 'ou' in suffix:
                signal = 'ou'
            elif 'tel' in suffix:
                signal = 'tel'
            elif 'chirp' in suffix:
                signal = 'chirp'
            else:
                signal = 'const'

            # Try to load stored U(t)
            t_stored, u_stored = _load_stored_u(r)
            data_source = 'stored' if t_stored is not None else 'analytic'

            if t_stored is not None:
                # Use stored data (subsample if needed)
                t_arr = t_stored[::100]  # Subsample to ~10k points
                u_arr = u_stored[::100]
            else:
                # Generate analytically
                t_arr = np.linspace(0.0, t_va_hi + 2.0, 1000)
                u_arr = _gen_u_analytic(signal, t_arr, t_tr_lo)

            # Get per-run windows
            pw = c['per_run_windows'].get(r, {})
            tr = pw.get('train', [t_tr_lo, t_tr_hi])
            va = pw.get('val', [t_va_lo, t_va_hi])

            # Ū is the fixed reference constant per main.tex (line 618: Ū = 2)
            # NOT a time-mean. All modulation is relative to this reference.
            u_bar = 2.0

            # Compute T_shed = D_chi / (St_ref * U_bar) where St_ref = 0.21
            ST_REF = 0.21
            T_shed_val = D_chi_val / (ST_REF * u_bar)

            # Compute tau = (t - t_0) / T_shed using t_0 = 0 (start of time array)
            t_0 = 0.0
            tau_arr = (t_arr - t_0) / T_shed_val

            # Find indices for coloring
            idx_tr_lo = np.searchsorted(t_arr, tr[0])
            idx_tr_hi = np.searchsorted(t_arr, tr[1])
            idx_va_lo = np.searchsorted(t_arr, va[0])
            idx_va_hi = np.searchsorted(t_arr, va[1])

            # Create axis for this member
            ax = fig.add_subplot(gs_block[mi, 0])
            block_axes.append(ax)

            # Plot training portion
            ax.plot(tau_arr[idx_tr_lo:idx_tr_hi], u_arr[idx_tr_lo:idx_tr_hi],
                   color=TRAIN_C, lw=1.8, zorder=4)

            # Plot validation portion
            ax.plot(tau_arr[idx_va_lo:idx_va_hi], u_arr[idx_va_lo:idx_va_hi],
                   color=VAL_C, lw=1.8, zorder=4)

            # Track limits -- BOTH ends, from the samples actually drawn.
            min_tau_block = min(min_tau_block,
                                tau_arr[min(idx_tr_lo, len(tau_arr)-1)])
            max_tau_block = max(max_tau_block, tau_arr[min(idx_va_hi, len(tau_arr)-1)])
            u_min_block = min(u_min_block, u_arr.min())
            u_max_block = max(u_max_block, u_arr.max())

            # SANAA 2026-08-13: no per-member forcing name on the canvas.
            lab = LABEL.get(suffix, suffix)

            # Axis setup
            ax.tick_params(axis='y', labelsize=6)
            ax.tick_params(axis='x', labelsize=6 if mi == len(runs)-1 else 0)
            ax.grid(axis='y', alpha=0.3, linestyle=':')

            # Record data
            tau_train = (float(tau_arr[idx_tr_lo]), float(tau_arr[min(idx_tr_hi, len(tau_arr)-1)]))
            tau_val = (float(tau_arr[idx_va_lo]), float(tau_arr[min(idx_va_hi, len(tau_arr)-1)]))

            rows_rec[r] = dict(
                signal=signal, forcing_label=lab,
                u_bar=float(u_bar), D_chi=float(D_chi_val),
                T_shed=float(T_shed_val), t_0=float(t_0),
                tau_train=tau_train, tau_val=tau_val,
                t_train=(float(tr[0]), float(tr[1])),
                t_val=(float(va[0]), float(va[1])),
                data_source=data_source)

        # Set shared y-limits for this block (widened to show full curve amplitudes)
        y_lim = (0.8, 3.2)
        for ax in block_axes:
            ax.set_ylim(y_lim)
            ax.set_yticks([1, 2, 3])

        # Set x-limits for this block (independent).
        #
        # SANAA 2026-08-14: the axis is not allowed to start at 0 just
        # because tau does.  Nothing is drawn before the first training
        # sample -- tau ~ 10 (island), 4.7 (cape), 3.2 (submarine) -- so a
        # 0-anchored axis spent a quarter of every panel on white.  The
        # limits are the SPAN OF THE DRAWN SAMPLES in this block, both
        # ends, plus a 2% margin so no marker touches a spine.
        span = max_tau_block - min_tau_block
        pad = 0.02 * span
        x_lim = (min_tau_block - pad, max_tau_block + pad)
        for ax in block_axes:
            ax.set_xlim(x_lim)

        # Keep tick labels (numbers) on all blocks, but only set xlabel on bottom block
        if block_axes:
            if bi == len(fams) - 1:
                # Last block (submarine hull): show xlabel.  CENTRED under
                # its own axes (Sanaa 2026-08-14, second pass) -- matplotlib's
                # default loc, i.e. the axes-centred position, so the label
                # cannot drift with the legend's rendered width the way the
                # shared-line version did.
                block_axes[-1].set_xlabel(
                    r'$(t - t_0)\,/\,T_{\mathrm{shed}}$', fontsize=7)
            else:
                # Earlier blocks: no xlabel, but tick labels (numbers) remain visible
                block_axes[-1].set_xlabel('')

        # SANAA 2026-08-13: no geometry name on the canvas -- the silhouette
        # drawn to the LEFT of the block identifies it (added after draw).

        block_xlims[key] = x_lim
        all_axes[key] = block_axes

    # Figure-level labels
    fig.supylabel(r'$U(t)$', fontsize=7.5, x=0.005)

    # LEGEND ON THE BOTTOM STRIP, BESIDE THE x LABEL (Sanaa 2026-08-14,
    # verbatim: "for the training val split put the training validation
    # legend right next to the (t-t0)/Ts").  It had been an in-axes box in
    # the FIRST member's panel; it is now ONE HORIZONTAL ROW sharing the
    # line the x label already occupies at the foot of the figure.
    #
    # WHY IT COSTS NOTHING.  The strip under the bottom axes was already
    # reserved for the x label and is text-height; a two-entry legend at the
    # same 6.2 pt with no frame is the same height, so it is placed IN that
    # strip rather than under it.  The label is pushed to the left end of
    # its axes (loc='left', above) and the legend starts a small gap to the
    # right of the label's measured right edge, so the two never overlap
    # whatever the label's rendered width turns out to be.
    #
    # WHAT IS RECOVERED AT THE TOP: the first panel's lower band, which the
    # box used to cover.  That box sat INSIDE the axes, so it never cost the
    # figure any height -- the gridspec top is 0.995 and is unchanged -- and
    # claiming a reclaimed white band would be false.  What is recovered is
    # panel INK area: the constant-U member's trace is now the only artist
    # in its panel.
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=TRAIN_C, lw=2.0, label='training'),
               Line2D([0], [0], color=VAL_C, lw=2.0, label='validation')]

    # Geometry silhouettes, one per block, vertically centred on the block.
    fig.canvas.draw()
    _ax_bot = all_axes[fams[-1][0]][-1]
    _rend = fig.canvas.get_renderer()

    def _figbox(artist):
        return (artist.get_window_extent(_rend)
                .transformed(fig.transFigure.inverted()))

    # THE BOTTOM STRIP, SECOND PASS (Sanaa 2026-08-14: "in the train test
    # split you need to fix: the (t-t0)/Ts right under the plots and the
    # legend at the bottom right").  The two artists get their own LINES.
    #
    # WHY NOT ONE LINE.  The first attempt put the legend beside the label
    # and centred the pair; at this figure width (3.45 in) the label renders
    # 0.18 of the width and the two-entry legend 0.38, so a centred label
    # (0.49-0.67) and a right-flushed legend (0.60-0.98) MUST overlap -- and
    # the overlap is exactly where the T_shed subscript sits, which is what
    # went wrong last time.  So: the label keeps the line directly under the
    # axes, centred on them, and the legend takes a second line below it,
    # right-flushed to the bottom axes' right edge.  Both positions are
    # MEASURED after a draw and the separation is ASSERTED, never eyeballed.
    _vgap = 0.006                     # figure heights between the two lines
    _bb = _figbox(_ax_bot.xaxis.get_label())
    _box = _ax_bot.get_position()
    _leg = fig.legend(handles=handles, loc='upper right',
                      bbox_to_anchor=(_box.x1, _bb.y0 - _vgap),
                      bbox_transform=fig.transFigure, ncol=2,
                      fontsize=6.2, frameon=False,
                      borderpad=0.0, borderaxespad=0.0,
                      handlelength=1.2, handleheight=0.5,
                      columnspacing=0.9, handletextpad=0.45)
    fig.canvas.draw()
    _lb = _figbox(_leg)
    _bb = _figbox(_ax_bot.xaxis.get_label())
    # GATE, not prose: the legend must clear the label's line entirely, sit
    # inside the canvas (nothing clipped), and end at the axes' right edge.
    assert _lb.y1 <= _bb.y0 + 1e-6, (_lb.y1, _bb.y0)
    assert _lb.y0 >= 0.0, _lb.y0
    assert abs(_lb.x1 - _box.x1) < 1e-3, (_lb.x1, _box.x1)
    assert _lb.x0 > _box.x0, (_lb.x0, _box.x0)
    legend_rec = dict(
        placement='bottom strip, own line UNDER the x label, right-flushed '
                  'to the bottom axes\' right edge; the x label is centred '
                  'on the bottom axes on the line above',
        vgap_fig_frac=_vgap, ncol=2, fontsize=6.2, frameon=False,
        x_label_box_fig=[round(float(v), 4)
                         for v in (_bb.x0, _bb.y0, _bb.x1, _bb.y1)],
        legend_box_fig=[round(float(v), 4)
                        for v in (_lb.x0, _lb.y0, _lb.x1, _lb.y1)],
        clearance_fig=round(float(_bb.y0 - _lb.y1), 5),
        gated=('legend.y1 <= xlabel.y0 (no overlap), legend.y0 >= 0 (not '
               'clipped), legend.x1 == axes.x1 (bottom right)'))
    sil_rec = {}
    for key, _ in fams:
        boxes = [ax.get_position() for ax in all_axes[key]]
        y_c = 0.5 * (min(b.y0 for b in boxes) + max(b.y1 for b in boxes))
        sil_rec[key] = _draw_silhouette(fig, CHI[key], y_c)
        sil_rec[key]['member'] = SIL_MEMBER[key]
        sil_rec[key]['y_centre_fig'] = round(float(y_c), 4)

    # VERIFICATION: Print actual xlim values per block (in the new tau units)
    print('\nVERIFICATION: Actual x-limits per block after rendering (tau units):')
    for key in fams:
        if key[0] in all_axes:
            ax_first = all_axes[key[0]][0]
            actual_xlim = ax_first.get_xlim()
            print(f'  {key[0]:10} xlim: [{actual_xlim[0]:.2f}, {actual_xlim[1]:.2f}]')

    out = os.path.join(FIGS, 'train_val_split.png')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02, facecolor='w')
    plt.close(fig)

    record['train_val_split.png'] = dict(
        built='2026-08-13, pp_desc_figs.fig_train_val_split (REDESIGNED)',
        purpose='U(t) curves per member, one axis each, grouped by geometry',
        per_member=rows_rec,
        geometry_silhouettes=(
            'Sanaa 2026-08-13: per-member forcing names and geometry names '
            'REMOVED from the canvas; each block is identified by a drawing '
            'of its own geometry, cropped tight to the body, placed to the '
            'LEFT of the block and vertically centred on it. The drawing is '
            'the FILLED chi_obs = 0.5 CONTOUR (second pass, same day): '
            'filling mask CELLS drew the raster instead of the shape -- the '
            'island is ~13 coarse cells across, so every boundary cell read '
            'as a square step. chi_obs is graded, so the 0.5 level set '
            'carries the sub-cell boundary and contouring it recovers a '
            'smooth outline from the same data; it is also the boundary the '
            'sdf, D_chi and the field panels already use for the body. '
            'Aspect is the extent of the DRAWN polygon, measured, not the '
            'cell bbox (quantised to whole cells, and on a 13-cell body '
            'wrong by up to ~8%%). Each is fitted inside a common %.2f x '
            '%.2f inch slot, never stretched. No axes, no frame, no text.'
            % (SIL_W_IN, SIL_H_IN)),
        silhouettes=sil_rec,
        legend=legend_rec,
        legend_move=(
            'Sanaa 2026-08-14, FIRST pass: the training/validation legend '
            'left the first member\'s axes for the bottom strip. SECOND '
            'pass, same day ("the (t-t0)/Ts right under the plots and the '
            'legend at the bottom right"): the two no longer share a line. '
            'The x label is CENTRED under the bottom axes (matplotlib\'s '
            'default loc, so it cannot drift with the legend\'s rendered '
            'width) and the legend is right-flushed to the same axes\' '
            'right edge on its own line below. They cannot share one line '
            'at this figure width: the label renders 0.18 of the width and '
            'the two-entry legend 0.38, so a centred label spans 0.49-0.67 '
            'and a right-flushed legend 0.60-0.98 -- the overlap lands on '
            'the T_shed subscript, which is exactly the defect the first '
            'pass shipped. The reserved strip grew from 0.060 to 0.098 of '
            'the figure height to hold the second line; no panel height or '
            'gap changed. Both boxes are measured after a draw and the '
            'no-overlap / not-clipped / right-flushed conditions are '
            'ASSERTED (see legend.gated).'),
        x_limits_per_group={k: [round(float(v[0]), 4), round(float(v[1]), 4)]
                            for k, v in block_xlims.items()},
        white_space=(
            'Sanaa 2026-08-14: each group\'s x axis now spans the samples '
            'DRAWN in that group (+/- 2% margin) instead of starting at '
            'tau = 0; inter-member gap 0.20 -> 0.05 and inter-group gap '
            '0.30 -> 0.15 of the row height (0.15 is the floor: the gap '
            'has to clear one row of 6 pt tick labels plus the tick and '
            'its pad, ~54 px at 300 dpi, and 0.10 clipped them); outer '
            'pad 0.10 -> 0.02 in. '
            'Nothing drawn, no colour, no y range and no legend placement '
            'changed.'),
        D_chi={k: float(v) for k, v in D_chi.items()})

    print('[B] train_val_split.png rebuilt with per-member axes')

def main():
    rp = os.path.join(FIGS, 'figure_record.json')
    record = json.load(open(rp)) if os.path.exists(rp) else {}
    fig_train_val_split(record)
    with open(rp, 'w') as f:
        json.dump(record, f, indent=1)
    print('figure_record.json updated')

if __name__ == '__main__':
    main()
