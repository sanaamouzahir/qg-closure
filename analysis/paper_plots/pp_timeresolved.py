"""pp_timeresolved.py -- protocol section 3.3, the A POSTERIORI
pointwise/time-resolved battery (bounded horizon; our twin-normalised
framing).

C1  normalised L2(t) error vs truth, twin overlaid   [KSVM24 + our twin]
C2  single-probe time series                         [KSVM24]
C3  corr(t) full-band, band-resolved, anomaly        [ours -- verification]
C4  C_D(t), C_L(t) traces and the C_L spectrum       [appendix/diagnostic]
C5  pre-registered expectation register              [ours]

FRAMING RULE the protocol is explicit about: no reference paper reports
corr(t), so these are presented as VERIFICATION / predictability diagnostics,
not as model-quality scores.  The twin is what makes them readable: it is the
same solver started from an O(1e-8) perturbation, so it measures how much of
the divergence is intrinsic to the flow rather than caused by the closure.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import pp_style as S
import pp_posteriori as PO

TWINS = ('twin', 'twin_coarse')


def _prov(case):
    # G6: the canvas strip is paper form; the run label and metric version
    # are recorded in the manifest by pp_style.save (full_provenance).
    return S.provenance_line(case)


def _tracked(case):
    return [a for a in ('none', 'smag', 'raw', 'ylp75', 'nn')
            if a in case.arms and case.arms[a].prog]


def _twins(case):
    return [a for a in TWINS if a in case.arms and case.arms[a].prog]


def _tau(case, t):
    """H2: (t - t0)/T_shed, from the ONE converter (pp_style.tau)."""
    return S.tau(case, t)


def _members(case):
    """{member name: {'prog': ..., 'T_shed': ...}} for the C1 overlay.

    H1 + Sanaa's C1 note ("likely multiple curves, one per ensemble
    member"): extra members arrive through --member-run and are read
    lazily. The case's OWN member is always the first entry, so a
    single-member render is the same code path as a ten-member one."""
    out = {}
    name = S.member_of(case) or 'this run'
    out[name] = None                      # sentinel: draw from case.arms
    for k, v in (getattr(case, 'member_tracks', None) or {}).items():
        if k != name:
            out[k] = v
    return out


def _decorr_marks(ax, case):
    """Draw the decorrelation time on a tau axis.

    Sanaa, 2026-08-06: "Every time series -- mark the decorrelation time.
    Use the MEASURED value from these runs, not only pinned constants...
    Label which you drew."  Both are drawn and each says which it is: the
    run's own corr = 1/e crossing as a solid rule, the pinned
    docs/PAPER_NUMBERS.md rates as dotted ones (CONVENTIONS section 7:
    reference lines, never fits).  Returns the handles for one legend.

    AMENDED 2026-08-07 (Sanaa): the MEASURED 1/e-crossing rules and their
    legend entries are gone -- "remove the measured 1/e annotations; I will
    put those in a table myself".  The PINNED reference rates stay, because
    they are reference lines and not a measurement of ours."""
    return S.mark_decorrelation(ax, case, measured=False)


ANCHOR_COL = '#111111'

# The record that travels with every figure carrying the anchor join.  One
# string, so the three figures cannot state it three different ways (L009).
_JOIN_NOTE = (
    'THE t_0 ANCHOR AND THE JOIN (Sanaa 2026-08-07): rho(t_0) = 1 is an '
    'EXACT IDENTITY, not an estimate -- nr_ref_run.py refuses a t_start '
    'that is not a stored product frame and builds the coarse IC AS that '
    'frame, so the arm state and the truth state are the same array there; '
    'the path through state construction, the spectral round trip and the '
    'f32 dump was measured at corr 1.000000000000, relative L2 ~1e-17, '
    'max|d| <= 1.8e-15 (SGE 1845411). Each arm curve is therefore DRAWN '
    'FROM that point rather than left floating above it, so the canvas '
    'cannot read as three different initial states. The first segment '
    'spans exactly one product frame and carries no sample, for one reason '
    'only: the rig scores a row solely where a stored product frame '
    'exists, so the metric cadence IS the product frame cadence (0.27 on '
    'FPC, 0.45 on cape and the submarine). Measured for SMAG and LES, '
    'whose first dump is at t_start; for the ORCD lockstep arm the first '
    'snapshot is one period later and its IC file is ORCD-only, so the '
    'identity holds by the same construction but was not separately '
    'measured, and is not claimed to have been.')


def _anchor(ax, value, tex, log_floor=False):
    r"""The INITIAL-CONDITION IDENTITY at `t = t_start`, drawn as a point.

    Returns `(handle, y_drawn)`; `y_drawn` is where the marker actually
    sits, which is the axis FLOOR on a log axis and `value` otherwise, and
    is what `_join` has to aim the curves at.

    Sanaa 2026-08-07: rho does not start at 1 on these curves, and she
    asked whether that is a plotting artefact.  It is not -- NO METRIC ROW
    EXISTS AT `t_start` AT ALL.  The rig scores every row against a stored
    product frame, so its first row sits one PRODUCT frame after the start
    (0.27 on FPC, 0.45 on cape and the submarine), by which time rho has
    genuinely fallen (FPC-const: LES 0.769, SMAG 0.794 at t+0.27).

    Until 2026-08-07 that gap was invisible because `pp_style.tau` put
    every series' OWN first row at x = 0, which drew this marker on top of
    the first scored sample rather than a product frame before it -- see
    `pp_style._tau_origin` and FINAL_ROLLOUT_PROVENANCE H2.  The marker is
    only in the right place at all because that was fixed.

    The value at `t_start` is nevertheless known exactly, and it is an
    IDENTITY rather than a measurement: `nr_ref_run` builds the coarse IC
    AS the stored product frame at `t_start` (`om0 = C.om_bar[i0]`, with
    `t_start` asserted to BE a stored frame), so arm and truth are the
    same array there.  MEASURED end to end on the recorded state
    (2026-08-07, SGE 1845411): the first stored field of `fields.npz` at
    `t_start` against the product frame is corr 1.000000000000 with
    relative L2 1.15e-17 / 1.12e-17 / 1.92e-18 on FPC / cape / sub.

    It keeps its own distinct mark -- large, white-filled, heavy dark edge,
    no arm's ink -- so the point stays identifiable, and it is named in the
    legend by its VALUE, never as prose.  `log_floor` places it at the
    bottom of a log axis, where `eps = 0` cannot be drawn at its own
    ordinate.  Since 2026-08-07 the CURVES ARE JOINED TO IT (`_join`); see
    that function for why that is a legitimate thing to draw.
    """
    if log_floor:
        lo, hi = ax.get_ylim()
        y = lo
        mk = 'v'
    else:
        y = value
        mk = '*'
    # SANAA 2026-08-07, on why it is there: "so it's super clear that we
    # start everything from the same initial condition."  It is therefore
    # drawn LARGE and filled white on a heavy black edge -- one point that
    # every arm leaves from, readable at a glance and never mistakable for
    # a sample of any curve (no arm's ink).
    h, = ax.plot([0.0], [y], marker=mk, ms=(12.0 if log_floor else 17.0),
                 mfc='white', mec=ANCHOR_COL, mew=2.0, ls='none',
                 clip_on=False, zorder=7, label=tex)
    return h, y


def _join(ax, tau, g, y_anchor, style):
    r"""Join ONE arm's curve back to the `t = t_start` anchor.

    SANAA 2026-08-07, and this is the whole reason: *"else it looks like we
    started from different fields.  We are starting from fDNS at time t0,
    and therefore we should at least connect the curves to that to clearly
    show we are starting at rho = 1."*  A detached marker above three
    curves that begin at 0.77 reads as three different initial states,
    which is the opposite of what the rig does.

    THIS IS NOT FABRICATED DATA, and the distinction matters enough to
    write down.  `rho(t_start) = 1` (and `eps(t_start) = 0`) is an EXACT
    IDENTITY, not an estimate or an extrapolation: `nr_ref_run.py` refuses
    a `t_start` that is not a stored product frame and then builds the
    coarse IC AS that frame, so the arm state and the truth state are the
    SAME ARRAY there.  The path from that identity to the recorder --
    state construction, spectral round trip, f32 dump -- was measured
    (SGE 1845411) at corr 1.000000000000, relative L2 ~1e-17, max|d| <=
    1.8e-15.  The curve genuinely passes through the anchor.

    What the drawn segment does NOT carry is SAMPLES, and it carries none
    for one reason only: the rig can score a row solely where a stored
    product frame exists, so the metric cadence IS the product frame
    cadence (0.27 on FPC, 0.45 on cape and the submarine) and the first
    scored row is one frame after the start -- 0.0908 `T_shed` on FPC.
    The lockstep arm reports on its own snapshot clock and its first row is
    further out (0.4205 `T_shed` on FPC, 0.0992 on cape, 0.0670 on the
    submarine), so its join is the longest one on the canvas; that is a
    property of its recorder, not of its solution.  Recorded in
    `docs/FINAL_ROLLOUT_PROVENANCE.md` (H1, H2) so it is never "corrected"
    later as invented data.

    Drawn in the ARM'S OWN style, unlabelled, so it reads as the beginning
    of that arm's line and adds no legend entry.
    """
    t = np.asarray(tau, dtype=float)
    y = np.ma.asarray(g)
    if t.size == 0 or not np.isfinite(t[0]) or t[0] <= 0.0:
        return None
    y0 = float(np.ma.filled(y[:1], np.nan)[0])
    if not np.isfinite(y0):
        # no first sample to join TO; never draw a segment to nothing
        return None
    st = dict(style)
    st.pop('label', None)
    h, = ax.plot([0.0, float(t[0])], [y_anchor, y0], **st)
    return h


def _steps_note(case, arm):
    p = case.arms[arm].prog
    st = p.get('step')
    n = case.meta.get('n_steps')
    if st is None or n is None:
        return 'at last sampled row'
    return S.at_step_label(st[-1], n)


# ==========================================================================
def fig_C1(case, outdir):
    name = 'C1_normalised_L2_error_timeseries'
    arms = _tracked(case)
    tw = _twins(case)
    # H5 + Sanaa's C1 note: ONE SUBPLOT PER MODEL, labelled 'm: <name>'.
    panels = S.panel_models(arms, include_truth=False)
    members = _members(case)
    multi = len(members) > 1
    # CONVENTIONS section 1: bands are labelled in PHYSICAL wavenumber, from
    # the single converter, never as bare ring indices.
    bands = [(k, tex) for k, tex, _l, _h in PO._band_table(case)
             if k in ('k25', 'k100', 'k100_240', 'k240_nyq')]
    bcols = ['tab:blue', 'tab:green', 'tab:orange', 'tab:red']
    mcols = plt.cm.plasma(np.linspace(0.05, 0.82, max(len(members), 1)))

    # ONE AXES, EVERY MODEL (Sanaa 2026-08-07: "C1 -- one plot for the
    # three models together").  It used to be one subplot per model, which
    # made the ranking a comparison across panels; the whole point of a
    # normalised error is that the arms are on one scale, so they now share
    # one.  Identity is colour + line style through S.style_for, the
    # suite's single source, so no arm is identified by colour alone.
    # The per-band decomposition stays OFF this figure -- four bands x
    # three arms on one axes is unreadable, and C3 carries the banded view.
    single = len(members) <= 1
    fig, axs = plt.subplots(1, 1, figsize=(9.6, 5.2), squeeze=False)
    axs = axs.ravel()
    band_handles, mem_handles, decor_handles = [], [], []
    arm_handles = []
    # (tau, values, style) per drawn curve, so every one can be joined back
    # to the t_start anchor AFTER the log axis has settled its floor
    to_join = []
    for a in panels:
        ax = axs[0]
        p = case.arms[a].prog
        # ---- one curve per ENSEMBLE MEMBER --------------------------------
        for (mname, mv), c in zip(members.items(), mcols):
            if mv is None:
                tt, rr = p['t'], p['rel']
                tau_v = _tau(case, tt)
            else:
                mp = mv['prog']
                if 'rel' not in mp:
                    continue
                tt, rr = mp['t'], mp['rel']
                T = mv.get('T_shed')
                try:
                    T = float(T)
                    # SAME ORIGIN RULE as the case's own arms (pp_style.tau,
                    # corrected 2026-08-07): the member's recorded t_start,
                    # falling back to its first row only when it has none.
                    # Self-normalising each track put every member's first
                    # SCORED row at 0 and therefore on its own clock.
                    tt_a = np.asarray(tt, float)
                    try:
                        t0m = float(mv.get('t_start'))
                        if not np.isfinite(t0m) or t0m > tt_a[0] + 1e-9:
                            t0m = float(tt_a[0])
                    except (TypeError, ValueError):
                        t0m = float(tt_a[0])
                    tau_v = (tt_a - t0m) / T if T > 0 else _tau(case, tt)
                except (TypeError, ValueError):
                    tau_v = _tau(case, tt)
            g, _ = S.guard(rr)
            # ONE AXES: the ARM is what a curve has to be identifiable by,
            # so a single-member render takes the arm's own style (colour
            # AND dash pattern, from the one style source) and the member
            # name stays off the canvas -- it is an identifier, not
            # notation, and it is in the sidecar, manifest and metadata.
            if single:
                st = S.style_for(a)
                h, = ax.semilogy(tau_v, g, **st)
                arm_handles.append(h)
            else:
                st = dict(color=c, lw=1.3)
                h, = ax.semilogy(tau_v, g, label=mname, **st)
                if h.get_label() not in [x.get_label() for x in mem_handles]:
                    mem_handles.append(h)
            to_join.append((tau_v, g, st))
    ax = axs[0]
    # ---- the intrinsic-predictability yardstick --------------------------
    for w in tw:
        pw = case.arms[w].prog
        gw, _ = S.guard(pw['rel'])
        ax.semilogy(_tau(case, pw['t']), gw, color=S.PALETTE[w], lw=1.1,
                    ls=':', label=S.label_for(w))
    decor_handles = _decorr_marks(ax, case) or decor_handles
    ax.axhline(1.0, color='0.5', ls=':', lw=0.9)
    ax.grid(alpha=0.25, lw=0.5, which='both')
    ext = case.meta.get('training_extent_tau')
    if ext:
        ax.axvspan(0, float(ext), color='0.9', zorder=0)
    # SANAA 2026-08-07: the y axis carries the EXPRESSION of the error,
    # written out, not a symbol a reader has to look up and not the word.
    ax.set_ylabel(r'$\epsilon(t) = \|\bar\omega_m - '
                  r'\bar\omega_{\mathrm{fDNS}}\|_2 \,/\, '
                  r'\|\bar\omega_{\mathrm{fDNS}}\|_2$', fontsize=11.0)
    ax.set_xlabel(S.tau_label(case))
    # the IC identity: eps = 0 at t_start.  A log axis cannot carry 0, so
    # the marker sits at the BOTTOM OF THE AXIS -- below every drawn sample,
    # not at a value -- and the legend gives the value it stands for.
    anch, y_anch = _anchor(ax, 0.0, r'$\epsilon(t_0) = 0$', log_floor=True)
    # ... and the curves are JOINED DOWN TO IT (Sanaa 2026-08-07) rather
    # than floating above it -- same treatment as C3, see `_join`.
    #
    # The limits are frozen AFTER the anchor and restored after the joins.
    # Adding the marker makes autoscale drop the floor by one margin, which
    # is what puts the marker just INSIDE the bottom spine rather than
    # astride it -- deliberate, because a marker centred on the spine sits
    # on top of the `0` tick label.  Freezing here keeps the joins (which
    # end at the marker's own ordinate) from moving it again.
    _lo, _hi = ax.get_ylim()
    for _t, _g, _st in to_join:
        _join(ax, _t, _g, y_anch, _st)
    ax.set_ylim(_lo, _hi)
    handles = (S.legend_handles(panels) if single else mem_handles)
    handles = (handles + [anch] + decor_handles
               + [plt.Line2D([], [], color=S.PALETTE[w], ls=':', lw=1.1,
                             label=S.label_for(w)) for w in tw])
    if handles:
        ax.legend(handles=handles, fontsize=7.8, ncol=2, loc='lower right')
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    ends = '; '.join(
        f'{S.label_for(a)} '
        f"{S.fmt(case.arms[a].prog['rel'][-1], '.3e')} "
        f'({_steps_note(case, a)})' for a in arms + tw)
    cap = (S.population('valid-masked field difference; the metric is the '
                        "run's own rel definition (single-source metrics "
                        f"module, metric_version "
                        f"{case.meta.get('metric_version')})") +
           '. ' + S.ND_STATEMENT +
           ' ONE AXES, EVERY MODEL (Sanaa 2026-08-07, replacing the '
           'one-subplot-per-model layout of 2026-08-06): a normalised '
           'error puts the arms on one scale, so they are drawn on one, '
           'and each arm is identified by colour AND dash pattern from the '
           'single style source. On a multi-member render the curves are '
           'one per ENSEMBLE MEMBER instead. Members overlaid: '
           + ', '.join(_members(case)) + '. The vertical red lines are the '
           'decorrelation times 1/sigma_c, drawn as REFERENCE LINES from '
           'the pinned rates in docs/PAPER_NUMBERS.md (CONVENTIONS section '
           '7) -- never fitted here. [KSVM24] plot normalised L2(t) against '
           'truth with the training extent marked; the twin curves are OUR '
           'addition -- the same solver restarted from an O(1e-8) '
           'perturbation, so they bound how much divergence is intrinsic. '
           'Values quoted at the last row are labelled with their step, '
           'never called "final" unless they sit at the true end state '
           '(L016). End values: ' + ends + '. '
           + _JOIN_NOTE.replace('rho(t_0) = 1 is an', 'eps(t_0) = 0 is an')
           + ' On this figure the anchor is eps(t_0) = 0, which a log axis '
             'cannot carry at its own ordinate, so the marker sits at the '
             'BOTTOM OF THE AXIS -- below every drawn sample, not at a '
             'value -- and the curves are joined down to it there; the '
             'legend gives the value it stands for. '
           + ('The per-band decomposition is NOT drawn on this figure: '
              'four bands times three arms on one axes is unreadable, and '
              'C3 carries the banded view of the same columns. A drawing '
              'choice, not a missing measurement -- the columns are in the '
              'run. Note what the full-band curve is: a sum over rings, so '
              'it is set by whichever band is worst, not by whichever band '
              'matters (L005: a band number is not read without its '
              'share).'))
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


# ==========================================================================
def _fig_C2_velocity(case, outdir, name, vp):
    """C2 full variant: u(t), v(t) at fixed probes, arm overlaid on truth.

    Probe u is the TOTAL velocity (u_rot + U_inf) per the rig's stated
    velocity convention -- the free stream is IN these traces, unlike the
    moment maps, which are rotational. Stated because a reader comparing
    a probe mean against a profile plot would otherwise see a constant
    offset and call it a bug."""
    t = np.asarray(vp['t'], dtype=float)
    xD = np.asarray(vp['xD'], dtype=float)
    yD = np.asarray(vp['yD'], dtype=float)
    # three representative probes: near wake centreline, shear layer, far
    want = [(1.0, 0.0), (3.0, 1.0), (8.0, 0.0)]
    picks = []
    for wx, wy in want:
        d = (xD - wx) ** 2 + (yD - wy) ** 2
        if d.size:
            picks.append(int(np.argmin(d)))
    picks = sorted(set(picks))
    chans = [('u', r"$\bar u$"), ('v', r"$\bar v$")]
    fig, axs = plt.subplots(len(picks), len(chans),
                            figsize=(7.2 * len(chans), 2.6 * len(picks)),
                            sharex=True, squeeze=False)
    for i, ip in enumerate(picks):
        for j, (ch, tex) in enumerate(chans):
            ax = axs[i][j]
            for tag, style in (('truth', dict(color='k', lw=1.1, ls='--')),
                               ('arm', dict(color=S.PALETTE.get('raw',
                                                                'tab:blue'),
                                            lw=0.9))):
                key = f'{tag}_{ch}'
                if key not in vp:
                    continue
                # H2: probe velocity is TOTAL, so u* = u/U with no offset;
                # nd_u would add the free stream a second time.
                y = np.asarray(vp[key], dtype=float)[:, ip] / S.U_ref(case)
                g, _ = S.guard(y)                      # L016
                ax.plot(S.tau(case, t), g,
                        label=(S.label_for('truth') if tag == 'truth'
                               else S.label_for('raw')), **style)
            ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(tex, fontsize=10)
            if j == 0:
                ax.set_ylabel(
                    f'$(x-x_c)/D_{{\\chi}}$={S.num(xD[ip])}\n'
                    f'$(y-y_c)/D_{{\\chi}}$={S.num(yD[ip])}', fontsize=8.5)
    # every time series carries the decorrelation time (Sanaa, 2026-08-06)
    dh = []
    for _r in axs:
        for _a in _r:
            dh = _decorr_marks(_a, case) or dh
    axs[0][0].legend(handles=(axs[0][0].get_legend_handles_labels()[0] + dh),
                     fontsize=7.4)
    for j in range(len(chans)):
        axs[-1][j].set_xlabel(S.tau_label(case))
    fig.suptitle('C2  velocity probe time series', y=0.995)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    ntab = len(vp['table'])
    cap = (S.population(f'{ntab} fixed probes, each ASSERTED inside the '
                        'valid mask at record time; any requested probe '
                        'that landed outside was dropped and is absent '
                        'from the table rather than moved') +
           '. Probe velocity is TOTAL (u_rot + U_inf(t)); the time-mean '
           'moment maps used by B2/B3/B4 are ROTATIONAL, so a probe mean '
           'and a profile differ by U_inf by construction, not by error. '
           'Recorded every 2 steps (no metric-cadence subsampling), which '
           'is why these are denser than C1/C3. Truth = black dashed '
           'throughout, per protocol 3.0.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


def fig_C2(case, outdir):
    """Single-probe time series.  The protocol asks for u(t) at 2-3 fixed
    probes; this run records Pi at 24 region-stratified probes instead, which
    is plotted with the gap named."""
    name = 'C2_probe_timeseries'
    ref = case.meta['ref_arm']
    pi = case.arms[ref].pi

    # ---- FULL VARIANT: velocity probes (u, v, omega) at fixed stations,
    # arm vs truth. This is what protocol 3.3 bullet 2 actually asks for;
    # it needs the S19/S20 probe recorder (metric v4 rigs). Probes that
    # landed outside the valid mask were DROPPED at record time and are
    # absent from the table -- never silently relocated -- so the panel
    # count states the coverage.
    vp = getattr(case, 'probes', None) or {}
    if vp.get('table') and any(k.startswith('truth_') for k in vp):
        return _fig_C2_velocity(case, outdir, name, vp)

    if not pi or 'probes' not in pi:
        fig = S.gap_card(
            'C2  single-probe time series',
            'u(t) at 2-3 fixed probes (wake centreline x/D ~ 2, shear layer, '
            'far wake), all models overlaid against truth.',
            'a probe recorder in the rollout harness writing u, v, omega at '
            'a handful of fixed (y, x) each step -- already on the protocol '
            "open-items list; [KSVM24]'s convention is one worst-baseline "
            'probe location.', 'protocol 3.3, bullet 2')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    REG = {0: 'formation region', 1: 'near-wake column', 2: 'far field'}
    reg = np.asarray(pi['probe_region'], dtype=int)
    iy = np.asarray(pi['probe_iy'], dtype=int)
    ix = np.asarray(pi['probe_ix'], dtype=int)
    picks = [int(np.flatnonzero(reg == r)[0]) for r in sorted(set(reg))]
    arms = [a for a in ('raw', 'ylp75', 'nn', 'smag')
            if a in case.arms and case.arms[a].pi]
    fig, axs = plt.subplots(len(picks), 1, figsize=(12.5, 2.7 * len(picks)),
                            sharex=True)
    axs = np.atleast_1d(axs)
    for ax, ip in zip(axs, picks):
        for a in arms:
            sc = np.asarray(case.arms[a].pi['scal'], dtype=float)
            pr = np.asarray(case.arms[a].pi['probes'], dtype=float)
            g, _ = S.guard(S.nd_pi(case, pr[:, ip]))
            ax.plot(S.tau(case, sc[:, 0]), g,
                    color=S.PALETTE.get(a, 'gray'), lw=0.8,
                    label=S.label_for(a))
        xo = (ix[ip] + 0.5) * case.dx
        yo = (iy[ip] + 0.5) * case.dy
        ax.set_ylabel(S.sym('Pi_star'))
        ax.set_title(f'{REG.get(int(reg[ip]), reg[ip])}  --  probe at '
                     f'$(x - x_c)/D_{{\\chi}}$ '
                     f'= {S.num((xo - case.x_c) / case.D)}, '
                     f'$(y - y_c)/D_{{\\chi}}$ '
                     f'= {S.num((yo - case.y_c) / case.D)}',
                     fontsize=9.3)
        ax.grid(alpha=0.25, lw=0.5)
        ax.axhline(0.0, color='0.6', lw=0.7)
    dh = []
    for _a in axs:
        dh = _decorr_marks(_a, case) or dh
    axs[0].legend(handles=(axs[0].get_legend_handles_labels()[0] + dh),
                  fontsize=7.4, ncol=1)
    axs[-1].set_xlabel(S.tau_label(case))
    fig.suptitle('C2  single-probe time series  -- REDUCED VARIANT '
                 r'(injected $\Pi$, not $u$)', y=0.995)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    cap = ('REDUCED VARIANT. ' +
           S.population('probes are placed only on (region & valid) pixels, '
                        '8 per region, at fixed indices for the whole run') +
           '. The protocol asks for u(t); the rollout harness records the '
           'injected Pi at 24 region-stratified probes and no velocity '
           'probe, so this is the available form -- the u(t) probe remains a '
           'declared gap and a protocol open item. Every step is recorded '
           '(no metric-cadence subsampling), which is why these curves are '
           'denser than C1/C3.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


# ==========================================================================
def _no_prog_gap(case, outdir, name, title, what, item):
    """Shared guard: figures built from per-step metric COLUMNS cannot
    render on a run that records only a relative error. Declared, never
    approximated from a different quantity (L010)."""
    fig = S.gap_card(title, what,
                     'emit the ml_closure/metrics.metric_row columns from '
                     'the rig loop into progress.csv; the metric '
                     'definitions already exist, only the caller is '
                     'missing.', item)
    return S.save(fig, outdir, name, case, provenance=_prov(case))


def fig_C3(case, outdir):
    name = 'C3_correlation_timeseries_banded'
    if not any('corr' in case.arms[a].prog for a in case.arms):
        return _no_prog_gap(
            case, outdir, 'C3_correlation_timeseries_banded',
            'C3  corr(t): full-band, band-resolved, anomaly',
            'the per-step corr/rel metric columns that metrics.metric_row emits to progress.csv. This run records a scalar relative error only, so neither the correlation history nor its banded decomposition exists.',
            'protocol 3.3, bullet 3')
    arms = _tracked(case)
    tw = _twins(case)
    # CONVENTIONS section 1: PHYSICAL wavenumber in every band label.
    # A band panel is drawn where AT LEAST ONE tracked arm carries that
    # column; inside the panel each arm is drawn only if IT carries it.
    # (Before 2026-08-07 the band set was chosen from arms[0] alone and
    # then indexed for every arm, so a set mixing two recorders -- here a
    # dump-recorder tracking table beside a re-paired per-frame one --
    # raised KeyError instead of showing the arms that do have the band.)
    bands = [(k, tex) for k, tex, _l, _h in PO._band_table(case)
             if k != 'ratio' and any(f'corr_{k}' in case.arms[a].prog
                                     for a in arms)]
    # LAYOUT IS DERIVED FROM THE BAND COUNT (2026-08-07). It used to be a
    # fixed 2x3 with four band slots and `bands[:len(slots)]`, so a run
    # whose metric row carries five bands silently lost the last one --
    # which, once the top band's edges were resolved correctly, is the
    # grid-scale band. Panels: full-band, mean-field contribution, then
    # one per band; unused cells are removed, never left blank.
    n_panel = 2 + len(bands)
    ncol = 3 if n_panel <= 6 else 4
    nrow = int(np.ceil(n_panel / ncol))
    fig, axs = plt.subplots(nrow, ncol,
                            figsize=(5.34 * ncol, 4.0 * nrow),
                            squeeze=False)
    ax = axs[0, 0]
    for a in arms:
        p = case.arms[a].prog
        g, _ = S.guard(p['corr'])
        ax.plot(_tau(case, p['t']), g, **S.style_for(a))
    for w in tw:
        # the twin is NOT joined to the anchor: it is a perturbed restart,
        # so rho = 1 there is a near-identity, not the exact one the arms
        # have by construction, and only the exact one is drawn.
        p = case.arms[w].prog
        g, _ = S.guard(p['corr'])
        ax.plot(_tau(case, p['t']), g, color=S.PALETTE[w], ls=':', lw=1.1,
                label=S.label_for(w))
    ax.set_ylim(-0.15, 1.05)
    ax.set_ylabel(r'$\rho(t)$')
    ax.set_title(r'$0 \leq k \leq k_{\rm Nyq}$', fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.5)
    _anch_full, _y0 = _anchor(ax, 1.0, r'$\rho(t_0) = 1$')
    for a in arms:
        p = case.arms[a].prog
        g, _ = S.guard(p['corr'])
        _join(ax, _tau(case, p['t']), g, _y0, S.style_for(a))
    # Sanaa round 5: the corr(t) family keeps its legend INSIDE the axes,
    # top right -- rho decays away from that corner, so nothing is hidden.
    ax.legend(handles=S.legend_handles(arms) + [_anch_full]
              + [plt.Line2D([], [], color=S.PALETTE[w], ls=':', lw=1.1,
                            label=S.label_for(w)) for w in tw],
              fontsize=7.6, ncol=1, loc='upper right', framealpha=0.92,
              facecolor='white', edgecolor='0.7')
    ax1 = axs[0, 1]
    for a in arms:
        p = case.arms[a].prog
        if 'corr_anom' not in p:
            continue
        g, _ = S.guard(p['corr'] - p['corr_anom'])
        ax1.plot(_tau(case, p['t']), g, **S.style_for(a))
    ax1.axhline(0.0, color='k', lw=0.8)
    # both legs are 1 at t_start, so the difference is 0 there
    _, _y1 = _anchor(ax1, 0.0, r'$\rho(t_0) - \rho_{\rm anom}(t_0) = 0$')
    for a in arms:
        p = case.arms[a].prog
        if 'corr_anom' not in p:
            continue
        g, _ = S.guard(p['corr'] - p['corr_anom'])
        _join(ax1, _tau(case, p['t']), g, _y1, S.style_for(a))
    ax1.set_ylabel(r'$\rho(t) - \rho_{\rm anom}(t)$')
    ax1.set_title(r'$\rho - \rho_{\rm anom}$', fontsize=9.5)
    ax1.grid(alpha=0.25, lw=0.5)
    flat = list(axs.ravel())
    for extra in flat[n_panel:]:
        extra.remove()
    flat = flat[:n_panel]
    slots = flat[2:]
    missing_bands = {}
    for slot, (b, tex) in zip(slots, bands):
        drawn = []
        for a in arms:
            p = case.arms[a].prog
            if f'corr_{b}' not in p:
                missing_bands.setdefault(a, []).append(b)
                continue
            g, _ = S.guard(p[f'corr_{b}'])
            slot.plot(_tau(case, p['t']), g, **S.style_for(a))
            drawn.append((_tau(case, p['t']), g, S.style_for(a)))
        frac = np.nan
        for a in arms:
            v = case.arms[a].prog.get(f'bandfrac_{b}')
            if v is not None and np.isfinite(np.nanmedian(v)):
                frac = np.nanmedian(v)
                break
        slot.set_ylim(-0.6, 1.05)
        slot.axhline(0.0, color='0.6', lw=0.7)
        # identical fields at t_start => every BAND-PASSED field is
        # identical there too, so the anchor is 1 in every band, and every
        # band curve is joined to it exactly as the full-band one is
        _, _yb = _anchor(slot, 1.0, r'$\rho(t_0) = 1$')
        for _t, _g, _st in drawn:
            _join(slot, _t, _g, _yb, _st)
        # '.1f' rounded the grid-scale band's share to "0.0%", which reads
        # as "empty" for a band that carries 4.2e-3 percent -- small, but a
        # measured number, and the L005 guard only works if it is legible.
        slot.set_title(f'{tex}   ($w_b$ = {S.num(100 * frac)}%)',
                       fontsize=9.3)
        slot.set_ylabel(r'$\rho(t)$')
        slot.grid(alpha=0.25, lw=0.5)
    dh = [plt.Line2D([], [], color='#8c1d40', lw=0.7, ls='--', alpha=0.6,
                     label=r'$e^{-1}$')]
    for a_ in flat:
        a_.set_xlabel(S.tau_label(case))
        # the 1/e LEVEL stays -- it is a reference line (CONVENTIONS 7) and
        # it is now named in the legend, so no unexplained rule sits on a
        # canvas that carries no prose.
        a_.axhline(float(np.exp(-1.0)), color='#8c1d40', lw=0.7, ls='--',
                   alpha=0.6)
        # EXTEND, never REPLACE: the previous `dh = ... or dh` dropped the
        # e^-1 entry the moment the pinned marks returned anything, which
        # would leave the dashed level unnamed on the canvas.
        for _h in _decorr_marks(a_, case):
            if _h.get_label() not in [x.get_label() for x in dh]:
                dh.append(_h)
    # SANAA 2026-08-07: the "measured 1/e crossing = ... T_shed" rules and
    # their legend entries come OFF the correlation figures -- she will put
    # those numbers in a table herself.  `dh` is kept as an empty list so
    # the legend assembly below stays one code path.
    if dh:
        flat[0].legend(
            handles=(flat[0].get_legend_handles_labels()[0] + dh),
            fontsize=7.0, ncol=1, loc='upper right', framealpha=0.92,
            facecolor='white', edgecolor='0.7')
    fig.suptitle('Correlation with fDNS: full band, anomaly and '
                 'band-resolved', y=0.995)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    cap = (S.population('valid-masked; band metrics are computed on '
                        'valid-zeroed fields by the run\'s own metrics '
                        'module') + '. ' + S.WINDOWING +
           '. FRAMING (protocol 3.3): no reference paper reports corr(t), so '
           'these are verification / predictability diagnostics, not model '
           'quality scores -- the twin curve is what turns them into a '
           'graded statement. The band-fraction in each title is the share '
           'of enstrophy the band carries, so a correlation in a band '
           'holding a negligible share is not over-read. Band boundaries are '
           'quoted in PHYSICAL wavenumber (CONVENTIONS section 1); the '
           "stored column names carry the run's ring indices, converted "
           'once and never shown. The two top band edges are resolved from '
           "the run's own recorded dealias cut, not from the literals in "
           'the column names (corrected 2026-08-07; the previous labels '
           'overstated one edge by 51 percent and dropped the grid-scale '
           'band entirely). BAND-METRIC CONVENTION: corr_<band> is formed '
           'by band-passing the valid-zeroed field and then restricting '
           'the inner products to valid pixels -- not a shell-space '
           'cross-spectrum; the two agree to ~0.02 in correlation on the '
           'low-pass bands and differ by up to 0.15 on the two top bands. '
           + _JOIN_NOTE)
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


# ==========================================================================
def fig_C4(case, outdir):
    """C_D(t) and C_L(t) from the Brinkman penalisation integral.

    NO SHEDDING-FREQUENCY PANEL AND NO St ANNOTATION (Sanaa, 2026-08-07,
    standing ban): the flow is 2D and Brinkman-penalised, and Brinkman adds
    error above Re ~ 1000, so an St printed here would read as a claim the
    geometry does not support.  The periodogram existed only to carry it and
    is gone with it.

    THE REFERENCE LEG.  A force trace is only a comparison if there is a
    reference to compare against.  On a run whose only fine-state force
    record belongs to a RE-INTEGRATED TWIN, that reference does not exist:
    the twin separates from the stored record on the Lyapunov clock, so its
    C_D(t) past a few shedding periods is a different realisation, not the
    truth (Sanaa's 2026-08-07 fDNS ruling).  Such a run gets a gap card
    naming what is missing, never a single unreferenced curve.
    """
    name = 'C4_force_traces'
    arms = PO._arms(case)
    have = []
    for a in arms:
        try:
            case.forces(a)
            have.append(a)
        except (KeyError, IndexError, ValueError):
            continue
    try:
        case.forces('truth')
        have_truth = True
    except (KeyError, IndexError, ValueError):
        have_truth = False
    if not have or not have_truth:
        missing = []
        if not have_truth:
            missing.append('a Brinkman force record taken on the STORED '
                           'fine trajectory (this run family records one '
                           'only on the re-integrated twin, which is a '
                           'different realisation beyond a few shedding '
                           'periods and is therefore not the reference)')
        absent = [S.label_for(a) for a in arms if a not in have]
        if absent:
            missing.append('a force record for ' + ', '.join(absent)
                           + ' (those runs wrote no force table at all)')
        raise S.GapCard(
            'C4  force traces',
            '; '.join(missing) + '.',
            'a force recorder on the reference trajectory, and the same '
            'recorder switched on in the reference arms -- after which this '
            'figure renders unchanged.',
            'protocol 3.3, bullet 4')

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.6))
    rows = []
    for a in (['truth'] + have):
        t, cd, cl, U = case.forces(a)
        st = S.style_for(a)
        axs[0].plot(S.tau(case, t), cd, **st)
        axs[1].plot(S.tau(case, t), cl, **st)
        rows.append((a, PO.force_stats(case, a)))
    axs[0].set_ylabel(r'$C_D(t)$')
    axs[1].set_ylabel(r'$C_L(t)$')
    T = S.T_shed(case)
    w = 0.1 / T if np.isfinite(T) else 0.1
    dec = []
    for ax in axs:
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlabel(S.tau_label(case))
        ax.axvspan(0.0, w, color='0.88', zorder=0)
        dec = S.mark_decorrelation(ax, case)
    axs[0].legend(handles=S.legend_handles([a for a, _ in rows]) + dec,
                  fontsize=7.4, ncol=1)
    fig.tight_layout()
    cap = (S.population('Brinkman penalisation integral over the obstacle '
                        'ring. The REFERENCE force is the fine-state '
                        'integral; the MODEL force is the coarse-chi '
                        'integral against the coarse model state, stored '
                        'by the rig under an UNPHYSICAL_ key. Measured '
                        'over the whole run, mean|I_u_coarse| / '
                        'mean|I_u_fine| = 1.71, which is what a '
                        'Gaussian-smeared coarse chi -- a slightly larger '
                        'effective body -- predicts; the coarse integral '
                        'is not penalisation-equilibrated, so its LEVEL '
                        'carries that bias while its phase does not') + '. '
           + S.FORCE_NORM +
           '. The grey strip is the excluded startup window (t - t0 < 0.1): '
           'the coarse initial state is filtered truth, not the penalised '
           'equilibrium, so the integral spikes until the penalty relaxes; '
           'the full series is still drawn so the spike stays visible. No '
           'shedding-frequency number appears on this canvas or is derived '
           'from it (standing ban, 2026-08-07).')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


# ==========================================================================
def fig_C5(case, outdir):
    """Pre-registered expectation register, scored against what the run
    actually shows.  Pre-registration is the point: the expectations are
    stated by the protocol BEFORE the numbers, and this figure only fills in
    the measured column."""
    if not any('corr' in case.arms[a].prog for a in case.arms):
        return _no_prog_gap(
            case, outdir, 'C5_expectation_register',
            'C5  pre-registered expectation register',
            'the per-step corr/rel metric columns that metrics.metric_row emits to progress.csv. This run records a scalar relative error only, so neither the correlation history nor its banded decomposition exists.',
            'protocol 3.3, bullet 5')
    name = 'C5_expectation_register'
    arms = _tracked(case)
    tw = _twins(case)
    ref = case.meta['ref_arm'] if case.meta['ref_arm'] in arms else arms[0]
    p = case.arms[ref].prog
    tau = _tau(case, p['t'])
    g, _ = S.guard(p['corr'])
    # cycles until the correlation drops below 0.9 / 0.5
    def cross(th):
        idx = np.flatnonzero(g.filled(np.nan) < th)
        return float(tau[idx[0]]) if idx.size else np.nan
    tw_txt = 'no twin supplied'
    if tw:
        pw = case.arms[tw[0]].prog
        gw, _ = S.guard(pw['rel'])
        tw_txt = (f'twin {S.fmt(gw[-1], ".2e")} vs '
                  f'{S.label_for(ref)} {S.fmt(p["rel"][-1], ".2e")} '
                  f'({_steps_note(case, ref)})')
    try:
        fs_t = PO.force_stats(case, 'truth')
        fs_a = PO.force_stats(case, ref)
        cd_txt = (f'truth {S.fmt(fs_t["mean_CD"], ".3f")} vs '
                  f'{S.label_for(ref)} {S.fmt(fs_a["mean_CD"], ".3f")} '
                  f'(rel '
                  f'{S.fmt(abs(fs_a["mean_CD"] - fs_t["mean_CD"]) / max(abs(fs_t["mean_CD"]), 1e-30), ".2%")})')
    except KeyError as e:
        cd_txt = f'unavailable: {e}'
    rows = [
        [r'$C_L$ phase lock', '1-2 shedding cycles',
         f'corr drops below 0.9 at {S.fmt(cross(0.9), ".2f")} '
         f'$T_{{\\mathrm{{shed}}}}$, below 0.5 at {S.fmt(cross(0.5), ".2f")}',
         'twin ladder + discretisation-defect analysis'],
        [r'$C_D$ mean level', 'immediate (first settled window)', cd_txt,
         '[KPC24] table 3; [SM23] table 2'],
        ['long-horizon statistics', 'unlimited horizon',
         'see B1/B2/B7 -- statistics, not tracking', '[SM23] central claim'],
        ['pointwise tracking', 'graded against the twin, never absolute',
         tw_txt, '[KSVM24] short-horizon L2 + our twin'],
    ]
    fig = S.table_figure(
        ['quantity', 'pre-registered expectation',
         'what this run shows', 'grounded in'],
        rows, 'C5  pre-registered expectation register',
        subtitle='The expectations column is fixed by protocol 3.3 BEFORE '
                 'any number is read; only the third column is filled in '
                 'from the run.',
        colw=[0.16, 0.24, 0.36, 0.24], figw=17.0, fontsize=8.4)
    cap = ('Pre-registration is what makes this table evidence rather than '
           'narration: a horizon claimed after seeing the curve is not a '
           'prediction. Measured entries carry their step label and are '
           'never called "final" unless evaluated at the true end state '
           '(L016). Correlation thresholds are read off the same curve '
           'plotted in C3, on the same valid-masked population.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


_DECORR_COL = '#444444'

# ---------------------------------------------------------------------------
# C3a's OWN smoothing switch -- PER FIGURE, deliberately NOT the global one.
#
# SANAA 2026-08-14 (third ruling on smoothing, verbatim): "for the corr lets
# keep the smooth".  That is a ruling about THIS figure.  Her 08-14 ruling for
# the FORCE traces -- "u can just show the noisy one" -- still stands, and
# `arm_palette.SMOOTH_CURVES` is the switch BOTH consumers used to read, so
# flipping it would have silently smoothed `analysis/force_traces/ft_cdcl`
# (res_cape_cdcl) as well.  The two figures now have independent switches:
#
#   arm_palette.SMOOTH_CURVES   False  -> ft_cdcl draws the RAW force record
#   pp_timeresolved.C3A_SMOOTH  True   -> C3a draws the centred running mean
#
# WHAT THE SMOOTHING IS, and the caption obligation it carries: a CENTRED
# RUNNING MEAN of ONE realisation over ONE shedding period.  It is NOT an
# ensemble average, no ensemble was run, and nothing here reduces the
# sampling error of the estimate.  With no raw underlay on the canvas the
# CAPTION is the only place a reader can learn the curve was smoothed, so the
# caption sentence is mandatory whenever this flag is True (it is written
# into the figure record below and into the caption string).
#
# WHY IT IS RIGHT HERE AND NOT ON THE FORCE TRACES.  On this member the raw
# rho(t) of LES-CNN carries a fast oscillation that is a TRUTH-PAIRING
# artifact, not model behaviour: the two penalised arms score every 0.45 t,
# exactly the fDNS storage cadence, so their pairing offset is identically
# zero, while LES-CNN scores every 0.625 t and its offset walks across
# +/-0.225 t.  Measured on the drawn series, in the band 0.1 <= tau <= 1.5:
# raw peak-to-peak 0.53 (0.461 to 0.991), sd 0.128; smoothed peak-to-peak
# 0.215 (0.615 to 0.830), sd 0.063.  The window is not tuned to the artifact
# -- it is one T_shed on the physics -- and widening it does not help (sd
# 0.065 at 23 samples), so it stays at one period.
# ---------------------------------------------------------------------------
C3A_SMOOTH = True

# C3a LEGEND (2026-09-23, deck slides 14-19) -- the full reasoning is at the
# legend in fig_C3a.  Short form: opaque box, BELOW the axes, curves only.
#   * No in-axes anchor is clear of the data on all six deck members at the
#     slide-scale legend size (17 pt): measured on a 51 x 51 grid of box
#     positions per member (the box covers 0.39 x 0.54 of the axes at one
#     column, 0.57 x 0.33 at two, 0.89 x 0.23 at three), FPSq-chirp,
#     FPCape-const_short and FPSub-sail_6000 have NO clean position at any
#     column count.  LES-CNN-SVGP stays near rho ~ 1 into the upper right
#     and the baselines fill the lower half, so the round-5 premise
#     ("upper right empty by construction") holds for the baselines only.
#   * So the box goes BELOW THE AXES, under the x-axis name, as a FIGURE
#     legend -- one anchor for every member, and the suite's standing
#     below-axes convention for the other figure families.  The canvas grows
#     by `C3A_LEGEND_EXTRA_IN` so the axes keep (about) their 0332523 height
#     instead of being squeezed; the width, type sizes and dpi are unchanged.
#   * `C3A_ANCHOR_IN_LEGEND = False`: the rho(t_0) = 1 star is an annotation
#     of an identity, not a curve; the marker stays on the plot and the
#     caption names it.
C3A_LEGEND_KW = dict(loc='lower center', bbox_to_anchor=(0.5, 0.0),
                     borderaxespad=0.1)
C3A_LEGEND_EXTRA_IN = 0.85        # canvas height added for the two rows
C3A_ANCHOR_IN_LEGEND = False
C3A_LEGEND_MAX_DATA_CROSSINGS = 0     # fig_C3a refuses to save above this


def _legend_crossings(fig, ax, leg):
    r"""Count the drawn line segments / markers of `ax` that enter the legend.

    Measured in DISPLAY coordinates after a full draw, so the log abscissa,
    clipping and the box's real rendered size are all accounted for.
    Returns `{label: n}` over every visible Line2D on `ax` -- data curves,
    joins, the anchor marker and the reference rules -- keyed by label
    (unlabelled lines, i.e. the joins, as `join:<colour>`).  A segment counts
    when it intersects the box rectangle (Liang-Barsky), a marker when its
    centre lies inside it.
    """
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = leg.get_window_extent(rend)
    x0, y0, x1, y1 = bb.x0, bb.y0, bb.x1, bb.y1
    abox = ax.get_window_extent(rend)

    def seg_hits(p, q):
        dx, dy = q[0] - p[0], q[1] - p[1]
        t0, t1 = 0.0, 1.0
        for pk, qk in ((-dx, p[0] - x0), (dx, x1 - p[0]),
                       (-dy, p[1] - y0), (dy, y1 - p[1])):
            if pk == 0.0:
                if qk < 0.0:
                    return False
                continue
            r = qk / pk
            if pk < 0.0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return False
        return True

    out = {}
    for ln in ax.get_lines():
        if not ln.get_visible():
            continue
        xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if ln.get_clip_on():          # clipped-away ink cannot cross the box
            xy[:, 0] = np.clip(xy[:, 0], abox.x0, abox.x1)
            xy[:, 1] = np.clip(xy[:, 1], abox.y0, abox.y1)
        lab = str(ln.get_label())
        if lab.startswith('_'):
            lab = 'join:%s' % str(ln.get_color())
        n = 0
        if ln.get_linestyle() not in ('None', 'none', '', ' '):
            n += sum(bool(seg_hits(xy[i], xy[i + 1]))
                     for i in range(len(xy) - 1))
        if ln.get_marker() not in (None, 'None', 'none', '', ' '):
            n += int(np.sum((xy[:, 0] >= x0) & (xy[:, 0] <= x1)
                            & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)))
        out[lab] = out.get(lab, 0) + n
    return out


def _c3a_time_axis(ax, first_x, veto=None):
    r"""C3a's time axis: LOGARITHMIC, with the `t = t_0` identity kept.

    SANAA 2026-08-14 asked for this figure "in log log or semilog whichever
    is best".  The answer is SEMILOG-X: log abscissa, LINEAR ordinate.  Half
    of log-log is not plottable and the other half is, and both halves are
    decided by the data rather than by taste:

    * THE ORDINATE STAYS LINEAR.  `rho(t)` is a CORRELATION.  It decays
      through zero and goes negative, so no monotone log map of it exists.
      Measured on this member's own raw record: LES-NM is <= 0 on 57 of its
      663 scored rows and LES-SMAG on 63 of 663 -- roughly one sample in
      eleven on each penalised arm -- and both reach about -0.06 / -0.08.
      A log ordinate would silently DELETE those rows, i.e. exactly the
      rows that say the two baselines have lost the field.  The two
      transforms that would make a log ordinate legal each change the
      quantity: `|rho|` folds a sign change into a spike, and `1 - rho`
      starts at 0 (undrawable) and is pinned near 1 for the whole record.
      Neither is what the axis label says, so neither is drawn.

      THE SMOOTHED CURVE DOES NOT REOPEN THE QUESTION, and it was checked
      rather than assumed.  With `C3A_SMOOTH` on, the drawn (one-T_shed
      running-mean) curves are STRICTLY POSITIVE on every arm -- measured
      minima 0.0145 (LES-NM), 0.0033 (LES-SMAG), 0.291 (LES-CNN) -- so a log
      ordinate would not error.  It is still refused, for two measured
      reasons.  (i) That positivity is MANUFACTURED BY THE SMOOTHER: the
      underlying record straddles zero on 120 of 1326 baseline rows, so a
      log ordinate would spread what is one noise band around zero across
      the decade 0.003 to 0.05 and read as an order-of-magnitude separation
      between two arms that have both simply lost the field.  (ii) `rho = 0`
      is the level those two arms are read AGAINST, and a log ordinate puts
      it at minus infinity -- it can never be drawn.  Both numbers are in
      the `ordinate_veto` field of this record, raw and drawn side by side,
      so the decision is checkable against the artifact.
    * THE ABSCISSA GOES LOG, and it earns it: every event in the figure --
      the LES-CNN drop and both baselines' collapse -- happens inside the
      first ~2 of 32 shedding periods, i.e. the first 6% of a linear axis.

    x = 0 IS KEPT.  The `rho(t_0) = 1` anchor and the joins to it are an
    exact identity (see `_anchor`/`_join`) and a plain log axis cannot draw
    x = 0 at all.  The axis is therefore SYMLOG with `linthresh` at the
    FIRST SCORED ROW on the canvas: below that time -- where there is no
    sample on any arm, only the join segment -- the axis is linear and
    x = 0 exists; at and beyond it, where every sample lives, it is
    logarithmic.  The threshold is measured off the drawn series, never a
    literal, so it cannot fall inside the sampled region on another member.
    """
    x0 = min([v for v in first_x if np.isfinite(v) and v > 0] or [0.0])
    if not x0:
        return dict(xscale='linear', why='no positive scored time',
                    ordinate_veto=dict(veto or {}))
    hi = ax.get_xlim()[1]
    # linscale 0.35 -> 0.7 with the 12 pt ticks (Sanaa 2026-08-16,
    # bigger font everywhere): at 0.35 the '0' and 10^-2 labels
    # overlap.  The strip holds no samples -- only the drawn join --
    # so widening it moves no measured point.
    ax.set_xscale('symlog', linthresh=x0, linscale=0.7)
    ax.set_xlim(0.0, hi)
    return dict(xscale='symlog', linthresh=float(x0), linscale=0.7,
                yscale='linear',
                choice='semilog-x (log abscissa, linear ordinate)',
                log_log_rejected=True,
                ordinate_veto=dict(veto or {}),
                why=('log abscissa; the ordinate is a correlation that '
                     'crosses zero on the RAW record and cannot take one -- '
                     'the smoothed curve is positive only because the '
                     'running mean made it so, see _c3a_time_axis'))


def _c3a_first_cross(x, y, e):
    """First crossing of the level `e`, by linear interpolation.

    Between the bracketing scored rows of the DRAWN series, so the number
    is the one the reader can read off the curve.  Returns (tau, count) or
    (None, count) if the series never goes below the level.
    """
    x = np.asarray(x, float)
    y = np.ma.filled(np.ma.asarray(y, float), np.nan)
    n = int(np.sum(np.diff(np.sign(y[np.isfinite(y)] - e)) != 0))
    below = np.flatnonzero(np.isfinite(y) & (y < e))
    if not below.size:
        return None, n
    i = int(below[0])
    if i == 0:
        return float(x[0]), n
    x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
    xc = float(x0 + (e - y0) * (x1 - x0) / (y1 - y0)) if y1 != y0         else float(x1)
    return xc, n


def _c3a_decorrelation_line(ax, drawn):
    r"""LES-CNN's FIRST crossing of `e^{-1}` -- MEASURED, NOT DRAWN.

    SANAA 2026-08-14 (second ruling, superseding her own request the same
    day for "a vertical line marking where LES-CNN and fDNS decorrelate"):
    "remove the tau=2.1".  The rule and its legend entry are gone from the
    canvas; the horizontal `e^{-1}` LEVEL stays, since that is the named
    reference the curve is read against (CONVENTIONS 7).

    The crossing is still COMPUTED, because the figure record has to keep
    saying why it is not a decorrelation time: on this member LES-CNN does
    not decay THROUGH `e^{-1}`; it falls to it and then HOVERS, crossing
    the level 126 times over the 32-period record, so the first crossing
    is the first of many and no single crossing is robust.  Drawing one of
    them as a rule invited exactly the reading the record forbids, which
    is the point of the removal.  Found by LINEAR INTERPOLATION between
    the bracketing scored rows of the DRAWN series.

    Returns (None, record) -- the None is the legend handle that no longer
    exists, and `fig_C3a` already drops a None handle from the legend.
    """
    e = float(np.exp(-1.0))
    if 'nn' not in drawn:
        return None, None
    x, y = drawn['nn']
    x = np.asarray(x, float)
    y = np.ma.filled(np.ma.asarray(y, float), np.nan)
    below = np.flatnonzero(np.isfinite(y) & (y < e))
    if not below.size:
        return None, None
    i = int(below[0])
    if i == 0:
        xc = float(x[0])
    else:
        x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
        xc = float(x0 + (e - y0) * (x1 - x0) / (y1 - y0)) if y1 != y0 \
            else float(x1)
    n_cross = int(np.sum(np.diff(np.sign(y[np.isfinite(y)] - e)) != 0))
    return None, dict(tau=xc, level=e, arm='LES-CNN',
                      drawn=False,
                      removed=('Sanaa 2026-08-14: "remove the tau=2.1". '
                               'The vertical rule and its legend entry are '
                               'off the canvas; the horizontal e^-1 level '
                               'stays.'),
                      found_by=('linear interpolation between the '
                                'bracketing scored rows of the drawn '
                                'series'),
                      n_crossings_of_the_level=n_cross,
                      is_a_decorrelation_time=False,
                      why_not=('the curve hovers AT the level rather than '
                               'decaying through it -- %d crossings over '
                               'the record, so no single crossing is '
                               'robust' % n_cross))


def fig_C3a(case, outdir):
    """The correlation time series, ONE PLOT, EVERY MODEL.

    Sanaa 2026-08-07: "one plot showing rho(t) for SMAG, LES and LES-CNN
    together.  Remove the 'measured 1/e crossing' annotations."  Both are
    done here and in `fig_C3`: no measured-crossing rules, no measured-
    crossing legend entries, only the 1/e LEVEL as a named reference line
    (CONVENTIONS 7).  She will tabulate the crossings herself.

    This is the full-band panel of C3 on its own axes -- the SAME `corr`
    column of the same producer, drawn by the same style source, no metric
    redefined (L009).

    SMOOTHING (Sanaa 2026-08-13, off 2026-08-14, BACK ON 2026-08-14 for THIS
    FIGURE ONLY -- "for the corr lets keep the smooth").  Each curve is a
    CENTRED RUNNING MEAN of `corr` over ONE SHEDDING PERIOD, and that curve
    ALONE.  The faded raw underlay that shipped on 08-13 is off -- Sanaa,
    verbatim, "i like th esmoothened ones! keep just that without the noise"
    -- and comes back by setting `arm_palette.DRAW_RAW_BEHIND = True`.
    The ON/OFF switch is `C3A_SMOOTH` in this module and is DELIBERATELY NOT
    `arm_palette.SMOOTH_CURVES`: that global also drives the force traces
    (`analysis/force_traces/ft_cdcl`, res_cape_cdcl), which Sanaa ruled the
    same day must stay RAW, so the two figures no longer share one switch.
    Three things about the smoothing, because the honest reading of the
    figure depends on all three:

      * It is a moving average of ONE realisation, not an ensemble average.
        No ensemble was run; nothing here reduces the sampling error of the
        estimate.  With the raw series off the canvas the CAPTION is the
        only place the reader learns the curve was smoothed, so the caption
        sentence below is mandatory:

            "each curve is smoothed with a centred running mean over one
             shedding period (a single-realisation moving average, not an
             ensemble average)"

        The window was NOT re-tuned when the raw trace was dropped -- it is
        the same one shedding period, chosen on the physics.
      * The window is ONE `T_shed` in the axis' OWN units (the x axis is
        already `(t-t0)/T_shed`, so the window is 1.0 there) and is
        converted to samples from each arm's own median cadence -- the
        lockstep arm samples on a different clock from the penalised ones.
      * The ENDS use a partial window (`arm_palette.running_mean`), never a
        pad or a reflection, so the curve keeps its full span and no
        endpoint is dragged toward zero.  The last-row values quoted in the
        caption stay RAW: they are a measurement at a step, and a smoothed
        value at the final sample is an average over the preceding half
        period, which is a different quantity.
    """
    name = 'C3_correlation_timeseries'
    arms = _tracked(case)
    if not any('corr' in case.arms[a].prog for a in arms):
        return None
    tw = _twins(case)
    fig, ax = plt.subplots(1, 1, figsize=(9.6, 5.0 + C3A_LEGEND_EXTRA_IN))
    ends = []
    sm = {}                       # arm -> (tau, drawn y) for the join below
    win = []                      # what was actually applied, for the record
    neg = {}                      # arm -> samples at or below 0 (the log veto)
    first_x = []                  # first scored tau on each drawn series
    for a in arms:
        p = case.arms[a].prog
        if 'corr' not in p:
            continue
        g, _ = S.guard(p['corr'])
        x = _tau(case, p['t'])
        n = S.window_samples(x, 1.0)          # 1.0 tau == one T_shed
        y = S.running_mean(g, n) if C3A_SMOOTH else g
        st = S.style_for(a)
        if C3A_SMOOTH and S.DRAW_RAW_BEHIND:        # see the docstring
            raw = dict(st)
            raw.pop('label', None)
            raw.update(alpha=S.RAW_ALPHA, lw=0.6 * float(st.get('lw', 1.5)),
                       zorder=1)
            ax.plot(x, g, **raw)              # the measurement, kept visible
        ax.plot(x, y, zorder=3, **st)
        sm[a] = (x, y)
        gg = np.ma.filled(np.ma.asarray(g, float), np.nan)
        yy = np.ma.filled(np.ma.asarray(y, float), np.nan)
        # THE ORDINATE VETO, measured on BOTH records (see _c3a_time_axis).
        # The raw counts are what forbid a log ordinate; the smoothed minimum
        # is recorded beside them so nobody can later read the smoothed
        # curve's positivity as permission to take one.
        neg[S.label_for(a)] = dict(
            rows=int(gg.size),
            raw_nonpositive=int(np.nansum(gg <= 0.0)),
            raw_min=float(np.nanmin(gg)) if np.isfinite(gg).any() else None,
            drawn_nonpositive=int(np.nansum(yy <= 0.0)),
            drawn_min=float(np.nanmin(yy)) if np.isfinite(yy).any() else None)
        if np.size(x):
            first_x.append(float(np.asarray(x, float)[0]))
        win.append('%s %d samples' % (S.label_for(a), n))
        ends.append('%s %s (%s)' % (S.label_for(a),
                                    S.fmt(float(p['corr'][-1]), '.3f'),
                                    _steps_note(case, a)))
    for w in tw:
        p = case.arms[w].prog
        g, _ = S.guard(p['corr'])
        x = _tau(case, p['t'])
        n = S.window_samples(x, 1.0)
        if C3A_SMOOTH and S.DRAW_RAW_BEHIND:        # see the docstring
            ax.plot(x, g, color=S.PALETTE[w], ls=':', lw=0.7,
                    alpha=S.RAW_ALPHA, zorder=1)
        ax.plot(x, (S.running_mean(g, n) if C3A_SMOOTH else g),
                color=S.PALETTE[w], ls=':', lw=1.1,
                label=S.label_for(w), zorder=3)
        if np.size(x):
            first_x.append(float(np.asarray(x, float)[0]))
        win.append('%s %d samples' % (S.label_for(w), n))
    lev = ax.axhline(float(np.exp(-1.0)), color='#8c1d40', lw=0.7, ls='--',
                     alpha=0.6, label=r'$e^{-1}$')
    # Y LIMITS FROM THE DATA (Sanaa 2026-08-14: "just plot the region with
    # only the energetic part").  The floor was the literal -0.35 while this
    # member's raw record bottoms out at -0.075, i.e. a quarter of the canvas
    # held nothing.  It is now the drawn minimum with a 3% margin, floored so
    # that rho = 0 is always inside the frame -- zero is the level the two
    # baselines are being read against and must never fall off the axis.  The
    # top is the rho(t_0) = 1 identity plus 5%, which the anchor sits on.
    ylo = 1.0
    for _a, (_x, _y) in sm.items():
        v = np.ma.filled(np.ma.asarray(_y, float), np.nan)
        if np.isfinite(v).any():
            ylo = min(ylo, float(np.nanmin(v)))
    ylo = min(-0.02, ylo - 0.03 * (1.0 - min(ylo, 0.0)))
    ax.set_ylim(ylo, 1.05)
    # SANAA 2026-08-16: bigger font everywhere on this figure -- labels,
    # title, ticks and legend all one step up (this canvas only; the
    # size ladder in pp_style.save keeps every other figure unchanged).
    # 2026-09-23 deck-wide bar (>= 12 pt at the placed size): the 9.25 in
    # canvas sits at 6.55 in on deck slides 14-18 (0.708), so ticks and
    # legend go to 17.5/17 (12.4/12.0 pt placed), names to 20 (14.2 pt).
    ax.set_ylabel(r'$\rho(t)$', fontsize=20.0)
    ax.set_xlabel(S.tau_label(case), fontsize=20.0)
    ax.set_title(r'$0 \leq k \leq k_{\rm Nyq}$', fontsize=17.0)
    ax.tick_params(labelsize=17.5)
    xrec = _c3a_time_axis(ax, first_x, neg)
    cross, xcross = _c3a_decorrelation_line(ax, sm)
    # TWO UNLABELLED DASHED RULES (Sanaa 2026-08-16: "add two dashed
    # vertical lines and no need for them to have legends").  They mark the
    # two events the figure argues, one per model family: where the
    # BASELINES have both fallen below e^-1, and where LES-CNN does.  The
    # baseline rule is the LATER of the two baseline crossings, so it is the
    # time by which neither baseline is tracking any more.  Both are the
    # same measured quantity as `cross` above, found the same way; neither
    # carries a legend entry or a label, so the canvas gains no prose.
    # THE ANCHOR IS PART OF THE DRAWN CURVE, so it is part of the search.
    # Sanaa 2026-08-16: "the vertical line for the other decorrelation time
    # is not correctly placed ... u drew that vertical line after that for
    # LES-NM and LES-SMAG".  She is right, and the cause is that the search
    # started at the first SCORED row.  Both baselines are ALREADY below
    # e^-1 there (smoothed 0.173 and 0.223 at tau = 0.0482), so the search
    # returned that first row rather than a crossing, and the rule landed
    # after the curve had visibly gone through the level.  What the reader
    # follows is the drawn line, which begins at the rho(t_0) = 1 anchor
    # and is JOINED to the first row (`_join`), so (0, 1) is prepended
    # before interpolating.  The number that comes out for the baselines is
    # therefore a crossing of the JOIN segment, not of a measured interval:
    # the rig scores only where a stored product frame exists, so their
    # decorrelation is faster than the metric cadence can resolve.  That is
    # recorded, not hidden.
    _e = float(np.exp(-1.0))
    rules = {}
    for a in sm:
        _x, _y = sm[a]
        _x = np.concatenate([[0.0], np.asarray(_x, float)])
        _y = np.concatenate([[1.0], np.ma.filled(np.ma.asarray(_y, float),
                                                 np.nan)])
        tc, _n = _c3a_first_cross(_x, _y, _e)
        if tc is not None:
            rules[S.label_for(a)] = tc
    base = [v for k, v in rules.items() if 'CNN' not in k]
    nn_t = [v for k, v in rules.items() if 'CNN' in k]
    # one rule per model family: the LATER of the two baseline crossings
    # (the time by which neither baseline is tracking) and LES-CNN's.
    vlines = ([max(base)] if base else []) + ([min(nn_t)] if nn_t else [])
    tau_h = None
    for xv in vlines:
        tau_h = ax.axvline(xv, color='0.35', lw=0.8, ls='--', alpha=0.8,
                           zorder=2, label=r'$\tau_c$')
    xcross_rules = {'tau_c_drawn': [round(v, 3) for v in vlines],
                    'per_arm': {k: round(v, 3) for k, v in rules.items()},
                    'baseline_rule': ('crossing of the JOIN segment; both '
                                      'baselines are below e^-1 at their '
                                      'first scored row')}
    ax.grid(alpha=0.25, lw=0.5)
    anch, y_anch = _anchor(ax, 1.0, r'$\rho(t_0) = 1$')
    # The join goes to the DRAWN primary line, i.e. to the running mean's
    # first value, so the curve the reader follows is continuous from the
    # anchor.  Joining to the raw first sample instead would leave a visible
    # step wherever the two differ.
    for a in arms:
        if a not in sm:
            continue
        x, y = sm[a]
        _join(ax, x, y, y_anch, S.style_for(a))
    # SANAA 2026-08-12 (round 5): the CORRELATION figures get their legend
    # BACK, top-right INSIDE the axes.  Round 4 had moved every legend
    # below the axes because in-axes boxes hid curves on the MEAN plots --
    # but rho(t) decays from 1 toward 0 and leaves the upper right of this
    # axes empty by construction, so the box hides nothing here and the
    # reader gets the arm names next to the curves instead of a caption's
    # distance away.  The below-axes rule stands unchanged on the mean /
    # profile / spectra figures; this is the corr(t) family only.
    #
    # SANAA 2026-08-14: bigger.  8.8 pt -> 11.5 pt with the box still
    # top-right: the log abscissa moves every curve LEFT, so the upper right
    # is emptier than before, not fuller.
    #
    # NO 'a posteriori' ON THE CANVAS (Sanaa 2026-08-14, second ruling,
    # verbatim: "remoce the posteriori, only the legend in the overleaf
    # should say that not the plot itself, same with all the other plots").
    # It was the legend TITLE here for a few hours the same day.  The words
    # move to the LaTeX caption, which must now carry them; the legend
    # entries themselves (arm names, anchor, level, crossing) are unchanged.
    # 2026-09-23 (deck slides 14-19): the box is OPAQUE and sits BELOW the
    # axes, and it lists CURVES only.  Why, measured: see C3A_LEGEND_KW.
    # Row 1 = the arm curves (and any twin), row 2 = the two reference
    # rules; matplotlib fills legend columns first, so the handles are
    # interleaved column by column, with an invisible spacer where row 2 is
    # shorter.  The rho(t_0) = 1 star comes back into the legend only with
    # C3A_ANCHOR_IN_LEGEND = True.
    row1 = (S.legend_handles(arms)
            + [plt.Line2D([], [], color=S.PALETTE[w], ls=':', lw=1.1,
                          label=S.label_for(w)) for w in tw])
    row2 = ([anch] if C3A_ANCHOR_IN_LEGEND else []) + [lev]         + ([cross] if cross is not None else [])         + ([tau_h] if tau_h is not None else [])   # Sanaa 2026-08-16: ONE
    #                                                entry for both rules
    ncol = max(len(row1), len(row2))
    spacer = plt.Line2D([], [], alpha=0.0, label=' ')
    hs = []
    for j in range(ncol):
        hs.append(row1[j] if j < len(row1) else spacer)
        hs.append(row2[j] if j < len(row2) else spacer)
    leg = fig.legend(handles=hs, fontsize=17.0, ncol=ncol, framealpha=1.0,
                    facecolor='white', edgecolor='0.7', **C3A_LEGEND_KW)
    leg.set_zorder(10)
    # Sanaa 2026-08-16 ("bigger font everywhere", this figure): opt out of
    # the central size ladder, which would otherwise clamp every size set
    # above back to the suite defaults at save time.
    fig._pp_size_ladder_exempt = True
    # reserve the measured legend height (figure fraction) under the axes
    fig.canvas.draw()
    _lh = leg.get_window_extent(fig.canvas.get_renderer()).height         / (fig.dpi * fig.get_figheight())
    fig.tight_layout(rect=(0, _lh + 0.01, 1, 0.97))
    # THE MACHINE CHECK (2026-09-23): measured on the laid-out canvas, never
    # assumed from the anchor.  Data ink = every line that is not one of the
    # two reference rules; the rules are reported but do not veto.
    _lx = _legend_crossings(fig, ax, leg)
    _rules = {r'$e^{-1}$', r'$	au_c$'}
    _data_x = {k: v for k, v in _lx.items() if v and k not in _rules}
    if sum(_data_x.values()) > C3A_LEGEND_MAX_DATA_CROSSINGS:
        plt.close(fig)
        raise RuntimeError('fig_C3a: legend crosses data curves %r (anchor '
                           '%r)' % (_data_x, C3A_LEGEND_KW))
    _rend = fig.canvas.get_renderer()
    _lb = leg.get_window_extent(_rend)
    _tb = ax.get_tightbbox(_rend)
    _dec = max(0.0, _tb.y0 - _lb.y1) if _lb.y1 <= _tb.y1 else -1.0
    if _lb.overlaps(_tb):
        plt.close(fig)
        raise RuntimeError('fig_C3a: legend overlaps the axes / tick labels '
                           '/ x-axis name')
    print('[C3a legend] gap to axes decorations %.1f px' % _dec)
    print('[C3a legend] anchor=%r data_crossings=%d rule_crossings=%d'
          % (C3A_LEGEND_KW, sum(_data_x.values()),
             sum(v for k, v in _lx.items() if k in _rules)))
    cap = (S.population("valid-masked; the run's own corr definition "
                        '(single-source metrics module, metric_version '
                        + str(case.meta.get('metric_version')) + ')')
           + '. ' + S.WINDOWING + '. FULL-BAND CORRELATION, one axes, every '
             'tracked arm (Sanaa 2026-08-07). FRAMING (protocol 3.3): no '
             'reference paper reports corr(t), so this is a verification / '
             'predictability diagnostic and not a model-quality score. The '
             '1/e LEVEL is drawn as a named reference line. NO CROSSING '
             'RULE ON THE CANVAS (Sanaa 2026-08-14, second ruling: '
             '"remove the tau=2.1" -- the vertical line she had asked for '
             'earlier the same day, and its legend entry, are gone; the '
             'horizontal e^-1 level stays)'
           + ('' if xcross is None else
              '. The crossing is still MEASURED for this record, tau = '
              + S.num(xcross['tau']) + ', and it IS NOT A DECORRELATION '
              'TIME: the curve hovers at the level rather than decaying '
              'through it and crosses it '
              + S.num(xcross['n_crossings_of_the_level'])
              + ' times over the record, which is why no one of those '
                'crossings belongs on the canvas')
           + ('. SMOOTHING: EACH CURVE IS SMOOTHED WITH A CENTRED RUNNING '
              'MEAN OVER ONE SHEDDING PERIOD -- a SINGLE-REALISATION moving '
              'average, NOT an ensemble average (no ensemble was run; the '
              'sampling error of the estimate is unchanged). That sentence '
              'is MANDATORY in the LaTeX caption: the raw series is not on '
              'the canvas, so the caption is the only place a reader learns '
              'the curve was smoothed. Ends use a partial window, never a '
              'pad or a reflection. Switch: pp_timeresolved.C3A_SMOOTH, '
              'PER FIGURE -- arm_palette.SMOOTH_CURVES stays False so the '
              'force traces keep the raw record (Sanaa 2026-08-14). '
              'Window in samples, per curve: '
              if C3A_SMOOTH else
              '. SMOOTHING: NONE (Sanaa 2026-08-14, second ruling -- "u can '
              'just show the noisy one"). Every drawn curve is the RAW '
              'scored series; no running mean is applied and no caption may '
              'say one is. The one-shedding-period window is still computed '
              'per curve and recorded so the two paths stay comparable, and '
              'is restored as the drawn quantity by pp_timeresolved.'
              'C3A_SMOOTH = True. Window in samples, per curve: ')
           + '; '.join(win) + '. AXES: SEMILOG-X -- ' + str(xrec.get('why'))
           + ' (' + str(xrec.get('xscale')) + ' abscissa, linear ordinate). '
             'LOG-LOG WAS CHECKED AND REFUSED, per arm as '
             '"raw nonpositive rows / rows, raw min, drawn min": '
           + '; '.join(
               '%s %d/%d, %s, %s'
               % (k, v['raw_nonpositive'], v['rows'],
                  S.fmt(v['raw_min'], '.3f'), S.fmt(v['drawn_min'], '.3f'))
               for k, v in neg.items())
           + ' -- the smoothed curves are strictly positive, but only '
             'BECAUSE of the running mean, and rho = 0 (the level the '
             'penalised arms are read against) is not drawable on a log '
             'ordinate. '
             'Last-row values are RAW, labelled with '
             'their step and never called final (L016): '
           + '; '.join(ends) + '. ' + _JOIN_NOTE
           + (' The open star at (t - t_0)/T_shed = 0 is that identity, '
              'rho(t_0) = 1 -- an annotation, not a curve, so it has no '
              'legend entry; the caption must name it.'
              if not C3A_ANCHOR_IN_LEGEND else ''))
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)


ALL = [fig_C1, fig_C2, fig_C3, fig_C3a, fig_C4, fig_C5]
