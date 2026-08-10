"""ft_cdcl.py -- C_D(t) and C_L(t) traces, six members, every arm a CURVE.

Sanaa, 2026-08-10: "i dont want to have these weird dots".  The dots were
never a style choice -- they were the honest rendering of a force record
stored at the FIELD cadence, 2.38 samples per shedding period on FPC-const.
A line through 2.38 samples per period is a lie about resolution, so the
previous figure drew markers instead.  The fix is the record, not the
renderer: `ml_closure/nr_force_acc.py` now accumulates the Brinkman body
integral at its own dense cadence (90-150 samples per period), the twelve
coarse arms were re-run with it, and every leg here is a genuine continuous
trace.  Colour and dash only, never a marker, on every leg.

WHAT IS DRAWN (Sanaa's ruling of the same day): EACH ARM ON ITS OWN
BRINKMAN.  `DNS` is the fine 2048^2 field against the fine chi with the fine
eta; `LES`, `SMAG` and `LES-CNN` are coarse arms against the coarse
chi_obs_bar with the coarse eta.  Each is a real drag coefficient for its
own discretisation, so they share one axis legitimately.

WHAT IS NOT DRAWN.  The filtered truth's coarse-chi body integral.  It is
not a drag -- the filter does not commute with the product across a
penalised body -- and Sanaa has ruled that no ratio be formed against it.
It is absent from this module entirely rather than present and unplotted.

NORMALISATION, identical on every leg: C = 2F/(rho U(t)^2 D), rho = 1,
D the CONVENTIONS 3 half-height diameter from the coarse chi_obs, and U(t)
the INSTANTANEOUS inflow from the member's own inlet table.  These are
PROBES: the traces are raw, with no time-averaging of any kind.

CANVAS RULES.  No English text anywhere on the figure -- axis labels are
mathtext, and the only words are the arm TOKENS in the legend.  No shedding
number is printed, quoted or implied: this is a 2D wake with Brinkman
penalisation and a Strouhal number is not ours to claim.  `\\tfrac` is not
available in matplotlib mathtext and is not used.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                 # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'paper_plots'))
import arm_palette as P                                         # noqa: E402

# draw order: reference first so the arms sit on top of it
ORDER = ('DNS', 'LES', 'SMAG', 'LES-CNN')

# SECONDARY-CUE OVERRIDE FOR `DNS` ON THIS CANVAS, and it is the palette
# file's own instruction rather than a preference of this module.
# arm_palette.py assigns `DNS` blue-DASHED and states, in terms:
#
#     "`DNS` is not in her list because it never shares a canvas with the
#      three model arms ... If a future figure ever puts `DNS` beside the
#      model arms, they must be re-checked."
#
# This figure is exactly that figure -- Sanaa's 2026-08-10 ruling makes DNS
# the reference leg ON the arm axis.  Two problems then need fixing, and
# both are fixed HERE, in the consumer, so the shared palette module is not
# altered under another figure's feet:
#   1. `DNS` and `LES` were the one same-dash pair (both '--', lw 2.0 vs
#      1.7) -- the exact failure mode the palette's secondary-cue rule
#      exists to prevent.
#   2. the palette records `SMAG`/`DNS` at deltaE 14.0 under protanomaly and
#      `LES-CNN`/`DNS` at 11.7 under tritanomaly, its two sub-15 pairs, and
#      it flags both as never having shared a canvas. They do now.
# The fix applies the palette's OWN convention rather than inventing one:
# there, the REFERENCE leg is the only heavy line (`fDNS` at lw 3.0) and
# every model arm is thin.  `fDNS` is absent from this canvas by the same
# ruling, so `DNS` takes that role and its cue -- heavy and solid.  The
# canvas is then LES dashed, SMAG dash-dot, LES-CNN thin solid, DNS heavy
# solid: every pair differs in weight or dash as well as hue, and at ~1200
# samples per shedding period the reference reads as a smooth line instead
# of the chain of segments a dash pattern degenerates into at that density.
# Colour and the no-marker law are untouched.
DNS_OVERRIDE = {'ls': '-', 'lw': 2.4}

# Y-LIMIT PERCENTILES, and the reason they are percentiles rather than the
# data range.  On the telegraph member the inflow SWITCHES, and every leg --
# DNS included, where no finite difference is taken at all -- shows a force
# impulse at each switch: 12 samples of 58526 on the DNS record reach
# |C_D| ~ 1.4e3 against a median of 1.8.  Those are real (an impulsive
# change of inflow past a penalised body is a real impulsive force), they
# are DRAWN, and they are not allowed to set the axis: min/max limits put
# 26 shedding periods of signal on a 3000-wide axis, which showed as a flat
# line.  The limits come from percentiles over every drawn leg and the
# number of samples left off-scale is RECORDED per panel, so a reader is
# told what the axis excludes instead of having to notice it.
PCT_LO, PCT_HI = 0.1, 99.9

MEMBERS = ('FPC-const', 'FPCape-const', 'FPSub-sail_3900',
           'FPC-telS-A', 'FPCape-const_short', 'FPSub-sail_6000')


def load(member, stage):
    z = np.load(os.path.join(stage, 'cdcl_%s.npz' % member),
                allow_pickle=True)
    r = json.load(open(os.path.join(stage, 'cdcl_%s.json' % member)))
    return z, r


def _legs(z, rec):
    """(token, t, Cd, Cl) for every leg CLEARED for this axis, in draw order.

    A leg is cleared only if it is the same object as the others: a drag
    coefficient formed from its own Brinkman.  The extractor MEASURES that
    for the LES-CNN leg (its coarse-chi body integral against the penalised
    coarse arms') and records the verdict; a leg it blocks is skipped here
    rather than drawn under a name it does not have.  Three definitions
    under one token is the one failure this figure exists to avoid.
    """
    out = []
    for tok in ORDER:
        if '%s_Cd' % tok not in z.files:
            continue
        if tok == 'LES-CNN' and rec.get('LES-CNN_on_Cd_axis') is False:
            continue
        out.append((tok, np.asarray(z['%s_t' % tok], float),
                    np.asarray(z['%s_Cd' % tok], float),
                    np.asarray(z['%s_Cl' % tok], float)))
    return out


def _window(legs):
    """The common time window of the coarse arms: the DNS record is much
    longer than any arm, and drawing its full span would squeeze every arm
    into a corner of the axis."""
    arms = [(t[0], t[-1]) for tok, t, _c, _l in legs if tok != 'DNS']
    if not arms:
        arms = [(t[0], t[-1]) for _tok, t, _c, _l in legs]
    return max(a for a, _b in arms), min(b for _a, b in arms)


def _draw(ax_cd, ax_cl, legs, Ts, t0, t1):
    for tok, t, Cd, Cl in legs:
        m = (t >= t0) & (t <= t1)
        if m.sum() < 2:
            continue
        x = (t[m] - t0) / Ts
        st = dict(P.style(tok))
        if tok == 'DNS':
            st.update(DNS_OVERRIDE)
        for ax, y in ((ax_cd, Cd[m]), (ax_cl, Cl[m])):
            ax.plot(x, y, color=st['color'], ls=st['ls'], lw=st['lw'],
                    marker='none', label=(tok if ax is ax_cd else None),
                    solid_capstyle='round')
    ax_cd.set_ylabel(r'$C_D$')
    ax_cl.set_ylabel(r'$C_L$')
    ax_cl.set_xlabel(r'$(t-t_0)/T_{s}$')
    for ax in (ax_cd, ax_cl):
        ax.grid(alpha=0.22)
        ax.set_xlim(0.0, (t1 - t0) / Ts)
    ax_cl.axhline(0.0, color='#888888', lw=0.8, zorder=0)
    rc = {'Cd': {}, 'Cl': {}}
    _yscale(ax_cd, legs, 2, Ts, t0, t1, rc['Cd'])
    _yscale(ax_cl, legs, 3, Ts, t0, t1, rc['Cl'])
    return rc


def _yscale(ax, legs, which, Ts, t0, t1, record=None):
    """Y limits set by the SETTLED record, with the restart transient left
    visible and allowed to run off the top.

    An arm restarts from the filtered-truth frame with its body not yet
    penalised.  Row 0 of the force record is that frame and the extractor
    drops it (measured at 72-123x the record median), but the Brinkman
    relaxation still takes a few hundred steps to settle, so the first few
    samples are a genuine transient of the arm -- part of the solution, not
    an artifact, and NOT removed.  They are simply not allowed to set the
    scale: at 1 sample in 1900 they would otherwise squash 20 shedding
    periods into the lower third of the axis, which is the unreadable form
    this figure exists to fix.  Limits come from t >= t0 + 1 T_shed, the
    campaign's own transient allowance (nr_ref_run's t0_stats), and the
    transient is drawn and clipped rather than hidden.
    """
    vals = []
    for _tok, t, Cd, Cl in legs:
        y = Cd if which == 2 else Cl
        m = (t >= t0 + Ts) & (t <= t1)
        if m.sum() >= 2:
            vals.append(y[m])
    if not vals:
        return
    allv = np.concatenate(vals)
    lo, hi = np.percentile(allv, [PCT_LO, PCT_HI])
    if not np.isfinite(lo) or hi <= lo:
        return
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ax.set_ylim(lo, hi)
    if record is not None:
        n_out = int(((allv < lo) | (allv > hi)).sum())
        record.update(y_limits=[float(lo), float(hi)],
                      y_limits_from=('percentiles %g-%g of every drawn leg '
                                     'over t >= t0 + 1 T_shed' % (PCT_LO,
                                                                 PCT_HI)),
                      n_samples_off_scale=n_out,
                      n_samples_drawn=int(allv.size),
                      data_absmax=float(np.abs(allv).max()))


def member_figure(member, stage, out):
    z, rec = load(member, stage)
    legs = _legs(z, rec)
    assert legs, '%s: no legs' % member
    Ts = float(rec['T_shed'])
    t0, t1 = _window(legs)
    fig, ax = plt.subplots(2, 1, figsize=(11.0, 6.4), sharex=True)
    axis_rec = _draw(ax[0], ax[1], legs, Ts, t0, t1)
    ax[0].legend(fontsize=9, ncol=len(legs), frameon=False)
    fig.tight_layout()
    p = os.path.join(out, 'F1_CdCl_%s.png' % member)
    fig.savefig(p, dpi=170)
    plt.close(fig)
    rows = {}
    for tok, t, Cd, Cl in legs:
        m = (t >= t0) & (t <= t1)
        rows[tok] = dict(
            n=int(m.sum()),
            samples_per_T_shed=float(
                Ts / np.median(np.diff(t[m]))) if m.sum() > 2 else None,
            Cd_mean=float(Cd[m].mean()), Cd_rms=float(Cd[m].std()),
            Cl_mean=float(Cl[m].mean()), Cl_rms=float(Cl[m].std()),
            drawn_as='line (colour and dash only; never a marker)')
    return {'member': member, 'png': p, 'T_shed': Ts,
            'window': [t0, t1], 'window_periods': (t1 - t0) / Ts,
            'axes': axis_rec, 'legs': rows}


def panel_figure(members, stage, out, which='Cd'):
    """All six members, one quantity, 3x2."""
    n = max(1, len(members))
    nrow = int(np.ceil(n / 2.0))
    fig, ax = plt.subplots(nrow, 2, figsize=(14.0, 3.2 * nrow), squeeze=False)
    axf = ax.ravel()
    for j in range(len(members), axf.size):    # never ship an empty frame
        axf[j].set_axis_off()
    handles = {}
    for i, member in enumerate(members):
        b = axf[i]
        try:
            z, rec = load(member, stage)
        except FileNotFoundError:
            b.set_axis_off()
            continue
        legs = _legs(z, rec)
        Ts = float(rec['T_shed'])
        t0, t1 = _window(legs)
        for tok, t, Cd, Cl in legs:
            m = (t >= t0) & (t <= t1)
            if m.sum() < 2:
                continue
            y = (Cd if which == 'Cd' else Cl)[m]
            st = dict(P.style(tok))
            if tok == 'DNS':
                st.update(DNS_OVERRIDE)
            ln, = b.plot((t[m] - t0) / Ts, y, color=st['color'], ls=st['ls'],
                         lw=st['lw'], marker='none')
            handles.setdefault(tok, ln)
        b.grid(alpha=0.22)
        b.set_xlim(0.0, (t1 - t0) / Ts)
        b.set_ylabel(r'$C_D$' if which == 'Cd' else r'$C_L$')
        b.set_xlabel(r'$(t-t_0)/T_{s}$')
        if which == 'Cl':
            b.axhline(0.0, color='#888888', lw=0.8, zorder=0)
        _yscale(b, legs, 2 if which == 'Cd' else 3, Ts, t0, t1)
    fig.legend([handles[k] for k in ORDER if k in handles],
               [k for k in ORDER if k in handles],
               loc='upper center', ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    p = os.path.join(out, 'F2_%s_all_members.png' % which)
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--member', nargs='*', default=list(MEMBERS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec = {'members': [], 'panels': {}}
    have = []
    for m in a.member:
        if not os.path.exists(os.path.join(a.stage, 'cdcl_%s.npz' % m)):
            rec['members'].append({'member': m, 'drawn': False,
                                   'why': 'no cdcl_%s.npz in stage' % m})
            continue
        rec['members'].append(member_figure(m, a.stage, a.out))
        have.append(m)
    for w in ('Cd', 'Cl'):
        rec['panels'][w] = panel_figure(have, a.stage, a.out, w)
    print(json.dumps(rec, indent=1, default=float))


if __name__ == '__main__':
    main()
