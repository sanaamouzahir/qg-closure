"""The `fieldplots/` chooser tree -- Sanaa's request of 2026-08-07.

One vorticity field per leaf, rendered at nine colour scalings so that the
limit can be PICKED by looking rather than argued:

    fieldplots/
      SMAG/        T3/  Tend/
      LES_nomodel/ T3/  Tend/
      LES_CNN/     T3/  Tend/
      Combined/    T3/  Tend/

`T3` is the ruled 3 T_shed panel of CONVENTIONS 3b/8; `Tend` is THAT ARM's
final stored horizon, and since the arms of one geometry do not all end at
the same physical time, the integer T_s is written into every filename.

SCALINGS.  `free` is the symmetric full range +/- max|omega*| of the
canvas; the rest are the fixed symmetric limits 1.5, 2, 3, 5, 7, 10, 20,
30.  CONVENTIONS 3a BANS free scaling for vorticity in the deliverable
proper, and that ban stands -- on FPC the Brinkman penalization sheet
reaches |omega*| ~ 190 against a p99 of 2.13, so the free panel renders
almost empty.  It is here because Sanaa asked to see it beside the fixed
ones while choosing, and its measured max is recorded, so the emptiness is
a datum rather than an accident.

BLANKING.  Every panel goes through fr_core.field_panel, so exactly the
coarse Brinkman obstacle is blanked (and cape's top wrap strip with it)
and the outline is traced on chi_obs.  DISPLAY ONLY -- no metric in this
deliverable is computed here, and CONVENTIONS 2 is untouched.

COMBINED.  fDNS first, then the arms that share the horizon, side by side.
Two versions of every scaling: one SHARED colour bar for the row, and one
with a colour bar PER PANEL -- which at `free` also means a per-panel
limit, i.e. each field on its own full range.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import fr_core as C

# leaf directory -> arm token.  `Combined` is handled separately.
LEAF = (('SMAG', 'SMAG'), ('LES_nomodel', 'LES'), ('LES_CNN', 'LES-CNN'))
HORIZON = (('T3', 'short'), ('Tend', 'long'))
FIXED = (1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)


def _free_limit(*arrays):
    """+/- max|omega*| OF THE CANVAS -- i.e. of the arrays as drawn, after
    the obstacle (and cape's wrap strip) have been zeroed.  Measured, not
    assumed: the number goes into the record."""
    v = 0.0
    for a in arrays:
        d = C.display(a)
        f = d[np.isfinite(d)]
        if f.size:
            v = max(v, float(np.abs(f).max()))
    return v if v > 0 else 1.0


def _single(case, out, horizon, hlab):
    """One arm, one horizon, nine scalings."""
    raw = case.field(horizon, 'arm')
    t = case.field_t(horizon)
    free = _free_limit(raw)
    figs = {}
    for tag, v in [('free', free)] + [('range%g' % f, f) for f in FIXED]:
        fig, ax = plt.subplots(figsize=(6.4, 5.8))
        sat, _ = C.field_panel(ax, fig, raw, case.token, t, v)
        fig.tight_layout()
        nm = 'omega_T%d_%s.png' % (hlab, tag)
        C.save(fig, os.path.join(out, nm))
        figs[tag] = dict(png=nm, vlim=float(v), sat_percent_m_rig=sat)
    return dict(token=case.token, t=float(t), T=float(C.tshed(t)),
                T_label=int(hlab), free_max_abs=float(free), scalings=figs,
                population='m_rig (%d px) for the saturating fraction; the '
                           'panel blanks chi_obs > 0.5 only'
                           % int(C.M_RIG.sum()))


def _combined(cases, out, horizon, hlab):
    """fDNS + the arms sharing this horizon, side by side, two colour-bar
    conventions per scaling."""
    # The truth panel is the record of the ONE NAMED arm (fr_core.TRUTH_ARM),
    # selected by token -- never cases[0].  Order-dependence here is exactly
    # the behaviour truth_case() exists to remove; the previous cases[0]
    # only landed on LES because build() happened to order it first.
    ref = C.truth_case(cases)
    t = ref.field_t(horizon)
    keep = [c for c in cases
            if abs(C.tshed(c.field_t(horizon)) - C.tshed(t))
            <= C.HORIZON_TOL_TS]
    raws = [(C.TRUTH, ref.field(horizon, 'truth'), t)]
    for c in keep:
        raws.append((c.token, c.field(horizon, 'arm'), c.field_t(horizon)))
    free_shared = _free_limit(*[r[1] for r in raws])
    figs = {}
    for tag, v in [('free', None)] + [('range%g' % f, f) for f in FIXED]:
        for mode in ('shared', 'own'):
            n = len(raws)
            fig, ax = plt.subplots(1, n, figsize=(4.9 * n, 5.4))
            ax = np.atleast_1d(ax)
            sat, lims, im = {}, {}, None
            for j, (tok, arr, tt) in enumerate(raws):
                if v is None:
                    vv = _free_limit(arr) if mode == 'own' else free_shared
                else:
                    vv = v
                s, im = C.field_panel(ax[j], fig, arr, tok, tt, vv,
                                      cbar=(mode == 'own'))
                sat[tok] = s
                lims[tok] = float(vv)
            if mode == 'shared':
                fig.colorbar(im, ax=list(ax), fraction=0.020, pad=0.012)
            else:
                fig.tight_layout()
            nm = 'omega_T%d_%s_%s.png' % (hlab, mode, tag)
            C.save(fig, os.path.join(out, nm))
            figs['%s_%s' % (mode, tag)] = dict(
                png=nm, vlim=lims, sat_percent_m_rig=sat)
    return dict(arms=[r[0] for r in raws],
                panel_times={r[0]: [float(r[2]), float(C.tshed(r[2]))]
                             for r in raws},
                T_label=int(hlab), free_max_abs_shared=float(free_shared),
                scalings=figs,
                population='m_rig (%d px) for the saturating fraction'
                           % int(C.M_RIG.sum()))


def build(root):
    """`root` is <geometry>/fieldplots.  Returns the record."""
    rec = {'note': 'display-only tree; CONVENTIONS 2 metric populations '
                   'are not affected by anything in it',
           'fixed_scalings': list(FIXED), 'leaves': {}}
    cases = {t: C.Case(t) for _, t in LEAF}
    for leaf, tok in LEAF:
        c = cases[tok]
        for hdir, horizon in HORIZON:
            if horizon == 'long' and not c.has_long():
                continue
            hlab = C.itshed(c.field_t(horizon))
            rec['leaves']['%s/%s' % (leaf, hdir)] = _single(
                c, os.path.join(root, leaf, hdir), horizon, hlab)
    order = [cases['LES'], cases['SMAG'], cases['LES-CNN']]
    for hdir, horizon in HORIZON:
        ok = [c for c in order if horizon == 'short' or c.has_long()]
        if not ok:
            continue
        hlab = C.itshed(ok[0].field_t(horizon))
        rec['leaves']['Combined/%s' % hdir] = _combined(
            ok, os.path.join(root, 'Combined', hdir), horizon, hlab)
    return rec
