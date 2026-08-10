"""pp_dnsfdns.py -- build a paper-suite Case whose two curves are the
UNFILTERED DNS (fine 2048^2) and the FILTERED DNS (fDNS, 256^2).

This is a loader, in the same position as pp_rarm.load_rarm: it produces a
pp_data.Case and every figure is then the SAME function the rest of the
suite uses.  Nothing about the mean-statistics figures is re-implemented
here.

Two things are specific to this pairing and are handled once, here:

1.  TWO GRIDS ON ONE FIGURE.  fDNS lives on the 256^2 coarse mesh, DNS on
    the 2048^2 fine one, and the same physical station x/D is a different
    column index in each.  Case.arm_grids carries the fine curve's own
    cross-stream coordinate and its own station->column table, so each
    curve is sampled on its own mesh at the same physical cut.

2.  THE FREE-STREAM CONVENTION, which is NOT shared by the two products.
    The fine solver output stores the ROTATIONAL (mean-free) velocity --
    its domain mean is MEASURED per staging chunk and travels in
    consistency['fine_u_rot_domain_mean'] (-1.3e-17 on the 2026-08-07
    re-stage; this docstring used to assert a typed-in -2.5e-18) -- while
    the shipped filtered product stores the TOTAL velocity, domain mean
    exactly U = 2.  Both legs are converted to the TOTAL convention while
    the moments are accumulated, so this Case declares u_rotational = False
    truthfully and u* = u/U reaches ~1 in the free stream on BOTH curves.
    Reading that one flag wrong is worth a whole free stream and has
    already cost this campaign three separate defects.

POPULATION (CONVENTIONS section 2, amended 2026-08-07), stated because the
two legs live on different meshes and cannot share a pixel mask:

  * This is a DNS-vs-fDNS comparison -- the truth against its own filtered
    copy -- i.e. the ARM-STATE row of section 2, so the RIG mask
    m_rig = 1{chi_obs <= 0.5 and chi_sponge <= 1e-2} is the population.
    It is NAMED on every panel with its pixel count, never left implicit.
  * The rig mask is defined on the COARSE 256^2 mesh. The fine leg is
    2048^2 and was accumulated on station columns without a mask, so the
    population is matched PHYSICALLY, not per pixel: every scalar that
    compares the two legs restricts both to the same y-interval, the one
    the coarse valid column spans at that station. The profile panels grey
    the transverse segments that fall outside it.
  * Consequence, stated rather than hidden: a fine-mesh profile is drawn
    over its full column, and only the comparison SCALARS are restricted.

MOMENTS are central (section 13) at every stage: the staging divides the
raw accumulators by n_stats, and Case.var_field / rms_field /
reynolds_stress then form <x^2> - <x>^2 and <xy> - <x><y>. No raw second
moment reaches a figure.
"""
from __future__ import annotations

import json

import numpy as np

from pp_data import Arm, Case

FPC_STROUHAL = 0.21          # St used to define T_shed for this family


def load_dns_fdns(npz_path, label='', member='', stations=None):
    z = np.load(npz_path, allow_pickle=True)
    x_c, y_c, dx_c, dy_c, D = [float(v) for v in z['geom']]
    L = float(z['L_dom'][0])
    U = float(z['U'][0])
    dx_f = float(z['dx_fine'][0])
    n_frames = int(z['n_frames'][0])
    t_lo, t_hi = [float(v) for v in z['window']]
    times = np.asarray(z['times'], dtype=float)
    dt_frame = float(np.median(np.diff(times)))
    valid = np.asarray(z['valid'], dtype=bool)
    chi = np.asarray(z['chi_obs'], dtype=float)

    fine = np.asarray(z['fine'], dtype=float)       # (5, n_station, Nf)
    coarse = np.asarray(z['coarse'], dtype=float)   # (5, Nc, Nc)
    sts = [float(s) for s in z['stations']]
    Nc = coarse.shape[-1]
    Nf = fine.shape[-1]

    keys = ('u', 'u2', 'v', 'v2', 'uv')
    truth = {f's_{k}': coarse[i] for i, k in enumerate(keys)}
    # the fine curve stores ONLY the station columns it was accumulated on;
    # its column table below maps a station to its position in that array.
    dns = Arm('dns', stats={f'arm_s_{k}': fine[i].T for i, k in enumerate(keys)})

    yf = (np.arange(Nf) + 0.5) * dx_f
    arm_grids = {'dns': {'y_over_D': (yf - y_c) / D,
                         'cols': {s: j for j, s in enumerate(sts)}}}

    T_shed = D / (FPC_STROUHAL * U)
    periods = (t_hi - t_lo + dt_frame) / T_shed
    st_default = [s for s in (1.06, 1.54, 2.02) if s in sts]

    meta = {
        'ref_arm': 'dns',
        'member_name': str(member or ''),
        # BOTH legs are stored TOTAL by the time they reach a figure.
        'u_rotational': False,
        # CONVENTIONS section 13 / convention sweep F7. s_u and s_uv must
        # be in the SAME convention or the central cross-moment carries a
        # spurious -U<v>. The staging converts the fine leg
        #     s_uv <- s_uv + U s_v      (rotational -> total)
        # in the same block that does s_u <- s_u + U, and the coarse
        # product is total already, so BOTH accumulators are total on BOTH
        # legs. Declared here because Case.reynolds_stress refuses to serve
        # <u'v'> to a run that does not say -- an undeclared run would
        # silently lose B4's third row.
        'uv_convention': 'total',
        'U_mean': U,
        'T_shed': T_shed,
        'periods': periods,
        'n_frames': n_frames,
        'dt': float(z['dt_solver'][0]),
        'n_stats': n_frames,
        'stats_every': int(round(dt_frame / float(z['dt_solver'][0]))),
        'coarse_n': Nc,
        'n_valid': int(valid.sum()),
        'station_xD': [float(s) for s in (stations or st_default)],
        't0_stats': t_lo,
        'metric_version': 'stored products (fine solver fields; shipped '
                          'filtered product)',
        'population_stored':
            'RIG valid mask m_rig = 1{chi_obs <= 0.5 and chi_sponge <= 1e-2} '
            f'on the coarse {Nc}^2 mesh, {int(valid.sum())} px '
            f'({100.0 * valid.mean():.1f}% of the frame). This is a '
            'DNS-vs-fDNS state comparison, the ARM-STATE row of CONVENTIONS '
            'section 2, so the rig mask is the population and not the '
            'training mask. The fine 2048^2 leg cannot carry a coarse pixel '
            'mask; every scalar comparing the two legs is restricted to the '
            'same PHYSICAL y-interval instead, and profile panels grey the '
            'segments outside it.',
    }

    case = Case(
        label=label, mock=False,
        geom=(x_c, y_c, dx_c, dy_c, D), Nc=Nc, L_dom=L,
        chi=chi, valid=valid, region=None,
        arms={'dns': dns}, truth=truth, meta=meta,
        arm_grids=arm_grids,
        consistency=json.loads(str(z['checks'][0])),
        provenance={'kind': 'real',
                    'why': 'stored solver fields and the shipped filtered '
                           'product; both read read-only from the member '
                           'directory'},
    )
    # the identity that decides whether the free stream was handled right:
    # a filtered field and the field it was filtered from must agree far
    # from the wake, where there is nothing for the filter to remove.
    case.consistency['free_stream_u_over_U'] = _free_stream(case, fine, coarse,
                                                            sts, U, valid)
    # section 3: never the free-stream number alone. The wake core is where
    # the two legs can actually differ, and it is the ratio that matters.
    case.consistency['wake_core'] = _wake_core(case, fine, coarse, sts, U,
                                               valid)
    # section 3 / L011: D must be the coarse-chi diameter, not the nominal
    # L/20. The staged product records both; refuse the nominal outright
    # rather than drawing a figure whose every x/D is 0.66% off.
    D_nom = L / 20.0
    if abs(D - D_nom) < 1e-9:
        raise ValueError(
            f'[CONVENTIONS s3] this staged product carries D = {D:.9f}, '
            f'which is the NOMINAL L/20 -- the fine station columns were '
            f'accumulated at the wrong x. Re-run '
            f'analysis/paper_plots/dns_fdns_staging/accum_fine.py and '
            f'combine.py (see docs/CONVENTION_SWEEP_2026-08-07.md 6c).')
    return case


def _free_stream(case, fine, coarse, sts, U, valid):
    """<u>/U over the free-stream band, on both curves, SAME population.

    ONE-LEG MASKING FIXED 2026-08-07 (convention sweep, D-1). The fine leg
    used the whole band while the coarse leg used the band intersected with
    `valid` -- two different physical intervals compared as if they were
    one. The two meshes cannot share a pixel mask (2048 vs 256), so the
    population is defined PHYSICALLY: the coarse valid column fixes the
    y-interval, and the fine curve is restricted to the same interval.

    Reported, never corrected: it is the check, not a knob. It is also a
    WEAK check by construction -- the staging added U back to the fine leg,
    so both curves are ~1 here whatever else is wrong. The wake-core
    numbers below are the ones with discriminating power (section 3)."""
    out = {}
    yoDf = case.y_over_D_for('dns')
    yoDc = case.y_over_D
    for j, s in enumerate(sts):
        ixc = case.ix_at(s)
        bc = (np.abs(yoDc) >= 5.0) & (np.abs(yoDc) <= 8.0) & valid[:, ixc]
        if not bc.any():
            continue
        # the SAME physical region on the fine mesh. This band is a
        # SYMMETRIC ANNULUS in |y|, not an interval in y: taking min/max of
        # the signed coordinate collapses it to [-7.99, +7.99] and swallows
        # the entire wake, which is the opposite of a free-stream sample
        # (caught 2026-08-07 by the fine-cell count printing 1624 where the
        # annulus holds ~610).
        alo = float(np.abs(yoDc[bc]).min())
        ahi = float(np.abs(yoDc[bc]).max())
        bf = (np.abs(yoDf) >= alo) & (np.abs(yoDf) <= ahi)
        if not bf.any():
            continue
        out[f'x/D={s:g}'] = (
            f'DNS {fine[0][j][bf].mean() / U:.4f} ({int(bf.sum())} fine '
            f'cells), fDNS {coarse[0][:, ixc][bc].mean() / U:.4f} '
            f'({int(bc.sum())} coarse cells), '
            f'common annulus |y-y_c|/D in [{alo:.2f}, {ahi:.2f}]')
    return out


def _wake_core(case, fine, coarse, sts, U, valid, half=0.5):
    """The section-3 companion to the free-stream check: <u>/U, <u>/U - 1
    and u_rms/U over the WAKE CORE, on both legs, same physical interval.

    CENTRAL moments (section 13): u_rms = sqrt(<u^2> - <u>^2), from the
    stored first and second moments, never sqrt(<u^2>)."""
    out = {}
    yoDf = case.y_over_D_for('dns')
    yoDc = case.y_over_D

    def _rms(su, su2):
        return np.sqrt(np.maximum(su2 - su ** 2, 0.0))

    for j, s in enumerate(sts):
        ixc = case.ix_at(s)
        bc = (np.abs(yoDc) < half) & valid[:, ixc]
        bf = np.abs(yoDf) < half
        if not bc.any() or not bf.any():
            continue
        du_c = float(coarse[0][:, ixc][bc].mean()) / U
        du_f = float(fine[0][j][bf].mean()) / U
        r_c = float(_rms(coarse[0][:, ixc], coarse[1][:, ixc])[bc].mean()) / U
        r_f = float(_rms(fine[0][j], fine[1][j])[bf].mean()) / U
        out[f'x/D={s:g}'] = (
            f'<u>/U  DNS {du_f:.4f} fDNS {du_c:.4f} | '
            f'<u>/U-1  DNS {du_f - 1:+.4f} fDNS {du_c - 1:+.4f} | '
            f'u_rms/U  DNS {r_f:.4f} fDNS {r_c:.4f} '
            f'(ratio {r_c / r_f:.3f})' if r_f else
            f'<u>/U  DNS {du_f:.4f} fDNS {du_c:.4f}')
    return out
