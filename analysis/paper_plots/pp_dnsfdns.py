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
    its domain mean is -2.5e-18 -- while the shipped filtered product
    stores the TOTAL velocity, domain mean exactly U = 2.  Both legs are
    converted to the TOTAL convention while the moments are accumulated
    (see the staging script recorded in the sidecar), so this Case declares
    u_rotational = False truthfully and u* = u/U reaches ~1 in the free
    stream on BOTH curves.  Reading that one flag wrong is worth a whole
    free stream and has already cost this campaign three separate defects.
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
        'population_note':
            'the DNS curve is taken on the fine 2048^2 mesh over the SAME '
            'physical region: the coarse valid mask is the population '
            'definition and the fine curve is read at the same station cuts '
            'inside it',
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
    return case


def _free_stream(case, fine, coarse, sts, U, valid):
    """<u>/U averaged over |y - y_c|/D in [5, 8] at each station, on both
    curves.  Reported, never corrected: it is the check, not a knob."""
    out = {}
    yoDf = case.y_over_D_for('dns')
    yoDc = case.y_over_D
    bf = (np.abs(yoDf) >= 5.0) & (np.abs(yoDf) <= 8.0)
    for j, s in enumerate(sts):
        ixc = case.ix_at(s)
        bc = (np.abs(yoDc) >= 5.0) & (np.abs(yoDc) <= 8.0) & valid[:, ixc]
        if not bc.any():
            continue
        out[f'x/D={s:g}'] = (f'DNS {fine[0][j][bf].mean() / U:.4f}, '
                             f'fDNS {coarse[0][:, ixc][bc].mean() / U:.4f}')
    return out
