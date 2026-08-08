"""newcase_stability_table.py -- the AB2 stability index S on ONE stated
population, for the blow-up survey members and the two new DNS cases.

WHY THIS EXISTS (L003).  A whole-record scan of FPCape-const returns
S(u_max) = 2.34, while the blow-up survey records 0.59 for the same member.
That is a contradiction between two numbers about the same run, so it is a
STOP, not a finding.  The reconciliation is a POPULATION difference, and it
is the same lesson as L001 in the time axis: |U|_max is not a property of a
member, it is a property of a member ON A TIME WINDOW.

  * the IMPULSIVE-START transient (t small) carries the largest speeds in
    the whole record -- the flow is driven past a body from rest, and the
    starting vortex overshoots the developed operating point badly;
  * the DEVELOPED window (t >= t_usable_lo = 30, nr_make_manifest's own
    spin-up cutoff) is the sustained operating point, and it is what the
    survey's numbers describe.

Both are reported here.  The transient one is empirically survivable --
every clean member in the ensemble passed through its own startup at its
production dt -- so the GATE is read on the developed window, with the
transient quoted beside it rather than hidden.

THE NEW CASES CANNOT REACH t = 30 IN A PREFLIGHT.  So their developed S is
not measured directly; it is projected by a WINDOW-MATCHED RATIO against
their own parent:

    S_new(developed) = S_new(W) * [ S_parent(developed) / S_parent(W) ]

with W the identical early window on both sides.  Every factor is measured;
nothing is assumed about how the new geometry accelerates the flow.  The
projection is reported next to the direct early-window number so the size
of the extrapolation is visible.

Usage (cluster, qg-env, from ml_closure/):
    python newcase_stability_table.py --stab-dir <PREFLIGHT_newcases> \
        --out <PREFLIGHT_newcases>/stability_table.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from newcase_preflight import (ab2_stability_index, k_cut_phys,   # noqa: E402
                               S_GATE)

T_USABLE_LO = 30.0          # nr_make_manifest.py spin-up cutoff

# member -> the parent it is projected from, and the shared early window.
PARENT_OF = {
    'FPCape-const_short_dev': ('FPCape-const', 20.0),
    'FPSub-sail_6000_dev':    ('FPSub-sail_3900', 12.0),
}

# the blow-up survey's own numbers, for the calibration column ONLY.
SURVEY_S = {'FPC-telS-A': 0.26, 'FPCape-const': 0.59, 'FPC-const': 0.77,
            'FPC-sine': 1.26, 'FPC-ramp': 2.37, 'FPCape-ramp': 3.13}
SURVEY_DIED = {'FPC-ramp': 85.95, 'FPCape-ramp': 61.0}


KEYS = ('u_max', 'speed_max', 'sum_uv_max',
        'speed_p999', 'sum_uv_p99', 'sum_uv_p999', 'sum_uv_p9999')


def load(p):
    with open(p) as f:
        return json.load(f)


def sweep(d, out_path):
    """Score every |U| convention against the survey.

    Two independent requirements, and BOTH must hold (L003):
      (1) numerical agreement with the survey's own S values;
      (2) SEPARATION -- max(S over survivors) < min(S over casualties).
    (2) is the physical one: the survey's claim is that S orders the
    ensemble into survivors and casualties.  A convention that scores well
    on (1) but cannot separate is measuring something else that happens to
    correlate.
    """
    js = {load(p)['member']: load(p) for p in sorted(d.glob('stab1_*.json'))}
    print(f'\nconvention sweep over {len(js)} members, developed window '
          f't >= {T_USABLE_LO}\n')
    rows = {}
    for key in KEYS:
        rec = {}
        for m, j in js.items():
            pk = window_peak(j['frames'], key, T_USABLE_LO, None)
            if pk is None:
                continue
            rec[m] = ab2_stability_index(pk['value'], float(j['numerics']['dt']),
                                         float(j['numerics']['nu']),
                                         float(j['grid']['dx']))
        rows[key] = rec

    surv = [m for m in js if m not in SURVEY_DIED]
    died = [m for m in js if m in SURVEY_DIED]
    hdr = f'{"convention":14s}' + ''.join(f'{m[:13]:>14s}' for m in js) + \
          f'{"ratio/survey":>14s}{"separates":>11s}'
    print(hdr); print('-' * len(hdr))
    print(f'{"SURVEY":14s}' +
          ''.join(f'{SURVEY_S.get(m, float("nan")):14.3f}' for m in js) +
          f'{1.0:14.2f}{"yes":>11s}')
    best = None
    for key, rec in rows.items():
        r = [rec[m] / SURVEY_S[m] for m in js if m in SURVEY_S and m in rec]
        spread = (max(r) / min(r)) if r else float('inf')
        s_ok = (max((rec[m] for m in surv if m in rec), default=0)
                < min((rec[m] for m in died if m in rec), default=float('inf')))
        print(f'{key:14s}' + ''.join(f'{rec.get(m, float("nan")):14.3f}' for m in js) +
              f'{np.median(r) if r else float("nan"):14.2f}{("YES" if s_ok else "no"):>11s}'
              f'   spread {spread:.2f}')
        if s_ok and (best is None or spread < best[1]):
            best = (key, spread)
    print(f'\nsurvivors: {surv}\ncasualties: {died}')
    if best:
        print(f'\n=> BEST separating convention: {best[0]} '
              f'(survey-ratio spread {best[1]:.2f})')
    else:
        print('\n=> NO convention separates. The S survey does not reproduce '
              'on this population; DO NOT gate on it.')
    Path(out_path).write_text(json.dumps(
        dict(sweep={k: v for k, v in rows.items()}, survey=SURVEY_S,
             survivors=surv, casualties=died,
             best=(best[0] if best else None)), indent=2, default=float))
    print(f'[sweep] wrote {out_path}')


def window_peak(rows, key, t_lo=None, t_hi=None):
    """(peak value, its frame, its t) of `key` over a STATED time window."""
    sel = [r for r in rows
           if (t_lo is None or r['t'] >= t_lo) and (t_hi is None or r['t'] <= t_hi)]
    if not sel:
        return None
    j = int(np.argmax([r[key] for r in sel]))
    return dict(value=float(sel[j][key]), t=float(sel[j]['t']),
                frame=int(sel[j]['frame']), n=len(sel))


def member_row(js, key='u_max'):
    rows = js['frames']
    dt = float(js['numerics']['dt'])
    nu = float(js['numerics']['nu'])
    dx = float(js['grid']['dx'])
    out = dict(member=js['member'], dt=dt, nu=nu,
               n_frames=len(rows), t_hi=float(rows[-1]['t']),
               nan_clean=bool(js['stab_summary']['nan_clean']))
    for tag, lo, hi in (('all', None, None),
                        ('transient', None, T_USABLE_LO),
                        ('developed', T_USABLE_LO, None)):
        pk = window_peak(rows, key, lo, hi)
        if pk is None:
            out[tag] = None
            continue
        out[tag] = dict(U_max=pk['value'], t=pk['t'], n_frames=pk['n'],
                        S=ab2_stability_index(pk['value'], dt, nu, dx))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stab-dir', required=True)
    ap.add_argument('--key', default='u_max', choices=list(KEYS),
                    help='which |U| convention (S ~ |U|^4, so this matters)')
    ap.add_argument('--sweep-keys', action='store_true',
                    help='print S under EVERY |U| convention against the '
                         'survey column and score each convention, instead '
                         'of building the table. This is the calibration: '
                         'the survey never stated which |U| it used, and a '
                         'convention that cannot separate the survivors from '
                         'the casualties is disqualified whatever it scores.')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    if args.sweep_keys:
        return sweep(Path(args.stab_dir), args.out)

    d = Path(args.stab_dir)
    rows, byname, dx0 = [], {}, None
    for p in sorted(d.glob('stab1_*.json')) + sorted(d.glob('stabnew_*.json')):
        js = load(p)
        r = member_row(js, args.key)
        r['source'] = p.name
        rows.append(r)
        byname[r['member']] = r
        dx0 = float(js['grid']['dx'])
    assert rows, f'no stab json found under {d}'

    print(f'\n|U| convention: {args.key}   k_cut = {k_cut_phys(dx0):.3f}'
          f'   gate S <= {S_GATE}   (developed window: t >= {T_USABLE_LO})\n')
    hdr = (f'{"member":24s} {"dt":>9s} {"nu":>10s} '
           f'{"S_all":>7s} {"S_trans":>8s} {"S_dev":>7s} '
           f'{"|U|dev":>7s} {"survey":>7s} {"clean":>6s}')
    print(hdr); print('-' * len(hdr))
    for r in rows:
        sv = SURVEY_S.get(r['member'])
        dev = r.get('developed')
        tr = r.get('transient')
        print(f'{r["member"]:24s} {r["dt"]:9.3e} {r["nu"]:10.4e} '
              f'{r["all"]["S"]:7.3f} '
              f'{(tr["S"] if tr else float("nan")):8.3f} '
              f'{(dev["S"] if dev else float("nan")):7.3f} '
              f'{(dev["U_max"] if dev else float("nan")):7.3f} '
              f'{(sv if sv is not None else float("nan")):7.2f} '
              f'{str(r["nan_clean"]):>6s}')

    # ---- window-matched projection for the new cases ----------------------
    proj = {}
    for new, (par, tw) in PARENT_OF.items():
        if new not in byname or par not in byname:
            continue
        jn = load(d / byname[new]['source'])
        jp = load(d / byname[par]['source'])
        pn = window_peak(jn['frames'], args.key, None, tw)
        pp = window_peak(jp['frames'], args.key, None, tw)
        pd = window_peak(jp['frames'], args.key, T_USABLE_LO, None)
        if not (pn and pp and pd):
            continue
        dtn = float(jn['numerics']['dt']); nun = float(jn['numerics']['nu'])
        dxn = float(jn['grid']['dx'])
        ratio = pd['value'] / pp['value']         # parent developed / early
        U_proj = pn['value'] * ratio
        S_direct = ab2_stability_index(pn['value'], dtn, nun, dxn)
        S_proj = ab2_stability_index(U_proj, dtn, nun, dxn)

        # ---- put S on the SURVEY's scale before gating on the survey's 0.8 --
        # My S does not reproduce the survey's absolute values under ANY |U|
        # convention (sweep spread >= 1.76); only the ORDERING reproduces.  So
        # the raw number below is NOT comparable to 0.8, and gating it against
        # 0.8 is a category error -- on my scale FPCape-const scores 2.338 and
        # would "fail" 0.8 despite a clean 120 t record.
        #
        # What IS convention-independent is the RATIO to the parent: S goes as
        # |U|^4 / nu * dt^3, so S_new/S_parent depends only on the measured
        # speed ratio and the nu/dt ratios, and the |U| convention cancels.
        # Anchoring that ratio on the survey's own value for the parent puts
        # the new case on the scale the 0.8 gate was written for.
        S_par_mine = ab2_stability_index(
            pd['value'], float(jp['numerics']['dt']),
            float(jp['numerics']['nu']), float(jp['grid']['dx']))
        ratio_to_parent = S_proj / S_par_mine
        anchor = SURVEY_S.get(par)
        S_survey_scale = (anchor * ratio_to_parent) if anchor else None
        proj[new] = dict(
            parent=par, window_hi=tw,
            U_new_early=pn['value'], U_parent_early=pp['value'],
            U_parent_developed=pd['value'], growth_ratio=ratio,
            U_new_projected=U_proj,
            S_new_early_direct=S_direct, S_new_projected=S_proj,
            S_projected_at_half_dt=S_proj / 8.0,
            S_parent_mine=S_par_mine, ratio_to_parent=ratio_to_parent,
            survey_anchor_parent=anchor, S_survey_scale=S_survey_scale,
            gate=S_GATE,
            passes=bool(S_survey_scale is not None and S_survey_scale <= S_GATE),
            passes_by_ordering=bool(S_proj < S_par_mine),
            speed_ratio_vs_parent=pn['value'] / pp['value'])
        print(f'\n[project] {new}  parent {par}  window t <= {tw}')
        print(f'  |U|_max new(early)      = {pn["value"]:.4f}  (t={pn["t"]:.2f})')
        print(f'  |U|_max parent(early)   = {pp["value"]:.4f}  (t={pp["t"]:.2f})')
        print(f'  |U|_max parent(dev)     = {pd["value"]:.4f}  (t={pd["t"]:.2f})')
        print(f'  developed/early ratio   = {ratio:.4f}')
        print(f'  => |U|_max new(dev)     = {U_proj:.4f}')
        print(f'  => S new(developed), MY scale = {S_proj:.4f}   '
              f'(parent {par} on my scale = {S_par_mine:.4f}, '
              f'ratio {ratio_to_parent:.4f})')
        print(f'     ordering check: {"SAFER" if S_proj < S_par_mine else "WORSE"} '
              f'than a parent with a clean 120 t record at the same dt/nu')
        if S_survey_scale is not None:
            verdict = 'PASS' if S_survey_scale <= S_GATE else 'FAIL -> HALVE dt'
            print(f'  => S on the SURVEY scale     = {S_survey_scale:.4f}   '
                  f'[gate {S_GATE}]  {verdict}')
        print(f'     S at half dt (my scale) = {S_proj / 8.0:.4f}')

    out = dict(key=args.key, t_usable_lo=T_USABLE_LO, gate=S_GATE,
               survey_S=SURVEY_S, survey_died=SURVEY_DIED,
               members=rows, projections=proj)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(f'\n[table] wrote {args.out}')


if __name__ == '__main__':
    main()
