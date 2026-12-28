"""s8_verify.py -- Stage 0 verification of the NEW 1-D comparators (spec Sec. 1 rule 5, Sec. 3 item 2). Light, laptop CPU, one
process, one run at a time.
  (a) scalar split problem (s8_problems.ScalarSplit, T = 1): N = 20 * 2^k, k = 0..6; slope within 0.2 of the order.
  (b) 1-D nonlinear heat equation = the final job's heated rod F1_n1 (hermes_cases PART1 'F1_n1', T_f = 1.5 of p1_plan.CASES),
      M = 256, N = 20 * 2^k, k = 0..8; slope within 0.3 over >= 4 step sizes.  Reference: the final job's own procedure at M = 256
      (benchmark/refcache.prepare: Radau IIA rtol 1e-12 in process, floor from a second Radau at rtol 1e-10; M < 512 is never
      cached on mseas either), errors by hermes_core.errors (relative l2 and l-infinity at T).
  Slope rule (spec Sec. 4.7 / Sec. 8.3): least squares of log err_l2 against log dt over the runs with 1e-11 < err < 1e-2 (and, for
  (b), err > 3 x reference floor); at least 3 runs for a slope, at least 4 for the (b) verdict.
  Methods: ARK4, ARK5, SBDF4, SBDF5, AdamsPade5 (Pade(3,4), default) + AdamsPade5-ii (Pade(4,5), switch) + the existing ARK3 (sanity);
  multistep methods with start_values 'herm_ramp' (the default, Sanaa 28 Dec) and, as a diagnostic row, 'reference'.
  Back-end: benchmark.protocols.BACKEND (HOI_BACKEND, default 'banded' = production), start protocol PR.START ('ramp').
  python -s s8_verify.py OUT_DIR [scalar|heat|ark3|all]"""
import os, sys, json, math, time, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import s8_methods as M, s8_problems as SP

ORDERS = dict(M.ORDERS, ARK3=3)
METHODS = ('ARK4', 'ARK5', 'SBDF4', 'SBDF5', 'AdamsPade5', 'AdamsPade5-ii', 'ARK3')
MULTISTEP = ('SBDF4', 'SBDF5', 'AdamsPade5', 'AdamsPade5-ii')
SCALAR_T = 1.0; SCALAR_N = tuple(20 * 2 ** k for k in range(7))      # dt 0.05 .. 7.8e-4: omega dt <= 0.2 (asymptotic range; N = 10 is reported as a sensitivity row)
HEAT_KEY = 'F1_n1'; HEAT_T = 1.5; HEAT_M = 256; HEAT_N = tuple(20 * 2 ** k for k in range(9))      # 20 .. 5120 (the final job's ladder rungs of this cell)
ARK5_EDGE_N = (360, 400, 450, 500, 560)      # diagnostic rungs at ARK5's stability edge on the heated rod (not part of the slope rule)
BAND = (1e-11, 1e-2)


def _pkgpaths():
    import HighOrderIntegration as HOI
    pkg = os.path.dirname(os.path.abspath(HOI.__file__))
    for p in (os.path.join(pkg, 'ml', 'hermes_1d_rerun'), os.path.join(pkg, 'ml', 'hermlocked_1d')):
        if p not in sys.path: sys.path.insert(0, p)


def make_scheme(name, eq, start_values=None):
    from HighOrderIntegration.benchmark import protocols as PR
    if name == 'ARK3':
        from HighOrderIntegration.integrators.competitors import ARK3
        return ARK3(eq, backend=PR.BACKEND)
    kw = {} if start_values is None else dict(start_values=start_values)
    return M.NEW_SCHEMES[name](eq, backend=PR.BACKEND, **kw)


def heat_eq():
    """F1_n1 at T_f 1.5, M 256 with its reference installed (refcache.prepare: the final job's procedure at M 256)"""
    _pkgpaths()
    import hermes_cases as HC
    from HighOrderIntegration.benchmark import refcache as RC
    row = [r for r in HC.PART1 if r[0] == HEAT_KEY][0]
    case = dict(case_id=f'{HEAT_KEY}_T1p5__M{HEAT_M}', key=HEAT_KEY, family=row[2], kw=dict(row[3], M=HEAT_M, T=HEAT_T), M=HEAT_M)
    eq = HC.make_eq(case); t0 = time.perf_counter(); refp = RC.prepare(eq); refp['ref_wall_s'] = time.perf_counter() - t0
    return eq, case, refp


def run(name, eq, N, start_values=None, ref=None):
    from HighOrderIntegration.benchmark import protocols as PR
    s = make_scheme(name, eq, start_values)
    t0 = time.perf_counter(); fail = ''
    try:
        u = s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
        if u is None: fail = 'advance returned None (non-finite or blow-up guard)'
    except Exception as e:
        u = None; fail = f'{type(e).__name__}: {str(e)[:160]}'
    wall = time.perf_counter() - t0
    _pkgpaths(); import hermes_core as CO
    e2, ei = CO.errors(eq, u)              # the final job's error rule: relative l2 / l-inf at T; non-finite or err_l2 > 10 -> inf (unstable)
    if not math.isfinite(e2) and not fail: fail = 'err_l2 > 10 (unstable: protocol stability rule)'
    c = s.c
    row = dict(scheme=name, start_values=(start_values or ('herm_ramp' if name in MULTISTEP else 'ramp (own substeps)')), N=N,
               dt=eq.T / N, err_l2=e2, err_linf=ei, status='ok' if math.isfinite(e2) else 'failed', fail=fail, wall_s=wall,
               nf=c.nf, nL=c.nL, nS=c.nS, nsteps=c.nsteps, nrampsteps=c.nrampsteps,
               start_nf=c.start_counts.get('nf') if hasattr(c, 'start_counts') else None,
               start_nS=c.start_counts.get('nS') if hasattr(c, 'start_counts') else None)
    si = getattr(s, 'start_info', None)
    if si: row.update(start_ramp_steps=si.get('ramp_steps'), start_ramp_halvings=si.get('ramp_halvings'), start_ramp_passes=si.get('ramp_passes'))
    return row, s, u


def slope(rows, floor=None, nmin=3, finest=None):
    lo, hi = BAND; lo = max(lo, 3 * floor) if floor else lo
    pts = sorted([(math.log(r['dt']), math.log(r['err_l2'])) for r in rows if r['status'] == 'ok' and lo < r['err_l2'] < hi])
    if finest: pts = pts[:finest]
    if len(pts) < nmin: return None, len(pts)
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0]), len(pts)


def _write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]


def verify_scalar(out):
    rows = []; summ = []
    for name in METHODS:
        for sv in ((None, 'reference') if name in MULTISTEP else (None,)):
            rr = []
            for N in SCALAR_N:
                eq = SP.ScalarSplit(T=SCALAR_T); r, _, _ = run(name, eq, N, sv); r['test'] = 'scalar'; rr.append(r); rows.append(r)
            sl, n = slope(rr); p = ORDERS[name]; s4, n4 = slope(rr, nmin=4, finest=4)
            summ.append(dict(test='a_scalar', scheme=name, start_values=rr[0]['start_values'], order=p, slope=sl, runs_in_band=n,
                             tol=0.2, verdict=('PASS' if sl is not None and abs(sl - p) <= 0.2 else 'FAIL'), slope_finest4=s4,
                             verdict_finest4=('PASS' if s4 is not None and abs(s4 - p) <= 0.2 else ('n/a (< 4 runs in band)' if s4 is None else 'FAIL'))))
            print(f"scalar {name:14s} {rr[0]['start_values']:20s} slope {sl} ({n} runs) errs", ' '.join(f"{r['err_l2']:.2e}" for r in rr), flush=True)
    _write_csv(os.path.join(out, 'verify_scalar_runs.csv'), rows)
    return summ


def verify_heat(out):
    eq, case, refp = heat_eq(); floor = refp.get('ref_floor')
    print(f"heat reference: {refp.get('ref_solver')} floor {floor:.2e} wall {refp['ref_wall_s']:.1f} s", flush=True)
    rows = []; summ = []
    for name in METHODS:
        for sv in ((None, 'reference') if name in MULTISTEP else (None,)):
            rr = []
            for N in HEAT_N:
                r, _, _ = run(name, eq, N, sv); r.update(test='heat_F1_n1_M256', ref_floor=floor); rr.append(r); rows.append(r)
                print(f"  {name} {r['start_values']} N {N} err {r['err_l2']:.3e} wall {r['wall_s']:.1f}s {r['fail']}", flush=True)
            sl, n = slope(rr, floor=floor, nmin=3); p = ORDERS[name]; s4, n4 = slope(rr, floor=floor, nmin=4, finest=4)
            ok = sl is not None and n >= 4 and abs(sl - p) <= 0.3; ok4 = s4 is not None and abs(s4 - p) <= 0.3
            summ.append(dict(test='b_heat_F1_n1_M256', scheme=name, start_values=rr[0]['start_values'], order=p, slope=sl, runs_in_band=n,
                             tol=0.3, verdict=('PASS' if ok else 'FAIL'), slope_finest4=s4, verdict_finest4=('PASS' if ok4 else 'FAIL'),
                             first_stable_N=min([r['N'] for r in rr if r['status'] == 'ok'] or [None])))
            print(f"heat {name:14s} {rr[0]['start_values']:20s} slope {sl} ({n} runs); finest 4: {s4}", flush=True)
    for N in ARK5_EDGE_N:
        r, _, _ = run('ARK5', eq, N); r.update(test='heat_F1_n1_M256_ARK5_edge_diagnostic', ref_floor=floor); rows.append(r)
        print(f"  ARK5 edge N {N} err {r['err_l2']:.3e}", flush=True)
    _write_csv(os.path.join(out, 'verify_heat_runs.csv'), rows)
    with open(os.path.join(out, 'verify_heat_reference.json'), 'w') as fh: json.dump({k: (v if not isinstance(v, float) or math.isfinite(v) else None) for k, v in refp.items()}, fh, indent=1, default=str)
    return summ


def verify_ark3_path(out):
    """sanity: the generic ARKIMEX class run with the ARS(3,4,3) tableau of the lab's ARK3 reproduces ARK3 (same problem, same N),
    and ARK4 / ARK5 against ARK3 on the heated rod at the same N"""
    from HighOrderIntegration.integrators.competitors import ARK3
    from HighOrderIntegration.benchmark import protocols as PR
    g = ARK3.g; s = 4
    T = dict(key='ARS343-via-ARKIMEX', order=3, order_emb=2, AE=[list(r) for r in ARK3.AE], AI=[list(r) for r in ARK3.AI],
             b=list(ARK3.b), c=list(ARK3.cn), bhat=None)
    eq, case, refp = heat_eq(); res = []
    for N in (160, 320):          # ARK3 is unstable on this case below N = 160 (as in the final job)
        a = ARK3(eq, backend=PR.BACKEND); ua = a.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
        b = M.ARKIMEX(eq, T, backend=PR.BACKEND); ub = b.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
        d = float(np.linalg.norm(ua - ub) / np.linalg.norm(ua))
        res.append(dict(N=N, rel_diff_generic_vs_ARK3=d, nf_ARK3=a.c.nf, nf_generic=b.c.nf, nS_ARK3=a.c.nS, nS_generic=b.c.nS,
                        nL_ARK3=a.c.nL, nL_generic=b.c.nL))
        print('ark3-path', res[-1], flush=True)
    with open(os.path.join(out, 'verify_ark3_path.json'), 'w') as fh: json.dump(res, fh, indent=1)
    return res


def verify_self(out, names=('ARK5', 'ARK4'), Ns=(360, 400, 450, 500, 560, 640, 800), N_ref=12800):
    """SUPPLEMENT (declared deviation): ARK5 is unstable on the heated rod for N <= 330 and its first stable run (N = 360) is
    already at 3.5e-12 < 1e-11, so the band rule of (b) has no run. Here the error is measured against the same scheme at
    N_ref = 12800 (self-convergence; its own error ~1e-19, below round-off) instead of the Radau reference (floor 1.65e-13);
    least-squares slope over these rungs (errors 1e-15 < e < 1e-2)."""
    eq, case, refp = heat_eq(); rows = []; summ = []
    for name in names:
        _r, _s, uref = run(name, eq, N_ref)
        rr = []
        for N in Ns:
            r, _, u = run(name, eq, N)
            e = float(np.linalg.norm(u - uref) / np.linalg.norm(uref)) if u is not None and np.all(np.isfinite(u)) else math.inf
            r.update(test='heat_F1_n1_M256_selfconv', err_self=e, N_ref=N_ref, err_vs_radau_of_ref=_r['err_l2']); rr.append(r); rows.append(r)
            print(f"  self {name} N {N} err_self {e:.3e} err_radau {r['err_l2']:.3e}", flush=True)
        pts = [(math.log(r['dt']), math.log(r['err_self'])) for r in rr if 1e-15 < r['err_self'] < 1e-2]
        sl = float(np.polyfit([a for a, _ in pts], [b for _, b in pts], 1)[0]) if len(pts) >= 4 else None
        summ.append(dict(test='b_heat_selfconv_supplement', scheme=name, start_values=rr[0]['start_values'], order=ORDERS[name], slope=sl,
                         runs_in_band=len(pts), tol=0.3, verdict=('PASS' if sl is not None and abs(sl - ORDERS[name]) <= 0.3 else 'FAIL')))
        print(f"self {name} slope {sl} ({len(pts)} runs)", flush=True)
    _write_csv(os.path.join(out, 'verify_selfconv_runs.csv'), rows)
    return summ


if __name__ == '__main__':
    out = sys.argv[1]; what = sys.argv[2] if len(sys.argv) > 2 else 'all'
    os.makedirs(out, exist_ok=True); summ = []
    if what in ('scalar', 'all'): summ += verify_scalar(out)
    if what in ('heat', 'all'): summ += verify_heat(out)
    if what in ('ark3', 'all'): verify_ark3_path(out)
    if what in ('self', 'all'): summ += verify_self(out)
    if summ:
        p = os.path.join(out, f'verify_slopes_{what}.csv'); _write_csv(p, summ); print('wrote', p)
