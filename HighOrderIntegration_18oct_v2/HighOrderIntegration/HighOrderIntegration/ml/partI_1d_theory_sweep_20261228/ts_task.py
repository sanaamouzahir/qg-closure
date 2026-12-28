"""ts_task.py -- ONE task of the theory-check sweep, in its own fresh process: python -s ts_task.py <task.json>
Writes <task dir>/end.json (atomic) and nothing outside its own folder (references: HOI_REF_DIR of the run folder). end.json
'final' = False means "run again on resubmit"; a final task is skipped by ts_job.py.

kinds
  ref   Radau IIA rtol 1e-12 reference to T_f on the same grid (benchmark/refcache.build, unchanged; = the Part I job's ref task)
  b2    at t = 0 and T_f: max |u| (the Burgers speed), spectral radius of L and of J - L, dense eigenvalues (= the Part I job's
        b2 task, without the T_stored row)
  herm  one HERM run: hl_driver.run_one (unchanged), series ptol3e-10_B19; exit 'on' = hl_driver.build_scheme arm 'on' (every
        lock flag on, as the Part I job); exit 'off' = the same scheme built with hermlocked's flag exit_rule = False (an
        instance-level stand-in for hl_driver.build_scheme with the same body, flags dict(FLAGS_LOCKED, exit_rule=False); the
        locked files are not edited). The flags are read back from the scheme and checked. Priced on the recost table.
        Records: hl_records.write_run (steps.csv, passes.csv, pieces.csv, start.csv, steps_ledger.csv, run_row.json) + checks.json."""
import os, sys, json, time, math, traceback, socket, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
try: import resource
except ImportError: resource = None


def rss_mb():
    if resource is None: return 0.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def write_json(p, doc):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, p)


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    try:
        import numpy as np
        if isinstance(x, np.floating): x = float(x)
        elif isinstance(x, np.integer): return int(x)
        elif isinstance(x, np.bool_): return bool(x)
    except ImportError: pass
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


def assert_threads(t):
    want = str(t['threads'])
    got = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    bad = {k: v for k, v in got.items() if v != want}
    if bad: raise RuntimeError(f'thread pins {bad} != {want} (cores / workers)')
    return got


# ------------------------------------------------------------------------------------------------ kinds
def k_ref(t):
    from HighOrderIntegration.benchmark import refcache as RC
    import hermes_cases as HC
    eq = HC.make_eq(t['case']); t0 = time.time()
    p, how = RC.build(eq)
    m = RC.install(eq)
    if m is None: raise RuntimeError(f'no reference after build: {p}')
    return dict(final=True, ok=True, status='built' if how != 'present' else 'present', path=p, how=how, floor=m.get('floor'),
                hash=m.get('hash'), T=float(eq.T), radau_wall_s=m.get('wall_s'), floor_wall_s=m.get('wall_floor_s'),
                nsteps=m.get('nsteps'), solver=m.get('solver_ref'), wall_s=time.time() - t0)


def _dense(A):
    import numpy as np
    from HighOrderIntegration.benchmark import refcache as RC
    if hasattr(A, 'toarray'): return np.asarray(A.toarray(), dtype=float)
    if hasattr(A, 'diags') and hasattr(A, 'corners'): return np.asarray(RC._to_sparse(A).toarray(), dtype=float)
    if hasattr(A, 'dense'): return np.asarray(A.dense(), dtype=float)
    return np.asarray(A, dtype=float)


def k_b2(t):
    import numpy as np
    import hermes_core as CO
    from HighOrderIntegration.benchmark import refcache as RC
    eq, _ = CO.case_eq(t['case']); sol = eq._cache[RC.KEY(eq)]; J_of, jname = RC.jac_fun(eq)
    if eq.family != 'F3': raise RuntimeError(f'b2: family {eq.family} (this job is the Burgers case only)')
    rows = []
    for lab, tt in (('t0', 0.0), ('T_f', float(eq.T))):
        u = np.asarray(eq.u0() if tt == 0.0 else sol.sol(tt), dtype=float)
        speed = float(np.max(np.abs(u)))
        d = np.asarray(eq.diffusivity(u), dtype=float)
        Ld = _dense(eq.L(u)); Jd = _dense(J_of(tt, u)); Rd = Jd - Ld
        t0 = time.time(); eL = np.linalg.eigvals(Ld); eR = np.linalg.eigvals(Rd); weig = time.time() - t0
        rows.append(dict(time=lab, t=tt, max_advective_speed=speed, speed_definition='max |u| (Burgers flux u^2 / 2)',
                         diffusivity_min=float(np.min(d)), diffusivity_max=float(np.max(d)),
                         spectral_radius_L=float(np.max(np.abs(eL))), spectral_radius_remainder=float(np.max(np.abs(eR))),
                         min_real_eig_L=float(np.min(eL.real)), max_real_eig_remainder=float(np.max(eR.real)),
                         max_imag_eig_remainder=float(np.max(np.abs(eR.imag))), u_min=float(np.min(u)), u_max=float(np.max(u)),
                         eig_wall_s=weig, n=int(Ld.shape[0])))
    return dict(final=True, ok=True, status='done', rows=rows, jacobian=jname,
                remainder_definition='J - L, J = the full Jacobian of f (refcache.jac_fun: exact banded), L = eq.L(u)')


def expected_flags(exit_):
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    import ts_plan as P
    return dict(H.FLAGS_LOCKED, exit_rule=(exit_ == 'on'), piece_tol=bool(P.PIECE_TOL), budget=int(P.BUDGET))


def k_herm(t):
    import ts_plan as P
    _HC, D = P._mods()
    import hl_records as R
    from HighOrderIntegration.benchmark import group as BG
    if not t['run']:
        return dict(final=True, ok=True, status='not_run_N_below_4', N=int(t['N']),
                    why=f"N = round(T_f / dt_target) = {t['N']} < {P.NMIN} (spec rule gives fewer steps than the ramp start needs)")
    case = t['case']; N = int(t['N']); ex = t['exit']
    orig = D.build_scheme
    if ex == 'off':
        def bs(eq, arm, piece_tol=False, budget=19, **opts):
            # hl_driver.build_scheme's body with ONE flag different: hermlocked's own flag exit_rule = False
            from HighOrderIntegration.integrators.sanaa import hermlocked as H
            from HighOrderIntegration.benchmark import protocols as PR
            bad = sorted(k for k in opts if k in H.REFUSED_OPTS)
            if bad or opts: raise ValueError(f'exit-off build: no option accepted (got {sorted(opts)})')
            if arm != 'on': raise ValueError(f'exit-off build: arm {arm!r} (expected on)')
            flags = dict(H.FLAGS_LOCKED, exit_rule=False, piece_tol=bool(piece_tol), budget=int(budget))
            s = H.make_hermlocked(eq, flags=dict(flags), backend=PR.BACKEND)
            return s, dict(s.hl_flags)
        D.build_scheme = bs
    t0 = time.time()
    try:
        row, _c0, s, rec = D.run_one(case, N, 'on', t['dir'], price_dir=None, write=False, piece_tol=bool(P.PIECE_TOL),
                                     budget=P.BUDGET, stamp=P.STAMP)
    finally: D.build_scheme = orig
    wall = time.time() - t0
    fl = dict(s.hl_flags); want = expected_flags(ex)
    if fl != want: raise RuntimeError(f'scheme flags {fl} differ from the task ({want})')
    M = int(case['M']); extra = dict(wall_s=wall, unpriced={}, flags=fl, exit=ex, series=D.series_name(fl['piece_tol'], fl['budget']))
    tab = None
    try: tab = BG.load_price_table(t['price_dir'], case['family'], M)
    except Exception as e: extra['unpriced']['recost'] = f'{type(e).__name__}: {e}'
    if tab is not None:
        try:
            pf = R.price_fields(s, rec, tab[0], M)
            row.update({k: v for k, v in pf.items() if not k.startswith('_')})
            row['price_table_id'], row['price_table_sha256'] = tab[1], tab[2]
            extra.update(C_recost=pf['C'], C_start_recost=pf['C_start'], C_recost_with_start=pf['C'] + pf['C_start'], table_sha_recost=tab[2])
        except Exception as e: extra['unpriced']['recost'] = f'{type(e).__name__}: {e}'
    checks = R.check_run(s, rec, row, float(case['kw']['T']), N, fl, tab[0] if tab else None)
    sr = R.write_run(t['dir'], rec, row)
    write_json(os.path.join(t['dir'], 'checks.json'), [dict(check=n, ok=o, detail=d) for n, o, d in checks])
    fails = [n for n, ok, _ in checks if not ok]
    return clean(dict(final=True, ok=not fails and not extra['unpriced'], status=sr['status'], run_row=sr, checks_failed=fails,
                      N=N, dt=float(case['kw']['T']) / N, number=t['number'], number_actual=t['number_actual'], **extra))


KINDS = dict(ref=k_ref, b2=k_b2, herm=k_herm)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    t = json.load(open(argv[0])); end = os.path.join(t['dir'], 'end.json'); t0 = time.time()
    try:
        pins = assert_threads(t)
        import ts_plan as P
        P._mods()
        res = KINDS[t['kind']](t)
    except Exception as e:
        res = dict(final=False, ok=False, status='error', error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-4000:])
        pins = None
    res.update(task=t['id'], kind=t['kind'], node=socket.gethostname(), task_wall_s=time.time() - t0, rss_peak_mb=rss_mb(),
               thread_pins=pins, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(end, clean(res))
    return 0 if res.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main())
