"""p1_task.py -- ONE task of the Part I job, in its own fresh process: python -s p1_task.py <task.json>
Writes <task dir>/end.json (atomic) and nothing outside its own folders. end.json 'final' = False means "not finished, run again on
resubmit" (deadline / unit budget / crash); a task whose end.json is final is skipped by p1_job.py (resume, idempotent).

kinds
  ref         Radau IIA rtol 1e-12 reference of a case to its T (benchmark/refcache.build, unchanged) into HOI_REF_DIR
  gate        evolution check from the T_f reference: |f(u(T_f), T_f)| / |f(u(T_stored), T_stored)|, burnt / relaxed state;
              decision run / stop (spec: a steady or trivial case is stopped and reported, nothing else runs for it)
  b2          spec B2 numbers at t = 0, T_stored, T_f (speed, diffusivity range, spectral radius of L and of J - L)
  herm        one locked HERM run (hl_driver.run_one unchanged; series of the case: t['piece_tol']), priced on the recost AND the stored table
  cmp         one (case, comparator) unit (p1_cmp.unit = job 1904765's unit, three declared differences)
  ident_herm / ident_cmp   record-only identity: a stored rung at the stored T must reproduce the stored errors and costs
No price is measured: every price table the job needs (recost basis 1906652 + 1907171, stored basis 1906830) is shipped in the
package, byte-checked against the sha256 list taken on mseas."""
import os, sys, json, time, math, traceback, socket, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
try: import resource
except ImportError: resource = None


def rss_mb():
    if resource is None: return 0.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0          # kB on Linux


def write_json(p, doc):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True, default=_jdef)
    os.replace(tmp, p)


def _jdef(x):
    try:
        import numpy as np
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.floating): return float(x)
        if isinstance(x, np.ndarray): return x.tolist()
    except ImportError: pass
    return str(x)


def clean(x):
    """json-safe: non-finite floats -> None"""
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x): return None
    try:
        import numpy as np
        if isinstance(x, np.floating): x = float(x); return x if math.isfinite(x) else None
        if isinstance(x, np.integer): return int(x)
    except ImportError: pass
    return x


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def assert_threads(t):
    """the worker's thread pins must be the job's (OMP / MKL / OPENBLAS = cores / workers); refuses to run otherwise"""
    want = str(t['threads'])
    got = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    bad = {k: v for k, v in got.items() if v != want}
    if bad: raise RuntimeError(f'thread pins {bad} != {want} (cores / workers)')
    return got


# ------------------------------------------------------------------------------------------------ snapshots (observe only)
def attach_snapshots(s, times, T):
    """record u at the given times when a constant step ends exactly there (|t + h - tc| <= 1e-9 T); the scheme is untouched
    (an instance wrapper around step that copies its return value)"""
    s._p1_snaps = {}
    if not times: return s
    step0 = s.step
    def step(t, h, *a, **k):
        u = step0(t, h, *a, **k)
        tn = t + h
        for tc in times:
            if abs(tn - tc) <= 1e-9 * T and u is not None: s._p1_snaps[tc] = u.copy()
        return u
    s.step = step
    return s


def snapshot_errors(eq, snaps, times):
    """{t: (rel l2, rel max)} against the reference's dense output; None where no step ended at t"""
    import numpy as np
    from HighOrderIntegration.benchmark import refcache as RC
    sol = eq._cache[RC.KEY(eq)]; out = {}
    for tc in times:
        u = snaps.get(tc)
        if u is None or not np.all(np.isfinite(u)): out[f'{tc:g}'] = None; continue
        ref = np.asarray(sol.sol(tc), dtype=float); u = np.asarray(u, dtype=float)
        out[f'{tc:g}'] = [float(np.linalg.norm(u - ref) / max(np.linalg.norm(ref), 1e-300)),
                         float(np.max(np.abs(u - ref)) / max(np.max(np.abs(ref)), 1e-300))]
    return out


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


def _field(eq, u):
    return u[:eq.M] if eq.family == 'F5' else u


def k_gate(t):
    import numpy as np
    import hermes_core as CO
    import p1_plan as P
    from HighOrderIntegration.benchmark import refcache as RC
    eq, refp = CO.case_eq(t['case']); sol = eq._cache[RC.KEY(eq)]
    Ts, Tf = float(t['T_stored']), float(eq.T)
    nf = lambda tt: float(np.linalg.norm(eq.f(np.asarray(sol.sol(tt), dtype=float), tt)))
    f_Ts, f_Tf, f_0 = nf(Ts), nf(Tf), nf(0.0)
    ratio = f_Tf / f_Ts if f_Ts > 0 else math.inf
    def degen(tt):
        u = _field(eq, np.asarray(sol.sol(tt), dtype=float))
        burnt = eq.family in ('F7', 'F9') and float(np.max(np.abs(u - 1.0))) < P.GATE_DEGENERATE
        relaxed = float(np.max(np.abs(u - np.mean(u)))) < P.GATE_DEGENERATE
        return burnt, relaxed
    bT, rT = degen(Tf)
    t_deg = None
    for tt in np.linspace(0.0, Tf, int(round(Tf / 0.01)) + 1):
        b, r = degen(float(tt))
        if b or r: t_deg = float(tt); break
    uf = _field(eq, np.asarray(sol.sol(Tf), dtype=float))
    dec, why = P.gate_decision(ratio, bT, rT, t_deg)
    return dict(final=True, ok=True, status=dec, decision=dec, why=why, norm_f_T0=f_0, norm_f_Tstored=f_Ts, norm_f_Tf=f_Tf,
                ratio_Tf_over_Tstored=ratio, T_stored=Ts, T_f=Tf, burnt_at_Tf=bT, relaxed_at_Tf=rT, first_degenerate_time=t_deg,
                u_min_Tf=float(np.min(uf)), u_max_Tf=float(np.max(uf)), ref_hash=refp.get('ref_hash'), ref_floor=refp.get('ref_floor'),
                rule=f'stop if ratio < {P.GATE_RATIO_MIN:g} or burnt (F7 / F9) or relaxed at T_f')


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
    rows = []
    for lab, tt in (('t0', 0.0), ('T_stored', float(t['T_stored'])), ('T_f', float(eq.T))):
        u = np.asarray(eq.u0() if tt == 0.0 else sol.sol(tt), dtype=float)
        fam = eq.family
        if fam == 'F3': speed = float(np.max(np.abs(u))); sp_def = 'max |u| (Burgers flux u^2 / 2)'
        elif fam == 'F6': speed = float(np.max(np.abs(eq.a_face(tt)))); sp_def = 'max |a(x, t)| at the faces'
        elif fam == 'F5': speed = float(np.max(np.abs(eq.velocity(u, tt)))); sp_def = 'max |u| of the diagnostic face velocity'
        else: speed = 0.0; sp_def = 'no advection term in f'
        d = np.asarray(eq.diffusivity(u), dtype=float); d = d[:eq.M] if fam == 'F5' else d
        Ld = _dense(eq.L(u)); Jd = _dense(J_of(tt, u)); Rd = Jd - Ld
        t0 = time.time(); eL = np.linalg.eigvals(Ld); eR = np.linalg.eigvals(Rd); weig = time.time() - t0
        rows.append(dict(time=lab, t=tt, max_advective_speed=speed, speed_definition=sp_def, diffusivity_min=float(np.min(d)),
                         diffusivity_max=float(np.max(d)), spectral_radius_L=float(np.max(np.abs(eL))),
                         spectral_radius_remainder=float(np.max(np.abs(eR))), min_real_eig_L=float(np.min(eL.real)),
                         max_real_eig_remainder=float(np.max(eR.real)), eig_wall_s=weig, n=int(Ld.shape[0])))
    return dict(final=True, ok=True, status='done', rows=rows, jacobian=jname,
                remainder_definition='J - L, J = the full Jacobian of f (refcache.jac_fun: exact banded, dense on F5), L = eq.L(u)')


def _herm_once(t, case, N):
    """hl_driver.run_one (unchanged) on the locked series, priced afterwards on both tables -> (row, sr-ready row, extras)"""
    import p1_plan as P
    _HC, D = P._mods()
    import hl_records as R
    import hermes_core as CO
    from HighOrderIntegration.benchmark import group as BG
    times = tuple(t.get('snap_times') or ())
    orig = D.build_scheme
    def bs(eq, arm, piece_tol=False, budget=19, **opts):
        s, flags = orig(eq, arm, piece_tol=piece_tol, budget=budget, **opts)
        attach_snapshots(s, times, float(eq.T)); return s, flags
    D.build_scheme = bs
    t0 = time.time()
    try:
        row, _checks0, s, rec = D.run_one(case, N, 'on', t['dir'], price_dir=None, write=False, piece_tol=bool(t['piece_tol']),
                                          budget=P.BUDGET, stamp=P.STAMP)
    finally: D.build_scheme = orig
    wall = time.time() - t0
    M = int(case['M']); fam = case['family']; extra = dict(wall_s=wall, unpriced={})
    fl = dict(s.hl_flags); extra['piece_tol_flag'] = fl.get('piece_tol'); extra['series'] = D.series_name(fl.get('piece_tol'), fl.get('budget'))
    if bool(fl.get('piece_tol')) != bool(t['piece_tol']) or extra['series'] != t.get('series', extra['series']):
        raise RuntimeError(f"scheme flags piece_tol={fl.get('piece_tol')} ({extra['series']}) differ from the task ({t.get('series')})")
    tabs = {}
    for name in ('stored', 'recost'):
        try: tabs[name] = BG.load_price_table(t['price_dirs'][name], fam, M)
        except Exception as e: extra['unpriced'][name] = f'{type(e).__name__}: {e}'
    for name in ('stored', 'recost'):          # recost last: the per-piece / start costs written to the records are the recost ones
        if name not in tabs: continue
        try:
            pf = R.price_fields(s, rec, tabs[name][0], M)
            extra[f'C_{name}'] = pf['C']; extra[f'C_start_{name}'] = pf['C_start']
            extra[f'table_{name}'] = tabs[name][1]; extra[f'table_sha_{name}'] = tabs[name][2]
            if name == 'recost':
                row.update({k: v for k, v in pf.items() if not k.startswith('_')})
                row['price_table_id'], row['price_table_sha256'] = tabs[name][1], tabs[name][2]
        except Exception as e: extra['unpriced'][name] = f'{type(e).__name__}: {e}'
    checks = R.check_run(s, rec, row, float(case['kw']['T']), int(N), dict(s.hl_flags), tabs['recost'][0] if 'recost' in tabs else None)
    eq, _ = CO.case_eq(case)
    extra['snapshot_errors'] = snapshot_errors(eq, getattr(s, '_p1_snaps', {}), times) if times else {}
    return row, checks, rec, extra


def k_herm(t):
    import p1_plan as P
    import hl_records as R
    gate = t.get('gate_file')
    if gate:
        if not os.path.isfile(gate): return dict(final=False, ok=False, status='gate_missing', why=f'no gate result {gate}')
        g = json.load(open(gate))
        if g.get('decision') != 'run': return dict(final=True, ok=True, status='skipped_by_gate', why=g.get('why'))
    case = t['case']; N = int(t['N'])
    row, checks, rec, extra = _herm_once(t, case, N)
    sr = R.write_run(t['dir'], rec, row)
    write_json(os.path.join(t['dir'], 'checks.json'), [dict(check=n, ok=o, detail=d) for n, o, d in checks])
    fails = [n for n, ok, _ in checks if not ok]
    return clean(dict(final=True, ok=not fails and not extra['unpriced'], status=sr['status'], run_row=sr, checks_failed=fails,
                      N=N, dt=float(case['kw']['T']) / N, rung=t.get('rung'), dt_target=t.get('dt_target'), **extra))


def k_cmp(t):
    import p1_cmp
    import hermes_core as CO
    import p1_plan as P
    gate = t.get('gate_file')
    if gate:
        if not os.path.isfile(gate): return dict(final=False, ok=False, status='gate_missing')
        g = json.load(open(gate))
        if g.get('decision') != 'run': return dict(final=True, ok=True, status='skipped_by_gate', why=g.get('why'))
    tg = {'l2': [], 'linf': []}
    for p in t['herm_end_files']:
        if not os.path.isfile(p): continue
        e = json.load(open(p))
        if not e.get('final') or e.get('status') != 'completed': continue
        r = e['run_row']
        for norm, k in (('l2', 'err_rel_l2'), ('linf', 'err_rel_linf')):
            v = r.get(k)
            if v not in (None, '') and math.isfinite(float(v)): tg[norm].append((int(r['N']), float(v)))
    for v in tg.values(): v.sort()
    times = tuple(t.get('snap_times') or ())
    if times: _patch_one_for_snapshots(CO, times)
    dl = t.get('deadline_epoch')
    try:
        out = p1_cmp.unit(t['cmp_root'], t['case'], t['scheme'], tg, t['N0'], t['scale'], run_wall_cap_s=float(t['run_wall_cap_s']),
                          deadline=dl, unit_budget_h=float(t['unit_budget_h']))
    except CO.DeadlineReached as e:
        return dict(final=False, ok=False, status='deadline', why=str(e))
    return dict(final=True, ok=True, status='done', targets=tg, **out)


def _patch_one_for_snapshots(CO, times):
    """observe-only: every scheme instance hermes_core._one builds gets the snapshot hook; the record gets snapshot_errors"""
    from HighOrderIntegration.integrators import registry as RG
    if getattr(CO, '_p1_patched', False): return
    orig_one = CO._one; last = {}
    reg = RG.REGISTRY
    for name, cls in list(reg.items()):
        def make(cls=cls):
            def build(eq, *a, **k):
                s = cls(eq, *a, **k); attach_snapshots(s, times, float(eq.T)); last['s'] = s; last['eq'] = eq; return s
            return build
        reg[name] = make()
    def one(case, scheme, Nt, trace=False):
        rec, wall = orig_one(case, scheme, Nt, trace=trace)
        s = last.get('s')
        rec['snapshot_errors'] = snapshot_errors(last['eq'], getattr(s, '_p1_snaps', {}), times) if s is not None else {}
        return rec, wall
    CO._one = one; CO._p1_patched = True


def k_ident_herm(t):
    import p1_plan as P
    case = t['case']; N = int(t['N']); exp = t['expected']
    row, checks, rec, extra = _herm_once(t, case, N)
    import hl_records as R
    sr = R.write_run(t['dir'], rec, row)
    import hermes_core as CO
    _eq, refp = CO.case_eq(case)
    cmp = dict(err_l2=(sr['err_rel_l2'], exp['err_l2']), err_linf=(sr['err_rel_linf'], exp['err_linf']),
               C_stored=(extra.get('C_stored'), exp['C_stored']), C_recost=(extra.get('C_recost'), exp['C_recost']),
               C_start_stored=(extra.get('C_start_stored'), exp['C_start']), ref_hash=(refp.get('ref_hash'), exp['ref_sha']))
    return _ident(cmp, dict(run_row=sr, **extra))


def k_ident_cmp(t):
    import hermes_core as CO
    from HighOrderIntegration.benchmark import group as BG
    case = t['case']; out = {}; allcmp = {}
    for sch, exp in t['expected'].items():
        try:
            r = CO.run_record(case, sch, int(exp['N']), kind='probe')
            pr = {}
            for name in ('stored', 'recost'):
                prices = BG.load_price_table(t['price_dirs'][name], case['family'], case['M'])[0]
                pr[name] = CO.price_record(r, prices)
        except Exception as e:
            out[sch] = dict(identity='FAIL', error=f'{type(e).__name__}: {e}'); continue
        allcmp[sch] = dict(err_l2=(r['err_T_rel_l2'], exp['err_l2']), err_linf=(r['err_T_rel_linf'], exp['err_linf']),
                           C_stored=(pr['stored']['cost_feq'], exp['C_stored']), C_recost=(pr['recost']['cost_feq'], exp['C_recost']),
                           C_stored_with_start=(pr['stored']['cost_feq_with_start'], exp['C_stored_with_start']),
                           ref_hash=(r.get('ref_hash'), exp['ref_sha']))
        out[sch] = _ident(allcmp[sch], {})
    ok = all(v['identity'] == 'PASS' for v in out.values())
    return dict(final=True, ok=True, status='PASS' if ok else 'FAIL', identity='PASS' if ok else 'FAIL', per_scheme=out)


def _ident(cmp, extra):
    res = {}; ok = True
    for k, (got, want) in cmp.items():
        if isinstance(want, str): good = got == want; rel = None
        else:
            try: got, want = float(got), float(want); rel = abs(got - want) / max(abs(want), 1e-300); good = rel <= 1e-12
            except (TypeError, ValueError): good, rel = False, None
        res[k] = dict(got=got, stored=want, rel_diff=rel, ok=good); ok &= good
    return clean(dict(final=True, ok=True, status='PASS' if ok else 'FAIL', identity='PASS' if ok else 'FAIL', compare=res,
                      rule='record only: equal to 1e-12 relative (hashes exactly); a FAIL is reported, it stops nothing', **extra))


KINDS = dict(ref=k_ref, gate=k_gate, b2=k_b2, herm=k_herm, cmp=k_cmp, ident_herm=k_ident_herm, ident_cmp=k_ident_cmp)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    t = json.load(open(argv[0])); end = os.path.join(t['dir'], 'end.json'); t0 = time.time()
    try:
        pins = assert_threads(t)
        if t.get('ref_dir'): os.environ['HOI_REF_DIR'] = t['ref_dir']      # identity: the stored references, read only
        import p1_plan as P
        P._mods()                                                          # sys.path: the pinned rerun + hermlocked_1d folders
        res = KINDS[t['kind']](t)
    except Exception as e:
        res = dict(final=False, ok=False, status='error', error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-4000:])
        pins = None
    plot_mods = ('arm_plots', 'generalisation', 'high_q_cost_error', 'high_q_plots', 'high_q_throughout_curves', 'high_q_vs_q', 'gm_style')
    res['plot_modules_imported'] = sorted(m for m in sys.modules if m.rsplit('.', 1)[-1] in plot_mods or 'hermes_1d_rerun_plots' in m)   # must stay empty
    res.update(task=t['id'], kind=t['kind'], node=socket.gethostname(), task_wall_s=time.time() - t0, rss_peak_mb=rss_mb(),
               thread_pins=pins, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(end, clean(res))
    return 0 if res.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main())
