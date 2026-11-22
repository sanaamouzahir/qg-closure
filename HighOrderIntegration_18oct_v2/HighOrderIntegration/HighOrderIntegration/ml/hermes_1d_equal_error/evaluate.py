"""ml/hermes_1d_equal_error/evaluate.py -- run and score 1-D HERMES arms on the 26 lock cells (spec 22 Nov, T4).

runs   every HERMES rung of the twin series ptol3e-10_B19 (hl_hermes_cases.plan, as job 1907271), through the job's own task
       (hl_job.task: fresh process, the job's reference install hl_job_hermes.case_eq_tolerant, the job's price tables, the Section 10
       checks, the run records) with hl_driver.build_scheme replaced in this process by arms.build_scheme_for(arm) (fork: the
       workers inherit it). Output: <out>/<arm>/ptol3e-10_B19/hermes/{runs/..., runs.csv}.
pacc   P_acc (spec §0) by a PAIRED replay: the locked HERM runs the cell; before each counted step a copy of HERM's full state
       (copy.deepcopy) gets the arm's configuration (every attribute in which a fresh arm scheme differs from a fresh HERM scheme,
       the gate re-bound to the copy) and runs one attempt (_step_core) at the same dt from the same u_n, in its own ledger; HERM
       then takes its step. The copy's carried secant _q_meas is set to HERM's last secant of the previous accepted step (what a
       HERMES run carries). Per step: passes, net calls, priced cost (hl_records._price_kept: the job's pricer) of both.
       P_acc = mean over steps both accept of (p_HERM - p_arm - n_net c_n / c_p); c_n = the net's price per call (table key, both
       the measured and the arithmetic price), c_p = slope of HERM's accepted-step cost against its passes (least squares over the
       cell's steps). Also dC/c_p = mean (C_HERM - C_arm) / c_p over the same steps.
  python evaluate.py runs --arm NAME --net NET --gate prod|k1|E --work W --expected E --out O --workers K [--cells c1,c2]
  python evaluate.py pacc --arm NAME --net NET --gate G --work W --expected E --out O --workers K --cells c1,c2 [--rungs-per-cell 3]"""
import os, sys, json, time, math, copy, argparse, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
HL = os.path.join(HERE, '..', 'hermlocked_1d')
if HL not in sys.path: sys.path.insert(0, HL)
import hl_driver as D            # noqa: E402
import hl_job as J               # noqa: E402
import hl_job_hermes as JH       # noqa: E402
import arms as A                 # noqa: E402

SERIES = ('ptol3e-10_B19', True, 19)
ORIG_BUILD = D.build_scheme
U0_TOL_EPS = 16.0          # |u0_here - y0_stored| <= 16 eps max|u0| (CPU-dependent SIMD exp / tanh): DECISIONS.md
_ORIG_INSTALL = JH.install_tolerant


def install_tolerant_u0(eq):
    """hl_job_hermes.install_tolerant, plus: a reference refused ONLY on u0_sha256 (this machine's eq.u0() differs from the bits the
    reference was built from, by round-off) is accepted when |u0 - y0| <= U0_TOL_EPS eps max|u0|, y0 = the stored solution's initial
    state whose sha256 IS the stored u0_sha256; the run then starts from y0 exactly (eq.u0 returns y0), i.e. from mseas's bits."""
    m, note = _ORIG_INSTALL(eq)
    if m is not None or "['u0_sha256']" not in str(note): return m, note
    import pickle, hashlib
    from HighOrderIntegration.benchmark import refcache as RC
    p = RC.cache_path(eq)
    with open(p, 'rb') as fh: d = pickle.load(fh)
    want = RC._meta(eq); got = d['meta']
    bad = [k for k in want if got.get(k) != want[k]]
    if bad != ['u0_sha256'] or got.get('kind') != 'radau': return None, note
    y0 = np.ascontiguousarray(np.asarray(d['sol'].y[:, 0], dtype=float))
    if hashlib.sha256(y0.tobytes()).hexdigest() != got['u0_sha256']: return None, note + ' (stored y0 does not carry the stored u0 sha)'
    u0 = np.ascontiguousarray(eq.u0(), dtype=float); dif = float(np.max(np.abs(u0 - y0))); lim = U0_TOL_EPS * np.finfo(float).eps * float(np.max(np.abs(u0)))
    if not dif <= lim: return None, note + f' (|u0 - y0| {dif:.3e} > {lim:.3e})'
    if not hasattr(eq, '_cache'): eq._cache = {}
    eq._cache[RC.KEY(eq)] = d['sol']; eq._ref_source = p; got['path'] = p
    eq.u0 = (lambda _y=y0: _y.copy())
    return got, f'u0 bits differ from the stored ones by {dif:.3e} (<= {U0_TOL_EPS:g} eps max|u0|): runs start from the stored y0 (mseas bits)'


JH.install_tolerant = install_tolerant_u0      # refs_stage and case_eq_tolerant look it up at call time


class NS: pass


def job_ns(work, out, expected):
    a = NS(); a.work = work; a.out = out; a.expected = expected; a.dry_run = False; a.stamp_branch = 'oned-equal-error-20261122'
    a.stamp_commit = os.environ.get('ONED_COMMIT', ''); a.t_start = time.time(); a.deadline_h = 0.0; return a


def arm_runs(a, cells=None):
    allc, _t, _k, _i, runs = JH.build(a, os.path.join(a.work, 'prices_recost'))
    ser, pt, B = SERIES
    runs = [t for t in runs if t['net'] and t['series'] == ser and (not cells or t['case']['case_id'] in cells)]
    return allc, runs


def pool(tasks, workers, label):
    import multiprocessing as mp
    res = []
    with mp.get_context('fork').Pool(workers, maxtasksperchild=1) as p:
        for i, r in enumerate(p.imap_unordered(J.task, tasks), 1):
            res.append(r)
            J.echo(f"{label} [{i}/{len(tasks)}] {'OK  ' if r['ok'] else 'FAIL'} {r['name']} {r.get('status', '')} {r.get('wall_s', 0):.0f} s "
                   f"{'' if r['ok'] else (r.get('fails') or '')}")
    return res


def cmd_runs(o):
    cfg = dict(net=o.net, gate=o.gate)
    a = job_ns(o.work, os.path.join(o.out, o.arm), o.expected)
    allc, runs = arm_runs(a, o.cells.split(',') if o.cells else None)
    bad = JH.refs_stage(a, allc)
    if bad: raise SystemExit('references: ' + '; '.join(bad[:5]))
    D.build_scheme = A.build_scheme_for(cfg)          # inherited by the forked workers
    todo = [t for t in runs if not os.path.isfile(os.path.join(t['dir'], 'DONE'))]
    J.echo(f'arm {o.arm} (net {o.net}, gate {o.gate}): {len(runs)} runs, {len(todo)} to do, {o.workers} workers')
    res = pool(todo, o.workers, o.arm)
    rows = [json.load(open(os.path.join(t['dir'], 'run_row.json'))) for t in runs if os.path.isfile(os.path.join(t['dir'], 'run_row.json'))]
    import hl_records as R
    root = os.path.join(a.out, SERIES[0], 'hermes'); os.makedirs(root, exist_ok=True)
    R.write_csv(os.path.join(root, 'runs.csv'), R.RUNS_CSV, rows)
    json.dump(dict(arm=o.arm, cfg=cfg, n_runs=len(runs), n_rows=len(rows), failed=[r for r in res if not r['ok']]),
              open(os.path.join(a.out, 'arm_summary.json'), 'w'), indent=1, default=str)
    J.echo(f'arm {o.arm}: runs.csv {len(rows)} rows; failed checks {sum(1 for r in res if not r["ok"])}')
    return 0


# ------------------------------------------------------------------------------------------------ P_acc
class _Carry:
    """record-only recorder on HERM (opts nn2_recorder): the last secant |d_K| / |D_(K-1)| of each accepted step (capped at 1)"""
    def __init__(self): self.q = None; self._n = []
    def begin_step(self, *a, **k): self._n = []
    def on_pass(self, u, d, D_prev=None, d_prev=None, net_called=False, c=None, dropped=False):
        self._n.append((float(np.linalg.norm(d)), None if D_prev is None else float(np.linalg.norm(D_prev))))
    def end_step(self, u, e=None):
        if self._n and self._n[-1][1]: self.q = min(self._n[-1][0] / self._n[-1][1], 1.0)
        self._n = []
    def abort_step(self): self._n = []


def _same(x, y):
    if type(x) is not type(y): return False
    if isinstance(x, (int, float, str, bool, type(None))): return x == y or (isinstance(x, float) and math.isnan(x) and math.isnan(y))
    if isinstance(x, dict): return set(x) == set(y) and all(_same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(_same(p, q) for p, q in zip(x, y))
    if isinstance(x, np.ndarray): return x.shape == y.shape and bool(np.array_equal(x, y, equal_nan=True))
    return True                         # other objects (back-end, ledger, counters, equation): state, same class -> taken from HERM


def config_keys(h0, e0):
    keys = sorted(k for k in set(h0.__dict__) | set(e0.__dict__) if k not in h0.__dict__ or k not in e0.__dict__ or not _same(h0.__dict__[k], e0.__dict__[k]))
    return [k for k in keys if k in e0.__dict__]


def fork_arm(h, e0, keys):
    e = copy.deepcopy(h)
    for k in keys:
        v = e0.__dict__[k]
        e.__dict__[k] = v if k in ('_ml_pass',) else copy.deepcopy(v)
    if isinstance(e.__dict__.get('_gate'), A.GateBand):
        g = e0._gate; e._gate = A.GateBand(e, g.lo, g.hi, g.kmin, g.strict_lo)
    return e


def replay(case, N, cfg, price_dir):
    from HighOrderIntegration.benchmark import protocols as PR, group as BG, ledger as LG
    import hl_records as R
    eq, refp = JH.case_eq_tolerant(case)
    h, _ = ORIG_BUILD(eq, 'on', piece_tol=SERIES[1], budget=SERIES[2], net=False)
    h0, _ = ORIG_BUILD(eq, 'on', piece_tol=SERIES[1], budget=SERIES[2], net=False)
    e0 = A.make_arm(eq, net=cfg['net'], gate=cfg['gate'], piece_tol=SERIES[1], budget=SERIES[2])
    keys = config_keys(h0, e0)
    prices, _p, _s = BG.load_price_table(price_dir, case['family'], case['M'])
    carry = _Carry(); h.opts['nn2_recorder'] = carry
    orig = h._step_body; rows = []
    def snap(s): return dict(s.c.led.counts), dict(s.c.led.bk_kinds)
    def cost(s, a0):
        c1, b1 = snap(s); dc = {k: n - a0[0].get(k, 0) for k, n in c1.items() if n - a0[0].get(k, 0)}
        db = {k: n - a0[1].get(k, 0) for k, n in b1.items() if n - a0[1].get(k, 0)}
        return R._price_kept(dc, prices, db)
    def body(t, hh):
        main = hasattr(h.c, 'start_counts')
        r = None
        if main:
            e = fork_arm(h, e0, keys); e.opts.pop('nn2_recorder', None)
            if carry.q is not None: e._q_meas = carry.q
            a0 = snap(e); n0, k0 = e.c.nnewton, e.c.nNN
            try:
                with LG.activate(e.c.led), np.errstate(all='ignore'):
                    ue = e._step_core(t, hh)
                okE = bool(np.all(np.isfinite(ue))); why = ''
            except Exception as ex: okE = False; why = f'{type(ex).__name__}: {str(ex)[:80]}'
            r = dict(t=float(t), h=float(hh), arm_ok=okE, arm_reason=why, arm_passes=e.c.nnewton - n0, arm_net_calls=e.c.nNN - k0, arm_C=cost(e, a0))
        a0 = snap(h); n0, fb0 = h.c.nnewton, h.c.nsubfb
        u = orig(t, hh)
        if r is not None:
            r.update(herm_ok=(h.c.nsubfb == fb0), herm_passes=h.c.nnewton - n0, herm_C=cost(h, a0)); rows.append(r)
        return u
    h._step_body = body
    with np.errstate(all='ignore'):
        h.advance(eq.u0(), float(eq.T) / N, float(eq.T), start=PR.START)
    netkey = next((k for k in prices if str(k).startswith('nn[')), None)
    return rows, keys, (float(prices[netkey]) / float(prices['f']) if netkey else float('nan'))


def pacc_stats(rows, c_n_meas, c_n_arith):
    both = [r for r in rows if r['arm_ok'] and r['herm_ok']]
    hs = [r for r in rows if r['herm_ok']]
    if len(hs) >= 3 and len({r['herm_passes'] for r in hs}) > 1:
        x = np.array([r['herm_passes'] for r in hs], float); y = np.array([r['herm_C'] for r in hs]); c_p = float(np.polyfit(x, y, 1)[0])
    else: c_p = float('nan')
    out = dict(steps=len(rows), both_accept=len(both), herm_only=sum(1 for r in rows if r['herm_ok'] and not r['arm_ok']),
               arm_only=sum(1 for r in rows if r['arm_ok'] and not r['herm_ok']), c_p=c_p, c_n_meas=c_n_meas, c_n_arith=c_n_arith)
    for tag, cn in (('meas', c_n_meas), ('arith', c_n_arith)):
        v = [r['herm_passes'] - r['arm_passes'] - r['arm_net_calls'] * cn / c_p for r in both] if math.isfinite(c_p) and c_p > 0 else []
        out[f'P_acc_{tag}'] = float(np.mean(v)) if v else float('nan')
    out['dC_over_cp_meas'] = float(np.mean([(r['herm_C'] - r['arm_C']) / c_p for r in both])) if both and math.isfinite(c_p) and c_p > 0 else float('nan')
    fired = [r for r in both if r['arm_net_calls'] > 0]
    out['steps_net_fired'] = len(fired)
    out['passes_saved_per_fired_step_median'] = float(np.median([r['herm_passes'] - r['arm_passes'] for r in fired])) if fired else float('nan')
    out['passes_saved_per_fired_step_mean'] = float(np.mean([r['herm_passes'] - r['arm_passes'] for r in fired])) if fired else float('nan')
    return out


def _pacc_task(t):
    try:
        J._env(t)
        rows, keys, cn = replay(t['case'], t['N'], t['cfg'], t['price_dir'])
        os.makedirs(t['dir'], exist_ok=True)
        with open(os.path.join(t['dir'], 'paired_steps.csv'), 'w', newline='') as fh:
            if rows: w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        st = pacc_stats(rows, cn, t['p_arith'])
        res = dict(ok=True, name=t['name'], case_code=t['case']['case_id'], N=t['N'], config_keys=keys, **st)
    except Exception as ex:
        import traceback
        res = dict(ok=False, name=t['name'], case_code=t['case']['case_id'], N=t['N'], err=f'{type(ex).__name__}: {ex}', tb=traceback.format_exc()[-2000:])
    os.makedirs(t['dir'], exist_ok=True)
    json.dump(res, open(os.path.join(t['dir'], 'pacc.json'), 'w'), indent=1, default=str)
    return res


def cmd_pacc(o):
    cfg = dict(net=o.net, gate=o.gate)
    a = job_ns(o.work, os.path.join(o.out, o.arm), o.expected)
    cells = o.cells.split(',') if o.cells else None
    allc, runs = arm_runs(a, cells)
    bad = JH.refs_stage(a, allc)
    if bad: raise SystemExit('references: ' + '; '.join(bad[:5]))
    parith = {r['case_code']: float(r['p_arith_feq']) for r in J.rcsv(o.net_price)} if o.net_price else {}
    by = {}
    for t in runs: by.setdefault(t['case']['case_id'], []).append(t['N'])
    tasks = []
    for cc, Ns in sorted(by.items()):
        Ns = sorted(n for n in Ns if n <= o.max_n) or sorted(Ns)[:1]; pick = Ns if o.rungs_per_cell <= 0 else [Ns[int(round(i * (len(Ns) - 1) / max(o.rungs_per_cell - 1, 1)))] for i in range(o.rungs_per_cell)]
        case = next(t['case'] for t in runs if t['case']['case_id'] == cc)
        for N in sorted(set(pick)):
            tasks.append(dict(kind='pacc', name=f'pacc {o.arm} {cc} N {N}', case=case, N=N, cfg=cfg, price_dir=os.path.join(o.work, 'prices_recost'),
                              work=o.work, p_arith=parith.get(cc, float('nan')), dir=os.path.join(a.out, 'pacc', cc, f'N{N:05d}')))
    import multiprocessing as mp
    res = []
    with mp.get_context('fork').Pool(o.workers, maxtasksperchild=1) as p:
        for i, r in enumerate(p.imap_unordered(_pacc_task, tasks), 1):
            res.append(r); J.echo(f"pacc {o.arm} [{i}/{len(tasks)}] {'OK' if r['ok'] else 'FAIL ' + r.get('err', '')} {r['name']}")
    cols = ['arm', 'case_code', 'N', 'steps', 'both_accept', 'herm_only', 'arm_only', 'c_p', 'c_n_meas', 'c_n_arith', 'P_acc_meas', 'P_acc_arith',
            'dC_over_cp_meas', 'steps_net_fired', 'passes_saved_per_fired_step_median', 'passes_saved_per_fired_step_mean', 'ok', 'err']
    with open(os.path.join(a.out, 'pacc_by_run.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore'); w.writeheader()
        for r in sorted(res, key=lambda r: (r['case_code'], r['N'])): w.writerow(dict(r, arm=o.arm))
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('runs', 'pacc'))
    for k in ('--arm', '--net', '--gate', '--work', '--expected', '--out'): ap.add_argument(k, required=True)
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--cells', default=''); ap.add_argument('--rungs-per-cell', type=int, default=3)
    ap.add_argument('--net-price', default=''); ap.add_argument('--max-n', type=int, default=512)
    o = ap.parse_args()
    sys.exit(cmd_runs(o) if o.cmd == 'runs' else cmd_pacc(o))
