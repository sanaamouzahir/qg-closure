"""st1_task.py -- ONE task of the Section-8 Stage-1 job, in its own fresh process: python -s st1_task.py <task.json>
Writes <task dir>/end.json (atomic) and, for cmp tasks, the run files under <out>/cmp/runs/; nothing else. end.json 'final' False =
not finished (deadline / crash): run again on resubmit. A task whose end.json is final is skipped by st1_job.py.

kinds
  gate   BEFORE production; the job stops if it fails. (a) every stored reference of the 16 cells installs (read only) and its
         hash equals the hash the final job recorded for that cell (reused/expected_refs.json); (b) the new-HERM identity check
         (Sanaa 28 Dec): with the switch on, a run with no fallback is bit-identical to the locked version, a run with fallbacks is
         identical up to the first piece the new test rejects (s8_identity.check: F1_n1 N 80, F3_sindecay_n0 N 160 and N 60, M 256);
         and with the switch off every run is bit-identical; (c) every comparator's ledger keys are priced by the recost table of every
         cell (one short run per cell and comparator at the smallest HERM N).
  herm   one new-HERM(3,1) run: hl_driver.run_one unchanged, with hl_driver.build_scheme replaced for this process by
         s8_herm31new.build_scheme(piece_exit=True); priced on the recost table (hl_records.price_fields = hermes_core.price_record);
         records hl_records.write_run (steps / passes / pieces / start / ledgers) + the piece exit test counts.
  cmp    one (cell, comparator) ladder unit (spec 4.5): hermes_core.Store probes (one run per N, the final job's run record:
         counters, ledger, start ledger, errors, wall) over the HERM N, then doubling.
c_k / c_f: no price is measured here; the recost tables of the final job (price jobs 1906652 + 1907171, ibfdr-compute nodes, the
same tables every final-job run was priced on) are shipped byte for byte; C = sum over keys of n_k c_k / c_f (hermes_core.price_record)."""
import os, sys, json, time, math, traceback, socket, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
try: import resource
except ImportError: resource = None


def rss_mb():
    if resource is None: return 0.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _jdef(x):
    try:
        import numpy as np
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.floating): return float(x)
        if isinstance(x, np.ndarray): return x.tolist()
    except ImportError: pass
    return str(x)


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x): return None
    try:
        import numpy as np
        if isinstance(x, np.floating): x = float(x); return x if math.isfinite(x) else None
        if isinstance(x, np.integer): return int(x)
    except ImportError: pass
    return x


def write_json(p, doc):
    os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True, default=_jdef)
    os.replace(tmp, p)


def assert_threads(t):
    want = str(t['threads'])
    got = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    bad = {k: v for k, v in got.items() if v != want}
    if bad: raise RuntimeError(f'thread pins {bad} != {want} (cores / workers)')
    return got


def _mods():
    import st1_plan as P
    P.P1._mods()
    import hermes_core as CO, hl_driver as D, hl_records as R
    import s8_methods as M, s8_herm31new as S
    M.register()
    return P, CO, D, R, M, S


def _gate_ok(t):
    g = t.get('gate_file')
    if not g: return True, None
    if not os.path.isfile(g): return False, dict(final=False, ok=False, status='gate_missing', why=f'no gate result {g}')
    e = json.load(open(g))
    if not e.get('final'): return False, dict(final=False, ok=False, status='gate_not_final')
    if e.get('verdict') != 'PASS': return False, dict(final=True, ok=False, status='refused_gate_failed', why=e.get('why'))
    return True, None


def _led(d):
    return [[str(c), str(k), int(n)] for (c, k), n in sorted(d.items())]


# ------------------------------------------------------------------------------------------------ gate
def k_gate(t):
    P, CO, D, R, M, S = _mods()
    import s8_identity as I
    from HighOrderIntegration.benchmark import group as BG, protocols as PR
    why = []; out = dict(refs=[], identity=[], prices=[])
    exp = json.load(open(t['expected_refs']))
    for c in t['cells']:
        try:
            eq, refp = CO.case_eq(c['case'])
            want = exp.get(c['cell_short'], {}).get('ref_sha')
            ok = bool(want) and refp.get('ref_hash') == want
            out['refs'].append(dict(cell=c['cell_short'], path=refp.get('ref_path'), hash=refp.get('ref_hash'), expected=want,
                                    floor=refp.get('ref_floor'), ok=ok))
            if not ok: why.append(f"reference {c['cell_short']}: hash {refp.get('ref_hash')} != final job {want}")
        except Exception as e:
            out['refs'].append(dict(cell=c['cell_short'], ok=False, error=f'{type(e).__name__}: {e}')); why.append(f"reference {c['cell_short']}: {e}")
    for key, N in P.GATE_RUNS:
        Tf = P.P1.CASES[key][3]
        row = I.check(key, Tf, P.GATE_PIECE_TOL, int(N))
        okk = row['verdict'].startswith('PASS') and row['verdict_switch_off'].startswith('PASS')
        row['ok'] = okk; out['identity'].append(row)
        if not okk: why.append(f"identity {key} N {N}: {row['verdict']} / switch off {row['verdict_switch_off']}")
    # the same check through the production path (hl_driver.run_one with its recorder), on the runs without a rejected piece:
    # the run rows (errors, pass counts, fallbacks, ledger) of the locked and the new version must be equal
    out['identity_run_one'] = []
    for key, N in P.GATE_RUNS_RUN_ONE:
        c = P.P1.make_case(key, P.GATE_M, P.P1.CASES[key][3])
        rl = _run_one(D, S, c, int(N), P.GATE_PIECE_TOL, new=False); rn = _run_one(D, S, c, int(N), P.GATE_PIECE_TOL, new=True)
        keys = ('status', 'err_T_rel_l2', 'err_T_rel_linf', 'passes_total', 'passes_pieces', 'steps_fell_back', 'exit_tests', 'exit_rejects',
                'counted_steps', 'ledger_counts')
        diff = [k for k in keys if rl.get(k) != rn.get(k)]
        out['identity_run_one'].append(dict(case=key, N=N, equal=not diff, differing=diff, fell_back=rl.get('steps_fell_back'),
                                            err_rel_l2=rl.get('err_T_rel_l2'), passes_total=rl.get('passes_total')))
        if diff: why.append(f'identity through run_one {key} N {N}: rows differ in {diff}')
    fb = [r for r in out['identity'] if r['locked_fallbacks'] > 0]; rj = [r for r in out['identity'] if r['piece_exit_rejects'] > 0]
    nofb = [r for r in out['identity'] if r['locked_fallbacks'] == 0]
    if not (fb and rj and nofb): why.append('identity gate did not cover all three kinds (no fallback / fallbacks / rejected pieces)')
    for c in t['cells']:
        prices = BG.load_price_table(t['price_dir'], c['family'], c['M'])[0]
        eq, _ = CO.case_eq(c['case'])
        for sch in t['comparators']:
            N = int(c['herm_N'][0])
            try:
                s = M.NEW_SCHEMES[sch](eq, backend=PR.BACKEND)
                try: s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
                except Exception: pass
                rec = dict(scheme=sch, ledger=_led(s.c.led.counts), ledger_start=_led(s.c.led_start or {}), bk_kinds=_led(s.c.led.bk_kinds))
                pr = CO.price_record(rec, prices)
                out['prices'].append(dict(cell=c['cell_short'], scheme=sch, N=N, ok=True, keys=sorted(pr['unit_prices_used'])))
            except Exception as e:
                out['prices'].append(dict(cell=c['cell_short'], scheme=sch, N=N, ok=False, error=f'{type(e).__name__}: {e}'))
                why.append(f"pricing {c['cell_short']} {sch}: {e}")
    verdict = 'PASS' if not why else 'FAIL'
    return clean(dict(final=True, ok=verdict == 'PASS', status=verdict, verdict=verdict, why=why, **out))


def _run_one(D, S, case, N, piece_tol, new):
    import tempfile
    orig = D.build_scheme
    if new:
        D.build_scheme = lambda eq, arm, piece_tol=False, budget=19, **o: S.build_scheme(eq, piece_tol=piece_tol, budget=budget, piece_exit=True)
    try:
        with tempfile.TemporaryDirectory() as d:
            row, _c, _s, _r = D.run_one(case, N, 'on', d, price_dir=None, write=False, piece_tol=bool(piece_tol), budget=19)
    finally: D.build_scheme = orig
    return row


def end_cause_of(status, status_reason, fallback_failures):
    """'completed' | 'dt32_piece_exit' (the run failed because a fallback chain failed at its dt/32 piece, and that piece was
    rejected by the piece exit test alone) | 'dt32_other_piece_test' (that piece failed one of the existing piece failure tests)
    | 'failed_other' (the run failed for another reason). The run's error must be the last failed chain's error."""
    if status in ('completed', 'ok'): return 'completed'
    ff = fallback_failures
    if ff and ff[-1]['reason'].split(': ', 1)[-1][:40] in status_reason:
        return 'dt32_piece_exit' if ff[-1]['by_piece_exit'] else 'dt32_other_piece_test'
    return 'failed_other'


# ------------------------------------------------------------------------------------------------ herm
def k_herm(t):
    ok, res = _gate_ok(t)
    if not ok: return res
    P, CO, D, R, M, S = _mods()
    from HighOrderIntegration.benchmark import group as BG
    case = t['case']; N = int(t['N']); holder = {}
    orig = D.build_scheme
    def bs(eq, arm, piece_tol=False, budget=19, **opts):
        if arm != 'on' or opts: raise ValueError('st1: only arm on, no options')
        s, flags = S.build_scheme(eq, piece_tol=piece_tol, budget=budget, piece_exit=True); holder['s'] = s
        return s, flags
    D.build_scheme = bs
    t0 = time.time()
    try:
        row, _c0, s, rec = D.run_one(case, N, 'on', t['dir'], price_dir=None, write=False, piece_tol=bool(t['piece_tol']),
                                     budget=P.BUDGET, stamp=('section8-1d-methods-20261228', t.get('code_commit', '')))
    finally: D.build_scheme = orig
    wall = time.time() - t0
    fl = dict(s.hl_flags)
    if bool(fl.get('piece_tol')) != bool(t['piece_tol']) or not getattr(s, 's8_piece_exit', False):
        raise RuntimeError(f'scheme flags {fl} / piece_exit {getattr(s, "s8_piece_exit", None)} differ from the task')
    prices, ppath, psha = BG.load_price_table(t['price_dir'], case['family'], int(case['M']))
    pf = R.price_fields(s, rec, prices, int(case['M']))
    row.update({k: v for k, v in pf.items() if not k.startswith('_')}); row['price_table_id'], row['price_table_sha256'] = ppath, psha
    checks = R.check_run(s, rec, row, float(case['kw']['T']), N, dict(s.hl_flags), prices)
    sr = R.write_run(t['dir'], rec, row)
    write_json(os.path.join(t['dir'], 'checks.json'), [dict(check=n, ok=o, detail=d) for n, o, d in checks])
    fails = [n for n, o, _ in checks if not o]
    raw = dict(ledger=_led(s.c.led.counts), ledger_start=_led(s.c.led_start or {}), bk_kinds=_led(s.c.led.bk_kinds),
               bk_kinds_start=_led(s.bk_kinds_start or {}))
    # how the run ended (Sanaa 28 Dec): a run that failed because a fallback chain failed at its dt/32 piece, split by the cause
    # of THAT piece's failure: the piece exit test alone, or one of the existing piece failure tests (contraction, 60 passes,
    # non-finite, Newton). end_cause: 'completed' | 'dt32_piece_exit' | 'dt32_other_piece_test' | 'failed_other'
    ff = list(getattr(s, 's8_fallback_failures', []))
    end_cause = end_cause_of(sr['status'], str(sr.get('status_reason') or row.get('reason') or ''), ff)
    return clean(dict(final=True, ok=True, status=sr['status'], run_row=sr, checks_failed=fails, N=N, dt=float(case['kw']['T']) / N,
                      end_cause=end_cause, ended_dt32_by_piece_exit=(end_cause == 'dt32_piece_exit'), fallback_failures=ff[:20],
                      rung=t.get('rung'), wall_s=wall, C_recost=pf['C'], C_start_recost=pf['C_start'], table_sha_recost=psha,
                      piece_exit_tests=int(s.n_piece_exit_tests), piece_exit_rejects=int(s.n_piece_exit_rejects),
                      piece_exit_log=s.piece_exit_log[:50], flags=dict(s.hl_flags, piece_exit=True), raw_ledger=raw,
                      counters={k: getattr(s.c, k) for k in type(s.c).FIELDS}))


# ------------------------------------------------------------------------------------------------ cmp
def k_cmp(t):
    ok, res = _gate_ok(t)
    if not ok: return res
    P, CO, D, R, M, S = _mods()
    case = t['case']; sch = t['scheme']; root = t['cmp_root']
    bp = os.path.join(root, 'units', case['case_id'], f'{sch}.budget.json')
    used = float(CO.read_json(bp).get('used_s', 0.0)) if os.path.isfile(bp) else 0.0
    t_start = time.time(); t_unit = t_start + max(3600.0 * float(t['unit_budget_h']) - used, 0.0)
    dl_job = t.get('deadline_epoch'); dl = min(dl_job, t_unit) if dl_job else t_unit
    st = CO.Store(root, case, sch, float(t['run_wall_cap_s']), dl, print)
    eq, refp = CO.case_eq(case); thr = P.threshold(refp.get('ref_floor'))
    ladder = []; stop = None; job_over = False
    try:
        for N in t['herm_N']:
            r = st.get(int(N), kind='probe'); ladder.append(int(N))
        best = min([CO.err_of(st.recs[n], 'l2') for n in ladder if st.recs[n].get('stable')] or [math.inf])
        N = max(ladder)
        if best < thr: stop = f'met the threshold {thr:.3g} within the HERM N'
        elif t.get('no_doubling'): stop = 'smoke test: no doubling'
        while stop is None:
            if CO._wall_seen(st.recs[N]) > float(t['run_wall_cap_s']): stop = f'run wall over the cap ({t["run_wall_cap_s"]:.0f} s) at N = {N}'; break
            n2 = P.ladder_doubling(ladder, N)
            if n2 is None: stop = f'N reached the cap 2^20 = {P.NMAX}'; break
            N = n2; r = st.get(N, kind='probe'); ladder.append(N)
            if r.get('stable') and CO.err_of(r, 'l2') < thr: stop = f'err_l2 {CO.err_of(r, "l2"):.3e} < threshold {thr:.3g} at N = {N}'
    except CO.DeadlineReached:
        job_over = dl_job is not None and time.time() > dl_job
        stop = None if job_over else f'unit budget ({t["unit_budget_h"]} h) reached'
    finally:
        CO.write_json(bp, dict(used_s=used + time.time() - t_start))
    if job_over: return dict(final=False, ok=False, status='deadline', ladder=ladder)
    doc = dict(case_id=case['case_id'], scheme=sch, ladder=ladder, herm_N=t['herm_N'], ladder_stop=stop, threshold=thr,
               ref_floor=refp.get('ref_floor'), ref_hash=refp.get('ref_hash'), nmax=P.NMAX, run_wall_cap_s=t['run_wall_cap_s'],
               unit_budget_h=t['unit_budget_h'], rule='spec 4.5: HERM N, then doubling until err_l2 < max(1e-11, 3 x floor) or N = 2^20')
    CO.write_json(os.path.join(root, 'units', case['case_id'], f'{sch}.json'), doc)
    return clean(dict(final=True, ok=True, status='done', **doc))


KINDS = dict(gate=k_gate, herm=k_herm, cmp=k_cmp)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    t = json.load(open(argv[0])); end = os.path.join(t['dir'], 'end.json'); t0 = time.time()
    try:
        pins = assert_threads(t)
        os.environ['HOI_REF_DIR'] = t['ref_dir']                      # the final job's stored references, read only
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
