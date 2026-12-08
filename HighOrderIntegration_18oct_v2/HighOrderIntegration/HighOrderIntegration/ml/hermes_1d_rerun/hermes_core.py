"""hermes_core.py -- the runs, the exact equal-error search, the pricing and the per-case JSON of the 1-D HERMES rerun.

RUN (run_record): one constant-step run of a registry scheme on a case, the protocol of every 1-D benchmark row
(benchmark/protocols.py: ramp start, dt = T / Nt, the semi-discrete Radau reference rtol 1e-12 from the job's reference cache):
  err_T_rel_l2 = |u - u_ref|_2 / |u_ref|_2, err_T_rel_linf = max|u - u_ref| / max|u_ref| (both inf -> null when the run failed or
  err_l2 > 10, the protocol's stability rule). Every counter (Counters.FIELDS), the exact ledger counts (component, key) of the
  whole run AND at the end of the start (Counters.led_start), the bookkeeping counts split by kind, RunStats metrics, q_map.
WALL (ruling F4, the 21 Oct rule): kind 'timed' = 1 warm-up (discarded; it also carries the q_map trace) + 3 timed runs, wall =
  the median, all 4 raw walls kept; counts, ledger and final error must be identical across the 4 (else flagged). kind 'probe'
  = one run (a bisection probe of the equal-error search; its wall is recorded as wall_single, never as the row's wall).
  A run whose warm-up exceeds run_wall_cap_s is not repeated (wall_rule 'warmup_only_over_cap').
EQUAL ERROR (ruling F5, exact, never interpolated): per (case, comparator, norm, HERMES rung): N* = the smallest whole step count
  with a stable comparator error <= e_HERMES, found by integer bisection inside the bracket of the comparator's doubling ladder;
  N* and N* - 1 are both measured (timed); N* - 2 is probed as a monotonicity check (flag), as the 3-D job 27728303. The comparator
  ladder rungs and the bisection probes are single runs (kind 'probe': exact counts and errors, wall_single only); every HERMES rung
  and every comparator N* / N* - 1 is timed.
COST (rulings F1-F3, F7; pricing stage, from the stored counts only): cost_feq = sum_k n_k pi_k / pi_f over the ledger charges
  AFTER the start (start ramp excluded, F3) minus feature builds and bookkeeping (nofeat_nobk), PLUS the error estimates (F1:
  bookkeeping kind 'est', its norms excluded). cost_feq_with_start and C_start are kept beside it. Prices: the shared (family, M)
  table (benchmark/prices.py) of the job's price folder."""
import os, sys, json, math, time, socket, hashlib
import numpy as np

NMAX_IMPLICIT = 2 ** 15            # benchmark campaign ladder Nmax (splits.CAMPAIGN_LADDER)
NMAX_EXPLICIT = 2 ** 18            # SSPRK3: explicit steps are cheap (~1 ms at M = 2048): 2^18 steps ~ 5 min per run
UNIT_BUDGET_H = 24.0               # finite guard: the compute of ONE (case, comparator) unit; past it the remaining targets are 'unit_budget'
STAG_FACTOR = 1.5                  # ladder stop: two stable rungs in a row each < 1.5x smaller in l2 (the comparator's error floor)
NMIN = 4
BISECT_MAX = 40                    # finite guard on one bisection (log2(2^21) = 21)
FLOOR = 1e-9                       # ladder stop when a comparator has no HERMES target (protocols.FLOOR)
WALL_WARMUP = 1; WALL_REPEATS = 3
COST_CONVENTION = 'hermes_1d_v1_counts_x_prices_nofeat_nobk_est_counted_start_excluded'
SCHEMA = 'hermes_1d_rerun_v1'
ALLOWED_COMPONENTS = ('main', 'pass', 'newton', 'einv', 'est', 'pred', 'start', 'gmres', 'jacbuild', 'precond_build', 'phi')


def nmax_for(scheme):
    return NMAX_EXPLICIT if scheme == 'SSPRK3' else NMAX_IMPLICIT


def jsafe(x):
    """json-safe copy: NaN / inf -> None, numpy scalars -> python, tuples -> lists"""
    if isinstance(x, dict): return {str(k): jsafe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [jsafe(v) for v in x]
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x); return x if math.isfinite(x) else None
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, np.ndarray): return jsafe(x.tolist())
    return x


def write_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(jsafe(doc), fh, indent=1, sort_keys=True, allow_nan=False)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as fh: return json.load(fh)


# ------------------------------------------------------------------------------------------------ one run
_EQ = {}
def case_eq(case):
    """the case's equation with its reference installed from the job's reference cache (HOI_REF_DIR), cached per process.
    No reference file -> RuntimeError (the refs stage builds them; runs never build)."""
    cid = case['case_id']
    if cid not in _EQ:
        import hermes_cases as HC
        from HighOrderIntegration.benchmark import refcache as RC
        eq = HC.make_eq(case); m = RC.install(eq)
        if m is None: raise RuntimeError(f'{cid}: no reference file {RC.cache_path(eq)} (run the refs stage first)')
        def _no_build(T=None, rtol=1e-12, atol=1e-13, _eq=eq):
            key = ('ref', _eq.T if T is None else T, rtol)
            if key in _eq._cache: return _eq._cache[key]
            raise RuntimeError(f'{cid}: reference at T={T} rtol={rtol} not cached (runs never build)')
        eq.reference = _no_build
        _EQ[cid] = (eq, dict(ref_path=m.get('path'), ref_floor=m.get('floor'), ref_hash=m.get('hash'), ref_solver=m.get('solver_ref')))
    return _EQ[cid]


def errors(eq, u):
    from HighOrderIntegration.benchmark import protocols as PR
    if u is None or not np.all(np.isfinite(u)): return math.inf, math.inf
    ref = np.asarray(PR.error_ref(eq, eq.T), dtype=float); u = np.asarray(u, dtype=float)
    e2 = float(np.linalg.norm(u - ref) / max(np.linalg.norm(ref), 1e-300))
    ei = float(np.max(np.abs(u - ref)) / max(np.max(np.abs(ref)), 1e-300))
    if not math.isfinite(e2) or e2 > 10: return math.inf, math.inf
    return e2, ei


def _led_list(d):
    return sorted([[str(c), str(k), int(n)] for (c, k), n in d.items()])


def _one(case, scheme, Nt, trace=False):
    """one fresh run -> (record dict without wall protocol, wall seconds of advance alone)"""
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.benchmark import protocols as PR
    from HighOrderIntegration.benchmark import run_metrics as RM
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as EV
    import hermes_scheme as HS
    HS.register()
    eq, refp = case_eq(case)
    if int(Nt) < NMIN: raise ValueError(f'Nt = {Nt} below the ladder floor NMIN = {NMIN} (BDF4 / ramp starts cover the first steps): refused')
    s = REGISTRY[scheme](eq, backend=PR.BACKEND)
    probe = EV._attach_trace(s) if trace else None
    fail = ''; t0 = time.perf_counter()
    try:
        u = s.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START)
        if u is None: fail = 'advance returned None (non-finite or blow-up guard)'
    except Exception as e:
        u = None; s.c.nfail += 1; fail = f'{type(e).__name__}: {str(e)[:160]}'
    wall = time.perf_counter() - t0
    e2, ei = errors(eq, u); stable = math.isfinite(e2)
    c = s.c.as_dict(); cnt = {k: c[k] for k in type(s.c).FIELDS if k not in ('w_ft', 'cost_start')}
    rs = getattr(s, '_rs', None)
    rej = bool(cnt.get('nsubfb', 0) > 0.5 * max(cnt.get('nsteps', 0), 1))      # evaluate's rejected_regime
    status = ('rejected_regime' if rej else 'ok') if stable else ('failed' if fail else 'unstable')
    span = int(Nt) - int(cnt.get('nsteps', 0)) if stable else None      # steps of [0, T] covered by the start (HERMES 2, one-step 1, BDF4 3 exact)
    rec = dict(scheme=scheme, Nt=int(Nt), dt=float(eq.T) / Nt, T=float(eq.T), err_T_rel_l2=e2, err_T_rel_linf=ei, stable=stable,
               start_span_steps=span, start_fraction=(span / int(Nt) if span is not None else None),
               rejected_regime=rej, status=status, fail=fail, counters=cnt,
               ledger=_led_list(s.c.led.counts), ledger_start=_led_list(s.c.led_start or {}),
               bk_kinds=_led_list(s.c.led.bk_kinds), backend=s.lin.name, node=socket.gethostname(), **refp)
    try: rec['run_metrics'] = RM.fields(s)
    except Exception as e: rec['run_metrics'] = dict(error=f'{type(e).__name__}: {e}')
    if rs is not None: rec['nnewton_start'] = rs.nnewton_start
    if scheme == HS.SCHEME_NAME:
        rec.update(rules_tag=getattr(s, 'rules_tag', None), scheme_rules=getattr(s, 'rules_v', None), fallback_schedule=s.fallback_schedule,
                   max_halving_depth_start=s.max_depth_start, max_halving_depth_fallback=s.max_depth_fallback,
                   bk_kinds_start=_led_list(s.bk_kinds_start or {}))
    if probe is not None:
        af = EV.attribution_fields(c, probe)
        rec.update(q_map=af.get('q_map'), q_iter=af.get('q_iter'), q_attempts=af.get('q_attempts'), passes_per_step_eval=af.get('passes_per_step'))
    return rec, wall


def _same(a, b):
    return (a['counters'] == b['counters'] and a['ledger'] == b['ledger'] and a['bk_kinds'] == b['bk_kinds']
            and (a['err_T_rel_l2'] == b['err_T_rel_l2'] or (not math.isfinite(a['err_T_rel_l2']) and not math.isfinite(b['err_T_rel_l2']))))


def run_record(case, scheme, Nt, kind='timed', run_wall_cap_s=3600.0, repeats=WALL_REPEATS):
    """kind 'timed': warm-up (traced) + `repeats` timed runs, wall = median; 'probe': one run"""
    if kind == 'probe':
        rec, w = _one(case, scheme, Nt, trace=False)
        rec.update(kind='probe', wall_single=w, wall_s=None, wall_rule='single_probe_not_a_wall', wall_reps=[], wall_warmup=None)
        return rec
    rec0, w0 = _one(case, scheme, Nt, trace=True)
    if w0 > run_wall_cap_s:
        rec0.update(kind='timed', wall_s=None, wall_rule='warmup_only_over_cap (no timed repeat: wall_s null, wall_warmup kept)', wall_reps=[],
                    wall_warmup=w0, repeats_identical=None)
        return rec0
    reps = [_one(case, scheme, Nt, trace=False) for _ in range(max(int(repeats), 1))]
    walls = [w for _, w in reps]; order = sorted(range(len(walls)), key=lambda i: walls[i]); med = order[len(order) // 2]
    rec = reps[med][0]
    for k in ('q_map', 'q_iter', 'q_attempts', 'passes_per_step_eval'):
        if k in rec0: rec[k] = rec0[k]
    ident = all(_same(rec0, r) for r, _ in reps)
    rec.update(kind='timed', wall_s=walls[med], wall_rule=f'warmup{WALL_WARMUP}_median{len(walls)} (one single-threaded run among the job\'s concurrent workers)', wall_reps=walls, wall_warmup=w0,
               repeats_identical=ident)
    if not ident: rec['fail'] = (rec['fail'] + '; ' if rec['fail'] else '') + 'counts / ledger / error differ between the warm-up and the timed repeats'
    return rec


# ------------------------------------------------------------------------------------------------ run store (resumable)
def run_path(root, case_id, scheme, Nt):
    return os.path.join(root, 'runs', case_id, scheme.replace('/', '_'), f'Nt{int(Nt):08d}.json')


class Store:
    """the run files of one (case, scheme): load / get-or-run; a probe is upgraded to timed when needed (same counts checked)"""
    def __init__(self, root, case, scheme, run_wall_cap_s=3600.0, deadline=None, log=print):
        self.root, self.case, self.scheme, self.cap, self.deadline, self.log = root, case, scheme, run_wall_cap_s, deadline, log
        self.recs = {}
        d = os.path.dirname(run_path(root, case['case_id'], scheme, 1))
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.startswith('Nt') and fn.endswith('.json'):
                    r = read_json(os.path.join(d, fn)); self.recs[int(r['Nt'])] = r
    def _check_deadline(self):
        if self.deadline is not None and time.time() > self.deadline: raise DeadlineReached(f'deadline reached before {self.case["case_id"]} {self.scheme}')
    def get(self, Nt, kind='probe'):
        r = self.recs.get(int(Nt))
        if r is not None and (kind == 'probe' or r.get('kind') == 'timed'): return r
        self._check_deadline()
        new = run_record(self.case, self.scheme, int(Nt), kind=kind, run_wall_cap_s=self.cap)
        if r is not None:                 # probe -> timed upgrade: the probe must be the same run
            new['probe_consistent'] = bool(r['counters'] == new['counters'] and r['ledger'] == new['ledger'])
            new['wall_single_probe'] = r.get('wall_single')
            if not new['probe_consistent']: new['fail'] = (new['fail'] + '; ' if new['fail'] else '') + 'timed run differs from its earlier probe (counts / ledger)'
        self.log(f"  {self.case['case_id']:40s} {self.scheme:8s} Nt={int(Nt):8d} {kind:5s} err_l2={_f(new['err_T_rel_l2'])} "
                 f"status={new['status']} wall={_f(new.get('wall_s') if kind == 'timed' else new.get('wall_single'))}")
        write_json(run_path(self.root, self.case['case_id'], self.scheme, Nt), new); self.recs[int(Nt)] = jsafe_back(new)
        return self.recs[int(Nt)]


class DeadlineReached(RuntimeError): pass


def _f(x):
    try: return f'{float(x):.3e}'
    except (TypeError, ValueError): return 'null'


def jsafe_back(r):
    """the record as it reads back from disk (None for inf / NaN), so in-memory and resumed records are the same"""
    return json.loads(json.dumps(jsafe(r), allow_nan=False))


def err_of(r, norm):
    v = r.get('err_T_rel_l2' if norm == 'l2' else 'err_T_rel_linf')
    return math.inf if v is None else float(v)


def meets(r, e, norm):
    """a comparator run meets e: stable, not rejected regime, error <= e"""
    return bool(r.get('stable')) and not r.get('rejected_regime') and err_of(r, norm) <= e


# ------------------------------------------------------------------------------------------------ the exact search (pure)
def exact_nstar(get, known, e, norm, nmax, bisect_max=BISECT_MAX, guided=True):
    """N* = smallest whole N with meets(get(N), e); bracket from the measured runs `known` {N: rec} (the doubling ladder).
    get(N) measures (and returns) a probe. The probe POSITION may be guessed from the log-log line through the bracket ends
    (guided; as the 3-D job: a guess never enters a result, only measured runs decide); a guided step that does not halve the
    bracket is followed by a bisection step, so the search ends in <= ~2 log2(bracket) probes. Returns dict(status, N_star,
    N_star_minus_1, probes, flags); status 'exact' (N* meets, N* - 1 measured and misses), 'not_reached', 'bisect_guard'."""
    ok = [N for N in sorted(known) if meets(known[N], e, norm)]
    if not ok: return dict(status='not_reached', N_star=None, N_star_minus_1=None, probes=0, flags=[])
    hi = ok[0]; below = [N for N in known if N < hi]
    if not below:      # the ladder floor already meets: no run below NMIN is made (BDF4 exact start, ramp-only runs)
        return dict(status='meets_at_ladder_floor', N_star=hi, N_star_minus_1=None, probes=0,
                    flags=[f'N = {hi} (the ladder floor NMIN = {NMIN}) already meets the error; N* <= {hi}, nothing below is run'])
    lo = max(below)
    probes = 0; force_bisect = False
    while hi - lo > 1:
        if probes >= bisect_max: return dict(status='bisect_guard', N_star=None, N_star_minus_1=None, probes=probes, flags=['bisection guard hit'])
        mid = None; w0 = hi - lo; guided_step = False
        if guided and not force_bisect and lo >= 1:
            elo, ehi = err_of(known[lo], norm), err_of(known[hi], norm)
            if math.isfinite(elo) and elo > e and 0.0 < ehi <= e and known[lo].get('stable'):
                t = (math.log(elo) - math.log(e)) / max(math.log(elo) - math.log(ehi), 1e-300)
                g = math.exp(math.log(lo) + t * (math.log(hi) - math.log(lo)))
                mid = min(max(int(math.ceil(g)), lo + 1), hi - 1); guided_step = True
        if mid is None: mid = (lo + hi) // 2
        r = known.get(mid) or get(mid); known[mid] = r; probes += 1
        if meets(r, e, norm): hi = mid
        else: lo = mid
        force_bisect = guided_step and (hi - lo) > w0 // 2
    flags = []
    if hi - 2 >= NMIN:
        try:
            r2 = known.get(hi - 2) or get(hi - 2); known[hi - 2] = r2
            if meets(r2, e, norm): flags.append(f'nonmonotone: N*-2 = {hi - 2} meets the error')
        except DeadlineReached: flags.append('N*-2 monotonicity probe not run (deadline / unit budget)')
    above_bad = [N for N in sorted(known) if N > hi and known[N].get('stable') and not meets(known[N], e, norm)]
    if above_bad: flags.append(f'nonmonotone: stable N > N* missing the error: {above_bad[:6]}')
    return dict(status='exact', N_star=hi, N_star_minus_1=(lo if lo >= 1 else None), probes=probes, flags=flags)


def stability_limit(get, known, nmax, bisect_max=BISECT_MAX):
    """(N_min_stable or None, flags): the smallest whole N with a stable run, by bisection between the largest unstable measured N
    below the smallest stable measured N (protocols.stability_limit, here to the integer)"""
    st = [N for N in sorted(known) if known[N].get('stable')]
    if not st: return None, ['no stable run up to the cap']
    hi = st[0]; below = [N for N in known if N < hi]
    if not below: return hi, [f'stable at the ladder floor N = {hi}: N_min <= {hi} (h_rk3 is a lower bound)']
    lo = max(below); k = 0
    while hi - lo > 1 and k < bisect_max:
        mid = (lo + hi) // 2; r = get(mid); known[mid] = r; k += 1
        if r.get('stable'): hi = mid
        else: lo = mid
    flags = [] if hi - lo <= 1 else ['bisection guard hit']
    if any(not known[N].get('stable') for N in known if N > hi): flags.append('unstable run above the stability limit (non-monotone)')
    return hi, flags


# ------------------------------------------------------------------------------------------------ the units
def hermes_unit(root, case, run_wall_cap_s, deadline, log=print):
    import hermes_scheme as HS
    st = Store(root, case, HS.SCHEME_NAME, run_wall_cap_s, deadline, log)
    for Nt in case['ladder']: st.get(Nt, kind='timed')
    return dict(case_id=case['case_id'], scheme=HS.SCHEME_NAME, n=len(st.recs))


def hermes_targets(root, case):
    """{norm: [(Nt_H, e)]} of the case's finite HERMES errors (every stable HERMES rung, the rejected regime included)"""
    import hermes_scheme as HS
    st = Store(root, case, HS.SCHEME_NAME, log=lambda *a, **k: None)
    out = {'l2': [], 'linf': []}
    for Nt, r in sorted(st.recs.items()):
        for norm in out:
            e = err_of(r, norm)
            if r.get('stable') and math.isfinite(e): out[norm].append((Nt, e))
    return out, sorted(st.recs)


def comparator_unit(root, case, scheme, run_wall_cap_s, deadline, log=print, unit_budget_h=None):
    """the comparator's doubling ladder (one run per rung) from NMIN until it meets the smallest HERMES error in both norms (or FLOOR
    when HERMES has none), its error stagnates (two stable rungs in a row each decreasing the l2 error by less than STAG_FACTOR),
    the cap, a run over the wall cap, or the unit budget; then the exact N* of every HERMES rung in both norms, N* and N* - 1 TIMED
    (1 warm-up + median of 3); SSPRK3 also the integer stability limit (h_RK3). Writes search/<case>/<scheme>.json."""
    unit_budget_h = UNIT_BUDGET_H if unit_budget_h is None else unit_budget_h
    tg, hn = hermes_targets(root, case)
    if set(hn) != set(case['ladder']): raise RuntimeError(f"{case['case_id']}: HERMES ladder incomplete ({sorted(set(case['ladder']) - set(hn))} missing): run the hermes stage first")
    bp = os.path.join(root, 'search', case['case_id'], f'{scheme}.budget.json')
    used = float(read_json(bp).get('used_s', 0.0)) if os.path.isfile(bp) else 0.0      # cumulative over resubmits
    t_start = time.time(); t_unit = t_start + max(3600.0 * unit_budget_h - used, 0.0)
    dl = min(deadline, t_unit) if deadline is not None else t_unit
    try: return _comparator_unit(root, case, scheme, run_wall_cap_s, deadline, dl, log, unit_budget_h, tg)
    finally: write_json(bp, dict(used_s=used + time.time() - t_start))


def _wall_seen(r):
    return max(float(r.get(k) or 0.0) for k in ('wall_single', 'wall_single_probe', 'wall_warmup'))


def _comparator_unit(root, case, scheme, run_wall_cap_s, deadline, dl, log, unit_budget_h, tg):
    st = Store(root, case, scheme, run_wall_cap_s, dl, log); nmax = nmax_for(scheme)
    job_over = lambda: deadline is not None and time.time() > deadline
    e_min = {n: (min(e for _, e in v) if v else FLOOR) for n, v in tg.items()}
    ladder = []; N = NMIN; stop = 'cap'; stag = 0; e_prev = None
    e_stag = max([e for _, e in tg['l2']] or [FLOOR])
    try:
        while N <= nmax:
            r = st.get(N, kind='probe'); ladder.append(N)
            if _wall_seen(r) > run_wall_cap_s: stop = f'run wall over the cap ({run_wall_cap_s:.0f} s) at N = {N}'; break
            if meets(r, e_min['l2'], 'l2') and meets(r, e_min['linf'], 'linf'): stop = 'met the smallest HERMES error in both norms'; break
            e2 = err_of(r, 'l2')
            if r.get('stable') and math.isfinite(e2) and e2 <= e_stag:      # stagnation counts only inside the HERMES error range
                if e_prev is not None and e2 > e_prev / STAG_FACTOR: stag += 1
                else: stag = 0
                e_prev = e2
                if stag >= 2: stop = f'error stagnated (two rungs in a row each < {STAG_FACTOR}x smaller) at N = {N}'; break
            N *= 2
    except DeadlineReached:
        if job_over(): raise
        stop = f'unit budget ({unit_budget_h} h) reached in the ladder'
    known = {k: v for k, v in st.recs.items()}
    get = lambda n: st.get(n, kind='probe')
    res = {'l2': {}, 'linf': {}}
    for norm in res:
        for NtH, e in tg[norm]:
            if not any(meets(known[k], e, norm) for k in known if k <= nmax):
                res[norm][str(NtH)] = dict(e_hermes=e, status='not_reached', N_star=None, N_star_minus_1=None, probes=0,
                                           flags=[f'comparator ladder stop: {stop}'])
                continue
            try:
                out = exact_nstar(get, known, e, norm, nmax); out['e_hermes'] = e
                if out['status'] in ('exact', 'meets_at_ladder_floor'):
                    for n in (out['N_star'], out['N_star_minus_1']):
                        if n is not None: known[n] = st.get(n, kind='timed')
                    out['err_N_star'] = err_of(known[out['N_star']], norm)
                    out['err_N_star_minus_1'] = err_of(known[out['N_star_minus_1']], norm) if out['N_star_minus_1'] else None
                    if not meets(known[out['N_star']], e, norm) or (out['N_star_minus_1'] and meets(known[out['N_star_minus_1']], e, norm)):
                        out['flags'].append('timed rerun disagrees with the probe (N* / N*-1 decision changed)')
            except DeadlineReached:
                if job_over(): raise
                out = dict(e_hermes=e, status='unit_budget', N_star=None, N_star_minus_1=None, probes=None, flags=[f'unit budget {unit_budget_h} h reached'])
            res[norm][str(NtH)] = out
    doc = dict(case_id=case['case_id'], scheme=scheme, ladder=ladder, ladder_stop=stop, nmax=nmax, e_min=e_min, search=res,
               unit_budget_h=unit_budget_h, run_wall_cap_s=run_wall_cap_s)
    if scheme == 'SSPRK3':
        try: nst, fl = stability_limit(get, known, nmax)
        except DeadlineReached:
            if job_over(): raise
            nst, fl = None, [f'unit budget {unit_budget_h} h reached']
        doc['h_rk3'] = dict(N_min_stable=nst, h_rk3=(float(case_eq(case)[0].T) / nst if nst else None), flags=fl,
                            definition='h_RK3 = T / N_min, N_min = the smallest whole step count with a stable SSPRK3 run (finite error <= 10 at T), '
                                       'integer bisection inside the doubling ladder; the 1-D protocol (ramp start, constant dt); null when SSPRK3 is '
                                       f'unstable up to its cap N = {nmax}')
    write_json(os.path.join(root, 'search', case['case_id'], f'{scheme}.json'), doc)
    return dict(case_id=case['case_id'], scheme=scheme, n=len(st.recs), stop=stop)


# ------------------------------------------------------------------------------------------------ pricing (from stored counts)
def _cnt(lst): return {(c, k): int(n) for c, k, n in lst}


def price_record(rec, prices):
    """the cost fields of one stored run under a price table {key: s}; KeyError naming the unpriced keys"""
    from HighOrderIntegration.benchmark import ledger as LG
    pf = float(prices['f'])
    tot = _cnt(rec['ledger']); s0 = _cnt(rec.get('ledger_start') or [])
    kept, fx, bk = LG.split_cost(tot); kept0, fx0, bk0 = LG.split_cost(s0)
    bkk = _cnt(rec.get('bk_kinds') or []); bkk0 = _cnt(rec.get('bk_kinds_start') or [])
    need = {k for (_, k) in list(kept) + list(bk)}
    miss = sorted(k for k in need if k not in prices)
    if miss: raise KeyError(f'unpriced keys {miss}')
    post = {}
    for ck, n in kept.items():
        d = n - kept0.get(ck, 0)
        if d < 0: raise ValueError(f'ledger after the start smaller than at the start for {ck}')
        if d: post[ck] = d
    comp_raw = {}
    for (c, k), n in post.items(): comp_raw[c] = comp_raw.get(c, 0.0) + n * float(prices[k]) / pf
    C_start = sum(n * float(prices[k]) for (c, k), n in kept0.items()) / pf
    est_c = 0.0; est_norm = 0.0; est_start = 0.0; est_start_norm = 0.0
    for (kind, k), n in bkk.items():
        if kind != 'est': continue
        n0 = bkk0.get((kind, k), 0); p = float(prices[k]) / pf
        if str(k).startswith('norm['): est_norm += (n - n0) * p; est_start_norm += n0 * p
        else: est_c += (n - n0) * p; est_start += n0 * p
    C_bk_total = sum(n * float(prices[k]) for (_, k), n in bk.items()) / pf
    comps = {}
    for c, v in comp_raw.items():
        cc = c if c in ALLOWED_COMPONENTS else 'main'
        comps[cc] = comps.get(cc, 0.0) + v
    if est_c: comps['est'] = comps.get('est', 0.0) + est_c
    cost = sum(comps.values())
    nf = sum(n for (c, k), n in tot.items() if k == 'f'); nf_post = sum(n for (c, k), n in post.items() if k == 'f')
    njv = sum(n for (c, k), n in tot.items() if k == 'jv')
    sv = lambda d, rc: sum(n for (c, k), n in d.items() if str(k).startswith(('gbtrs[', 'dense_solve[')) and str(k).endswith(f',{rc}]'))
    gr, gc, gr0, gc0 = sv(tot, 'r'), sv(tot, 'c'), sv(s0, 'r'), sv(s0, 'c')
    herm = rec.get('scheme') == 'HERMES'
    return dict(cost_feq=cost, cost_components_feq=comps, cost_components_raw_feq=comp_raw,
                cost_feq_with_start=cost + C_start + est_start, C_start_feq=C_start, C_est_start_feq=est_start,
                C_est_counted_feq=est_c, C_est_norms_excluded_feq=est_norm + est_start_norm,
                bookkeeping_excluded_feq=max(C_bk_total - est_c - est_start, 0.0) if C_bk_total else 0.0,
                C_bookkeeping_total_feq=C_bk_total,
                C_feat_excluded_feq=sum(n * float(prices.get(k, 0.0)) for (_, k), n in fx.items()) / pf,
                n_f_total=nf, n_f_after_start=nf_post, n_jv_total=njv,
                n_solve_real_total=gr, n_solve_complex_total=gc, n_solve_real_after_start=gr - gr0, n_solve_complex_after_start=gc - gc0,
                einv_actions_after_start=((gc - gc0) if herm else None), einv_actions_total=(gc if herm else None),
                einv_action_def='HERMES: one E^-1 action = 1 real + 1 complex shifted banded solve '
                '(partial fractions of the Pade (2,3) denominator; Counters.nS += 3 per action: 1 per real pole + 2 per complex pair); '
                'einv_actions = the complex solve count (gbtrs / dense_solve [..,c]; every HERMES E^-1 action has exactly one); comparators: null (solve counts only)',
                unit_prices_used={k: float(prices[k]) / pf for k in sorted(need)})


# ------------------------------------------------------------------------------------------------ the per-case JSON
def hermes_counts(rec):
    """the schema's required HERMES count names, from the raw counters + RunStats"""
    c = rec.get('counters', {}); rm = rec.get('run_metrics', {}) or {}
    ns = rec.get('nnewton_start')
    def i(v):
        try: return int(round(float(v)))
        except (TypeError, ValueError): return None
    out = dict(steps_main=i(c.get('nsteps')), passes_total=i(c.get('nnewton')),
                passes_start=i(ns) if ns is not None else i(c.get('nnewton')),     # no main step began (failed in the start): all passes are start passes
                substep_fallbacks=i(c.get('nsubfb')), pass_cap_rejects=i(rm.get('m_reject_pass_cap')), rate_gt1_rejects=i(rm.get('m_reject_rate_gt1')),
                slow_cap_rejects=i(rm.get('m_reject_slow_cap')), other_rejects=i(rm.get('m_reject_other')),
                max_halving_depth=max(i(rec.get('max_halving_depth_fallback')) or 0, 0), max_halving_depth_start=i(rec.get('max_halving_depth_start')),
                fallback_pieces_and_start_substeps=i(c.get('nrampsteps')), piece_rehalvings_incl_start=i(c.get('nstarthalve')),
                L_refreshes=i(c.get('nLrefresh')), first_step_estimates=i(c.get('nfirstest')))
    miss = [k for k in REQUIRED_HERMES_COUNTS if out.get(k) is None]
    if miss: raise ValueError(f"HERMES Nt={rec.get('Nt')}: required counts {miss} not formed (run_metrics: {rm.get('error', 'ok')})")
    return out


REQUIRED_HERMES_COUNTS = ('steps_main', 'passes_total', 'passes_start', 'substep_fallbacks', 'pass_cap_rejects')
