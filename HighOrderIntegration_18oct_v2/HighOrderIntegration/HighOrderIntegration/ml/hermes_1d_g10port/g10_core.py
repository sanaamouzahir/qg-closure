"""g10_core.py -- the runs, the exact equal-error search over every arm, the identity probes and the pricing of the g10-port rerun.

Everything not written here is the rerun's (ml/hermes_1d_rerun/hermes_core.py, imported read only): the reference install
(case_eq), the errors at T, the wall protocol (1 warm-up + median of 3; the warm-up carries the q trace), the JSON helpers, the
exact integer search exact_nstar (N* and N* - 1 measured, never interpolated), stability_limit (h_RK3), price_record (counts x
prices / pi_f, start excluded with its own column, features and bookkeeping excluded, the estimates counted).

Run files: <work>/runs/<case_id>/<scheme dir>/Nt<8 digits>.json; scheme dir = HERMES__<arm> for an arm, the comparator name for
a comparator (the stored rerun runs are copied there by the seed stage, so the Store reuses them: a stored run is never redone).
Search files: <work>/search/<case_id>/<comparator>.json with search[arm][norm][Nt_arm]."""
import os, math, time, socket, json
import numpy as np
import hermes_core as CO
import g10_cases as GC
import g10_scheme as G

PRICE_ALIASES = {'f_fd': 'f', 'f_fd_base': 'f'}         # + fdnorm[n=..] -> norm[n=..]
SCHEMA = CO.SCHEMA
COST_CONVENTION = CO.COST_CONVENTION


def is_alias_key(k): return k in PRICE_ALIASES or str(k).startswith('fdnorm[')


def run_dir_scheme(scheme): return scheme if scheme in GC.COMPARATORS else GC.arm_dir(scheme)


def make_arm(eq, arm, backend):
    a = GC.ARMS[arm]
    return G.make(eq, g10=dict(a['g10']), backend=backend, **dict(a['opts']))


def _one_arm(case, arm, Nt, trace=False):
    """one fresh run of an arm -> (record, wall of advance); the record = hermes_core._one's HERMES record + the rule set, the
    switches, the g10 counts, the piece log and (traced run) the q of every main pass"""
    from HighOrderIntegration.benchmark import protocols as PR
    from HighOrderIntegration.benchmark import run_metrics as RM
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as EV
    eq, refp = CO.case_eq(case)
    if int(Nt) < CO.NMIN: raise ValueError(f'Nt = {Nt} below NMIN = {CO.NMIN}: refused')
    s = make_arm(eq, arm, PR.BACKEND)
    probe = EV._attach_trace(s) if trace else None
    fail = ''; t0 = time.perf_counter()
    try:
        u = s.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START)
        if u is None: fail = 'advance returned None (non-finite or blow-up guard)'
    except Exception as e:
        u = None; s.c.nfail += 1; fail = f'{type(e).__name__}: {str(e)[:160]}'
    wall = time.perf_counter() - t0
    e2, ei = CO.errors(eq, u); stable = math.isfinite(e2)
    c = s.c.as_dict(); cnt = {k: c[k] for k in type(s.c).FIELDS if k not in ('w_ft', 'cost_start')}
    rs = getattr(s, '_rs', None)
    rej = bool(cnt.get('nsubfb', 0) > 0.5 * max(cnt.get('nsteps', 0), 1))
    status = ('rejected_regime' if rej else 'ok') if stable else ('failed' if fail else 'unstable')
    span = int(Nt) - int(cnt.get('nsteps', 0)) if stable else None
    rec = dict(scheme='HERMES', arm=arm, arm_words=GC.ARMS[arm]['words'], Nt=int(Nt), dt=float(eq.T) / Nt, T=float(eq.T),
               err_T_rel_l2=e2, err_T_rel_linf=ei, stable=stable, start_span_steps=span,
               start_fraction=(span / int(Nt) if span is not None else None), rejected_regime=rej, status=status, fail=fail, counters=cnt,
               ledger=CO._led_list(s.c.led.counts), ledger_start=CO._led_list(s.c.led_start or {}), bk_kinds=CO._led_list(s.c.led.bk_kinds),
               backend=s.lin.name, node=socket.gethostname(), **refp)
    try: rec['run_metrics'] = RM.fields(s)
    except Exception as e: rec['run_metrics'] = dict(error=f'{type(e).__name__}: {e}')
    if rs is not None: rec['nnewton_start'] = rs.nnewton_start
    rec.update(rules_tag=getattr(s, 'rules_tag', None), scheme_rules=getattr(s, 'rules_v', None), rule_set=s.rule_set,
               switches=dict(s.g10), not_ported=dict(G.NOT_PORTED), fallback_schedule=s.fallback_schedule,
               max_halving_depth_start=s.max_depth_start, max_halving_depth_fallback=s.max_depth_fallback,
               bk_kinds_start=CO._led_list(s.bk_kinds_start or {}), g10_counts=dict(s.g10_counts),
               piece_log=[{k: v for k, v in p.items()} for p in s.piece_log], pass_net=s.opts.get('pass_net'),
               n_qnet_mismatch=getattr(s, 'n_qnet_mismatch', 0), n_rate_nonfinite=getattr(s, 'n_rate_nonfinite', 0))
    if probe is not None:
        af = EV.attribution_fields(c, probe)
        rec.update(q_map=af.get('q_map'), q_iter=af.get('q_iter'), q_attempts=af.get('q_attempts'), passes_per_step_eval=af.get('passes_per_step'))
        tr = probe.get('trace') or []; t0i = probe.get('tr0') or 0
        rec['q_per_pass_main'] = [[float(x[0]), int(x[1]), float(x[3]), float(x[4])] for x in tr[t0i:]]      # [t_n, pass k, rate, |D_k|]
        rec['q_per_pass_def'] = 'main-step passes after the start (rhem3 pass_trace): [t_n, k, rate (pass 0: min(1, carried rate)), |D_k|]; pieces: piece_log rates'
    return rec, wall


def run_record_arm(case, arm, Nt, kind='timed', run_wall_cap_s=3600.0, repeats=None):
    """hermes_core.run_record for an arm (same wall protocol)"""
    repeats = CO.WALL_REPEATS if repeats is None else repeats
    if kind == 'probe':
        rec, w = _one_arm(case, arm, Nt, trace=False)
        rec.update(kind='probe', wall_single=w, wall_s=None, wall_rule='single_probe_not_a_wall', wall_reps=[], wall_warmup=None)
        return rec
    rec0, w0 = _one_arm(case, arm, Nt, trace=True)
    if w0 > run_wall_cap_s:
        rec0.update(kind='timed', wall_s=None, wall_rule='warmup_only_over_cap (no timed repeat: wall_s null, wall_warmup kept)', wall_reps=[],
                    wall_warmup=w0, repeats_identical=None)
        return rec0
    reps = [_one_arm(case, arm, Nt, trace=False) for _ in range(max(int(repeats), 1))]
    walls = [w for _, w in reps]; order = sorted(range(len(walls)), key=lambda i: walls[i]); med = order[len(order) // 2]
    rec = reps[med][0]
    for k in ('q_map', 'q_iter', 'q_attempts', 'passes_per_step_eval', 'q_per_pass_main', 'q_per_pass_def'):
        if k in rec0: rec[k] = rec0[k]
    ident = all(CO._same(rec0, r) for r, _ in reps)
    rec.update(kind='timed', wall_s=walls[med], wall_rule=f'warmup{CO.WALL_WARMUP}_median{len(walls)} (one single-threaded run among the job\'s concurrent workers)',
               wall_reps=walls, wall_warmup=w0, repeats_identical=ident)
    if not ident: rec['fail'] = (rec['fail'] + '; ' if rec['fail'] else '') + 'counts / ledger / error differ between the warm-up and the timed repeats'
    return rec


class Store(CO.Store):
    """hermes_core.Store over the scheme dir of an arm or a comparator; arms run through run_record_arm"""
    def __init__(self, root, case, scheme, run_wall_cap_s=3600.0, deadline=None, log=print):
        self.root, self.case, self.scheme, self.cap, self.deadline, self.log = root, case, scheme, run_wall_cap_s, deadline, log
        self.sdir = run_dir_scheme(scheme); self.recs = {}
        d = os.path.dirname(CO.run_path(root, case['case_id'], self.sdir, 1))
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.startswith('Nt') and fn.endswith('.json'):
                    r = CO.read_json(os.path.join(d, fn)); self.recs[int(r['Nt'])] = r
    def get(self, Nt, kind='probe', need_linf=False):
        """the run at Nt; a stored job-1904010 row (row_probe: error L2 only, no ledger) serves only as an L2 probe: when the max
        norm or a timed run is needed it is rerun here and replaced (the row's L2 error kept beside the new one, record only)"""
        r = self.recs.get(int(Nt))
        row = r is not None and bool(r.get('row_probe'))
        if r is not None and not (row and (need_linf or kind == 'timed')) and (kind == 'probe' or r.get('kind') == 'timed'): return r
        if self.scheme == GC.STORED_ARM: raise RuntimeError(f"{self.case['case_id']}: stored arm run Nt={Nt} missing (never rerun)")
        self._check_deadline()
        if self.scheme in GC.COMPARATORS: new = CO.run_record(self.case, self.scheme, int(Nt), kind=kind, run_wall_cap_s=self.cap)
        else: new = run_record_arm(self.case, self.scheme, int(Nt), kind=kind, run_wall_cap_s=self.cap)
        if row:
            e0, e1 = r.get('err_T_rel_l2'), new.get('err_T_rel_l2')
            new['replaced_stored_row'] = dict(source_file=r.get('source_file'), err_l2_row=e0, err_l2_new=e1, stable_row=r.get('stable'),
                                              rel_diff=(abs(e1 - e0) / max(abs(e0), 1e-300) if (e0 is not None and e1 is not None and math.isfinite(e1)) else None))
        elif r is not None:
            new['probe_consistent'] = bool(r['counters'] == new['counters'] and r['ledger'] == new['ledger'])
            new['wall_single_probe'] = r.get('wall_single')
            if not new['probe_consistent']: new['fail'] = (new['fail'] + '; ' if new['fail'] else '') + 'timed run differs from its earlier probe (counts / ledger)'
        self.log(f"  {self.case['case_id']:36s} {self.scheme:20s} Nt={int(Nt):8d} {kind:5s} err_l2={CO._f(new['err_T_rel_l2'])} "
                 f"status={new['status']} wall={CO._f(new.get('wall_s') if kind == 'timed' else new.get('wall_single'))}")
        CO.write_json(CO.run_path(self.root, self.case['case_id'], self.sdir, Nt), new); self.recs[int(Nt)] = CO.jsafe_back(new)
        return self.recs[int(Nt)]


# ------------------------------------------------------------------------------------------------ units
def arm_unit(root, case, arm, run_wall_cap_s, deadline, log=print):
    st = Store(root, case, arm, run_wall_cap_s, deadline, log)
    for Nt in case['ladder']: st.get(Nt, kind='timed')
    return dict(case_id=case['case_id'], arm=arm, n=len(st.recs))


def identity_unit(root, case, log=print):
    """the tree check: plain Picard with every switch at its default (g7) at the smallest ladder rung (1) against the stored rerun
    run (counters, ledger, bookkeeping kinds, error at T, bit for bit), (2) against a fresh hermes_scheme.RHEM3Halves run in this
    process (every cell; the only check for the 8 new cells, which have no stored run). Writes identity/<case>.json; raises on a mismatch."""
    import hermes_scheme as HS
    from HighOrderIntegration.benchmark import protocols as PR
    Nt = int(min(case['ladder'])); out = dict(case_id=case['case_id'], Nt=Nt)
    eq, _ = CO.case_eq(case)
    def fresh(mk):
        s = mk(eq, backend=PR.BACKEND); u = None
        try: u = s.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START)
        except Exception as e: s.c.nfail += 1; u = None
        c = s.c.as_dict(); return dict(counters={k: c[k] for k in type(s.c).FIELDS if k not in ('w_ft', 'cost_start')},
                                       ledger=CO._led_list(s.c.led.counts), bk_kinds=CO._led_list(s.c.led.bk_kinds),
                                       err=CO.errors(eq, u), u=(None if u is None else np.asarray(u)))
    a = fresh(HS.make_hermes); b = fresh(lambda p, **k: G.make(p, g10={}, **k))
    same_u = (a['u'] is None and b['u'] is None) or (a['u'] is not None and b['u'] is not None and np.array_equal(a['u'], b['u']))
    out['fresh_vs_rhem3halves'] = bool(same_u and a['counters'] == b['counters'] and a['ledger'] == b['ledger'] and a['bk_kinds'] == b['bk_kinds'])
    sp = CO.run_path(root, case['case_id'], GC.arm_dir(GC.STORED_ARM), Nt)
    if os.path.isfile(sp):
        r = CO.read_json(sp); e2 = b['err'][0]
        out['stored_file'] = sp
        out['vs_stored'] = dict(counters=r['counters'] == b['counters'], ledger=r['ledger'] == [list(x) for x in b['ledger']],
                                bk_kinds=r['bk_kinds'] == [list(x) for x in b['bk_kinds']],
                                err_l2=(r['err_T_rel_l2'] == e2) or (r['err_T_rel_l2'] is None and not math.isfinite(e2)))
        out['stored_identical'] = all(out['vs_stored'].values())
    else: out['stored_identical'] = None; out['stored_file'] = None
    CO.write_json(os.path.join(root, 'identity', f"{case['case_id']}.json"), out)
    if not out['fresh_vs_rhem3halves'] or out['stored_identical'] is False:
        raise RuntimeError(f"identity FAILED for {case['case_id']} Nt={Nt}: {out}")
    return out


def arm_targets(root, case, arm):
    """{norm: [(Nt, e)]} of the arm's finite errors (every stable rung, the rejected regime included)"""
    st = Store(root, case, arm, log=lambda *a, **k: None)
    if not GC.ARMS[arm]['run'] or arm == GC.STORED_ARM: pass
    out = {'l2': [], 'linf': []}
    for Nt, r in sorted(st.recs.items()):
        for norm in out:
            e = CO.err_of(r, norm)
            if r.get('stable') and math.isfinite(e): out[norm].append((Nt, e))
    return out, sorted(st.recs)


def comparator_unit(root, case, scheme, run_wall_cap_s, deadline, log=print, unit_budget_h=None):
    """hermes_core.comparator_unit for every searched arm at once: the comparator's doubling ladder (stored runs reused) until it
    meets the smallest target of all arms in both norms (or stagnates / the cap / the budget), then the exact N* of every arm rung
    in both norms, N* and N* - 1 timed. Writes search/<case>/<scheme>.json."""
    unit_budget_h = CO.UNIT_BUDGET_H if unit_budget_h is None else unit_budget_h
    tg = {}
    for arm in case['search_arms']:
        t, hn = arm_targets(root, case, arm)
        if set(hn) != set(case['ladder']): raise RuntimeError(f"{case['case_id']}: arm {arm} ladder incomplete ({sorted(set(case['ladder']) - set(hn))} missing)")
        tg[arm] = t
    bp = os.path.join(root, 'search', case['case_id'], f'{scheme}.budget.json')
    used = float(CO.read_json(bp).get('used_s', 0.0)) if os.path.isfile(bp) else 0.0
    t_start = time.time(); t_unit = t_start + max(3600.0 * unit_budget_h - used, 0.0)
    dl = min(deadline, t_unit) if deadline is not None else t_unit
    try: return _comparator_unit(root, case, scheme, run_wall_cap_s, deadline, dl, log, unit_budget_h, tg)
    finally: CO.write_json(bp, dict(used_s=used + time.time() - t_start))


def _comparator_unit(root, case, scheme, run_wall_cap_s, deadline, dl, log, unit_budget_h, tg):
    st = Store(root, case, scheme, run_wall_cap_s, dl, log); nmax = CO.nmax_for(scheme)
    job_over = lambda: deadline is not None and time.time() > deadline
    allt = {n: [e for a in tg for _, e in tg[a][n]] for n in ('l2', 'linf')}
    e_min = {n: (min(v) if v else CO.FLOOR) for n, v in allt.items()}
    rowcheck = row_probe_check(st)
    ladder = []; N = CO.NMIN; stop = 'cap'; stag = 0; e_prev = None
    e_stag = max(allt['l2'] or [CO.FLOOR])
    try:
        while N <= nmax:
            r = st.get(N, kind='probe'); ladder.append(N)
            if CO._wall_seen(r) > run_wall_cap_s: stop = f'run wall over the cap ({run_wall_cap_s:.0f} s) at N = {N}'; break
            if CO.meets(r, e_min['l2'], 'l2') and CO.meets(st.get(N, kind='probe', need_linf=True), e_min['linf'], 'linf'): stop = 'met the smallest target error (all arms) in both norms'; break
            e2 = CO.err_of(r, 'l2')
            if r.get('stable') and math.isfinite(e2) and e2 <= e_stag:
                if e_prev is not None and e2 > e_prev / CO.STAG_FACTOR: stag += 1
                else: stag = 0
                e_prev = e2
                if stag >= 2: stop = f'error stagnated (two rungs in a row each < {CO.STAG_FACTOR}x smaller) at N = {N}'; break
            N *= 2
    except CO.DeadlineReached:
        if job_over(): raise
        stop = f'unit budget ({unit_budget_h} h) reached in the ladder'
    getn = {'l2': (lambda n: st.get(n, kind='probe')), 'linf': (lambda n: st.get(n, kind='probe', need_linf=True))}
    res = {a: {'l2': {}, 'linf': {}} for a in tg}
    for arm in tg:
        for norm in ('l2', 'linf'):
            get = getn[norm]
            for NtH, e in tg[arm][norm]:
                # the measured runs this norm may read: every run in L2; in the max norm only runs that carry it (rows: no)
                known = {k: v for k, v in st.recs.items() if norm == 'l2' or not v.get('row_probe')}
                if not any(CO.meets(known[k], e, norm) for k in known if k <= nmax):
                    res[arm][norm][str(NtH)] = dict(e_hermes=e, status='not_reached', N_star=None, N_star_minus_1=None, probes=0,
                                                    flags=[f'comparator ladder stop: {stop}'])
                    continue
                try:
                    out = CO.exact_nstar(get, known, e, norm, nmax); out['e_hermes'] = e
                    if out['status'] in ('exact', 'meets_at_ladder_floor'):
                        for n in (out['N_star'], out['N_star_minus_1']):
                            if n is not None: known[n] = st.get(n, kind='timed')
                        out['err_N_star'] = CO.err_of(known[out['N_star']], norm)
                        out['err_N_star_minus_1'] = CO.err_of(known[out['N_star_minus_1']], norm) if out['N_star_minus_1'] else None
                        if not CO.meets(known[out['N_star']], e, norm) or (out['N_star_minus_1'] and CO.meets(known[out['N_star_minus_1']], e, norm)):
                            out['flags'].append('timed rerun disagrees with the probe (N* / N*-1 decision changed)')
                except CO.DeadlineReached:
                    if job_over(): raise
                    out = dict(e_hermes=e, status='unit_budget', N_star=None, N_star_minus_1=None, probes=None, flags=[f'unit budget {unit_budget_h} h reached'])
                res[arm][norm][str(NtH)] = out
    doc = dict(stored_rows_check=rowcheck, n_row_probes_left=sum(1 for v in st.recs.values() if v.get('row_probe')),
               case_id=case['case_id'], scheme=scheme, arms=sorted(tg), ladder=ladder, ladder_stop=stop, nmax=nmax, e_min=e_min, search=res,
               unit_budget_h=unit_budget_h, run_wall_cap_s=run_wall_cap_s)
    if scheme == 'SSPRK3':
        try: nst, fl = CO.stability_limit(getn['l2'], dict(st.recs), nmax)
        except CO.DeadlineReached:
            if job_over(): raise
            nst, fl = None, [f'unit budget {unit_budget_h} h reached']
        doc['h_rk3'] = dict(N_min_stable=nst, h_rk3=(float(CO.case_eq(case)[0].T) / nst if nst else None), flags=fl,
                            definition='h_RK3 = T / N_min, N_min = the smallest whole step count with a stable SSPRK3 run (as job 1904765)')
    CO.write_json(os.path.join(root, 'search', case['case_id'], f'{scheme}.json'), doc)
    return dict(case_id=case['case_id'], scheme=scheme, n=len(st.recs), stop=stop)


ROW_CHECK_RTOL = 1e-6        # the job-1904010 rows: the rerun of the smallest stored row must reproduce its L2 error to this


def row_probe_check(st):
    """the compatibility check of the stored job-1904010 rows of one (cell, comparator): their reference hash was checked at import
    (seed); here the smallest finite stored row is rerun on this node and must reproduce the row's L2 error (rel <= 1e-6) and its
    stability flag; else every remaining row of the unit is set aside (file renamed *.rowrejected) and the search runs fresh"""
    rows = sorted(N for N, v in st.recs.items() if v.get('row_probe'))
    if not rows: return None
    fin = [N for N in rows if st.recs[N].get('stable') and st.recs[N].get('err_T_rel_l2') is not None]
    N = (fin or rows)[0]; r0 = st.recs[N]
    new = st.get(N, kind='probe', need_linf=True); info = new.get('replaced_stored_row') or {}
    ok = bool(new.get('stable') == r0.get('stable') and (info.get('rel_diff') is None and not new.get('stable') or
                                                        (info.get('rel_diff') is not None and info['rel_diff'] <= ROW_CHECK_RTOL)))
    out = dict(N=N, ok=ok, rel_diff=info.get('rel_diff'), n_rows=len(rows), rtol=ROW_CHECK_RTOL)
    if not ok:
        for M_ in rows:
            if M_ == N or not st.recs.get(M_, {}).get('row_probe'): continue
            p = CO.run_path(st.root, st.case['case_id'], st.sdir, M_)
            if os.path.isfile(p): os.replace(p, p + '.rowrejected')
            del st.recs[M_]
        st.log(f"  {st.case['case_id']} {st.scheme}: stored rows REJECTED (rerun of N={N} differs: {info}); the search runs fresh")
    return out


# ------------------------------------------------------------------------------------------------ pricing
def priced_table(prices, rec, family, M, price_dir, models_dir=None):
    """the price table of one run: the (family, M) table + the FD aliases (f_fd, f_fd_base = f; fdnorm[n=..] = norm[n=..]) + the
    nets at their arithmetic price (benchmark/group.nn_arith_overrides, the hermes_1d_v1 convention)"""
    from HighOrderIntegration.benchmark import group as BG
    pz = dict(prices)
    keys = {k for _, k, _ in (rec.get('ledger') or [])} | {k for _, k, _ in (rec.get('bk_kinds') or [])}
    for k in keys:
        if k in PRICE_ALIASES: pz[k] = float(prices[PRICE_ALIASES[k]])
        elif str(k).startswith('fdnorm['): pz[k] = float(prices['norm[' + str(k)[len('fdnorm['):]])
    kept = {(c, k): n for c, k, n in (rec.get('ledger') or []) if c not in ('feat', 'bk')}
    ov, prov = BG.nn_arith_overrides(kept, price_dir, BG.price_table_name(family), M, models_dir=models_dir)
    pz.update(ov)
    return pz, prov


def price_arm_record(rec, prices, family, M, price_dir, models_dir=None):
    pz, prov = priced_table(prices, rec, family, M, price_dir, models_dir)
    out = CO.price_record(rec, pz)
    out['nn_arith'] = prov or None
    nfd = sum(n for _, k, n in (rec.get('ledger') or []) if k in ('f_fd', 'f_fd_base'))
    out['n_f_fd_total'] = int(nfd)
    out['n_Jf_fd_total'] = int(sum(n for _, k, n in (rec.get('ledger') or []) if k == 'f_fd'))
    return out
