"""st3_post.py -- the tables of package v3, from the job's files only (no run); safe at any time. Writes <out>/tables/ and <out>/ANSWERS.md.
Reuses package v2's st1_post.py (shipped unchanged): recompute_C, Prices, cmp_rows (the six comparators, ETDRK4 run fresh), _write.

  all_runs_v3.csv              one row per run: HERM variant rows (member, rules, scheme label) + comparator rows; C recost, C
                               recomputed from n_k c_k / c_f, start work (the member's dt/8 start: C_start_dt8_recost), run kind
  herm_ladders_v3.csv          per (cell, variant): N, dt, errors, observed order, passes per step, fallbacks, end cause, run kind
  comparator_ladders_v3.csv    per (cell, comparator)
  equal_error_recost_v3.csv    per (cell, norm, target 1e-4 .. 1e-10): the cheapest C of every HERM variant and every comparator among
                               its ok runs with error <= target; best HERM variant, best comparator, ratio, winner
  slopes_v3.csv                SPEC_8 3 (Sanaa 29 Dec): a slope is fitted only over runs of one kind (every step a full step, or
                               pieces only; a run that mixes full and recomputed steps is left out), and a pair enters only if both
                               errors are >= 10 x the reference floor; least squares of log err vs log dt, >= 3 runs; both norms
  checks_v3.json               task counts, finiteness, C recomputed, gate verdict, end causes per variant
Estimate (preflight): see estimate()."""
import os, sys, csv, json, math, glob, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import st3_plan as P3   # noqa: E402
import st1_post as SP1  # noqa: E402

TARGETS = SP1.TARGETS
CASE_WORDS = SP1.CASE_WORDS
ORDER_KEYS = SP1.ORDER_KEYS
fnum, rj, short, keyof, Mof, _write = SP1.fnum, SP1.rj, SP1.short, SP1.keyof, SP1.Mof, SP1._write
FLOOR_FACTOR_SLOPE = 10.0


def herm_rows(out, T, prices, problems):
    rows = []
    for t in T:
        if t['kind'] != 'herm': continue
        e = rj(os.path.join(t['dir'], 'end.json'))
        if not e or not e.get('final'): continue
        r = e.get('run_row') or {}
        pr = prices.get(t['family'], t['M']); C2, nk, nk0 = (None, {}, {})
        try: C2, nk, nk0 = SP1.recompute_C(e.get('raw_ledger') or {}, pr[0])
        except Exception as ex: problems.append(f"{t['id']}: C recompute failed: {ex}")
        C = fnum(e.get('C_recost')); S = fnum(e.get('C_start_recost'))
        # run_row = hl_records.write_run's row: its key is 'passes_accepted_full' (the in-memory row's 'passes_accepted_full_steps'
        # is renamed there); v2's st1_post reads the in-memory name and counts 0 accepted full-step passes (29 Dec, INCIDENT_LOG)
        pa = sum(int(r.get(k) or 0) for k in ('passes_accepted_full', 'passes_rejected_attempts', 'passes_pieces'))
        if 'passes_accepted_full' not in r: problems.append(f"{t['id']}: run row has no passes_accepted_full")
        if r.get('passes_total') is not None and pa + int(r.get('passes_start') or 0) != int(r['passes_total']):
            problems.append(f"{t['id']}: passes after the start {pa} + start {r.get('passes_start')} != passes_total {r['passes_total']}")
        cs = int(r.get('counted_steps') or 0); st = e.get('s8_start') or {}
        rows.append(dict(source='package v3', cell=short(t['cell']), case=CASE_WORDS[keyof(t['cell'])], fam=keyof(t['cell']), M=int(t['M']),
                         scheme=t['scheme'], member=t['member'], rules=t['rules'], series=t.get('series'), rung=t.get('rung'), N=int(t['N']),
                         dt=fnum(r.get('dt')), status=r.get('status'), err_l2=fnum(r.get('err_T_rel_l2', r.get('err_rel_l2'))),
                         err_linf=fnum(r.get('err_T_rel_linf', r.get('err_rel_linf'))), ref_floor=fnum(r.get('reference_floor')),
                         C_recost=C, C_start_recost=S, C_recost_with_start=(C + S) if (C is not None and S is not None) else None,
                         C_start_dt8_recost=fnum(st.get('C_start_dt8_recost')), start_sub_steps=st.get('sub_steps'),
                         C_recomputed=C2, n_k=json.dumps(nk, sort_keys=True), n_k_start=json.dumps(nk0, sort_keys=True),
                         wall=fnum(e.get('wall_s')), wall_kind='single run (run_one wall incl. records), worker pool on the node',
                         counted_steps=cs, passes_after=pa, passes_per_step=(pa / cs if cs else None), fell_back=r.get('steps_fell_back'),
                         run_kind_steps=e.get('run_kind_steps'), exit_tests=r.get('exit_tests'), exit_rejects=r.get('exit_rejects'),
                         piece_exit_tests=e.get('piece_exit_tests'), piece_exit_rejects=e.get('piece_exit_rejects'),
                         end_cause=e.get('end_cause'), deepest=r.get('deepest_level'), node=e.get('node'), ref_sha=r.get('reference_sha256'),
                         table_sha=e.get('table_sha_recost'), notes='; '.join(e.get('checks_failed') or [])[:200]))
    return rows


def ok_row(r): return r['status'] in ('ok', 'completed') and r.get('err_l2') is not None


def slope_spec8(rows, norm='l2'):
    """SPEC_8 3: runs of ONE kind only (the caller passes one kind); log-log least squares over runs whose error is >= 10 x the
    reference floor (so every pair has both errors >= 10 x floor) and < 1e-2; >= 3 runs"""
    k = 'err_' + norm
    pts = sorted((math.log(r['dt']), math.log(r[k])) for r in rows if ok_row(r) and r.get(k) and r['dt']
                 and r[k] < 1e-2 and r[k] >= FLOOR_FACTOR_SLOPE * float(r.get('ref_floor') or 0.0))
    if len(pts) < 3: return None, len(pts)
    n = len(pts); mx = sum(x for x, _ in pts) / n; my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    return (sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx > 0 else None), n


def post(out, here=HERE):
    P3.P1._mods()
    plan = json.load(open(os.path.join(out, 'plan.json')))
    T = [json.load(open(os.path.join(out, 'tasks', tid, 'task.json'))) for tid in plan['tasks']]
    problems = []; prices = SP1.Prices(here)
    H = herm_rows(out, T, prices, problems); Cm = SP1.cmp_rows(out, T, prices, problems)
    for r in Cm: r['source'] = 'package v3'
    cells_in = {short(c['cell']) for c in plan['cells']}
    ALL = H + Cm
    cols_all = ['source', 'cell', 'case', 'fam', 'M', 'scheme', 'member', 'rules', 'series', 'rung', 'N', 'dt', 'status', 'err_l2', 'err_linf',
                'ref_floor', 'C_recost', 'C_start_recost', 'C_recost_with_start', 'C_start_dt8_recost', 'start_sub_steps', 'C_recomputed', 'n_k',
                'n_k_start', 'wall', 'wall_kind', 'counted_steps', 'passes_after', 'passes_per_step', 'fell_back', 'run_kind_steps', 'exit_tests',
                'exit_rejects', 'piece_exit_tests', 'piece_exit_rejects', 'end_cause', 'deepest', 'ladder_stop', 'node', 'ref_sha', 'table_sha', 'notes']
    td = os.path.join(out, 'tables')
    _write(os.path.join(td, 'all_runs_v3.csv'), cols_all, ALL)
    labels = sorted({r['scheme'] for r in H}, key=lambda s: (s != 'HERM31new', s))
    comps = list(plan['comparators'])

    def ladder(rows, key):
        L = []
        for (cell, sch) in sorted({(r['cell'], r[key]) for r in rows}):
            prev = None
            for r in sorted([r for r in rows if r['cell'] == cell and r[key] == sch], key=lambda r: r['N']):
                o = None
                if prev and ok_row(prev) and ok_row(r) and prev['err_l2'] > 0 and r['err_l2'] > 0:
                    o = math.log(prev['err_l2'] / r['err_l2']) / math.log(r['N'] / prev['N'])
                L.append(dict(r, order_l2_n=o)); prev = r
        return L
    _write(os.path.join(td, 'herm_ladders_v3.csv'), ['cell', 'scheme', 'member', 'rules', 'M', 'N', 'dt', 'err_l2', 'err_linf', 'order_l2_n', 'C_recost',
                                                     'passes_per_step', 'fell_back', 'run_kind_steps', 'exit_rejects', 'piece_exit_rejects',
                                                     'end_cause', 'status', 'wall', 'notes'], ladder(H, 'scheme'))
    _write(os.path.join(td, 'comparator_ladders_v3.csv'), ['cell', 'scheme', 'M', 'N', 'dt', 'status', 'err_l2', 'err_linf', 'order_l2_n', 'C_recost',
                                                           'rung', 'ref_floor', 'wall', 'ladder_stop', 'notes'], ladder(Cm, 'scheme'))

    def cheapest(rows, norm, tgt):
        m = [r for r in rows if ok_row(r) and r.get('err_' + norm) is not None and r['err_' + norm] <= tgt and r.get('C_recost') is not None]
        return min(m, key=lambda r: r['C_recost']) if m else None
    W = []
    for cell in sorted(cells_in, key=lambda c: (ORDER_KEYS.index(keyof(c)), Mof(c))):
        for norm in ('l2', 'linf'):
            for tgt in TARGETS:
                row = dict(cell=cell, case=CASE_WORDS[keyof(cell)], M=Mof(cell), norm=norm, target=tgt)
                bh = bc = None
                for s in labels + comps:
                    src = H if s in labels else Cm
                    b = cheapest([r for r in src if r['cell'] == cell and r['scheme'] == s], norm, tgt)
                    row[f'{s}_cost'] = b['C_recost'] if b else None; row[f'{s}_N'] = b['N'] if b else None
                    if b and s in labels and (bh is None or b['C_recost'] < bh[1]): bh = (s, b['C_recost'])
                    if b and s in comps and (bc is None or b['C_recost'] < bc[1]): bc = (s, b['C_recost'])
                h31 = row.get('HERM31new_cost')
                for s in labels + comps:
                    row[f'{s}_over_HERM31new'] = (row[f'{s}_cost'] / h31) if (row[f'{s}_cost'] is not None and h31) else None
                row.update(best_herm=bh[0] if bh else None, best_herm_cost=bh[1] if bh else None, best_cmp=bc[0] if bc else None,
                           best_cmp_cost=bc[1] if bc else None, best_cmp_over_best_herm=(bc[1] / bh[1]) if (bh and bc) else None,
                           winner=(bh[0] if bh[1] < bc[1] else bc[0]) if (bh and bc) else (bh[0] if bh else (bc[0] if bc else 'none reached')))
                W.append(row)
    wcols = ['cell', 'case', 'M', 'norm', 'target']
    for s in labels + comps: wcols += [f'{s}_cost', f'{s}_N', f'{s}_over_HERM31new']
    wcols += ['best_herm', 'best_herm_cost', 'best_cmp', 'best_cmp_cost', 'best_cmp_over_best_herm', 'winner']
    _write(os.path.join(td, 'equal_error_recost_v3.csv'), wcols, W)
    S = []
    for cell in sorted(cells_in, key=lambda c: (ORDER_KEYS.index(keyof(c)), Mof(c))):
        for s in labels + comps:
            g = [r for r in (H if s in labels else Cm) if r['cell'] == cell and r['scheme'] == s]
            if not g: continue
            kinds = {'full': [r for r in g if (r.get('run_kind_steps') or 'full') == 'full'],
                     'pieces': [r for r in g if r.get('run_kind_steps') == 'pieces']}
            nmixed = sum(1 for r in g if r.get('run_kind_steps') == 'mixed')
            for kind, gg in kinds.items():
                if not gg: continue
                for norm in ('l2', 'linf'):
                    sl, n = slope_spec8(gg, norm)
                    S.append(dict(cell=cell, case=CASE_WORDS[keyof(cell)], M=Mof(cell), scheme=s, run_kind=kind, norm=norm,
                                  order=P3.ORDERS.get(s.split('_')[0] if s != 'HERM31new' else 'HERM31'), slope=sl, runs_in_fit=n,
                                  runs_of_kind=len(gg), runs_mixed_left_out=nmixed,
                                  rule='SPEC_8 3: one run kind per fit; both errors of a pair >= 10 x floor; err < 1e-2; >= 3 runs'))
    _write(os.path.join(td, 'slopes_v3.csv'), ['cell', 'case', 'M', 'scheme', 'run_kind', 'norm', 'order', 'slope', 'runs_in_fit', 'runs_of_kind',
                                               'runs_mixed_left_out', 'rule'], S)
    checks = consistency(out, plan, T, H, Cm, problems)
    with open(os.path.join(td, 'checks_v3.json'), 'w') as fh: json.dump(checks, fh, indent=1, default=str)
    answers(out, W, labels, comps, checks)
    return checks


def consistency(out, plan, T, H, Cm, problems):
    c = dict(problems=problems); kinds = {}
    for t in T:
        e = rj(os.path.join(t['dir'], 'end.json')) or {}
        k = kinds.setdefault(t['kind'], dict(planned=0, end_json=0, final=0, ok=0))
        k['planned'] += 1; k['end_json'] += bool(e); k['final'] += bool(e.get('final')); k['ok'] += bool(e.get('ok'))
    c['task_counts'] = kinds
    g = rj(os.path.join(out, 'tasks', 'gate', 'end.json')) or {}
    c['gate'] = dict(verdict=g.get('verdict'), why=g.get('why'))
    bad = []
    for r in H + Cm:
        if not ok_row(r): continue
        for k in ('err_l2', 'err_linf', 'C_recost', 'wall', 'ref_floor'):
            if r.get(k) is None or not math.isfinite(float(r[k])): bad.append(f"{r['cell']} {r['scheme']} N {r['N']}: {k} not finite")
    c['nonfinite_count'] = len(bad); c['nonfinite'] = bad[:200]
    mism = []; mx = 0.0
    for r in H + Cm:
        a, b = r.get('C_recost'), r.get('C_recomputed')
        if a is None or b is None: continue
        d = abs(a - b) / max(abs(a), 1e-300); mx = max(mx, d)
        if d > 1e-9: mism.append(f"{r['cell']} {r['scheme']} N {r['N']}: C {a} vs recomputed {b}")
    c['C_recomputed_max_rel_diff'] = mx; c['C_recomputed_mismatches'] = mism[:200]
    ec = {}
    for r in H: ec.setdefault(r['scheme'], {}); ec[r['scheme']][str(r.get('end_cause'))] = ec[r['scheme']].get(str(r.get('end_cause')), 0) + 1
    c['herm_end_cause_counts_per_variant'] = ec
    rk = {}
    for r in H: rk.setdefault(r['scheme'], {}); rk[r['scheme']][str(r.get('run_kind_steps'))] = rk[r['scheme']].get(str(r.get('run_kind_steps')), 0) + 1
    c['herm_run_kind_counts_per_variant'] = rk
    c['rows'] = dict(herm=len(H), comparators=len(Cm))
    c['ok'] = not (problems or bad or mism) and c['gate']['verdict'] == 'PASS'
    return c


def answers(out, W, labels, comps, checks):
    f = lambda v: '' if v is None else f'{v:.3g}'      # noqa: E731
    L = ['# ANSWERS (package v3, one dimension): numbers only, from tables/equal_error_recost_v3.csv (recost basis, start-up excluded)', '',
         f"Gate: {checks['gate']['verdict']}. Consistency checks ok: {checks['ok']} (tables/checks_v3.json).", '',
         'Settings: tol 3e-10, tol_p 1e-7 in every HERM run, B = 19, exit rule ON, plain fixed point; members HERM(3,3), HERM(4,4), HERM(6,2), '
         'HERM(7,1) start from the new HERM(3,1) marched at dt/8 (start work, outside C).', '',
         '## Work relative to the new HERM(3,1) (RL) at eps_T = 1e-8 (relative l2), M = 1024', '',
         '| case | HERM(3,1) C | ' + ' | '.join(labels[1:] + comps) + ' |', '|---|---|' + '---|' * (len(labels) - 1 + len(comps))]
    for k in ORDER_KEYS:
        r = next((x for x in W if x['cell'] == f'{k}__M1024' and x['norm'] == 'l2' and x['target'] == 1e-8), None)
        if r: L.append(f"| {CASE_WORDS[k]} | {f(r.get('HERM31new_cost'))} | " + ' | '.join(f(r.get(f'{s}_over_HERM31new')) for s in labels[1:] + comps) + ' |')
    L += ['', '## Winner per cell (relative l2)', '']
    for x in W:
        if x['norm'] == 'l2': L.append(f"- {x['cell']} {x['target']:.0e}: {x['winner']} (best HERM {x['best_herm']}, best comparator {x['best_cmp']}, "
                                       f"best comparator / best HERM = {f(x['best_cmp_over_best_herm'])})")
    open(os.path.join(out, 'ANSWERS.md'), 'w').write('\n'.join(L) + '\n')


# ------------------------------------------------------------------------------------------------ estimate (preflight)
def _etd_cal(here):
    """ETDRK4 per-step wall on mseas per cell (median of wall / N over the final job's single probe runs) and the error at the
    largest HERM N (the final job's ETDRK4 run with the nearest N), from reused/final_job_rows.csv (mseas-measured)"""
    p = os.path.join(here, 'reused', 'final_job_rows.csv'); rate = {}; errs = {}
    for r in csv.DictReader(open(p, newline='')):
        if r['scheme'] != 'ETDRK4': continue
        c = short(r['cell']); N = int(float(r['N'])); w = fnum(r['wall']); e = fnum(r['err_l2'])
        if r.get('wall_kind') == 'single probe run' and w and N: rate.setdefault(c, []).append(w / N)
        if r['status'] == 'ok' and e is not None: errs.setdefault(c, []).append((N, e))
    return {c: statistics.median(v) for c, v in rate.items()}, errs


def estimate(T, here=HERE):
    """CPU time model (preflight; numbers for the report).
    HERM run of a variant = the final job's mean HERM wall per run of the cell (estimate_calibration.json herm_wall_s_per_run, mseas)
      x the laptop ratio (variant / new HERM(3,1), same case, M 256, the same N; reused/estimate_calibration_v3.json, measured by
      test_s8rp.py smoke + st3 calibration; a ratio not measured -> the largest measured ratio of that member).
    Comparators ARK4 / ARK5 / SBDF4 / SBDF5 / AdamsPade5 = package v2's model (ARK3 mseas per-step wall x laptop ratio; doublings
      predicted from the laptop error at the largest HERM N with the design order; failed calibration -> 3 doublings).
    ETDRK4 = the final job's mseas per-step wall of the cell (median wall / N, single probe runs), doublings from its error at the
      nearest N to the largest HERM N with order 4.
    'upper': every comparator unit doubles to N = 2^20 (each run capped at the 3600 s guard); HERM unchanged (no doubling).
    Gate = 1800 s."""
    import st1_plan as S1
    cal = json.load(open(os.path.join(here, 'reused', 'estimate_calibration.json')))
    p3 = os.path.join(here, 'reused', 'estimate_calibration_v3.json')
    cal3 = json.load(open(p3)) if os.path.isfile(p3) else dict(herm_ratio={})
    etd_rate, etd_err = _etd_cal(here)
    ok_ratio = {}
    for k, d in cal['ratio_to_ark3'].items():
        for s_, v in d.items():
            if cal['err_at_largest_herm_N'][k].get(s_) is not None: ok_ratio.setdefault(s_, []).append(v)
    hr_all = cal3.get('herm_ratio', {})
    def hratio(key, label):
        if label == 'HERM31new': return 1.0
        v = hr_all.get(key, {}).get(label)
        if v is not None: return float(v)
        mem = label.split('_')[0]; vals = [float(x) for d in hr_all.values() for l, x in d.items() if l.split('_')[0] == mem and x is not None]
        return max(vals) if vals else float('nan')
    out = {}
    for mode in ('likely', 'upper'):
        cpu = 0.0; runs = hr = cr = 0; disk = 0.0; longest = (0.0, ''); per = {}
        for t in T:
            cs = short(t['cell']) if t['kind'] != 'gate' else ''
            if t['kind'] == 'herm':
                w = cal['herm_wall_s_per_run'].get(cs, 30.0) * hratio(keyof(cs), t['scheme'])
                cpu += w; runs += 1; hr += 1; disk += 0.1e6 + 2e3 * int(t['N']); per[t['scheme']] = per.get(t['scheme'], 0.0) + w
            elif t['kind'] == 'cmp':
                k = keyof(cs); s_ = t['scheme']; Ns = list(t['herm_N']); dmax = int(math.log2(P3.NMAX / max(Ns)))
                if s_ == 'ETDRK4':
                    rate = etd_rate[cs]; ee = etd_err.get(cs, []); e = min(ee, key=lambda x: abs(x[0] - max(Ns)))[1] if ee else None
                else:
                    e = cal['err_at_largest_herm_N'][k].get(s_)
                    ratio = cal['ratio_to_ark3'][k][s_] if e is not None else statistics.median(ok_ratio[s_])
                    rate = cal['ark3_step_s_mseas'][cs] * ratio
                if t.get('no_doubling'): d = 0
                elif mode == 'upper': d = dmax
                elif e is None: d = min(3, dmax)
                else:
                    thr = S1.threshold(cal['ref_floor'].get(cs, 0.0))
                    d = 0 if e < thr else min(int(math.ceil(math.log2(e / thr) / P3.ORDERS[s_])), dmax)
                Nall = Ns + [max(Ns) * 2 ** i for i in range(1, d + 1)]
                w = sum(min(n * rate, P3.RUN_WALL_CAP_S) for n in Nall); cpu += w; runs += len(Nall); cr += len(Nall); disk += 6e3 * len(Nall)
                per[s_] = per.get(s_, 0.0) + w
                if w > longest[0]: longest = (w, f'{cs} {s_}')
            else: cpu += 1800.0
        out[mode] = dict(cpu_h=cpu / 3600.0, runs=runs, herm_runs=hr, cmp_runs=cr, disk_gb=disk / 1e9, longest_unit_h=longest[0] / 3600.0,
                         longest_unit=longest[1], cpu_h_per_scheme={k: v / 3600.0 for k, v in sorted(per.items())})
    r = dict(out['likely']); r['upper'] = out['upper']; r['herm_ratio_source'] = p3 if os.path.isfile(p3) else 'missing (ratios NaN)'
    return r
