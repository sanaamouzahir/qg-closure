"""ts_post.py -- post-processing of the theory-check sweep (spec Part A, A3-A5). Reads only the run folder (plan.json, tasks/*/task.json,
end.json and the per-run records written by hl_records.write_run) and, read only, the Part I job's all_runs.csv for the paper-case
comparison. Writes into <out>/tables/:
  sweep_runs.csv       one row per planned run (A3)
  threshold.csv        per (u0, kappa0, amp, M, exit): largest number with no fallback, smallest with a fallback, median ratio at both (A5.1)
  rate_vs_number.csv   per run: number, dt rho(L), dt rho(J - L), passes per step, the contraction-ratio numbers (A5.2)
  identity_exit_off.csv  A4: exit-off run vs its exit-on twin, records compared up to the twin's first exit reject
  paper_case.csv       A4: first fallback of the pair (u0 2, kappa0 0.15, amp 0.5 u0) vs the paper case (Part I job)
  checks.json          A4 results + problems found while assembling
  ANSWERS.md           draft: numbers only, no interpretation (A5.3)
  python -s ts_post.py --out <run folder> [--paper-csv <Part I tables/all_runs.csv>]

Contraction ratio (A3): from passes.csv. A full-step attempt = the consecutive kind 'full' rows of one step from k = 0; a piece
attempt = the rows of one piece_id. Ratio of an attempt = d_norm(last pass) / d_norm(previous pass) (attempts with >= 2 passes);
median, 90th percentile (numpy linear) and maximum over the run's attempts, full steps and pieces separately.
Number = dt u_max^2 / kappa0: 'number' = the spec value (target), 'number_actual' = with the run's dt = T_f / N.
Fallback (threshold.csv) = steps_fell_back > 0 in a completed run; runs not run (N < 4) and failed runs are left out and counted."""
import os, sys, csv, json, math, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
NAN = float('nan')


def fnum(v):
    try:
        x = float(v); return x
    except (TypeError, ValueError): return NAN


def fin(x): return isinstance(x, float) and math.isfinite(x)


def read_csv(p):
    if not os.path.isfile(p): return None
    with open(p, newline='') as fh: return list(csv.DictReader(fh))


def write_csv(p, cols, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(cols)
        for r in rows: w.writerow(['' if r.get(c) is None or (isinstance(r.get(c), float) and math.isnan(r.get(c))) else
                                   (repr(r[c]) if isinstance(r[c], float) else r[c]) for c in cols])


def pct(v, q):
    import numpy as np
    return float(np.percentile(np.asarray(v, dtype=float), q)) if v else NAN


# ------------------------------------------------------------------------------------------------ contraction ratios
def attempts_of(passes):
    """(full attempts, piece attempts): lists of d_norm lists, in record order"""
    full, piece = [], {}; order = []; cur = None; cur_step = None
    for r in passes:
        if r['kind'] == 'full':
            if cur is None or r['k'] == '0' or r['step'] != cur_step:
                cur = []; full.append(cur); cur_step = r['step']
            cur.append(fnum(r['d_norm']))
        else:
            cur = None
            if r['kind'] == 'piece':
                if r['piece_id'] not in piece: piece[r['piece_id']] = []; order.append(r['piece_id'])
                piece[r['piece_id']].append(fnum(r['d_norm']))
    return full, [piece[k] for k in order]


def ratios(atts):
    out = []
    for d in atts:
        if len(d) >= 2 and fin(d[-1]) and fin(d[-2]) and d[-2] > 0: out.append(d[-1] / d[-2])
    return out


def contraction(passes_csv):
    rows = read_csv(passes_csv)
    if rows is None: return {}
    fa, pa = attempts_of(rows); qf, qp = ratios(fa), ratios(pa)
    return dict(q_full_median=pct(qf, 50), q_full_p90=pct(qf, 90), q_full_max=(max(qf) if qf else NAN), n_full_attempts=len(fa),
                n_full_attempts_ge2=len(qf), q_piece_median=pct(qp, 50), q_piece_p90=pct(qp, 90), q_piece_max=(max(qp) if qp else NAN),
                n_piece_attempts=len(pa), n_piece_attempts_ge2=len(qp))


# ------------------------------------------------------------------------------------------------ A4: exit-off vs exit-on twin
PASS_SKIP = ('run', 'exit_T', 'exit_j', 'exit_k_plus_j')


def identity_prefix(on_dir, off_dir):
    """compare the records of the exit-off run with its exit-on twin up to (and including) the twin's first exit-rule reject:
    start.csv all rows; passes.csv rows 0..i* (every column but run / exit_*; at row i* also not decision / L_reformed);
    steps.csv the steps before the reject step. Values are the written repr strings, so equality is bit equality."""
    pon, poff = read_csv(os.path.join(on_dir, 'passes.csv')), read_csv(os.path.join(off_dir, 'passes.csv'))
    if pon is None or poff is None: return dict(result='MISSING', detail='passes.csv missing')
    i_star = next((i for i, r in enumerate(pon) if r['decision'] == 'reject:exit_rule'), None)
    if i_star is None: return dict(result='NO_EXIT_REJECT', detail='the exit-on run has no exit-rule reject')
    rs = pon[i_star]
    if len(poff) <= i_star: return dict(result='FAIL', detail=f'exit-off run has {len(poff)} pass rows < {i_star + 1}', first_reject_step=rs['step'], first_reject_k=rs['k'])
    for i in range(i_star + 1):
        a, b = pon[i], poff[i]
        skip = PASS_SKIP + (('decision', 'L_reformed') if i == i_star else ())
        for c in a:
            if c in skip: continue
            if a[c] != b.get(c):
                return dict(result='FAIL', detail=f'passes.csv row {i} column {c}: {a[c]!r} vs {b.get(c)!r}', first_reject_step=rs['step'],
                            first_reject_k=rs['k'], pass_rows_compared=i_star + 1)
    if poff[i_star]['decision'] == 'reject:exit_rule': return dict(result='FAIL', detail='exit-off run rejected by the exit rule')
    son, soff = read_csv(os.path.join(on_dir, 'start.csv')) or [], read_csv(os.path.join(off_dir, 'start.csv')) or []
    if [{k: v for k, v in r.items() if k != 'run'} for r in son] != [{k: v for k, v in r.items() if k != 'run'} for r in soff]:
        return dict(result='FAIL', detail='start.csv differs')
    ston = [r for r in (read_csv(os.path.join(on_dir, 'steps.csv')) or []) if rs['step'] != '' and int(r['step']) < int(rs['step'])]
    stoff = [r for r in (read_csv(os.path.join(off_dir, 'steps.csv')) or []) if rs['step'] != '' and int(r['step']) < int(rs['step'])]
    if [{k: v for k, v in r.items() if k != 'run'} for r in ston] != [{k: v for k, v in r.items() if k != 'run'} for r in stoff]:
        return dict(result='FAIL', detail='steps.csv differs before the reject step')
    return dict(result='PASS', detail='', first_reject_step=rs['step'], first_reject_k=rs['k'], pass_rows_compared=i_star + 1,
                start_rows_compared=len(son), step_rows_compared=len(ston))


# ------------------------------------------------------------------------------------------------ assembly
RUN_COLS = ['u0', 'kappa0', 'amp_factor', 'amp', 'u_max', 'M', 'T_f', 'number', 'number_index', 'number_actual', 'N', 'dt', 'dt_target',
            'exit', 'status', 'duplicate_of_number',
            'spectral_radius_L_t0', 'spectral_radius_remainder_t0', 'max_advective_speed_t0',
            'spectral_radius_L_Tf', 'spectral_radius_remainder_Tf', 'max_advective_speed_Tf',
            'err_rel_l2', 'err_rel_linf', 'reference_floor',
            'passes_per_step', 'passes_after', 'counted_steps', 'passes_total', 'passes_start', 'full_steps_kept', 'steps_fell_back',
            'exit_tests', 'exit_rejects', 'rejects_exit_rule', 'rejects_rate', 'rejects_pass_cap', 'rejects_nonfinite', 'rejects_other',
            'deepest_level', 'passes_pieces', 'max_passes_full_attempt',
            'C_recost', 'C_start_recost', 'C_recost_with_start',
            'q_full_median', 'q_full_p90', 'q_full_max', 'n_full_attempts', 'n_full_attempts_ge2',
            'q_piece_median', 'q_piece_p90', 'q_piece_max', 'n_piece_attempts', 'n_piece_attempts_ge2',
            'flags', 'checks_failed', 'wall_s', 'node', 'task', 'folder']
KEYC = ('u0', 'kappa0', 'amp_factor', 'M')


def b2_of(out, cell):
    e = _end(os.path.join(out, 'tasks', f'b2__{cell}'))
    d = {}
    for r in (e or {}).get('rows') or []:
        s = '_t0' if r['time'] == 't0' else '_Tf'
        for k in ('spectral_radius_L', 'spectral_radius_remainder', 'max_advective_speed'): d[k + s] = r.get(k)
    return d


def _end(d):
    p = os.path.join(d, 'end.json')
    if not os.path.isfile(p): return None
    try: return json.load(open(p))
    except ValueError: return None


def run_rows(out, problems):
    plan = json.load(open(os.path.join(out, 'plan.json')))
    T = [json.load(open(os.path.join(out, 'tasks', tid, 'task.json'))) for tid in plan['tasks']]
    b2 = {}; rows = []
    for t in T:
        if t['kind'] != 'herm': continue
        if t['cell'] not in b2: b2[t['cell']] = b2_of(out, t['cell'])
        e = _end(t['dir']) or _end(os.path.join(out, 'tasks', t['id']))
        d = os.path.join(out, 'tasks', t['id'])
        row = {k: t.get(k) for k in ('u0', 'kappa0', 'amp_factor', 'amp', 'u_max', 'M', 'number', 'number_index', 'number_actual', 'N',
                                     'dt', 'dt_target', 'exit', 'duplicate_of_number')}
        row.update(T_f=2.0, task=t['id'], folder=os.path.relpath(d, out), **b2[t['cell']])
        if e is None: row['status'] = 'no_result'; problems.append(f"no end.json: {t['id']}"); rows.append(row); continue
        if not e.get('final'): row['status'] = 'not_final:' + str(e.get('status')); problems.append(f"not final: {t['id']}"); rows.append(row); continue
        if e.get('status') == 'not_run_N_below_4': row['status'] = 'not_run_N_below_4'; rows.append(row); continue
        r = e.get('run_row') or {}
        pa = sum(int(r.get(k) or 0) for k in ('passes_accepted_full', 'passes_rejected_attempts', 'passes_pieces'))
        cs = int(r.get('counted_steps') or 0)
        try: flags = json.loads(r.get('flags') or '{}')
        except ValueError: flags = {}
        if bool(flags.get('exit_rule')) != (t['exit'] == 'on'): problems.append(f"exit_rule flag {flags.get('exit_rule')} in {t['id']}")
        if t['exit'] == 'off' and int(r.get('exit_tests') or 0) != 0: problems.append(f"exit tests in an exit-off run: {t['id']}")
        row.update(status=r.get('status'), err_rel_l2=fnum(r.get('err_rel_l2')), err_rel_linf=fnum(r.get('err_rel_linf')),
                   reference_floor=fnum(r.get('reference_floor')), passes_after=pa, counted_steps=cs,
                   passes_per_step=(pa / cs if cs else NAN), passes_total=r.get('passes_total'), passes_start=r.get('passes_start'),
                   full_steps_kept=r.get('full_steps_accepted'), steps_fell_back=r.get('steps_fell_back'), exit_tests=r.get('exit_tests'),
                   exit_rejects=r.get('exit_rejects'), rejects_exit_rule=r.get('full_rejected_exit_rule'), rejects_rate=r.get('full_rejected_rate'),
                   rejects_pass_cap=r.get('full_rejected_pass_cap'), rejects_nonfinite=r.get('full_rejected_nonfinite'),
                   rejects_other=sum(int(r.get(k) or 0) for k in ('full_rejected_solver_failure', 'full_rejected_inadmissible', 'full_rejected_other')),
                   deepest_level=r.get('deepest_level'), passes_pieces=r.get('passes_pieces'), max_passes_full_attempt=r.get('max_passes_full_attempt'),
                   C_recost=fnum(e.get('C_recost')), C_start_recost=fnum(e.get('C_start_recost')), C_recost_with_start=fnum(e.get('C_recost_with_start')),
                   flags=json.dumps(flags, sort_keys=True), checks_failed='; '.join(e.get('checks_failed') or []), wall_s=fnum(e.get('wall_s')),
                   node=e.get('node'))
        if e.get('unpriced'): problems.append(f"unpriced {t['id']}: {e['unpriced']}")
        row.update(contraction(os.path.join(d, 'passes.csv')))
        rows.append(row)
    rows.sort(key=lambda x: (x['u0'], x['kappa0'], x['amp_factor'], x['M'], x['exit'] != 'on', x['number_index']))
    return plan, rows


def thresholds(rows):
    groups = {}
    for r in rows: groups.setdefault(tuple(r[k] for k in KEYC) + (r['exit'],), []).append(r)
    out = []
    for key, g in sorted(groups.items()):
        g = sorted(g, key=lambda r: r['number'])
        done = [r for r in g if r['status'] == 'completed']
        nofb = [r for r in done if int(r['steps_fell_back'] or 0) == 0]
        fb = [r for r in done if int(r['steps_fell_back'] or 0) > 0]
        failed = [r for r in g if r['status'] == 'failed']
        missing = [r for r in g if r['status'] not in ('completed', 'failed', 'not_run_N_below_4')]
        a = nofb[-1] if nofb else None; b = fb[0] if fb else None
        out.append(dict(zip(KEYC + ('exit',), key), n_runs=len(g), n_completed=len(done), n_not_run=sum(1 for r in g if r['status'] == 'not_run_N_below_4'),
                        n_failed=len(failed), n_missing=len(missing), largest_number_no_fallback=(a['number'] if a else None),
                        largest_number_no_fallback_actual=(a['number_actual'] if a else None), q_full_median_at_largest_no_fallback=(a.get('q_full_median') if a else None),
                        smallest_number_with_fallback=(b['number'] if b else None), smallest_number_with_fallback_actual=(b['number_actual'] if b else None),
                        q_full_median_at_smallest_with_fallback=(b.get('q_full_median') if b else None),
                        q_piece_median_at_smallest_with_fallback=(b.get('q_piece_median') if b else None),
                        monotone=(int(not (a and b) or a['number'] < b['number']) if (a or b) else ''),
                        smallest_number_failed=(failed[0]['number'] if failed else None)))
    return out


TH_COLS = ['u0', 'kappa0', 'amp_factor', 'M', 'exit', 'n_runs', 'n_completed', 'n_not_run', 'n_failed', 'n_missing', 'largest_number_no_fallback',
           'largest_number_no_fallback_actual', 'q_full_median_at_largest_no_fallback', 'smallest_number_with_fallback',
           'smallest_number_with_fallback_actual', 'q_full_median_at_smallest_with_fallback', 'q_piece_median_at_smallest_with_fallback',
           'monotone', 'smallest_number_failed']
RV_COLS = ['u0', 'kappa0', 'amp_factor', 'M', 'exit', 'number', 'number_actual', 'N', 'dt', 'status', 'dt_rho_L_t0', 'dt_rho_remainder_t0',
           'dt_rho_L_Tf', 'dt_rho_remainder_Tf', 'passes_per_step', 'steps_fell_back', 'q_full_median', 'q_full_p90', 'q_full_max',
           'q_piece_median', 'q_piece_p90', 'q_piece_max']


def rate_rows(rows):
    out = []
    for r in rows:
        x = {k: r.get(k) for k in RV_COLS}
        for s in ('t0', 'Tf'):
            for a, b in (('L', 'spectral_radius_L'), ('remainder', 'spectral_radius_remainder')):
                v = fnum(r.get(f'{b}_{s}')); x[f'dt_rho_{a}_{s}'] = r['dt'] * v if (fin(v) and r['N'] >= 1) else None
        out.append(x)
    return out


def identity_rows(out, rows):
    on = {(r['u0'], r['kappa0'], r['amp_factor'], r['M'], r['number_index']): r for r in rows if r['exit'] == 'on'}
    res = []
    for r in rows:
        if r['exit'] != 'off': continue
        k = (r['u0'], r['kappa0'], r['amp_factor'], r['M'], r['number_index']); tw = on.get(k)
        if tw is None or tw['status'] not in ('completed', 'failed'): continue
        if int(tw.get('rejects_exit_rule') or 0) == 0 and int(tw.get('exit_rejects') or 0) == 0: continue
        d = identity_prefix(os.path.join(out, tw['folder']), os.path.join(out, r['folder']))
        res.append(dict(u0=r['u0'], kappa0=r['kappa0'], amp_factor=r['amp_factor'], M=r['M'], number=r['number'], N=r['N'], **d))
    return res


ID_COLS = ['u0', 'kappa0', 'amp_factor', 'M', 'number', 'N', 'result', 'first_reject_step', 'first_reject_k', 'pass_rows_compared',
           'start_rows_compared', 'step_rows_compared', 'detail']


def paper_rows(rows, paper_csv):
    import ts_plan as P
    out = []
    pr = read_csv(paper_csv) if paper_csv else None
    pp = P.PAPER; um_p = pp['mean'] + pp['amp']
    for M in P.MS:
        x = dict(M=M)
        sw = [r for r in rows if r['u0'] == P.PAPER_PAIR['u0'] and r['kappa0'] == P.PAPER_PAIR['kappa0'] and r['amp_factor'] == P.PAPER_PAIR['amp_factor']
              and r['M'] == M and r['exit'] == 'on' and r['status'] == 'completed' and int(r['steps_fell_back'] or 0) > 0]
        sw.sort(key=lambda r: r['number'])
        if sw: x.update(sweep_first_fallback_number=sw[0]['number'], sweep_first_fallback_number_actual=sw[0]['number_actual'],
                        sweep_first_fallback_dt=sw[0]['dt'], sweep_first_fallback_N=sw[0]['N'], sweep_T_f=P.T_F)
        if pr:
            pc = [r for r in pr if r.get('cell') == f'{P.KEY}__M{M}' and str(r.get('scheme', '')).upper() == 'HERM' and fin(fnum(r.get('dt')))
                  and int(fnum(r.get('fell_back')) or 0) > 0]
            pc.sort(key=lambda r: fnum(r['dt']))
            if pc:
                dt = fnum(pc[0]['dt'])
                x.update(paper_first_fallback_dt=dt, paper_first_fallback_N=pc[0].get('N'), paper_first_fallback_number=dt * um_p ** 2 / pp['kappa0'],
                         paper_T_f=fnum(pc[0].get('T_f')), paper_source=paper_csv)
        else: x['paper_source'] = f'not available ({paper_csv})'
        out.append(x)
    return out


PAPER_COLS = ['M', 'sweep_first_fallback_number', 'sweep_first_fallback_number_actual', 'sweep_first_fallback_dt', 'sweep_first_fallback_N',
              'sweep_T_f', 'paper_first_fallback_number', 'paper_first_fallback_dt', 'paper_first_fallback_N', 'paper_T_f', 'paper_source']


# ------------------------------------------------------------------------------------------------ ANSWERS.md (numbers only)
def g(v, f='{:g}'):
    if isinstance(v, str): return v if v else '-'
    return '-' if v is None or (isinstance(v, float) and not math.isfinite(v)) else f.format(v)


def answers(plan, rows, th, ids, paper, checks):
    import ts_plan as P
    L = ['# Part A answers (draft: numbers only, no interpretation)', '',
         'Generated by ts_post.py from the run folder. "Threshold" below = the largest spec number dt u_max^2 / kappa0 with no fallback '
         '(left of the slash) and the smallest with a fallback (right); "-" = none in the 14 values. Runs not run (N < 4) and failed runs are '
         'left out (counted in threshold.csv).', '', '## Spec theory values (HERM(3,1), quoted from the spec)', '']
    for w, v in P.THEORY: L.append(f'- {w}: {v}')
    L += ['', '## A4 checks', '',
          f"- planned HERM runs {plan['herm_runs_planned']}; rows in sweep_runs.csv {len(rows)}; rows per (u0, kappa0, amp, M, exit): "
          f"{checks['rows_per_group']}; runs not run (N < 4): {checks['not_run']}; not final / missing: {checks['not_final']}",
          f"- exit-off vs exit-on twin, records equal up to the twin's first exit reject: {checks['identity']}",
          f"- exit-off runs with an exit test: {checks['exit_off_with_tests']}", '',
          '| M | sweep pair (2, 0.15, 1.0): first number with a fallback (target / actual, dt, N, T_f) | paper case (2.2, 0.15, 1.1): first fallback number (dt, N, T_f) |',
          '|---|---|---|']
    for x in paper:
        L.append(f"| {x['M']} | {g(x.get('sweep_first_fallback_number'))} / {g(x.get('sweep_first_fallback_number_actual'), '{:.4g}')}, "
                 f"dt {g(x.get('sweep_first_fallback_dt'), '{:.4g}')}, N {g(x.get('sweep_first_fallback_N'))}, T_f {g(x.get('sweep_T_f'))} | "
                 f"{g(x.get('paper_first_fallback_number'), '{:.4g}')} (dt {g(x.get('paper_first_fallback_dt'), '{:.4g}')}, "
                 f"N {g(x.get('paper_first_fallback_N'))}, T_f {g(x.get('paper_T_f'))}) |")
    TH = {tuple(r[k] for k in KEYC) + (r['exit'],): r for r in th}
    cellv = lambda r: f"{g(r['largest_number_no_fallback'])} / {g(r['smallest_number_with_fallback'])}" if r else 'n/a'
    L += ['', '## Q1. Threshold per (u0, kappa0), one table per (amplitude, M, exit)', '']
    for af in P.AMP_FACTORS:
        for M in P.MS:
            for ex in P.EXITS:
                L += [f'### amplitude {af} u0, M {M}, exit {ex}', '', '| u0 \\ kappa0 | ' + ' | '.join(f'{k:g}' for k in P.KAPPA0) + ' |',
                      '|---|' + '---|' * len(P.KAPPA0)]
                vals = []
                for u in P.U0:
                    cells = [TH.get((u, k, af, M, ex)) for k in P.KAPPA0]
                    vals += [c['largest_number_no_fallback'] for c in cells if c and c['largest_number_no_fallback'] is not None]
                    L.append(f'| {u:g} | ' + ' | '.join(cellv(c) for c in cells) + ' |')
                L += ['', f"Largest no-fallback number over the cells that have one: values {sorted(set(vals))}, "
                          f"min {g(min(vals) if vals else None)}, max {g(max(vals) if vals else None)} ({len(vals)} of 16 cells).", '']
    def compare(title, a_of, b_of, la, lb, fixed):
        out = [f'## {title}', '', f'| {" | ".join(fixed)} | u0 | kappa0 | {la} | {lb} |', '|' + '---|' * (len(fixed) + 4)]
        n = dict(same=0, higher=0, lower=0, na=0)
        for key in sorted(TH, key=lambda k: (k[0], k[1], k[2], k[3], k[4])):
            ra, rb = a_of(key), b_of(key)
            if ra is None or rb is None: continue
            va, vb = ra['largest_number_no_fallback'], rb['largest_number_no_fallback']
            fx = [str(key[KEYC.index(f)]) if f in KEYC else key[-1] for f in fixed]
            out.append(f"| {' | '.join(fx)} | {key[0]:g} | {key[1]:g} | {cellv(ra)} | {cellv(rb)} |")
            if va is None or vb is None: n['na'] += 1
            elif vb == va: n['same'] += 1
            elif vb > va: n['higher'] += 1
            else: n['lower'] += 1
        out += ['', f"Largest no-fallback number, {lb} vs {la}: same {n['same']}, higher {n['higher']}, lower {n['lower']}, "
                    f"not comparable {n['na']}.", '']
        return out
    # keys: (u0, kappa0, amp_factor, M, exit)
    L += compare('Q2. M 1024 vs M 256 (same u0, kappa0, amplitude, exit)',
                 lambda k: TH.get(k) if k[3] == 256 else None, lambda k: TH.get(k[:3] + (1024, k[4])) if k[3] == 256 else None,
                 'M 256', 'M 1024', ['amp_factor', 'exit'])
    L += compare('Q3a. amplitude 0.5 u0 vs 0.05 u0 (same u0, kappa0, M, exit)',
                 lambda k: TH.get(k) if k[2] == 0.05 else None, lambda k: TH.get(k[:2] + (0.5,) + k[3:]) if k[2] == 0.05 else None,
                 'amp 0.05 u0', 'amp 0.5 u0', ['M', 'exit'])
    L += compare('Q3b. exit off vs exit on (same u0, kappa0, amplitude, M)',
                 lambda k: TH.get(k) if k[4] == 'on' else None, lambda k: TH.get(k[:4] + ('off',)) if k[4] == 'on' else None,
                 'exit on', 'exit off', ['amp_factor', 'M'])
    return '\n'.join(L) + '\n'


def post(out, paper_csv=None):
    problems = []
    plan, rows = run_rows(out, problems)
    tdir = os.path.join(out, 'tables')
    write_csv(os.path.join(tdir, 'sweep_runs.csv'), RUN_COLS, rows)
    th = thresholds(rows); write_csv(os.path.join(tdir, 'threshold.csv'), TH_COLS, th)
    write_csv(os.path.join(tdir, 'rate_vs_number.csv'), RV_COLS, rate_rows(rows))
    ids = identity_rows(out, rows); write_csv(os.path.join(tdir, 'identity_exit_off.csv'), ID_COLS, ids)
    paper = paper_rows(rows, paper_csv); write_csv(os.path.join(tdir, 'paper_case.csv'), PAPER_COLS, paper)
    grp = {}
    for r in rows: k = tuple(r[c] for c in KEYC) + (r['exit'],); grp[k] = grp.get(k, 0) + 1
    idc = {}
    for x in ids: idc[x['result']] = idc.get(x['result'], 0) + 1
    checks = dict(rows=len(rows), planned=plan['herm_runs_planned'], every_planned_run_has_a_row=len(rows) == plan['herm_runs_planned'],
                  rows_per_group=sorted(set(grp.values())), groups=len(grp), counts_ok=(sorted(set(grp.values())) == [14] and len(grp) == 128),
                  not_run=sum(1 for r in rows if r['status'] == 'not_run_N_below_4'),
                  not_final=sum(1 for r in rows if str(r['status']).startswith(('not_final', 'no_result'))),
                  identity=(', '.join(f'{k} {v}' for k, v in sorted(idc.items())) or 'no exit-on run with an exit reject yet'),
                  exit_off_with_tests=sum(1 for r in rows if r['exit'] == 'off' and int(r.get('exit_tests') or 0) > 0),
                  paper=paper, problems=problems)
    with open(os.path.join(tdir, 'checks.json'), 'w') as fh: json.dump(checks, fh, indent=1, sort_keys=True, default=str)
    with open(os.path.join(out, 'ANSWERS.md'), 'w') as fh: fh.write(answers(plan, rows, th, ids, paper, checks))
    print(f"post: {len(rows)} rows, groups {len(grp)} x {sorted(set(grp.values()))}, identity {checks['identity']}, problems {len(problems)}", flush=True)
    return checks


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--paper-csv', default='')
    a = ap.parse_args(); post(os.path.abspath(a.out), a.paper_csv or None)
