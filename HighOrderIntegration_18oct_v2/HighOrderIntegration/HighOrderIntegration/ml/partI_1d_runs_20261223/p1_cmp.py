"""p1_cmp.py -- one (case, comparator) unit of the Part I runs: job 1904765's comparator unit (ml/hermes_1d_rerun/hermes_core.py
comparator_unit / _comparator_unit) with exactly three declared differences, everything else called unchanged from hermes_core
(Store, run_record, exact_nstar, stability_limit, meets, err_of, write_json, the 1-run probes and the timed N* / N* - 1):
  1. the ladder starts at N0 = 4 x T_f / T_stored (the stored ladder's first dt, spec A2 "at the step sizes of the stored ladder"),
     not at hermes_core.NMIN = 4;
  2. its cap is hermes_core.nmax_for(scheme) x T_f / T_stored (the stored smallest dt);
  3. the HERM targets are the new locked HERM errors, passed in (the stored unit read job 1904765's own g7 HERM rungs).
Settings kept from job 1904765 (its hermes_job.py defaults; its submit script set none): run wall cap 3600 s, unit budget 24 h,
stagnation factor 1.5, floor 1e-9, bisection guard 40, N* and N* - 1 timed (1 warm-up + median of 3), N* - 2 probed."""
import os, time, math


def unit(root, case, scheme, targets, N0, scale, run_wall_cap_s=3600.0, deadline=None, unit_budget_h=None, log=print):
    import hermes_core as CO
    unit_budget_h = CO.UNIT_BUDGET_H if unit_budget_h is None else unit_budget_h
    bp = os.path.join(root, 'search', case['case_id'], f'{scheme}.budget.json')
    used = float(CO.read_json(bp).get('used_s', 0.0)) if os.path.isfile(bp) else 0.0      # cumulative over resubmits
    t_start = time.time(); t_unit = t_start + max(3600.0 * unit_budget_h - used, 0.0)
    dl = min(deadline, t_unit) if deadline is not None else t_unit
    try: return _unit(CO, root, case, scheme, targets, int(N0), float(scale), run_wall_cap_s, deadline, dl, log, unit_budget_h)
    finally: CO.write_json(bp, dict(used_s=used + time.time() - t_start))


def _unit(CO, root, case, scheme, tg, N0, scale, run_wall_cap_s, deadline, dl, log, unit_budget_h):
    st = CO.Store(root, case, scheme, run_wall_cap_s, dl, log); nmax = int(round(CO.nmax_for(scheme) * scale))    # (2)
    job_over = lambda: deadline is not None and time.time() > deadline
    e_min = {n: (min(e for _, e in v) if v else CO.FLOOR) for n, v in tg.items()}
    ladder = []; N = N0; stop = 'cap'; stag = 0; e_prev = None                                                       # (1)
    e_stag = max([e for _, e in tg['l2']] or [CO.FLOOR])
    finished = True
    try:
        while N <= nmax:
            r = st.get(N, kind='probe'); ladder.append(N)
            if CO._wall_seen(r) > run_wall_cap_s: stop = f'run wall over the cap ({run_wall_cap_s:.0f} s) at N = {N}'; break
            if CO.meets(r, e_min['l2'], 'l2') and CO.meets(r, e_min['linf'], 'linf'): stop = 'met the smallest HERM error in both norms'; break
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
    known = {k: v for k, v in st.recs.items()}
    get = lambda n: st.get(n, kind='probe')
    res = {'l2': {}, 'linf': {}}
    for norm in res:
        for NtH, e in tg[norm]:                                                                                    # (3)
            if not any(CO.meets(known[k], e, norm) for k in known if k <= nmax):
                res[norm][str(NtH)] = dict(e_hermes=e, status='not_reached', N_star=None, N_star_minus_1=None, probes=0,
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
            res[norm][str(NtH)] = out
    doc = dict(case_id=case['case_id'], scheme=scheme, ladder=ladder, ladder_stop=stop, nmax=nmax, N0=N0, scale=scale, e_min=e_min,
               search=res, unit_budget_h=unit_budget_h, run_wall_cap_s=run_wall_cap_s,
               differences_vs_job_1904765='ladder from N0 = 4 x T_f / T_stored; cap nmax_for(scheme) x T_f / T_stored; targets = locked HERM errors')
    if scheme == 'SSPRK3':
        try: nst, fl = CO.stability_limit(get, known, nmax)
        except CO.DeadlineReached:
            if job_over(): raise
            nst, fl = None, [f'unit budget {unit_budget_h} h reached']
        doc['h_rk3'] = dict(N_min_stable=nst, h_rk3=(float(CO.case_eq(case)[0].T) / nst if nst else None), flags=fl)
    CO.write_json(os.path.join(root, 'search', case['case_id'], f'{scheme}.json'), doc)
    return dict(case_id=case['case_id'], scheme=scheme, n=len(st.recs), stop=stop, finished=finished)
