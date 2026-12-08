"""HERM step-size probe (spec 8 Dec 2026): per-(case, dt) statistics of section 3, read from the
records the existing writers produce. Read-only on its inputs. Pure python + numpy.

Two record schemas are read (both are the production writers' own files, never re-derived):
  * "bn"   : 2-D tg2 / 3-D stage-A' / any bn_herm-written run: <run>/steps.csv + <run>/solves.csv
             (+ hl_records/steps.csv for the exit-rule reject reason and tau_nu, if present).
  * "c1d"  : 1-D rec1d census runs: <run>/steps.csv + <run>/solves.csv + <run>/row.json.

Conventions (PASS_DISTRIBUTION.md): pass k counts from 0; a solve that stops on pass k used k + 1
passes (npass). The 3 start steps are not in steps.csv. Statistics exclude the first 10 counted
steps (spec section 4) unless stated ("all" columns keep them).

Absolute stop threshold tau = floor * nu (the solver's own: hl_records tau_nu = floor * nu, checked).
"""
import csv, json, math, os
import numpy as np

SKIP = 10  # spec section 4: first 10 counted steps after any start or restart


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _lst(s):
    if s in (None, ''):
        return []
    try:
        return json.loads(s)
    except Exception:
        return []


def _pct(a, q):
    return float(np.percentile(np.asarray(a, float), q)) if len(a) else None


def _summ(a):
    a = [x for x in a if x is not None]
    if not a:
        return dict(mean=None, median=None, p90=None, max=None, n=0)
    return dict(mean=float(np.mean(a)), median=float(np.median(a)), p90=_pct(a, 90),
                max=float(np.max(a)), n=len(a))


def _reason_class(reason):
    r = (reason or '').lower()
    if 'rate_gt1' in r or 'rate >' in r or 'rate_gt' in r:
        return 'rate_gt1'
    if 'pass_budget' in r or 'exit' in r:
        return 'exit_rule'
    return 'other'


def stats_bn(run_dir, skip=SKIP):
    """bn schema (2-D/3-D). Returns dict of section-3 quantities + identity checks."""
    st = list(csv.DictReader(open(os.path.join(run_dir, 'steps.csv'))))
    so = list(csv.DictReader(open(os.path.join(run_dir, 'solves.csv'))))
    by_step = {}
    for x in so:
        by_step.setdefault(int(x['step']), []).append(x)
    out = dict(schema='bn', n_counted_all=len(st))
    checks = {}
    # identity: passes_total == sum npass of the step's solves; attempts == accepted + rejected
    bad_pass = 0
    for s in st:
        n = int(s['step'])
        if sum(int(x['npass']) for x in by_step.get(n, [])) != int(s['passes_total']):
            bad_pass += 1
    checks['passes_total_eq_sum_solves_bad'] = bad_pass

    def block(steps):
        r = {}
        ns = len(steps)
        r['n_steps'] = ns
        fb = [s for s in steps if s['fell_back'] in ('1', 'True', 'true')]
        full = [s for s in steps if s not in fb]
        r['n_full'] = len(full)
        r['n_fallback'] = len(fb)
        r['share_fallback'] = len(fb) / ns if ns else None
        fp = [int(s['npass_accepted']) for s in full if s['npass_accepted'] not in ('', None)]
        sm = _summ(fp)
        r.update({'fullpass_' + k: v for k, v in sm.items()})
        tot_all = sum(int(s['passes_total']) for s in steps)
        r['passes_all_total'] = tot_all
        r['passes_per_step_incl_pieces_mean'] = tot_all / ns if ns else None
        for kk in (4, 5, 6):
            sel = [p for p in fp if p >= kk]
            r[f'share_full_ge{kk}'] = len(sel) / len(fp) if fp else None
            r[f'share_allpasses_in_full_ge{kk}'] = (sum(sel) / tot_all) if tot_all else None
        # solves of these steps
        ids = set(int(s['step']) for s in steps)
        sol = [x for x in so if int(x['step']) in ids]
        att = [x for x in sol if x['kind'] == 'full']
        acc = [x for x in att if x['ok'] in ('True', 'true', '1')]
        rej = [x for x in att if x not in acc]
        r['attempts_full'] = len(att)
        r['attempts_full_accepted'] = len(acc)
        r['attempts_full_rejected'] = len(rej)
        pcs = [x for x in sol if x['kind'] == 'piece']
        pok = [x for x in pcs if x['ok'] in ('True', 'true', '1')]
        r['pieces'] = len(pcs)
        r['pieces_rejected'] = len(pcs) - len(pok)
        dh = {}
        for x in pcs:
            dh[int(x['depth'])] = dh.get(int(x['depth']), 0) + 1
        r['pieces_by_depth'] = json.dumps(dict(sorted(dh.items())))
        pp = [int(x['npass']) for x in pcs]
        r['piece_passes_mean'] = float(np.mean(pp)) if pp else None
        r['piece_passes_max'] = int(max(pp)) if pp else None
        # rejection reasons (full attempts + pieces), update at rejection / tau
        rc = {'rate_gt1': 0, 'exit_rule': 0, 'other': 0}
        rr = []
        for x in rej + [p for p in pcs if p not in pok]:
            rc[_reason_class(x['reason'])] += 1
            D = _lst(x['D_list'])
            tau = _f(x['floor']) * _f(x['nu']) if _f(x['floor']) and _f(x['nu']) else None
            if D and tau and D[-1] is not None:
                rr.append(D[-1] / tau)
        r['rej_rate_gt1'] = rc['rate_gt1']
        r['rej_exit_rule'] = rc['exit_rule']
        r['rej_other'] = rc['other']
        r['rej_update_over_tau_median'] = float(np.median(rr)) if rr else None
        # rates of full attempts, passes k >= 1
        q = []
        d0 = []
        for x in att:
            ql = _lst(x['q_phi_list'])
            q += [v for v in ql[1:] if v is not None]
            D = _lst(x['D_list'])
            tau = _f(x['floor']) * _f(x['nu']) if _f(x['floor']) and _f(x['nu']) else None
            if D and tau and D[0] is not None:
                d0.append(D[0] / tau)
        r['rate_full_median'] = float(np.median(q)) if q else None
        r['rate_full_p90'] = _pct(q, 90)
        r['first_update_over_tau_median'] = float(np.median(d0)) if d0 else None
        r['n_f'] = sum(int(s['n_f']) for s in steps if s['n_f'] not in ('', None))
        r['wall_steps_s'] = sum(_f(s['wall_step_s']) or 0.0 for s in steps)
        r['passes_attempts_sum'] = sum(int(s['passes_attempts']) for s in steps)
        r['passes_pieces_sum'] = sum(int(s['passes_pieces']) for s in steps)
        return r, att, acc, rej, pcs

    main, att, acc, rej, pcs = block([s for s in st if int(s['step']) >= skip])
    allb, att2, acc2, rej2, _ = block(st)
    out.update(main)
    for k in ('n_steps', 'share_fallback', 'fullpass_mean', 'fullpass_median', 'fullpass_max', 'n_f',
              'passes_per_step_incl_pieces_mean'):
        out['all_' + k] = allb[k]
    checks['attempts_eq_acc_plus_rej'] = (len(att2) == len(acc2) + len(rej2))
    checks['passes_split_eq_total'] = (allb['passes_attempts_sum'] + allb['passes_pieces_sum'] ==
                                       allb['passes_all_total'])
    # f identity per step: n_f = passes_total + (number of solves) [one main f per solve]
    nfb = 0
    for s in st:
        n = int(s['step'])
        if s['n_f'] in ('', None):
            continue
        if int(s['n_f']) != int(s['passes_total']) + len(by_step.get(n, [])):
            nfb += 1
    checks['f_eq_passes_plus_solves_bad_steps'] = nfb
    # tau cross-check vs hl_records (tau_nu) when present
    hl = os.path.join(run_dir, 'hl_records', 'steps.csv')
    if os.path.exists(hl):
        h = list(csv.DictReader(open(hl)))
        ex = sum(1 for x in h if x.get('reject_reason') == 'exit_rule')
        out['hl_exit_rule_rejects_all'] = ex
        tn = [_f(x['tau_nu']) for x in h if _f(x.get('tau_nu'))]
        nu0 = [_f(x['nu']) * _f(x['floor']) for x in so if x['kind'] == 'full' and _f(x['nu'])]
        if tn and nu0:
            checks['tau_floor_nu_vs_hl_relmax'] = float(np.max(np.abs(np.array(tn[:len(nu0)]) -
                                                         np.array(nu0[:len(tn)])) / np.array(tn[:len(nu0)])))
    out['checks'] = json.dumps(checks)
    out['checks_ok'] = (checks['passes_total_eq_sum_solves_bad'] == 0 and checks['attempts_eq_acc_plus_rej']
                        and checks['passes_split_eq_total'])
    return out


def stats_c1d(run_dir, skip=SKIP):
    """1-D rec1d census schema. Pieces' own passes are not per-piece in these records: their total
    is derived as (ledger 'pass' f) - (passes of the full attempts), labelled derived."""
    st = list(csv.DictReader(open(os.path.join(run_dir, 'steps.csv'))))
    so = list(csv.DictReader(open(os.path.join(run_dir, 'solves.csv'))))
    row = json.load(open(os.path.join(run_dir, 'row.json')))
    led = {}
    for sec, op, n in row.get('ledger', []):
        led[(sec, op)] = led.get((sec, op), 0) + n
    out = dict(schema='c1d', n_counted_all=len(st), status=row.get('status'), T=row.get('T'))
    checks = {}

    def block(steps):
        r = {}
        ids = set(int(s['step']) for s in steps)
        ns = len(steps)
        r['n_steps'] = ns
        fb = [s for s in steps if s['outcome'] != 'full']
        r['n_full'] = ns - len(fb)
        r['n_fallback'] = len(fb)
        r['share_fallback'] = len(fb) / ns if ns else None
        sol = [x for x in so if int(x['step']) in ids]
        att = [x for x in sol if x['kind'] == 'full']
        acc = [x for x in att if x['outcome'] == 'accepted']
        rej = [x for x in att if x['outcome'] != 'accepted']
        fp = [int(x['npass']) for x in acc]
        sm = _summ(fp)
        r.update({'fullpass_' + k: v for k, v in sm.items()})
        tot_att = sum(int(x['npass']) for x in att)
        r['passes_attempts_sum'] = tot_att
        for kk in (4, 5, 6):
            sel = [p for p in fp if p >= kk]
            r[f'share_full_ge{kk}'] = len(sel) / len(fp) if fp else None
        r['attempts_full'] = len(att)
        r['attempts_full_accepted'] = len(acc)
        r['attempts_full_rejected'] = len(rej)
        pc = [int(s['pieces']) for s in fb]
        r['pieces'] = sum(pc)
        hist = {}
        for p in pc:
            hist[p] = hist.get(p, 0) + 1
        r['pieces_per_fallback_step_hist'] = json.dumps(dict(sorted(hist.items())))
        rc = {'rate_gt1': 0, 'exit_rule': 0, 'other': 0}
        rr = []
        q = []
        d0 = []
        for x in att:
            tau = _f(x['floor']) * _f(x['nu'])
            D = _lst(x['D_list'])
            if x in rej:
                rc[_reason_class(x['reason'])] += 1
                if D and D[-1] is not None:
                    rr.append(D[-1] / tau)
            if D and D[0] is not None:
                d0.append(D[0] / tau)
            ql = _lst(x['q_phi_list'])
            q += [v for v in ql[1:] if v is not None]
        r['rej_rate_gt1'] = rc['rate_gt1']
        r['rej_exit_rule'] = rc['exit_rule']
        r['rej_other'] = rc['other']
        r['rej_update_over_tau_median'] = float(np.median(rr)) if rr else None
        r['rate_full_median'] = float(np.median(q)) if q else None
        r['rate_full_p90'] = _pct(q, 90)
        r['first_update_over_tau_median'] = float(np.median(d0)) if d0 else None
        return r, att, acc, rej

    main, _, _, _ = block([s for s in st if int(s['step']) >= skip])
    allb, att, acc, rej = block(st)
    out.update(main)
    for k in ('n_steps', 'share_fallback', 'fullpass_mean', 'fullpass_median', 'fullpass_max'):
        out['all_' + k] = allb[k]
    checks['attempts_eq_acc_plus_rej'] = (len(att) == len(acc) + len(rej))
    # every counted step has exactly one full attempt (no retry in the lock)
    checks['one_attempt_per_step'] = (len(att) == len(st))
    pass_f = led.get(('pass', 'f'), 0)
    main_f = led.get(('main', 'f'), 0)
    start_f = led.get(('start', 'f'), 0)
    nf = row.get('counters', {}).get('nf')
    all_f = sum(n for (sec, op), n in led.items() if op == 'f')
    checks['f_identity_ledger_eq_counter'] = (nf == all_f)
    piece_passes_all = pass_f - allb['passes_attempts_sum']
    checks['piece_passes_derived_nonneg'] = piece_passes_all >= 0
    out['all_piece_passes_derived'] = piece_passes_all
    out['all_piece_passes_per_piece_derived'] = (piece_passes_all / allb['pieces']) if allb['pieces'] else None
    out['n_f_total_incl_start'] = nf
    out['n_f_excl_start'] = (nf - start_f) if nf is not None else None
    out['wall_run_s'] = row.get('wall_s')
    out['checks'] = json.dumps(checks)
    out['checks_ok'] = all(bool(v) for v in checks.values())
    return out
