"""benchmark/rejected_regime_investigation.py -- why some NN2 arms went 'rejected regime' (every step redone by the sub-step
fallback) on cells where the base arm was fine (job 1903872, unseen equations, rules g6_20261023). 25 Oct 2026.

The 8 cells (benchmark/rejected_regime_cells_20261025.json) are re-traced with all 8 arms of the generalisation lane under the three
rule sets (g6_20261023, g7_20261024 and g8_20261025: the option rules_v appended to every arm, nothing else changed), with the per-pass stop
trace of ml/validation/fullT.py (record only; every traced run is checked bit-identical to its untraced twin). This module only
builds the arm strings and reduces the two traces to plain tables; it never runs a scheme itself.

  python -m HighOrderIntegration.benchmark.rejected_regime_investigation specs RULES        # the arm string with rules_v=RULES
  python -m HighOrderIntegration.benchmark.rejected_regime_investigation summarize --trace RULES=DIR [--trace RULES=DIR ...] --out DIR

summarize writes (csv, one row per ...):
  per_pass_<rules>.csv            pass of an attempt: q_Phi (Phi secant), q_D (|D_k|/|D_{k-1}|), |d_k|, |c_k|, |D_k|, |c_k|/|d_k|, the
                                  true relative errors of Phi(u_k) and of u_k + D_k against the step's own u* (shadow), stopped / by,
                                  reject (rate_gt1 | slow_cap | pass_cap | pred_fallback | other), fallback reason, retry start
  rate_tests_<rules>.csv          every rate test (pre-net |d_k|/|d_{k-1}| and post-net |D_k|/|D_{k-1}|) with its outcome
  attempts_<rules>.csv            attempt: passes, how it ended (accepted by / rejected because), the last q_Phi, q_D, |c|/|d|, whether
                                  the net-corrected iterate was further from u* than plain Phi at the end, retry start
  cells_by_rule_set.csv           (cell, arm): steps, steps redone, rejected attempts and their reasons under each rule set, error
Exit 0 ok; 2 a trace folder missing / unreadable."""
import os, sys, csv, json, argparse, collections

CELLS_FILE = 'rejected_regime_cells_20261025.json'
RULES = ('g6_20261023', 'g7_20261024', 'g8_20261025')


def cells_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CELLS_FILE)


def arm_specs(rules):
    """the 8 generalisation arms (generalisation.arm_specs: table specs, same keys) with rules_v=<rules> appended to each"""
    from . import generalisation as G
    return with_rules(G.arm_specs(), rules)


def with_rules(spec, rules):
    """'k=scheme[:o=v,...];...' with rules_v=<rules> appended to every arm (refused when an arm already sets rules_v)"""
    from ..integrators.sanaa import rhem3 as R3
    if rules not in R3.RULES_V: raise ValueError(f'rules {rules!r} not in rhem3.RULES_V {R3.RULES_V}')
    out = []
    for e in [x.strip() for x in spec.split(';') if x.strip()]:
        k, sp = e.split('=', 1)
        if 'rules_v=' in sp: raise ValueError(f'arm {k}: the table spec already sets rules_v ({sp})')
        out.append(f'{k}={sp}{"," if ":" in sp else ":"}rules_v={rules}')
    return ';'.join(out)


def _read(p):
    with open(p, newline='', encoding='utf-8') as fh: return list(csv.DictReader(fh))


def _f(x):
    try: return float(x)
    except (TypeError, ValueError): return float('nan')


def _write(p, rows, cols):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore', restval=''); w.writeheader(); w.writerows(rows)


PASS_COLS = ['cell', 'arm', 'step', 'attempt', 'k', 'q_phi', 'q_D', 'd_norm', 'c_norm', 'D_norm', 'c_over_d', 'relerr_plain_phi',
             'relerr_net_corrected', 'stopped', 'stop_by', 'reject', 'fb_reason', 'exception', 'retry_start', 'slow_so_far', 'gate_on', 'first_step']


def summarize(traces, out, echo=print):
    """traces: {rules: trace dir (csv/{runs,passes,rates,steps}.csv)}; writes the tables listed in the module doc"""
    allruns = {}
    for rules, d in traces.items():
        need = [os.path.join(d, 'csv', f'{n}.csv') for n in ('runs', 'passes', 'rates', 'steps')]
        miss = [p for p in need if not os.path.isfile(p)]
        if miss: echo(f'summarize: REFUSED: missing {miss}'); return 2
        runs, passes, rates, steps = (_read(p) for p in need)
        pr = []
        for x in passes:
            pr.append(dict(cell=x['cell'], arm=x['arm'], step=x['step'], attempt=x['attempt'], k=x['k'], q_phi=x.get('trace_q_phi_secant', ''),
                           q_D=x.get('trace_q_drate', ''), d_norm=x.get('trace_d_norm', ''), c_norm=x.get('trace_c_norm', ''),
                           D_norm=x.get('trace_corrected_update_norm', ''), c_over_d=x.get('trace_c_over_d', ''),
                           relerr_plain_phi=x.get('trace_relerr_base', ''), relerr_net_corrected=x.get('trace_relerr_corr', ''),
                           stopped=x.get('trace_stopped', ''), stop_by=x.get('trace_stop_by', ''), reject=x.get('trace_reject', ''),
                           fb_reason=x.get('trace_fb_reason', ''), exception=x.get('trace_exception', ''), retry_start=x.get('trace_retry_start', ''),
                           slow_so_far=x.get('trace_slow_so_far', ''), gate_on=x.get('trace_gate_on', ''), first_step=x.get('trace_first_step', '')))
        _write(os.path.join(out, f'per_pass_{rules}.csv'), pr, PASS_COLS)
        rc = ['cell', 'arm', 'step', 'attempt', 'k', 'trace_test', 'trace_rho', 'trace_picard_rate', 'trace_outcome', 'trace_exception', 'trace_first_step']
        _write(os.path.join(out, f'rate_tests_{rules}.csv'), rates, rc)
        att = collections.OrderedDict()
        for x in pr: att.setdefault((x['cell'], x['arm'], x['step'], x['attempt']), []).append(x)
        ar = []
        for (c, a, s, t), ps in att.items():
            last = ps[-1]; ok = any(str(p['stopped']) == 'True' for p in ps)
            ar.append(dict(cell=c, arm=a, step=s, attempt=t, passes=len(ps), accepted=ok,
                           ended=(f"accepted by {next(p['stop_by'] for p in ps if str(p['stopped']) == 'True')}" if ok else
                                  f"rejected: {last['reject'] or 'no exception recorded'} {last['fb_reason']}".strip()),
                           q_phi_last=last['q_phi'], q_D_last=last['q_D'], c_over_d_last=last['c_over_d'],
                           net_iterate_further_from_ustar_than_plain_phi=(_f(last['relerr_net_corrected']) > _f(last['relerr_plain_phi'])),
                           retry_start=next((p['retry_start'] for p in ps if p['retry_start']), ''), first_step=last['first_step']))
        _write(os.path.join(out, f'attempts_{rules}.csv'), ar, list(ar[0]) if ar else ['cell'])
        by = collections.defaultdict(lambda: collections.Counter())
        for x in ar:
            if not x['accepted']: by[(x['cell'], x['arm'])][x['ended']] += 1
        for r in runs:
            allruns.setdefault((r['cell'], r['arm']), {})[rules] = dict(r, reasons='; '.join(f'{k} x{n}' for k, n in by[(r['cell'], r['arm'])].items()))
        echo(f'summarize {rules}: {len(runs)} runs, {len(pr)} passes, {sum(1 for x in ar if not x["accepted"])} rejected attempts -> {out}')
    cols = ['cell', 'arm']
    for rules in traces:
        cols += [f'{rules}:{c}' for c in ('nsteps', 'nsubfb', 'm_attempts_rejected', 'reasons', 'err', 'trace_same', 'fail')]
    rows = []
    for (c, a), d in allruns.items():
        row = dict(cell=c, arm=a)
        for rules in traces:
            for k in ('nsteps', 'nsubfb', 'm_attempts_rejected', 'reasons', 'err', 'trace_same', 'fail'): row[f'{rules}:{k}'] = d.get(rules, {}).get(k, '')
        rows.append(row)
    _write(os.path.join(out, 'cells_by_rule_set.csv'), rows, cols)
    with open(os.path.join(out, 'README.txt'), 'w', encoding='utf-8', newline='\n') as fh: fh.write(__doc__)
    echo(f'summarize: {len(rows)} (cell, arm) rows -> {os.path.join(out, "cells_by_rule_set.csv")}')
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv: print(__doc__); return 2
    if argv[0] == 'specs':
        print(arm_specs(argv[1])); return 0
    if argv[0] == 'with-rules':
        print(with_rules(argv[1], argv[2])); return 0
    if argv[0] == 'summarize':
        ap = argparse.ArgumentParser(prog='rejected_regime_investigation summarize')
        ap.add_argument('--trace', action='append', required=True, help='RULES=DIR'); ap.add_argument('--out', required=True)
        a = ap.parse_args(argv[1:])
        tr = collections.OrderedDict(t.split('=', 1) for t in a.trace)
        return summarize(tr, a.out)
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main())
