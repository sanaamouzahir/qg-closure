"""ht1d_vcheck.py -- offline recheck of the fallback-piece lock check on a finished RUN under piece_stop V (8 Dec, job 32272353).
Under V a fired piece pass never stops (its accept value is not tested); runs recorded before the record fix (commit after e2027281)
carry the plain min(1, q)|d| on those passes, which the campaign lock check reads as "an earlier pass already met the tolerance".
The records do not keep nu = 1 + |u_P| (the check's threshold), so the EXACT rule-aware check needs a replay (done on 3 runs: every
flagged earlier pass was a fired pass, every accept pass met tol nu). This script runs the necessary conditions on every run:
  no accepted piece ends on a fired pass; no PLAIN earlier pass has an accept value at or below the accepting pass's value.
    python ht1d_vcheck.py RUN/runs"""
import sys
import glob, os, csv, collections, json, math
def acc(r):
    d = float(r['d_norm']); q = float(r['q']) if r['q'] not in ('', 'nan') else 1.0
    return min(1.0, q) * d
tot = 0; n_acc = 0; acc_fired = 0; early_fired = 0; early_plain = 0; viol_runs = []; orcd_fail = 0; fail_explained = 0
for d in glob.glob(os.path.join(sys.argv[1], "*", "*", "*")):
    tot += 1
    pas = [r for r in csv.DictReader(open(os.path.join(d, 'passes.csv'))) if r['kind'] == 'piece']
    pcs = list(csv.DictReader(open(os.path.join(d, 'pieces.csv'))))
    hp = [r for r in csv.DictReader(open(os.path.join(d, 'ht_passes.csv'))) if r['level'] == 'piece']
    fired = collections.defaultdict(dict)
    for r in hp: fired[r['att']][int(r['k'])] = r['fired'] == '1'
    rows = collections.defaultdict(list)
    for r in pas: rows[r['piece_id']].append(r)
    bad = False; fired_early_here = 0
    for p in pcs:
        if p['outcome'] != 'accepted': continue
        L = rows[p['piece_id']]; n_acc += 1
        f = fired[p['piece_id']]; last = acc(L[-1])
        if f.get(int(L[-1]['k'])): acc_fired += 1; bad = True
        for r in L[:-1]:
            if acc(r) <= last:
                if f.get(int(r['k'])): early_fired += 1; fired_early_here += 1
                else: early_plain += 1; bad = True
    ck = any(not x['ok'] for x in json.load(open(os.path.join(d, 'checks.json'))))
    orcd_fail += ck; fail_explained += (ck and fired_early_here > 0)
    if bad: viol_runs.append(d)
print('runs', tot, 'accepted pieces', n_acc, '| accepted on a fired pass', acc_fired, '| earlier passes with accept value <= the accept pass value: on fired passes', early_fired, ', on plain passes', early_plain)
print('runs with a plain earlier pass at or below the accept value (a real violation for certain):', len(viol_runs))
print('ORCD-failed runs', orcd_fail, 'of which with a fired earlier pass at or below the accept value:', fail_explained)
