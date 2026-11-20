"""hl_prices_recost.py -- PRICES ONLY, run in a child process ON JOB 1906652'S RECOST PACKAGE (PYTHONPATH = <ml>/lform_speed_recost/
pinned/package, HOI_LFORM=analytic, single thread), alone on the node (hl_job.py stage A, before any pool; ruling 8 + item 9.1).
  check    the deployed recost package = what job 1906652 ran: its manifest hashes to 63076b7f... and every file matches it; the child
           reports L-form mode 'analytic' (the same check as job 1907171's missing6_prices.py)
  measure  the (family, M) tables the recost lacks (here: bistable Burgers F4 at M 512 and 2048), with job 1906652's call:
           benchmark/group.py measure_prices_stage0 (= benchmark/prices.py --state u0 --gmres-m-max 1000; 3 warm-up, 10 trials, per-key
           median, f units at pricing time)
  net      the 1-D net: benchmark/group.py price_arm_nets, THE 1-D way of timing an arm's nn[...] / feat[...] keys (the arm built
           through the registry exactly as the runs build it: 'rHEM3-base' + today's HERMES options; captured on a real input;
           timed with the same protocol; APPENDED to the table copy). Per (family, M) of the HERMES cells.
Usage: python hl_prices_recost.py {check|measure|net} --pkg <lform_speed_recost dir> --out <prices folder> [--tables F:M,...]
       [--cases <json file: [{family, M, kw}]>] [--dry-run]"""
import os, sys, json, argparse, hashlib, subprocess, time, socket

RECOST_MANIFEST_SHA256 = '63076b7fe61a4fb5571c89996274bdb5c3e0edd599c407138211118206ac9c0b'   # job 1906652's run identity (as job 1907171)
MODE = 'analytic'
HERMES_ARM = dict(pass_net='n2_v3_loop1', pass_stop='corrected_rate', pass_gate=0.2, rules_v='g7_20261024', solver='hybrid',
                  picard_rate=0.98, stop_bound='exact')      # arm_tree inloop_net_Dk_stop_gate_q0p2 on rHEM3-base (job 1904010's arm_opts_json)


def echo(*a, **k): print(time.strftime('%H:%M:%S'), *a, flush=True)      # the recost code passes flush=True


def sha(p):
    with open(p, 'rb') as fh: return hashlib.sha256(fh.read()).hexdigest()


def check_package(pkg):
    man = os.path.join(pkg, 'lform_speed_recost_manifest.sha256')
    if not os.path.isfile(man): return False, f'missing {man}'
    if sha(man) != RECOST_MANIFEST_SHA256: return False, f'manifest sha256 {sha(man)} is not job 1906652\'s {RECOST_MANIFEST_SHA256}'
    bad = []
    for line in open(man):
        line = line.strip()
        if not line: continue
        h, p = line.split(None, 1); p = p.lstrip('*'); fp = os.path.join(pkg, p)
        if not os.path.isfile(fp) or sha(fp) != h: bad.append(p)
    return (not bad), (f'{len(bad)} file(s) differ from the manifest: {bad[:5]}' if bad else 'manifest OK')


def child_mode():
    c = subprocess.run([sys.executable, '-c', 'from HighOrderIntegration.equations import operators as op; print(op.lform_mode())'],
                       capture_output=True, text=True, env=dict(os.environ))
    return c.stdout.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=('check', 'measure', 'net'))
    ap.add_argument('--pkg', required=True); ap.add_argument('--out', required=True); ap.add_argument('--tables', default='')
    ap.add_argument('--cases', default=''); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    ok, msg = check_package(a.pkg); echo(f'recost package {a.pkg}: {msg}')
    if not ok: echo('STOP: the recost package is not job 1906652\'s'); return 2
    os.environ['HOI_LFORM'] = MODE
    from HighOrderIntegration.benchmark import group as BG
    cm = child_mode(); echo(f'HighOrderIntegration from {os.path.dirname(BG.__file__)}; child L-form mode {cm!r}')
    if cm != MODE: echo('STOP: the measuring child would not run the analytic L-form code'); return 2
    if a.stage == 'check': return 0
    if not a.dry_run:
        for sub in ('csv', 'json'): os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    if a.stage == 'measure':
        tabs = [(t.split(':')[0], int(t.split(':')[1])) for t in a.tables.split(',') if t]
        todo = [(f, M) for f, M in tabs if not os.path.isfile(os.path.join(a.out, 'csv', f'prices_{f}_M{M}.csv'))]
        echo(f'measure: {len(tabs)} table(s), {len(tabs) - len(todo)} already present')
        if a.dry_run:
            res = BG.measure_prices_stage0(todo, os.path.join(a.out, 'DRYRUN_never_created'), dry_run=True, echo=echo); echo(f'dry: {len(res)} would be measured'); return 0
        fails = []
        for f, M in todo:
            try: BG.measure_prices_stage0([(f, M)], a.out, echo=echo)
            except (Exception, SystemExit) as e: echo(f'{f} M={M}: FAILED {type(e).__name__}: {e}'); fails.append(f'{f}_M{M}')
        with open(os.path.join(a.out, f'LFORM_MODE_measure.json'), 'w') as fh:
            json.dump(dict(HOI_LFORM=MODE, node=socket.gethostname(), tables=tabs, failures=fails), fh, indent=1)
        return 1 if fails else 0
    # net: the 1-D net (and its feature build) timed per (family, M), appended to the table copy
    from HighOrderIntegration.ml.training import splits
    cases = json.load(open(a.cases)); fails = []; done = {}
    for c in cases:
        f, M = c['family'], int(c['M']); tab = os.path.join(a.out, 'csv', f'prices_{f}_M{M}.csv')
        if (f, M) in done: continue
        prob = splits.make_equation(f, dict(c['kw']))
        if a.dry_run: echo(f'net {f} M={M}: would time the arm keys on {c["case_id"]} (table {os.path.basename(tab)})'); done[(f, M)] = []; continue
        if not os.path.isfile(tab): echo(f'net {f} M={M}: no table {tab}'); fails.append(f'{f}_M{M}'); continue
        try:
            keys = BG.price_arm_nets('rHEM3-base', prob, tab, opts=dict(HERMES_ARM))
            done[(f, M)] = keys; echo(f'net {f} M={M}: appended {keys} ({c["case_id"]})')
        except (Exception, SystemExit) as e: echo(f'net {f} M={M}: FAILED {type(e).__name__}: {e}'); fails.append(f'{f}_M{M}')
    if not a.dry_run:
        with open(os.path.join(a.out, 'NET_TIMING.json'), 'w') as fh:
            json.dump(dict(HOI_LFORM=MODE, HOI_MODELS=os.environ.get('HOI_MODELS'), node=socket.gethostname(), arm=HERMES_ARM,
                           appended={f'{f}_M{M}': k for (f, M), k in done.items()}, failures=fails), fh, indent=1)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
