"""ml/training/d53.py — D.5.3 regression (spec D.5 item 3), moved into the repo from the ORCD harness ~/hoi_stream_test/d53.py
(19 Oct, the run that fed the 673d8444 marker).

With the legacy-reproduced JAX nets registered as SANAA5-ML-jaxlegacy, each SANAA5-ML-clean row of tests/test_regression.py
must hold, PER ROW (no pooling):
  error: |err_jax / err_clean - 1| <= 5 %                (two-sided, unchanged)
  cost:   cost_jax / cost_clean - 1 <= 5 %                (ONE-SIDED, Sanaa ruling 19 Oct R12: a cheaper jaxlegacy row passes;
                                                           triggered by S1 at -6.72 % cost / +0.32 % error)
Production path only: the rows and the pinned -clean values come from tests/test_regression.ROWS, and every row is computed
by tests/test_regression.test_row (its make / rel_err / s.c.cost calls; this file only observes them). The -clean rows must
pass test_row against their pinned values; the jaxlegacy row runs through test_row with the -clean values as reference and
its (err, cost) are read from the same call.

  python -m HighOrderIntegration.ml.training.d53 [--out <json>] [--commit-file <DEPLOYED_COMMIT.txt>]
    default out: results/training/json/D5/D53_regression.json (R7); commit: acceptance_jax.commit_stamp() (git, else the
    deploy's DEPLOYED_COMMIT.txt); --commit-file overrides the file. Exit 0 iff every row passes.
The result JSON is what `acceptance_jax mark --d53` requires: every field of REQUIRED_TOP and, per row, REQUIRED_ROW; mark
recomputes each row's verdict with row_verdict() below and checks the commit / sha stamps."""
import sys, os, json, time, hashlib, numpy as np

TOL = 0.05
RULE = '|err_jax/err_clean - 1| <= 0.05 AND cost_jax/cost_clean - 1 <= 0.05 (cost one-sided: cheaper passes)'
RULING = 'Sanaa 2026-10-19 (R12): cost one-sided'
CLEAN, JAX = 'SANAA5-ML-clean', 'SANAA5-ML-jaxlegacy'
N_ROWS = 3                                                        # the three SANAA5-ML-clean rows of tests/test_regression.py
REQUIRED_ROW = ('setting', 'Nt', 'err_clean', 'cost_clean', 'err_clean_pinned', 'cost_clean_pinned', 'clean_matches_pinned',
                'err_jaxlegacy', 'cost_jaxlegacy', 'rel_err_diff', 'rel_cost_diff', 'passed')
REQUIRED_TOP = ('pass', 'check', 'rule', 'ruling', 'rows', 'models', 'deployed_commit', 'commit_source', 'd53_sha256',
                'test_regression_sha256', 'date')

def row_verdict(err_clean, cost_clean, err_jax, cost_jax, clean_matches_pinned, tol=TOL):
    """the per-row rule (R12): error two-sided within tol, cost one-sided (only MORE than tol above clean fails), all four
    values finite and positive denominators, and the -clean row reproducing its pinned value"""
    vals = (err_clean, cost_clean, err_jax, cost_jax)
    fin = all(isinstance(x, (int, float)) and np.isfinite(x) for x in vals) and err_clean > 0 and cost_clean > 0
    re = err_jax / err_clean - 1.0 if fin else float('nan'); rc = cost_jax / cost_clean - 1.0 if fin else float('nan')
    ok = bool(fin and clean_matches_pinned is True and abs(re) <= tol and rc <= tol)
    return dict(rel_err_diff=re, rel_cost_diff=rc, passed=ok)

def sha256_file(f):
    with open(f, 'rb') as fh: return hashlib.sha256(fh.read()).hexdigest()

def regression_module_path():
    from ... import paths
    return os.path.join(paths.PKG_ROOT, 'tests', 'test_regression.py')

def run(out=None, commit_file=None):
    from ... import paths
    from .acceptance_jax import commit_stamp
    tests = os.path.dirname(regression_module_path())
    if tests not in sys.path: sys.path.insert(0, tests)
    import test_regression as tr                                   # the production regression test of THIS tree
    seen = {}
    _make, _rel = tr.make, tr.rel_err
    def make_obs(name, p):
        s = _make(name, p); seen['s'], seen['p'] = s, p; return s
    def rel_obs(u, ref):
        e = _rel(u, ref); seen['err'] = float(e); return e
    def via_test_row(mk, name, N, err0, cost0):
        """run tests/test_regression.test_row; return the (err, cost) it computed and whether its asserts held"""
        seen.clear(); ok = True
        try: tr.test_row(mk, name, N, err0, cost0)
        except AssertionError: ok = False
        return seen['err'], float(seen['s'].c.cost(n=seen['p'].n)), ok
    st = commit_stamp(commit_file)
    if not st.get('commit'): raise SystemExit(f'D.5.3: no commit stamp for this tree ({st}); refusing to write an unstamped result')
    tr.make, tr.rel_err = make_obs, rel_obs
    try:
        clean = [r for r in tr.ROWS if r[1] == CLEAN]
        if len(clean) != N_ROWS: raise SystemExit(f'expected {N_ROWS} {CLEAN} rows in tests/test_regression.py, found {len(clean)}')
        rows, t0 = [], time.time()
        for mk, _, N, e_pin, c_pin in clean:
            ec, cc, pin_ok = via_test_row(mk, CLEAN, N, e_pin, c_pin)
            ej, cj, _ = via_test_row(mk, JAX, N, ec, cc)
            p0 = mk(); lab = f"{type(p0).__name__}(S={getattr(p0, 'S', None)})"
            v = row_verdict(ec, cc, ej, cj, bool(pin_ok))
            rows.append(dict(setting=lab, Nt=N, err_clean=ec, cost_clean=cc, err_clean_pinned=e_pin, cost_clean_pinned=c_pin,
                             clean_matches_pinned=bool(pin_ok), err_jaxlegacy=ej, cost_jaxlegacy=cj, **v))
            print(f"{lab} Nt={N}: clean err {ec:.4e} cost {cc:.1f} (test_row vs pinned {pin_ok}) | jaxlegacy err {ej:.4e} cost {cj:.1f} | "
                  f"d_err {v['rel_err_diff']:+.2%} d_cost {v['rel_cost_diff']:+.2%} -> {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    finally: tr.make, tr.rel_err = _make, _rel
    ok = all(r['passed'] for r in rows)
    res = {'pass': bool(ok), 'check': f'D.5.3: {JAX} vs {CLEAN} on the {CLEAN} rows of tests/test_regression.py, per row, every row via '
           'test_regression.test_row', 'rule': RULE, 'ruling': RULING, 'tol': TOL, 'rows': rows, 'models': os.path.abspath(paths.MODELS),
           'deployed_commit': st['commit'], 'commit_source': st['source'], 'd53_sha256': sha256_file(os.path.abspath(__file__)),
           'test_regression_sha256': sha256_file(tr.__file__), 'wall': time.time() - t0, 'date': time.strftime('%Y-%m-%d %H:%M')}
    out = out or paths.results_file('training', 'D53_regression.json', 'D5')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + '.tmp', 'w') as fh: json.dump(res, fh, indent=1)
    os.replace(out + '.tmp', out); print('D.5.3', 'PASS' if ok else 'FAIL', '->', out)
    return res, out

def problems(res):
    """[] iff a D.5.3 result is complete and self-consistent under the R12 rule (no stamp check here: acceptance_jax.mark
    adds the commit, models and sha checks against the current tree)"""
    if not isinstance(res, dict): return ['D.5.3 result is not a JSON object']
    probs = [f'D.5.3 result lacks {k!r}' for k in REQUIRED_TOP if k not in res]
    if probs: return probs
    if res['rule'] != RULE: probs.append(f"D.5.3 rule {res['rule']!r} is not the R12 rule {RULE!r}")
    rows = res['rows']
    if not isinstance(rows, list) or len(rows) != N_ROWS: return probs + [f'D.5.3 has {len(rows) if isinstance(rows, list) else rows!r} rows, expected {N_ROWS}']
    keys = set()
    for i, r in enumerate(rows):
        miss = [k for k in REQUIRED_ROW if k not in r]
        if miss: probs.append(f'D.5.3 row {i} lacks {miss}'); continue
        keys.add((r['setting'], r['Nt']))
        v = row_verdict(r['err_clean'], r['cost_clean'], r['err_jaxlegacy'], r['cost_jaxlegacy'], r['clean_matches_pinned'])
        if not v['passed']: probs.append(f"D.5.3 row {i} ({r['setting']} Nt={r['Nt']}) fails the rule: d_err {v['rel_err_diff']:+.3%}, d_cost {v['rel_cost_diff']:+.3%}, clean matches pinned {r['clean_matches_pinned']}")
        if r['passed'] is not v['passed']: probs.append(f"D.5.3 row {i}: recorded passed={r['passed']!r}, recomputed {v['passed']}")
        for k in ('rel_err_diff', 'rel_cost_diff'):
            if not (isinstance(r[k], (int, float)) and abs(r[k] - v[k]) <= 1e-12): probs.append(f'D.5.3 row {i}: recorded {k} {r[k]!r} != recomputed {v[k]!r}')
    if len(keys) != N_ROWS and not any('lacks' in p for p in probs): probs.append(f'D.5.3 rows are not {N_ROWS} distinct settings: {sorted(keys)}')
    if res['pass'] is not True: probs.append('D.5.3 "pass" is not true')
    elif probs: probs.append('D.5.3 says "pass": true but its rows do not support it')
    return probs

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    r, _ = run(opt('--out', None), opt('--commit-file', None)); sys.exit(0 if r['pass'] else 1)
