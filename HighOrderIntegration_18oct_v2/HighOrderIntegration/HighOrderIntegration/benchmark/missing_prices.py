"""benchmark/missing_prices.py -- glue of scripts/submit_comparators_missing_prices.sh (cost lane fix, Sanaa 21 Oct).

SGE job 1903655 (scripts/submit_cost_v1_comparators_and_v2.sh) ended exit=1: 38 comparator pairs (T1hiM 20, T5hiM 18) failed with
PricingError (unpriced counted keys). The fix job appends ONLY the missing keys to the 18 shared tables (benchmark/prices.py
--append: old csv bytes kept verbatim) and reruns exactly the not-done pairs. This module holds the checks around that:

  python -m HighOrderIntegration.benchmark.missing_prices tables   --price-dir D [--require]
         the 18 shared tables F1..F6 x M 512/1024/2048: present / missing (--require: exit 2 on any missing; no table is created)
  python -m ... snapshot --price-dir D --run-out R --phase before|after
         before: size + sha256 of every csv/json, a byte copy of every csv in R/json/prices_before/ (for `cmp -n`), provenance
         json R/json/provenance_prices.json; after: the new size + sha256 added to the same json
  python -m ... verify   --price-dir D --run-out R
         every new csv STARTS WITH the old bytes (sha256 of the prefix == the recorded old sha256) and loads (no duplicate,
         finite prices); records keys added per table (from the csv itself). Exit 2 on any violation.
  python -m ... coverage --price-dir D [--groups T1hiM,T5hiM]
         every key named by a PricingError failure row (results/testing/csv/failures/<group>/*.csv, error column, regex
         NO_PRICE_RE) is now in its table (family / M of the row, table name = benchmark.group.price_table_name). Exit 2 when
         a key is still missing for a pair without a done marker, or when no PricingError row is found at all.
  python -m ... todo     --groups G --schemes S --M 512,1024,2048 [--expect 38] [--allow-count-mismatch]
         the not-done pair count of comparators.plan (status todo), the wall rule the pair tasks get (comparators.TIMING_ENV,
         must be 1 warm-up + 3 timed), existing rung rows of the todo pairs (kept on resume unless HOI_RERUN_MMIN), and a
         runtime estimate from the done markers of the same settings. Last line 'TODO <n>'. Exit 3 on a count mismatch.
  python -m ... wall-rules [--groups T1hiM,T5hiM]
         wall_rule tally of the comparator rows per (group, M, scheme): the population the stage-2 plots draw.
stdlib + package modules only (lazy)."""
import os, sys, re, csv, json, glob, shutil, hashlib, argparse

FAMILIES = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6')
MS = (512, 1024, 2048)
GROUPS = ('T1hiM', 'T5hiM')
NO_PRICE_RE = re.compile(r"no price for counted key '([^']+)'")
WALL_RULE_REQUIRED = {'HOI_TIMING_REPEATS': '3', 'HOI_TIMING_WARMUP': '1'}   # Sanaa ruling 21 Oct: 1 discarded warm-up + median of 3
PROV = 'provenance_prices.json'


def _list(s, cast=str): return [cast(x) for x in re.split(r'[,\s]+', str(s or '')) if x.strip()]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def table_paths(price_dir, families=FAMILIES, Ms=MS):
    """[(family, M, csv path, json path)] of the shared tables, families outer"""
    return [(F, int(M), os.path.join(price_dir, 'csv', f'prices_{F}_M{int(M)}.csv'), os.path.join(price_dir, 'json', f'prices_{F}_M{int(M)}.json'))
            for F in families for M in Ms]


def _keys(csvp):
    with open(csvp, newline='') as fh: return [r['key'] for r in csv.DictReader(fh)]


# ------------------------------------------------------------------ tables / snapshot / verify ----------------------------------
def cmd_tables(price_dir, require=False):
    miss = []
    for F, M, c, _ in table_paths(price_dir):
        ok = os.path.isfile(c); miss += [] if ok else [c]
        print(f"  table {F} M={M:<5d} {'present' if ok else 'MISSING'}  {c}" + (f'  ({len(_keys(c))} keys)' if ok else ''))
    print(f'tables: {18 - len(miss)}/18 present in {price_dir}')
    if miss and require:
        print(f'ERROR: {len(miss)} shared table(s) missing (this job never creates a table): ' + ' '.join(miss), file=sys.stderr)
        return 2
    return 0


def _prov_path(run_out): return os.path.join(run_out, 'json', PROV)


def _load_prov(run_out):
    p = _prov_path(run_out)
    if os.path.isfile(p):
        with open(p) as fh: return json.load(fh)
    return {}


def _save_prov(run_out, doc):
    p = _prov_path(run_out); os.makedirs(os.path.dirname(p), exist_ok=True); tmp = f'{p}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(tmp, p)


def cmd_snapshot(price_dir, run_out, phase, reason=''):
    doc = _load_prov(run_out); doc.setdefault('tables', {}); doc['price_dir'] = os.path.abspath(price_dir)
    if reason: doc['reason'] = reason
    bdir = os.path.join(run_out, 'json', 'prices_before')
    for F, M, c, j in table_paths(price_dir):
        name = os.path.basename(c); t = doc['tables'].setdefault(name, dict(family=F, M=M, csv=c, json=j))
        if not os.path.isfile(c):
            print(f'ERROR: snapshot {phase}: table missing {c}', file=sys.stderr); return 2
        rec = dict(csv_size=os.path.getsize(c), csv_sha256=sha256_file(c), n_keys=len(_keys(c)),
                   json_sha256=sha256_file(j) if os.path.isfile(j) else '')
        if phase == 'before':
            os.makedirs(bdir, exist_ok=True); cp = os.path.join(bdir, name); shutil.copyfile(c, cp)
            if sha256_file(cp) != rec['csv_sha256']: print(f'ERROR: snapshot copy of {c} differs', file=sys.stderr); return 2
            rec['copy'] = cp
        t[phase] = rec
        print(f"  {phase:6s} {name:28s} {rec['csv_size']:9d} B  sha256 {rec['csv_sha256']}  keys {rec['n_keys']}")
    _save_prov(run_out, doc); print(f'snapshot {phase}: {len(doc["tables"])} tables -> {_prov_path(run_out)}')
    return 0


def cmd_verify(price_dir, run_out):
    """each new csv starts with the old bytes (sha256 of the old-size prefix == old sha256), loads, keeps every old key"""
    from . import ledger as LG
    doc = _load_prov(run_out); bad = []; tot = 0
    for F, M, c, _ in table_paths(price_dir):
        name = os.path.basename(c); t = doc.get('tables', {}).get(name, {}); b = t.get('before')
        if not b: bad.append(f'{name}: no before-snapshot'); continue
        with open(c, 'rb') as fh: new = fh.read()
        if len(new) < b['csv_size'] or hashlib.sha256(new[:b['csv_size']]).hexdigest() != b['csv_sha256']:
            bad.append(f'{name}: the new csv does not start with the old {b["csv_size"]} bytes (sha256 {b["csv_sha256"]})'); continue
        try: tab = LG.load_prices(F, M, price_dir)
        except Exception as e: bad.append(f'{name}: load_prices failed: {type(e).__name__}: {e}'); continue
        with open(b['copy'], newline='') as fh: old_keys = [r['key'] for r in csv.DictReader(fh)]
        with open(b['copy'], newline='') as fh: old_tab = {r['key']: r['median_s'] for r in csv.DictReader(fh)}
        lost = [k for k in old_keys if k not in tab]
        changed = [k for k in old_keys if k in tab and float(old_tab[k]) != tab[k]]
        if lost or changed: bad.append(f'{name}: old keys lost {lost[:5]} / prices changed {changed[:5]}'); continue
        added = [k for k in tab if k not in set(old_keys)]; tot += len(added)
        t['added_keys'] = added; t['n_added'] = len(added); t['prefix_verified'] = True
        print(f'  verify {name:28s} old {b["csv_size"]} B prefix sha256 OK; +{len(added)} keys')
    _save_prov(run_out, doc)
    for m in bad: print(f'ERROR: verify: {m}', file=sys.stderr)
    print(f'verify: {18 - len(bad)}/18 tables keep their old bytes; {tot} keys added')
    return 2 if bad else 0


# ------------------------------------------------------------------ coverage of the failure rows -------------------------------
def failure_rows(groups=GROUPS):
    """[(group, path, row)] of every failure csv of the groups (benchmark.group.failure_path layout)"""
    from .. import paths
    out = []
    for g in groups:
        for p in sorted(glob.glob(os.path.join(paths.results_dir('testing', 'csv', 'failures', g), '*.csv'))):
            with open(p, newline='') as fh:
                for r in csv.DictReader(fh): out.append((g, p, r))
    return out


def _done_of_failure(group, fpath):
    """the done marker of the pair of a failure row (same stem: <label>__N<M>__<scheme>)"""
    from .. import paths
    stem = os.path.splitext(os.path.basename(fpath))[0]
    return os.path.join(paths.results_dir('testing', 'json', 'done', group), stem + '.json')


def cmd_coverage(price_dir, groups=GROUPS):
    from . import group as G, ledger as LG
    mp = G.parse_family_key(''); tabs = {}; n_rows = n_open = 0; miss = []; warn = []
    for g, p, r in failure_rows(groups):
        keys = sorted(set(NO_PRICE_RE.findall(r.get('error', '') or '')))
        if not keys: continue
        n_rows += 1; done = os.path.exists(_done_of_failure(g, p)); n_open += 0 if done else 1
        F, M = r.get('family', ''), int(float(r.get('M', 0) or 0)); t = G.price_table_name(F, mp)
        if (t, M) not in tabs:
            try: tabs[(t, M)] = LG.load_prices(t, M, price_dir)
            except Exception as e: tabs[(t, M)] = None; print(f'ERROR: coverage: table {t} M={M}: {type(e).__name__}: {e}', file=sys.stderr)
        tab = tabs[(t, M)]
        for k in keys:
            if tab is not None and k in tab: continue
            (warn if done else miss).append(f'{g} {os.path.basename(p)}: key {k!r} not in prices_{t}_M{M}.csv')
    print(f'coverage: {n_rows} PricingError failure rows ({n_open} without a done marker) in {", ".join(groups)}; '
          f'{len(miss)} missing key(s) on open pairs, {len(warn)} on done (superseded) pairs')
    for m in warn: print(f'  WARNING (done pair): {m}')
    for m in miss: print(f'ERROR: coverage: {m}', file=sys.stderr)
    if n_rows == 0:
        print('ERROR: coverage: no PricingError failure row found (wrong HOI_RESULTS?): the check would be vacuous', file=sys.stderr); return 2
    return 2 if miss else 0


# ------------------------------------------------------------------ todo count, wall rule, estimate ----------------------------
def wall_rule_of(env):
    return f"warmup{int(env.get('HOI_TIMING_WARMUP', 1))}_median{max(int(env.get('HOI_TIMING_REPEATS', 3)), 1)}"


def _rung_rows(d):
    """existing rung rows of a pair (rows dir, <label>__N<M>_Nt<k>...__<scheme>.csv) -> [path]"""
    from .. import paths
    pat = os.path.join(paths.rows_dir(d['group']), f"{d['label']}__N{int(d['M'])}_Nt*__{d['scheme']}.csv")
    return sorted(glob.glob(pat))


def _wall_rule_of_row(p):
    try:
        with open(p, newline='') as fh: return next(csv.DictReader(fh)).get('wall_rule', '') or '(none)'
    except (OSError, StopIteration): return '(unreadable)'


def cmd_todo(groups, schemes, Ms, expect=None, allow=False):
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import comparators as C
    env = dict(C.TIMING_ENV); rule = wall_rule_of(env)
    print(f'pair-task timing env (comparators.TIMING_ENV): {json.dumps(env, sort_keys=True)} -> wall rule {rule}')
    if {k: env.get(k) for k in WALL_RULE_REQUIRED} != WALL_RULE_REQUIRED:
        print(f'ERROR: comparators.TIMING_ENV must be {WALL_RULE_REQUIRED} (1 discarded warm-up + median of 3)', file=sys.stderr); return 2
    items, excluded = C.plan(groups, schemes, Ms)
    todo = [d for d in items if not d['done']]
    print(f'plan: {len(items)} pairs, {len(items) - len(todo)} done (skipped), {len(todo)} todo, {len(excluded)} excluded')
    by = {}
    for d in todo: by.setdefault((d['group'], d['M'], d['family'], d['scheme']), []).append(d)
    cells = sorted(by.items())
    for (g, M, F, s), L in cells[:40]: print(f'  todo {g:6s} M={M:<5d} {F} {s:10s} x{len(L)}')
    if len(cells) > 40: print(f'  ... {len(cells) - 40} more (group, M, family, scheme) cells')
    rr = {}; nrow = 0
    for d in todo:
        for p in _rung_rows(d): nrow += 1; w = _wall_rule_of_row(p); rr[w] = rr.get(w, 0) + 1
    print(f'existing rung rows of the todo pairs: {nrow} ' + (json.dumps(rr, sort_keys=True) if rr else '') +
          ('  (rerun and overwritten: the job sets HOI_RERUN_MMIN=512 for the pool unless --keep-rung-rows)' if nrow else ''))
    est = []
    from .. import paths
    for d in todo:                                              # same setting, other schemes, done: their wall_s (old 1-run rule)
        dd = paths.results_dir('testing', 'json', 'done', d['group']); ws = []
        for p in glob.glob(os.path.join(dd, f"{d['label']}__N{int(d['M'])}__*.json")):
            try:
                with open(p) as fh: ws.append(float(json.load(fh).get('wall_s', 'nan')))
            except (OSError, ValueError): pass
        ws = [w for w in ws if w == w]
        if ws: est.append((max(ws), d))
    if est:
        mx, d = max(est, key=lambda x: x[0])
        print(f'estimate: the slowest done scheme of a todo setting took {mx / 3600:.2f} h ({d["group"]} M={d["M"]} {d["label"]}) '
              f'under warmup0_median1; under {rule} each rung runs 4x => ~{4 * mx / 3600:.1f} h for a pair of that weight '
              f'(EXPRB43 is among the heaviest schemes: treat as a lower bound)')
    else: print('estimate: no done marker of a todo setting readable here (laptop): see the dry-run bound')
    print(f'TODO {len(todo)}')
    if expect is not None and len(todo) != int(expect):
        msg = f'not-done pairs {len(todo)} != expected {expect}'
        if allow: print(f'WARNING: {msg} (--allow-count-mismatch)'); return 0
        print(f'ERROR: {msg} (pass --allow-count-mismatch to run anyway)', file=sys.stderr); return 3
    return 0


def cmd_wall_rules(groups=GROUPS):
    from .. import paths
    tally = {}
    for g in groups:
        for p in sorted(glob.glob(os.path.join(paths.rows_dir(g), '*.csv'))):
            try:
                with open(p, newline='') as fh: r = next(csv.DictReader(fh))
            except (OSError, StopIteration): continue
            k = (g, r.get('M', ''), r.get('scheme', ''), r.get('wall_rule', '') or '(none)'); tally[k] = tally.get(k, 0) + 1
    rules = sorted({k[3] for k in tally})
    print(f'wall rules of the comparator rows ({", ".join(groups)}): {rules}')
    for (g, M, s, w), n in sorted(tally.items()): print(f'  {g:6s} M={M:>5s} {s:12s} {w:20s} rows {n}')
    if len(rules) > 1:
        print('NOTE: more than one wall rule among these rows: wall comparisons across schemes mix populations; '
              'the rule is per row (wall_rule column of csv/cost_v1_cells.csv)')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m HighOrderIntegration.benchmark.missing_prices')
    ap.add_argument('cmd', choices=('tables', 'snapshot', 'verify', 'coverage', 'todo', 'wall-rules'))
    ap.add_argument('--price-dir', default=''); ap.add_argument('--run-out', default='')
    ap.add_argument('--phase', choices=('before', 'after'), default='before'); ap.add_argument('--reason', default='')
    ap.add_argument('--require', action='store_true')
    ap.add_argument('--groups', default=','.join(GROUPS)); ap.add_argument('--schemes', default='')
    ap.add_argument('--M', default=','.join(map(str, MS)))
    ap.add_argument('--expect', type=int, default=None); ap.add_argument('--allow-count-mismatch', action='store_true')
    a = ap.parse_args(argv)
    need = lambda *xs: [x for x in xs if not getattr(a, x.replace('-', '_'))]
    req = {'tables': ('price-dir',), 'snapshot': ('price-dir', 'run-out'), 'verify': ('price-dir', 'run-out'), 'coverage': ('price-dir',)}
    lack = need(*req.get(a.cmd, ()))
    if lack: raise SystemExit(f'{a.cmd}: --{" --".join(lack)} required')
    groups = _list(a.groups)
    if a.cmd == 'tables': return cmd_tables(a.price_dir, a.require)
    if a.cmd == 'snapshot': return cmd_snapshot(a.price_dir, a.run_out, a.phase, a.reason)
    if a.cmd == 'verify': return cmd_verify(a.price_dir, a.run_out)
    if a.cmd == 'coverage': return cmd_coverage(a.price_dir, groups)
    if a.cmd == 'todo':
        from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import comparators as C
        return cmd_todo(groups, _list(a.schemes) or list(C.COMP), _list(a.M, int), a.expect, a.allow_count_mismatch)
    return cmd_wall_rules(groups)


if __name__ == '__main__':
    sys.exit(main())
