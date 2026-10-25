"""benchmark/arm_guard.py -- the hard arm / row checks of a HOI 1-D NN2-only campaign job (packaging, 23 Oct 2026). Exit 2 on any
refusal (never a warning); prints one OK line per check otherwise.

  python -m HighOrderIntegration.benchmark.arm_guard specs --keys k1,k2,...      # the full-T --arms string of these table arms
  python -m HighOrderIntegration.benchmark.arm_guard arms --arms 'k=scheme:o=v,...;...' --rules TAG
  python -m HighOrderIntegration.benchmark.arm_guard rows --rows DIR --arms SPEC --convention C --rules TAG
  python -m HighOrderIntegration.benchmark.arm_guard trace --trace DIR --arms SPEC --rules TAG
  python -m HighOrderIntegration.benchmark.arm_guard trace-subset --trace DIR --keys k1,k2 --out DIR2

specs: the 'k=spec;...' string of exactly these keys from benchmark/arm_tree.py ARMS, in table order (an unknown key or a
       placeholder among THEM = exit 2; placeholders of other, unrequested arms are not this job's business).
arms : (1) every key matches ^[A-Za-z0-9_]+$ and is unique; (2) every key is in benchmark/arm_tree.py ARMS (the one arm -> folder
       table) with exactly the table's spec, and no table arm is a placeholder; (3) the scheme is in integrators.registry.REGISTRY;
       (4) every option NAME is read somewhere in the deployed package (opts.get('x') / opts['x'] / 'x' in ...opts, scanned from the
       source on disk): an integrator ignores an unknown option silently, so a typo would run the wrong arm under the right name;
       (5) every arm is CONSTRUCTED through the production path (evaluate.parse_arms -> REGISTRY[scheme](eq, backend=protocols.BACKEND,
       **opts), as evaluate does) on one validation equation, so the constructor's own value checks run (pass_stop registered,
       pass_floor, pass_gate combinations, the net loads from HOI_MODELS); (6) the constructed integrator runs rule set TAG
       (rules_v), and under g6_20261023 its slow-pass threshold and stop-factor cap are both rhem3.G6_RATE (global rule 1).
rows : every row of DIR/rows_*.csv carries cost_convention == C AND scheme_rules == TAG; every arm of SPEC has rows; no row of an
       arm outside SPEC.
trace: every row of DIR/csv/runs.csv carries scheme_rules == TAG; every arm of SPEC is in it.
trace-subset: DIR2/csv/{runs,passes,rates,steps}.csv = the rows of DIR/csv/*.csv whose arm is one of the keys (rows copied as
       read, header kept), + DIR2/json/meta.json copied: the input of the stop-rule replay when some traced arms have no replay
       rule (they stay in the full trace; the job lists them as not replayed). Every key must have runs; exit 2 otherwise.
"""
import os, re, sys, csv, glob, argparse

KEY_RE = re.compile(r'^[A-Za-z0-9_]+$')
_OPT_PATTERNS = (re.compile(r"""opts\.get\(\s*['"]([A-Za-z0-9_]+)['"]"""), re.compile(r"""opts\[\s*['"]([A-Za-z0-9_]+)['"]\s*\]"""),
                 re.compile(r"""['"]([A-Za-z0-9_]+)['"]\s+(?:not\s+)?in\s+(?:self\.|s\.)?opts\b"""),
                 re.compile(r"""opts\.pop\(\s*['"]([A-Za-z0-9_]+)['"]"""))


class Refuse(Exception):
    pass


def pkg_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def known_options(root=None):
    """every option name the package reads from an integrator's opts (scanned from the source files on disk)"""
    root = root or pkg_root(); names = set()
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d != '__pycache__']
        for f in fn:
            if not f.endswith('.py'): continue
            with open(os.path.join(dp, f), encoding='utf-8', errors='replace') as fh: src = fh.read()
            for p in _OPT_PATTERNS: names.update(p.findall(src))
    return names


def _parse(spec):
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    keys = [e.split('=', 1)[0].strip() for e in str(spec or '').split(';') if e.strip()]
    if not keys: raise Refuse('no arm in the arm string')
    bad = [k for k in keys if not KEY_RE.match(k)]
    if bad: raise Refuse(f'arm key(s) {bad}: only [A-Za-z0-9_]')
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup: raise Refuse(f'duplicate arm key(s) {dup}')
    return keys, E.parse_arms(spec)


def check_arms(spec, rules, echo=print):
    from . import arm_tree as AT
    from ..integrators.registry import REGISTRY
    from ..integrators.sanaa import rhem3 as R3
    keys, arms = _parse(spec)
    for k in keys:
        if k not in AT.ARMS: raise Refuse(f'arm {k!r} is not in benchmark/arm_tree.py ARMS (no folder name): add it there')
        if AT.is_placeholder(k): raise Refuse(f'arm {k!r} is a placeholder in arm_tree.ARMS (no spec)')
        # 25 Oct: a job may run the table arm under another rule set by appending rules_v=<the job's rules> (g7 / g8 campaigns);
        # the suffix is accepted only with exactly the --rules tag, everything before it must be the table's spec
        ents = [e.strip() for e in spec.split(';')]
        for sfx in (f',rules_v={rules}', f':rules_v={rules}'):
            ents = [e[:-len(sfx)] if e.endswith(sfx) else e for e in ents]
        if f'{k}={AT.ARMS[k]["spec"]}' not in ents:
            raise Refuse(f'arm {k!r}: the job spec differs from arm_tree.ARMS spec {AT.ARMS[k]["spec"]!r}')
    echo(f'arm_guard: {len(keys)} arm keys plain, unique, in the arm table with its spec')
    known = known_options()
    for k, (scheme, opts) in arms.items():
        if scheme not in REGISTRY: raise Refuse(f'arm {k}: scheme {scheme!r} is not in REGISTRY')
        unk = sorted(o for o in opts if o not in known)
        if unk: raise Refuse(f'arm {k}: unknown option(s) {unk} (no module of the package reads them)')
    echo(f'arm_guard: every scheme registered, every option name read by the package ({len(known)} known names)')
    if rules not in R3.RULES_V: raise Refuse(f'scheme-rules tag {rules!r} is not one of rhem3.RULES_V {R3.RULES_V}')
    from . import protocols as PR
    from ..ml.training import splits
    fam, kw, _ = next(iter(splits.settings('val')))
    eq = splits.make_equation(fam, kw)
    for k, (scheme, opts) in arms.items():
        try: s = REGISTRY[scheme](eq, backend=PR.BACKEND, **dict(opts))
        except Exception as e: raise Refuse(f'arm {k}: the constructor refused {scheme}:{opts}: {type(e).__name__}: {e}')
        rv = getattr(s, 'rules_v', None)
        if rv != rules: raise Refuse(f'arm {k}: the integrator runs rules_v={rv!r}, required {rules!r}')
        if rules in (R3.RULES_G6, R3.RULES_G7, getattr(R3, 'RULES_G8', R3.RULES_G7)):      # g7 / g8 keep g6 rule 1
            pr, qc = float(s._picard_rate), float(s._qcap)
            if pr != R3.G6_RATE or qc != R3.G6_RATE:
                raise Refuse(f'arm {k}: picard_rate {pr} / stop-factor cap {qc}, rule 1 requires both = {R3.G6_RATE}')
        echo(f'arm_guard: {k:28s} constructed ({type(s).__name__}, rules_v {rv}, picard_rate {s._picard_rate}, qcap {s._qcap})')
    return keys


def specs(keys):
    from . import arm_tree as AT
    ks = [k.strip() for k in str(keys or '').split(',') if k.strip()]
    if not ks: raise Refuse('specs: no key')
    bad = [k for k in ks if k not in AT.ARMS]
    if bad: raise Refuse(f'arm(s) {bad} not in benchmark/arm_tree.py ARMS')
    ph = [k for k in ks if AT.is_placeholder(k)]
    if ph: raise Refuse(f'arm(s) {ph} are placeholders in arm_tree.ARMS (no spec)')
    return ';'.join(f'{k}={AT.ARMS[k]["spec"]}' for k in AT.ARMS if k in ks)


def _read(path):
    with open(path, newline='') as fh: return list(csv.DictReader(fh))


def check_rows(rows_dir, spec, convention, rules, echo=print):
    keys, _ = _parse(spec)
    files = sorted(glob.glob(os.path.join(rows_dir, 'rows_*.csv')))
    if not files: raise Refuse(f'no rows_*.csv in {rows_dir}')
    n = 0; per = {k: 0 for k in keys}; bad_c = bad_r = 0; extra = set(); ex = []
    for p in files:
        for r in _read(p):
            n += 1; a = r.get('arm', '')
            if a in per: per[a] += 1
            else: extra.add(a)
            if r.get('cost_convention') != convention: bad_c += 1; ex.append(f"{os.path.basename(p)} {a} {r.get('label')}: cost_convention {r.get('cost_convention')!r}")
            if r.get('scheme_rules') != rules: bad_r += 1; ex.append(f"{os.path.basename(p)} {a} {r.get('label')}: scheme_rules {r.get('scheme_rules')!r}")
    if bad_c or bad_r:
        raise Refuse(f'{bad_c} of {n} rows not on cost convention {convention}, {bad_r} not on scheme rules {rules}; first: ' + '; '.join(ex[:5]))
    if extra: raise Refuse(f'rows of arm(s) outside this job: {sorted(extra)}')
    none = [k for k, v in per.items() if v == 0]
    if none: raise Refuse(f'arm(s) with no row: {none}')
    echo(f'arm_guard: {n} rows in {len(files)} files, all on cost convention {convention} AND scheme rules {rules}; rows per arm: '
         + ', '.join(f'{k} {v}' for k, v in per.items()))
    return n


def check_trace(trace_dir, spec, rules, echo=print):
    keys, _ = _parse(spec)
    p = os.path.join(trace_dir, 'csv', 'runs.csv')
    if not os.path.exists(p): raise Refuse(f'no {p}')
    rows = _read(p)
    bad = [r for r in rows if r.get('scheme_rules') != rules]
    if bad: raise Refuse(f'{len(bad)} of {len(rows)} trace runs not on scheme rules {rules} (first: {bad[0].get("arm")} {bad[0].get("scheme_rules")!r})')
    miss = sorted(set(keys) - {r.get('arm') for r in rows})
    if miss: raise Refuse(f'trace has no run of arm(s) {miss}')
    echo(f'arm_guard: {len(rows)} trace runs, all on scheme rules {rules}, every arm present')
    return len(rows)


def trace_subset(trace_dir, keys, out, echo=print):
    import shutil
    ks = [k.strip() for k in str(keys or '').split(',') if k.strip()]
    if not ks: raise Refuse('trace-subset: no key')
    os.makedirs(os.path.join(out, 'csv'), exist_ok=True); os.makedirs(os.path.join(out, 'json'), exist_ok=True)
    n = {}
    for t in ('runs', 'passes', 'rates', 'steps'):
        p = os.path.join(trace_dir, 'csv', f'{t}.csv')
        if not os.path.exists(p): raise Refuse(f'no {p}')
        with open(p, newline='') as fh:
            r = csv.DictReader(fh); hdr = list(r.fieldnames or [])
            if 'arm' not in hdr: raise Refuse(f'{p} has no arm column')
            rows = [x for x in r if x.get('arm') in ks]
        with open(os.path.join(out, 'csv', f'{t}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=hdr); w.writeheader(); w.writerows(rows)
        n[t] = len(rows)
        if t == 'runs':
            miss = sorted(set(ks) - {x.get('arm') for x in rows})
            if miss: raise Refuse(f'trace-subset: no traced run of arm(s) {miss}')
    m = os.path.join(trace_dir, 'json', 'meta.json')
    if os.path.exists(m): shutil.copyfile(m, os.path.join(out, 'json', 'meta.json'))
    echo(f'arm_guard: trace subset of arms {ks} -> {out}: ' + ', '.join(f'{t} {v}' for t, v in n.items()))
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m HighOrderIntegration.benchmark.arm_guard', description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=('specs', 'arms', 'rows', 'trace', 'trace-subset'))
    ap.add_argument('--arms'); ap.add_argument('--rules'); ap.add_argument('--keys')
    ap.add_argument('--rows'); ap.add_argument('--convention'); ap.add_argument('--trace'); ap.add_argument('--out')
    a = ap.parse_args(argv)
    try:
        if a.what == 'specs': print(specs(a.keys)); return 0
        if a.what == 'trace-subset':
            if not (a.trace and a.keys and a.out): raise Refuse('trace-subset: --trace, --keys and --out are required')
            trace_subset(a.trace, a.keys, a.out); return 0
        if not (a.arms and a.rules): raise Refuse(f'{a.what}: --arms and --rules are required')
        if a.what == 'arms': check_arms(a.arms, a.rules)
        elif a.what == 'rows':
            if not (a.rows and a.convention): raise Refuse('rows: --rows and --convention are required')
            check_rows(a.rows, a.arms, a.convention, a.rules)
        else:
            if not a.trace: raise Refuse('trace: --trace is required')
            check_trace(a.trace, a.arms, a.rules)
    except Refuse as e:
        print(f'arm_guard: REFUSED (exit 2): {e}', flush=True); return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
