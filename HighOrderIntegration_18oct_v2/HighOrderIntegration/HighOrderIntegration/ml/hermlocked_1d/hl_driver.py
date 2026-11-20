"""hl_driver.py -- the hermLOCKED (1-D) run driver (campaign spec v2, HERM_LOCKED_campaigns_spec_v2_20261118.md, Sections 3.3, 6.1, 9).

    python -B hl_driver.py plan --out <root>                         the plan table of Section 6.1 only (no run)
    python -B hl_driver.py run  --out <root> --arm on|off [--cases ...] [--rungs ...] --price-dir <dir>   (NOT before gate G2)

THE PRODUCTION PROTOCOL (benchmark/protocols.py, unchanged): ramp start (PR.START), constant dt = T / N_t, the linear back-end
PR.BACKEND (Banded by default: direct cyclic-banded solves), the semi-discrete Radau IIA reference of the job's reference cache
(hermes_core.case_eq: HOI_REF_DIR, runs never build), errors at T relative l2 / max (hermes_core.errors), the headline cost by the
stored campaign's own pricing code (hermes_core.price_record, convention hermes_1d_v1) on the (family, M) table of --price-dir.
THE SCHEME: integrators/sanaa/hermlocked.py, arm 'on' = every flag on (the campaign), arm 'off' = every flag off (today's HERM: the
identity / control arm).  No scheme option is accepted: the driver refuses every option of hermlocked.REFUSED_OPTS (and the scheme's
constructor refuses them again).  The plan table (case, rung, arm, output folder) is written BEFORE anything runs.
Records (hl_records.py): per run steps.csv, passes.csv, pieces.csv, start.csv, steps_ledger.csv, run_row.json and checks.json;
per campaign runs.csv, plan.csv and README_columns.md.

Cases: the 60 (setting, M) cells of jobs 1904765 (52, ml/hermes_1d_rerun/hermes_cases.py) and 1906611 (8, the low-q tier of
ml/hermes_1d_missing_M/hermes_cases.py); stored rungs = the code ladders (equal to the stored rows in all 60 cells: inventory item 1);
plus the fill-in rungs of FILL_RUNGS strictly between the cell's smallest and largest stored N_t; short = N_t - 3 < 10."""
import os, sys, json, math, time, socket, datetime, argparse, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..'))                      # .../HighOrderIntegration (package dir)
ROOT = os.path.dirname(PKG)                                                  # the dir holding the package
RERUN = os.path.join(PKG, 'ml', 'hermes_1d_rerun')
MISSING = os.path.join(PKG, 'ml', 'hermes_1d_missing_M')
for _p in (ROOT, RERUN, HERE):
    if _p not in sys.path: sys.path.insert(0, _p)

FILL_RUNGS = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
START_LEVELS = 3
ARMS = {'on': 'hermLOCKED_all_flags_on', 'off': 'hermLOCKED_all_flags_off'}
JOB_RERUN, JOB_MISSING = '1904765', '1906611'
FAMILY_WORDS = {'F1': 'heated rod (nonlinear conduction with a heater)', 'F2': 'hot spot (nonlinear conduction)', 'F3': 'viscous Burgers',
                'F4': 'bistable Burgers (reaction-advection-diffusion)', 'F5': 'low-Mach gas heating',
                'F6': 'advection-diffusion with varying velocity', 'F7': 'Fisher-KPP front', 'F8': 'Buckley-Leverett',
                'F9': 'Zeldovich combustion front', 'F11': 'cubic flux transport'}
import hl_records as _R
PLAN_COLUMNS = _R.PLAN_CSV          # the shared plan columns (section9.PLAN: case, rung, arm, output_folder, condition, source) + 1-D ADDED
ARM_SHORT = {'on': 'locked', 'off': 'control'}


# ------------------------------------------------------------------------------------------------ cases
def _missing_module():
    spec = importlib.util.spec_from_file_location('hermes_cases_missing_M_1906611', os.path.join(MISSING, 'hermes_cases.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def all_cases():
    """the 60 cells: [case dict (hermes_cases form) + 'job']"""
    import hermes_cases as HC
    out = [dict(c, job=JOB_RERUN) for c in HC.all_cases()]
    out += [dict(c, job=JOB_MISSING) for c in _missing_module().all_cases(which='lowq')]
    ids = [c['case_id'] for c in out]
    if len(ids) != len(set(ids)): raise SystemExit('hl_driver: duplicate case ids between the two jobs')
    return out


def case_words(c):
    kw = {k: v for k, v in c['kw'].items() if k != 'M'}
    w = FAMILY_WORDS.get(c['family'], c['family'])
    return w + (' (' + ', '.join(f'{k}={kw[k]}' for k in sorted(kw)) + ')' if kw else '') + f', M = {c["M"]}'


def rungs_for(ladder):
    """(stored rungs, fill-in rungs strictly between the smallest and the largest stored N_t)"""
    st = sorted(set(int(n) for n in ladder)); lo, hi = st[0], st[-1]
    return st, [n for n in FILL_RUNGS if lo < n < hi and n not in st]


def stored_verification(c, stored_json_dir=None):
    """how the stored rungs were verified: the local job-1904765 case JSON (HERMES rows) when given, else mseas-only"""
    if c['job'] == JOB_MISSING: return 'rungs from mseas, not verified locally (code ladder of job 1906611)'
    if not stored_json_dir: return 'code ladder of job 1904765 (local JSON not read)'
    import glob, hashlib
    pat = os.path.join(stored_json_dir, f"*__M{c['M']}.json")
    for f in glob.glob(_long(pat)) if os.name == 'nt' else glob.glob(pat):
        with open(f) as fh: d = json.load(fh)
        if d.get('case', {}).get('case_id') != c['case_id']: continue
        ns = sorted(int(r['Nt']) for r in d['rows'] if r['scheme'] == 'HERMES')
        ok = ns == sorted(set(int(n) for n in c['ladder']))
        return f"local JSON job 1904765 {'matches' if ok else 'DIFFERS'} ({os.path.basename(f)[-60:]}, HERMES rungs {ns})"
    return 'code ladder of job 1904765 (local JSON not found)'


def _long(p):
    p = os.path.abspath(p)
    return p if p.startswith('\\\\?\\') else '\\\\?\\' + p


def plan_rows(out_root, arm='on', cases=None, stored_json_dir=None):
    rows = []
    for c in (cases if cases is not None else all_cases()):
        from hermes_cases import make_eq
        T = float(make_eq(c).T)
        st, fill = rungs_for(c['ladder']); ver = stored_verification(c, stored_json_dir)
        for N in sorted(st + fill):
            rows.append(dict(case_code=c['case_id'], case_in_words=case_words(c), family=c['family'], M=c['M'], T=T, N_t=N, dt=T / N,
                             rung_source=('stored' if N in st else 'fill_in'), short=int(N - START_LEVELS < 10), arm=ARMS[arm],
                             output_folder=run_dir(out_root, c['case_id'], N, arm), stored_job=c['job'],
                             stored_rungs_verification=ver))
    return rows


def run_dir(out_root, case_id, N, arm):
    return os.path.join(out_root, 'runs', case_id, f'Nt{int(N):05d}__{ARMS[arm]}')


def to_plan(r, out_root):
    rel = os.path.relpath(r['output_folder'], out_root).replace(os.sep, '/')
    return dict(case=r['case_code'], rung=r['N_t'], arm=('locked' if r['arm'].endswith('_on') else 'control'), output_folder=rel,
                condition='always', source=('stored HERM rung' if r['rung_source'] == 'stored' else 'fill-in rung (spec 6.1 list)'),
                case_words=r['case_in_words'], family=r['family'], M=r['M'], T=r['T'], dt=r['dt'], short=r['short'], stored_job=r['stored_job'],
                stored_rungs_verification=r['stored_rungs_verification'])


def write_plan(out_root, rows):
    from hl_records import write_csv
    p = os.path.join(out_root, 'plan.csv'); write_csv(p, PLAN_COLUMNS, [to_plan(r, out_root) for r in rows])
    return p


# ------------------------------------------------------------------------------------------------ the scheme
def series_name(piece_tol=False, budget=19):
    """the campaign series of the late-evening ruling: piece tolerance {1e-7, 3e-10} x B {19, 13}, all six lock flags on"""
    return f"ptol{'3e-10' if piece_tol else '1e-7'}_B{int(budget)}"


SERIES = tuple((pt, b) for b in (19, 13) for pt in (False, True))


def build_scheme(eq, arm, piece_tol=False, budget=19, net=False, **opts):
    """hermLOCKED on the production back-end; arm 'on' | 'off'; every option of REFUSED_OPTS is refused (and any other option:
    the locked scheme takes none from the driver)"""
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    from HighOrderIntegration.benchmark import protocols as PR
    bad = sorted(k for k in opts if k in H.REFUSED_OPTS)
    if bad: raise ValueError(f'hl_driver: options {bad} are refused (hermlocked.REFUSED_OPTS)')
    if opts: raise ValueError(f'hl_driver: the locked scheme takes no option from the driver (got {sorted(opts)})')
    if arm not in ARMS: raise ValueError(f'hl_driver: arm {arm!r} not in {sorted(ARMS)}')
    flags = dict(H.FLAGS_LOCKED if arm == 'on' else H.FLAGS_TODAY, piece_tol=bool(piece_tol), budget=int(budget))   # tested switches
    s = H.make_hermlocked(eq, flags=dict(flags), net=bool(net), backend=PR.BACKEND)      # net: HERMES on the lock (ruling 8)
    return s, dict(s.hl_flags)


def provenance(s, flags, price_path='', price_sha='', ref=None, stamp=None):
    from hl_records import code_hashes, git_stamp
    hs = code_hashes()
    br, cm = (stamp or (None, None))
    if not br or not cm: br, cm = git_stamp(PKG)
    ref = ref or {}
    return dict(branch=br, commit=cm, sha256_hermlocked=hs['integrators/sanaa/hermlocked.py'], sha256_scheme_files=json.dumps(hs, sort_keys=True),
                flag_states=json.dumps(flags, sort_keys=True), preset='n/a (1-D)', backend=s.lin.name, price_table_id=price_path or '',
                price_table_sha256=price_sha or '', reference_id=ref.get('ref_path') or '', reference_sha256=ref.get('ref_hash') or '',
                node=socket.gethostname(), date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))


def run_one(case, N, arm, out_root, price_dir=None, eq=None, refp=None, stamp=None, write=True, piece_tol=False, budget=19, net=False,
            net_price_stored=None, prices=None):
    """one hermLOCKED run with its records -> (row, checks, scheme, recorder). eq / refp: given for toys (no reference cache);
    else hermes_core.case_eq (the job's reference cache, HOI_REF_DIR)."""
    import numpy as np
    import hermes_core as CO
    from HighOrderIntegration.benchmark import protocols as PR
    import hl_records as R
    if eq is None: eq, refp = CO.case_eq(case)
    refp = refp or {}
    s, flags = build_scheme(eq, arm, piece_tol=piece_tol, budget=budget, net=net)
    ser = '' if (not piece_tol and int(budget) == 19) else '__' + series_name(piece_tol, budget)
    tag = (ARMS[arm].replace('hermLOCKED', 'hermesLOCKED') if net else ARMS[arm]) + ser
    rid = f"{case['case_id']}_N{int(N)}_{ARM_SHORT[arm]}" + ('_hermes' if net else '') + ser.replace('__', '_')     # <case_code>_N<N>_<arm>[_hermes][_series]
    rec = R.HLRecorder(rid).attach(s)
    T = float(eq.T); fail = ''
    try:
        u = s.advance(eq.u0(), T / N, T, start=PR.START)
        if u is None: fail = 'advance returned None (non-finite or blow-up guard)'
    except Exception as e:
        u = None; fail = f'{type(e).__name__}: {str(e)[:200]}'
    rec.finish()
    try: e2, ei = CO.errors(eq, u) if refp.get('ref_path') or refp.get('ref_hash') else (math.nan, math.nan)
    except Exception: e2, ei = math.nan, math.nan
    status = 'failed' if fail else ('ok' if (u is not None and np.all(np.isfinite(u))) else 'unstable')
    if status == 'ok' and refp.get('ref_hash') and not math.isfinite(e2): status = 'unstable'
    ppath = psha = ''
    if prices is not None: prices = dict(prices); ppath, psha = prices.pop('__path__', ''), prices.pop('__sha__', '')
    elif price_dir:
        from HighOrderIntegration.benchmark import group as BG
        prices, ppath, psha = BG.load_price_table(price_dir, case['family'], case['M'])
    meta = provenance(s, flags, ppath, psha, refp, stamp)
    meta.update(net_price_stored=net_price_stored, T=T, arm=tag, case_code=case['case_id'], case_in_words=case_words(case), M_or_grid=int(case['M']), N=int(N), dt=T / N,
                time_window=f'0..{T!r}', status=status, reason=fail, time_reached=float(s.hist[-1][0]) if getattr(s, 'hist', None) else 0.0,
                short=int(int(N) - START_LEVELS < 10), err_T_rel_l2=e2, err_T_rel_linf=ei, reference_floor=refp.get('ref_floor', math.nan))
    row = R.run_row(s, rec, meta, prices)
    checks = R.check_run(s, rec, row, T, int(N), flags, prices)
    if write:
        d = run_dir(out_root, case['case_id'], N, arm) + ('__hermes' if net else '') + ser
        sr = R.write_run(d, rec, row)
        with open(os.path.join(d, 'checks.json'), 'w') as fh:
            json.dump([dict(check=n, ok=o, detail=dt) for n, o, dt in checks], fh, indent=1)
        R.write_csv(os.path.join(out_root, 'runs.csv'), R.RUNS_CSV, [sr], append=True)
    return row, checks, s, rec


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('mode', choices=('plan', 'run'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--arm', choices=sorted(ARMS), default='on')
    ap.add_argument('--cases', nargs='*', default=None)
    ap.add_argument('--rungs', nargs='*', type=int, default=None)
    ap.add_argument('--price-dir', default=None)
    ap.add_argument('--stored-json-dir', default=None, help='local job-1904765 case JSON folder (plan verification only)')
    ap.add_argument('--stamp', nargs=2, default=None, metavar=('BRANCH', 'COMMIT'), help='when the tree has no git (mseas deploy)')
    a = ap.parse_args(argv)
    cases = all_cases()
    if a.cases: cases = [c for c in cases if c['case_id'] in set(a.cases) or c['key'] in set(a.cases)]
    rows = plan_rows(a.out, a.arm, cases, a.stored_json_dir)
    if a.rungs: rows = [r for r in rows if r['N_t'] in set(a.rungs)]
    os.makedirs(a.out, exist_ok=True)
    p = write_plan(a.out, rows)
    import hl_records as R
    with open(os.path.join(a.out, 'README_columns.md'), 'w') as fh: fh.write(R.readme_columns_md())
    print(f'plan: {len(rows)} runs -> {p}', flush=True)
    if a.mode == 'plan': return 0
    if not a.price_dir: raise SystemExit('run: --price-dir is required (the stored (family, M) tables)')
    byid = {c['case_id']: c for c in cases}
    nbad = 0
    for r in rows:
        row, checks, _s, _rec = run_one(byid[r['case_code']], r['N_t'], a.arm, a.out, a.price_dir,
                                        stamp=(tuple(a.stamp) if a.stamp else None))
        fails = [n for n, ok, _d in checks if not ok]
        nbad += bool(fails)
        print(f"{r['case_code']:40s} N {r['N_t']:4d} {row['status']:8s} C {row['C']} checks {'OK' if not fails else 'FAIL ' + '; '.join(fails)}", flush=True)
        if fails: print('STOP: a Section 10 check failed (spec: a failed check is a STOP)', flush=True); return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
