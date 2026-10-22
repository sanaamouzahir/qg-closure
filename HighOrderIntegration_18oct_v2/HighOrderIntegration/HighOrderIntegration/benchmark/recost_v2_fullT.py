"""benchmark/recost_v2_fullT.py -- cost lane v1 (Sanaa 21 Oct): re-cost of the v2 full-T comparison, SANAA5-ML-v2 (NN
predictor + NN estimator) against rHEM3 exact, with the NEW ledger counts and the SHARED (family, M) price tables.
Part (b) of the combined job scripts/submit_cost_v1_comparators_and_v2.sh (part (a) = the comparators driver's own `run`).

SETTINGS (the earlier full-T study, ml/validation/fullT.py, reused as code: setting / equation / make / _hooks / NT_CHOICE)
  families F1 F2 F3 F4 F6, the FIRST validation setting of each family (splits.settings('val') at M = 512), run at M;
  T = the validation data's T (F4 T = 2); Nt = fullT.NT_CHOICE (F1 6, F2 6, F3 24, F4 48, F6 12); dt = T / Nt; ramp start;
  Banded back-end; picard_rate 0.5 and 0.9 (both arms of a pair at the same rate); arms fullT.ARMS: ML = SANAA5-ML-v2
  (estimator3_v2 + predictor3_v2, theta 0.2), exact = rHEM3 (theta 0.1). M = 512, 1024, 2048 (default).

STAGES (each a separate CLI call of this module; the job script orders them)
  prices   stage 0, ALONE, sequential: (i) the shared tables <price-dir>/csv/prices_<F>_M<M>.csv of F1..F6 (both parts) by
           the benchmark/prices.py CLI, family default constructor, --state u0 --gmres-m-max 1000 (a table present is reused;
           the comparator pool then reads the same files);
           (ii) the ML arm's nn[<net>] / feat[<set>] keys appended to the v2 families' shared tables by lane B5's helper
           price_arm_nets('SANAA5-ML-v2', <the run's equation>, <table>) (subcommand `netprices`, one subprocess per (F, M)).
  runs     the pool (nnpred_nnest_runs.run_pool, single-threaded subprocesses): first the Radau reference per (F, M)
           (fullT.reference, kept when present), then one task per (F, M, Nt, arm, picard_rate) (subcommand `cell`).
           A cell: 1 discarded warm-up run + R = 3 runs (wall = median of the R) (fresh integrator each), each with its ledger active (PathLedger: the
           Ledger API counts, keyed by the full component PATH so nested components are separable; innermost component =
           the standard ledger counts, which are what is priced). Counts, final state and pred_used must agree across runs.
           Writes json/cells/<tag>.json (counts by path and by innermost component + key, old Counters FIELDS, walls,
           provenance), csv/cells/<tag>.csv (one row), npz/cells/<tag>.npz (u(T)). Resume-safe: a cell with its json
           (status ok) is skipped.
  summary  csv/v2_cells.csv (every cell), csv/summary_v2_vs_exact.csv (per (F, M, Nt, picard_rate): ML / exact ratio in
           Cmeas (new) and wall, next to the OLD ratios of recost_v2_fullT_old_ratios.csv, + the gap decomposition), and
           the Cmeas / wall plots + order / stability tables through perf_plots.plot_cost_v1 (lane B5) for the v2 cells
           and for each comparator group's rows dir.

PASSES = Counters.nnewton (rhem3 corrections(): one per correction pass, Picard or Newton mode, whole run incl. the start);
passes_per_step = (nnewton - nnewton at the end of the start) / nsteps (the old study's column).

GAP DECOMPOSITION (f-equivalents, per pair; gap = Cmeas_ML - Cmeas_exact)
  path cost C[X] = sum over charges whose component PATH contains X, keys nn[...] and paths through 'feat' excluded
  (a) extra passes   = (P_ML - P_ex) x cbar, cbar = (C[pass]_ML + C[pass]_ex) / (P_ML + P_ex)
  (b) skipped exact estimate = C[est]_ML - C[est]_ex   (negative = saving; the ML est path keeps alpha + the est_check estimates)
  (c) NN + features  = (C_nn + C_feat)_ML - (C_nn + C_feat)_ex   (C_nn = all nn[...] keys, C_feat = every charge under 'feat')
  (d) predictor      = C[pred]_ML - C[pred]_ex   (reported; not part of the a+b+c check)
  residual_abc = gap - (a + b + c); residual_abcd = residual_abc - d. Components 'est' / 'pass' / 'pred' come from the scheme
  code (lane B4a); while absent their path costs are 0 and the residual carries everything (column comp_missing names them).

  python -m HighOrderIntegration.benchmark.recost_v2_fullT plan    [--M 512,1024] [--with-2048] [--picard-rates 0.5,0.9]
  python -m HighOrderIntegration.benchmark.recost_v2_fullT prices  --out DIR --price-dir PDIR [--M ...] [--dry-run]
  python -m HighOrderIntegration.benchmark.recost_v2_fullT runs    --out DIR --price-dir PDIR --pool N [--repeats 5] [--dry-run]
  python -m HighOrderIntegration.benchmark.recost_v2_fullT summary --out DIR [--comparator-groups T1hiM,T5hiM] [--comparators-only]
  (--comparators-only: only <out>/comparators/<group>/ is written, the v2 cells / summary / plots are not read or touched)
  (internal: netprices F M --price-dir PDIR ; ref F M ; cell F M arm pr Nt --out DIR --price-dir PDIR --repeats R)"""
import os, sys, csv, json, math, time, socket, subprocess

FAMILIES = ('F1', 'F2', 'F3', 'F4', 'F6')
NT = {'F1': 6, 'F2': 6, 'F3': 24, 'F4': 48, 'F6': 12}          # == ml/validation/fullT.NT_CHOICE (checked in `cell`)
ARMS = ('ML', 'exact')
PICARD_RATES = (0.5, 0.9)
M_DEFAULT = (512, 1024, 2048); M_2048 = 2048; M_MIN = 512     # 2048 on by default (Sanaa 21 Oct); --with-2048 kept as a no-op alias
REPEATS = 3                     # Sanaa ruling 21 Oct: 1 warm-up discarded + 3 timed runs, wall = MEDIAN
OLD_RATIOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recost_v2_fullT_old_ratios.csv')
THREAD_ENV = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
PKG = 'HighOrderIntegration'

def _py(): return os.environ.get('PYTHON') or sys.executable
def _list(s, cast=str): return [cast(x) for x in str(s).replace(':', ',').replace(' ', ',').split(',') if x.strip()]
def tag(F, M, Nt, arm, pr): return f'{F}__N{int(M)}__Nt{int(Nt)}__{arm}__pr{float(pr):g}'
def check_M(Ms):
    bad = [m for m in Ms if int(m) < M_MIN]
    if bad: raise SystemExit(f'M {bad}: every M must be >= {M_MIN}')
    return [int(m) for m in Ms]

# ------------------------------------------------------------------ ledger keyed by component path ---------------------------
def _ledger():
    from . import ledger as LG
    return LG

def make_path_ledger():
    LG = _ledger()
    class PathLedger(LG.Ledger):
        """Ledger API counts, keyed (component path 'main/start/est', key); innermost() = the standard Ledger counts"""
        __slots__ = ()
        def charge(self, key, k=1):
            if self._supp: return
            if type(k) is not int:
                if isinstance(k, bool) or not float(k).is_integer(): raise ValueError(f'ledger.charge({key!r}): non-integer count {k!r}')
                k = int(k)
            if k < 0: raise ValueError(f'ledger.charge({key!r}): negative count {k}')
            ck = ('/'.join(self._comp), key); c = self.counts; c[ck] = c.get(ck, 0) + k
    return PathLedger()

def innermost(path_counts):
    out = {}
    for (p, key), n in path_counts.items():
        ck = (p.rsplit('/', 1)[-1], key); out[ck] = out.get(ck, 0) + n
    return out

def path_costs(path_counts, prices):
    """f-equivalent costs by path class: C_nn (nn[...] keys), C_feat (charges under 'feat'), and per X in est/pass/pred/start
    C_path_X (path contains X, nn keys and 'feat' paths excluded). ValueError on an unpriced key."""
    pf = float(prices['f']); out = dict(C_nn=0.0, C_feat=0.0, C_path_est=0.0, C_path_pass=0.0, C_path_pred=0.0, C_path_start=0.0)
    seen = set()
    for (p, key), n in path_counts.items():
        if key not in prices: raise ValueError(f'path_costs: no price for counted key {key!r} (path {p!r})')
        c = float(n) * float(prices[key]) / pf; parts = p.split('/'); seen |= set(parts)
        if key.startswith('nn['): out['C_nn'] += c; continue
        if 'feat' in parts: out['C_feat'] += c; continue
        for X in ('est', 'pass', 'pred', 'start'):
            if X in parts: out[f'C_path_{X}'] += c
    out['comp_missing'] = ' '.join(X for X in ('est', 'pass', 'pred') if X not in seen)
    return out

def decompose(ml, ex):
    """gap decomposition of one pair (dicts with Cmeas, passes, C_nn, C_feat, C_path_*): see module docstring"""
    gap = ml['Cmeas'] - ex['Cmeas']; P = ml['passes'] + ex['passes']
    cbar = (ml['C_path_pass'] + ex['C_path_pass']) / P if P > 0 else math.nan
    a = (ml['passes'] - ex['passes']) * cbar if P > 0 else 0.0
    b = ml['C_path_est'] - ex['C_path_est']
    c = (ml['C_nn'] + ml['C_feat']) - (ex['C_nn'] + ex['C_feat'])
    d = ml['C_path_pred'] - ex['C_path_pred']
    r = gap - (a + b + c)
    return dict(gap=gap, cbar_pass=cbar, a_extra_passes=a, b_skipped_exact_est=b, c_nn_feat=c, d_predictor=d,
                residual_abc=r, residual_abc_frac=(r / gap if gap != 0 else math.nan), residual_abcd=r - d)

# ------------------------------------------------------------------ plan --------------------------------------------------------
def cells(Ms, prs=PICARD_RATES, families=FAMILIES):
    return [(F, int(M), NT[F], arm, float(pr)) for M in Ms for F in families for pr in prs for arm in ARMS]

def print_plan(Ms, prs, out='', price_dir=''):
    cs = cells(Ms, prs)
    print(f'v2 re-cost plan: families {",".join(FAMILIES)}  M {Ms}  picard_rates {list(prs)}  arms ML=SANAA5-ML-v2, exact=rHEM3')
    print(f'  Nt {NT}  (fullT.NT_CHOICE; T = validation T, F4 T = 2)')
    print(f'  stage 0 prices: {len(SHARED_FAMILIES) * len(Ms)} shared tables (reused when present) + nn/feat keys of {len(FAMILIES) * len(Ms)}, sequential, alone')
    print(f'  stage 1 pool  : {len(FAMILIES) * len(Ms)} Radau references, then {len(cs)} cells x ({REPEATS} + 1 warm-up) runs')
    print(f'  out {out or "(--out)"}  price dir {price_dir or "(--price-dir)"}')
    for c in cs: print('   cell', tag(*c))
    return cs

# ------------------------------------------------------------------ stage 0: prices ----------------------------------------------
def _ft(M):
    from ..ml.validation import fullT as FT
    FT.M = int(M)
    if dict(FT.NT_CHOICE) != NT: raise SystemExit(f'fullT.NT_CHOICE {FT.NT_CHOICE} != {NT}: the earlier study settings changed')
    if FT.ARMS.get('ML') != 'SANAA5-ML-v2' or FT.ARMS.get('exact') != 'rHEM3': raise SystemExit(f'fullT.ARMS changed: {FT.ARMS}')
    return FT

def _price_arm_nets():
    """lane B5's shared helper price_arm_nets(scheme_name, problem, out_table): loads the arm, collects its nets and feature
    builders, appends nn[...] / feat[...] prices (ledger.net_key / feat_key) to the (family, M) table. Looked up in
    benchmark.group, then benchmark.prices; SystemExit when absent (never re-implemented here)."""
    from . import group as G, prices as PR
    for mod in (G, PR):
        fn = getattr(mod, 'price_arm_nets', None)
        if callable(fn): return fn
    raise SystemExit('price_arm_nets(scheme_name, problem, out_table) not found in benchmark.group / benchmark.prices (lane B5)')

def _has_nn(table):
    with open(table, newline='') as fh: return any(r['key'].startswith('nn[') for r in csv.DictReader(fh))

def netprices(F, M, price_dir):
    """the ML arm's nn / feat prices appended to the shared (F, M) table (one call of B5's helper, on the run's equation)"""
    from . import group as G
    G.torch_threads1()
    table = os.path.join(price_dir, 'csv', f'prices_{F}_M{int(M)}.csv')
    if not os.path.isfile(table): raise SystemExit(f'netprices {F} M={M}: base table missing {table}')
    if _has_nn(table): print(f'netprices {F} M={M}: nn keys present in {table}'); return 0
    FT = _ft(M); eq = FT.equation(F)
    _price_arm_nets()(FT.ARMS['ML'], eq, table)
    if not _has_nn(table): raise SystemExit(f'netprices {F} M={M}: no nn[...] key in {table} after price_arm_nets')
    return 0

SHARED_FAMILIES = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6')     # comparators (T1hiM: F1-F4, F6; T5hiM: F5) + the v2 families
PRICE_ARGS = ('--state', 'u0', '--gmres-m-max', '1000')    # u0: no default-constructor refcache at M >= 512 (state recorded in json)
MIN_PER_TABLE = 7                                          # B3 estimate, minutes per shared table

def stage_prices(Ms, out, price_dir, dry_run=False, shared_families=SHARED_FAMILIES, price_args=PRICE_ARGS):
    """stage 0, alone and sequential: the SHARED tables (family default constructor, benchmark/prices.py CLI; a table present
    is reused) for every (family, M) of both parts, then the ML arm's nn / feat keys appended to the v2 families' tables"""
    print(f"\n== stage 0 (prices, alone, sequential) {time.strftime('%H:%M:%S')}: {len(shared_families) * len(Ms)} shared tables "
          f"(~{MIN_PER_TABLE} min each when missing, ~{MIN_PER_TABLE * len(shared_families) * len(Ms)} min if all are; one table per family, "
          f"default constructor; T5's S/kappa0 variants share F5) + nn/feat keys of SANAA5-ML-v2 for {len(FAMILIES) * len(Ms)} tables", flush=True)
    env = dict(os.environ); env.update(THREAD_ENV)
    for M in Ms:
        for F in shared_families:
            p = os.path.join(price_dir, 'csv', f'prices_{F}_M{M}.csv')
            argv = [_py(), '-m', f'{PKG}.benchmark.prices', '--family', F, '--M', str(M), '--out', price_dir, *price_args]
            if os.path.isfile(p): print(f'  shared {F} M={M}: present {p}', flush=True); continue
            if dry_run: print(f'  shared {F} M={M}: to measure: {" ".join(argv)}', flush=True); continue
            print(f'  shared {F} M={M}: measuring: {" ".join(argv)}', flush=True)
            rc = subprocess.run(argv, env=env).returncode
            if rc != 0 or not os.path.isfile(p): raise SystemExit(f'stage 0: shared table {F} M={M} failed (rc {rc})')
    for M in Ms:
        for F in FAMILIES:
            argv = [_py(), '-m', f'{PKG}.benchmark.recost_v2_fullT', 'netprices', F, str(M), '--price-dir', price_dir]
            if dry_run: print(f'  nn/feat {F} M={M}: {" ".join(argv)}', flush=True); continue
            rc = subprocess.run(argv, env=env).returncode
            if rc != 0: raise SystemExit(f'stage 0: nn/feat prices {F} M={M} failed (rc {rc})')
    return 0

# ------------------------------------------------------------------ stage 1: cells -----------------------------------------------
def load_all_prices(F, M, out, price_dir):
    from . import group as G
    base, bp, bsha = G.load_price_table(price_dir, F, M)
    return base, bp, bsha, any(k.startswith('nn[') for k in base)


def ref(F, M):
    FT = _ft(M); p = os.path.join(FT._dir('npz'), f'ref__{F}.npz')
    if os.path.isfile(p): print(f'reference present {p}'); return 0
    FT.reference(F, write=True); print(f'reference written {p}'); return 0

def cell(F, M, arm, pr, Nt, out, price_dir, repeats=REPEATS):
    import numpy as np
    from . import ledger as LG, group as G, instrument as INS
    from ..integrators.base import Counters
    from ..equations.base import rel_err
    G.torch_threads1()
    FT = _ft(M); eq = FT.equation(F); Nt = int(Nt); pr = float(pr); t0 = tag(F, M, Nt, arm, pr)
    jp = os.path.join(out, 'json', 'cells', f'{t0}.json')
    if os.path.isfile(jp):
        try:
            with open(jp) as fh:
                if json.load(fh).get('status') == 'ok': print(f'{t0}: done (resume)'); return 0
        except (OSError, ValueError): pass
    def one():
        s = FT.make(arm, eq, pr); s.c.led = make_path_ledger(); st = FT._hooks(s, None); fail = ''
        tic = time.perf_counter()
        try:
            u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp')
            if u is None: fail = 'advance returned None'
        except Exception as e: u = None; fail = f'{type(e).__name__}: {str(e)[:160]}'
        return u, s, st, time.perf_counter() - tic, fail
    one()                                                                  # warm-up, discarded
    R = [one() for _ in range(int(repeats))]
    u, s, st, _, fail = R[0]
    same = all(x[1].c.led.counts == s.c.led.counts and x[2]['pred_used'] == st['pred_used'] and
               ((u is None and x[0] is None) or (u is not None and x[0] is not None and np.array_equal(u, x[0]))) for x in R[1:])
    walls = [x[3] for x in R]; wall = float(np.median(walls))
    prices, bp, bsha, has_supp = load_all_prices(F, M, out, price_dir)
    pc = dict(s.c.led.counts); inn = innermost(pc)
    pr_out = LG.price_run(inn, prices); pcost = path_costs(pc, prices)
    finite = u is not None and bool(np.all(np.isfinite(u)))
    rp = os.path.join(FT._dir('npz'), f'ref__{F}.npz'); err = math.nan
    if os.path.isfile(rp) and finite:
        rf = np.load(rp)
        if int(rf['M']) == int(M) and float(rf['T']) == float(eq.T): err = float(rel_err(u, rf['u']))
    cs = st['c_start'] or {}; ns = max(int(s.c.nsteps), 1)
    row = dict(family=F, M=int(M), Nt=Nt, dt=eq.T / Nt, T=float(eq.T), arm=arm, scheme=FT.ARMS[arm], picard_rate=pr,
               theta=float(s.opts.get('E1', 0.1)), setting=json.dumps(FT.setting(F)[1], sort_keys=True), status='ok',
               finite=finite, fail=fail, stable=bool(finite and not fail and s.c.nfail == 0 and s.c.nsubfb <= 0.5 * ns),
               rejected_regime=bool(s.c.nsubfb > 0.5 * ns), err=err, err_vs_radau=err,
               passes=int(s.c.nnewton), passes_per_step=(s.c.nnewton - cs.get('nnewton', 0)) / ns, npicard=int(s.c.npicard),
               nsteps=int(s.c.nsteps), pred_used=int(st['pred_used']), est_used=int(st['est_calls']),
               Cmeas=pr_out['Cmeas'], Cmeas_def=G.LEDGER_DEF, Cmeas_source=G.CMEAS_SOURCE_LEDGER, T_model=pr_out['T_model'],
               wall=wall, wall_min=float(np.min(walls)), coverage=LG.coverage(pr_out['T_model'], wall), repeats=int(repeats), wall_rule=f'warmup1_median{int(repeats)}',
               repeats_identical=bool(same), price_table=bp, price_table_sha256=bsha, price_table_has_nn=has_supp)
    row.update({k: v for k, v in pr_out.items() if k.startswith(('T_', 'C_')) and k != 'T_model'})
    row.update(pcost)
    row.update({k: v for k, v in pr_out.items() if k.startswith('n_')})
    for k in Counters.FIELDS: row[f'old_{k}'] = getattr(s.c, k)
    row.update(node=socket.gethostname(), cpu_model=INS.cpu_model(), git_hash=os.environ.get('HOI_GIT_HASH', '') or INS.git_hash(),
               threads='/'.join(os.environ.get(v, '-') for v in THREAD_ENV))
    if not same: row['status'] = 'counts/state differ between repeats'
    for ext in ('json', 'csv', 'npz'): os.makedirs(os.path.join(out, ext, 'cells'), exist_ok=True)
    np.savez_compressed(os.path.join(out, 'npz', 'cells', f'{t0}.npz'), u=(u if finite else np.zeros(0)), T=eq.T, Nt=Nt, M=int(M))
    cp = os.path.join(out, 'csv', 'cells', f'{t0}.csv')
    with open(cp + '.tmp', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row)
    os.replace(cp + '.tmp', cp)
    doc = dict(row=row, counts_by_path={f'{p}|{k}': n for (p, k), n in sorted(pc.items())},
               counts_by_component={f'{c}|{k}': n for (c, k), n in sorted(inn.items())}, walls=walls,
               wall_rule=f'warmup1_median{int(repeats)}', wall_def='median of the timed runs (warm-up discarded)')
    with open(jp + '.tmp', 'w') as fh: json.dump(doc, fh, indent=1, default=str)
    os.replace(jp + '.tmp', jp)
    print(f"{t0}: Cmeas {row['Cmeas']:.1f} wall {wall:.4f} s coverage {row['coverage']:.3f} passes/step {row['passes_per_step']:.3f} "
          f"err {err:.3e} status {row['status']}", flush=True)
    return 0 if row['status'] == 'ok' else 3

def stage_runs(Ms, prs, out, price_dir, pool, repeats=REPEATS, dry_run=False):
    from .nnpred_nnest_runs import Task, run_pool
    mod = f'{PKG}.benchmark.recost_v2_fullT'
    refs = [Task(f'ref__{F}__N{M}', [_py(), '-m', mod, 'ref', F, str(M)], size=M) for M in Ms for F in FAMILIES]
    cts = [Task(f'cell__{tag(*c)}', [_py(), '-m', mod, 'cell', c[0], str(c[1]), c[3], str(c[4]), str(c[2]), '--out', out,
                                      '--price-dir', price_dir, '--repeats', str(repeats)], size=c[1] * c[2]) for c in cells(Ms, prs)]
    rc = 0
    for name, ts in (('references', refs), ('cells', cts)):
        print(f"\n== stage 1 {name}: {len(ts)} tasks, pool {pool}  {time.strftime('%H:%M:%S')}", flush=True)
        if dry_run:
            for t in ts: print(f"  {t.name}: {' '.join(t.argv[1:])}")
            continue
        res = run_pool(ts, pool, os.path.join(out, 'log', name), cwd=os.getcwd())
        bad = [(t.name, r, lp) for t, r, _, lp in res if r != 0]
        for b in bad: print(f'  FAILED {b[0]} rc={b[1]} log {b[2]}', flush=True)
        rc = rc or (1 if bad else 0)
    return rc

# ------------------------------------------------------------------ stage 2: summary ---------------------------------------------
OLD_COLS = ('family', 'M', 'Nt', 'picard_rate', 'old_Cmeas_ratio', 'old_wall_ratio', 'old_currency', 'source')

def read_old(path=OLD_RATIOS):
    with open(path, newline='') as fh: rows = [r for r in csv.DictReader(fh) if not r['family'].startswith('#')]
    return {(r['family'], int(r['M']), int(r['Nt']), float(r['picard_rate'])): r for r in rows}

def _num(v):
    try: return float(v)
    except (TypeError, ValueError): return v

def read_cells(out):
    d = os.path.join(out, 'csv', 'cells'); rows = []
    for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if fn.endswith('.csv'):
            with open(os.path.join(d, fn), newline='') as fh: rows += [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    return rows

SUMMARY_COLS = ('family', 'M', 'Nt', 'picard_rate', 'Cmeas_ML', 'Cmeas_exact', 'Cmeas_ratio', 'wall_ML', 'wall_exact', 'wall_ratio',
                'old_Cmeas_ratio', 'old_wall_ratio', 'old_currency', 'passes_ML', 'passes_exact', 'passes_per_step_ML',
                'passes_per_step_exact', 'gap', 'cbar_pass', 'a_extra_passes', 'b_skipped_exact_est', 'c_nn_feat', 'd_predictor',
                'residual_abc', 'residual_abc_frac', 'residual_abcd', 'coverage_ML', 'coverage_exact', 'err_ML_vs_exact',
                'err_vs_radau_ML', 'err_vs_radau_exact', 'comp_missing', 'status_ML', 'status_exact', 'node_ML', 'node_exact')

def summary_rows(rows, old, out=None):
    import numpy as np
    by = {}
    for r in rows: by[(r['family'], int(r['M']), int(r['Nt']), float(r['picard_rate']), r['arm'])] = r
    res = []
    for (F, M, Nt, pr, arm), ml in sorted(by.items()):
        if arm != 'ML' or (F, M, Nt, pr, 'exact') not in by: continue
        ex = by[(F, M, Nt, pr, 'exact')]; o = old.get((F, M, Nt, pr), {})
        dec = decompose(ml, ex); e = math.nan
        if out:
            pm = os.path.join(out, 'npz', 'cells', f'{tag(F, M, Nt, "ML", pr)}.npz'); pe = os.path.join(out, 'npz', 'cells', f'{tag(F, M, Nt, "exact", pr)}.npz')
            if os.path.isfile(pm) and os.path.isfile(pe):
                um, ue = np.load(pm)['u'], np.load(pe)['u']
                if um.size and ue.size: e = float(np.linalg.norm(um - ue) / np.linalg.norm(ue))
        res.append(dict(family=F, M=M, Nt=Nt, picard_rate=pr, Cmeas_ML=ml['Cmeas'], Cmeas_exact=ex['Cmeas'], Cmeas_ratio=ml['Cmeas'] / ex['Cmeas'],
                        wall_ML=ml['wall'], wall_exact=ex['wall'], wall_ratio=ml['wall'] / ex['wall'],
                        old_Cmeas_ratio=_num(o.get('old_Cmeas_ratio', '')), old_wall_ratio=_num(o.get('old_wall_ratio', '')), old_currency=o.get('old_currency', ''),
                        passes_ML=ml['passes'], passes_exact=ex['passes'], passes_per_step_ML=ml['passes_per_step'], passes_per_step_exact=ex['passes_per_step'],
                        coverage_ML=ml['coverage'], coverage_exact=ex['coverage'], err_ML_vs_exact=e, err_vs_radau_ML=ml.get('err_vs_radau'),
                        err_vs_radau_exact=ex.get('err_vs_radau'), comp_missing=' '.join(sorted(set(str(ml.get('comp_missing') or '').split()) | set(str(ex.get('comp_missing') or '').split()))),
                        status_ML=ml['status'], status_exact=ex['status'], node_ML=ml.get('node'), node_exact=ex.get('node'), **dec))
    return res

def _write(path, rows, cols=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = list(cols) if cols else list(dict.fromkeys(k for r in rows for k in r))
    with open(path + '.tmp', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval='', extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow(r)
    os.replace(path + '.tmp', path)

DECLARED = ('C_5', 'C_1', 'costm', 'cost', 'cost1d', 'cost3d', 'cost_meas_noNN')

def plot_rows(rows):
    """the v2 cells as perf_plots.plot_cost_v1 rows: method = arm + picard rate, err = error vs Radau"""
    return [dict(family=r['family'], label=f"{r['family']}_val__N{int(r['M'])}_Nt{int(r['Nt'])}", setting=f"{r['family']}_val",
                 M=int(r['M']), Nt=int(r['Nt']), dt=r['dt'], arm=f"{r['scheme']}_pr{float(r['picard_rate']):g}", err=r['err'],
                 stable=bool(r['stable'] in (True, 'True')), rejected_regime=bool(r['rejected_regime'] in (True, 'True')),
                 Cmeas=r['Cmeas'], Cmeas_def=r['Cmeas_def'], wall=r['wall'], T_model=r['T_model'], coverage=r['coverage'],
                 price_table=r.get('price_table', ''), price_table_sha256=r.get('price_table_sha256', ''), node=r.get('node', ''))
            for r in rows]

def stage_comparator_plots(out, comparator_groups):
    """the comparator part of `summary` only: perf_plots.plot_cost_v1 of each group's rows dir into <out>/comparators/<group>/
    (csv/cost_v1_{cells,order,stability}.csv + png/pdf). Touches nothing of the v2 outputs. Returns the exit code."""
    from . import perf_plots as PP
    from .. import paths
    rc = 0
    for g in comparator_groups:
        try:
            r = PP.plot_cost_v1(paths.rows_dir(g), os.path.join(out, 'comparators', g))
            print(f"comparator plots {g}: {len(r['tables']['cells'])} cells, {len(r['files'])} files -> {os.path.join(out, 'comparators', g)}", flush=True)
        except Exception as e: print(f'comparator plots {g} FAILED: {type(e).__name__}: {e}', flush=True); rc = 1
    return rc

def stage_summary(out, comparator_groups=(), comparators_only=False):
    if comparators_only:                      # missing-prices job (21 Oct): the comparator plots / tables only, v2 outputs untouched
        if not comparator_groups: raise SystemExit('summary --comparators-only needs --comparator-groups')
        return stage_comparator_plots(out, comparator_groups)
    rows = read_cells(out); rc = 0
    if any(k in DECLARED for r in rows for k in r): raise SystemExit('declared-currency column in the cells (never in cost-lane outputs)')
    _write(os.path.join(out, 'csv', 'v2_cells.csv'), rows)
    S = summary_rows(rows, read_old(), out)
    _write(os.path.join(out, 'csv', 'summary_v2_vs_exact.csv'), S, SUMMARY_COLS)
    for s in S:
        print(f"{s['family']} M={s['M']} Nt={s['Nt']} pr={s['picard_rate']:g}: Cmeas ratio {s['Cmeas_ratio']:.3f} (old {s['old_Cmeas_ratio']}) "
              f"wall ratio {s['wall_ratio']:.3f} (old {s['old_wall_ratio']}); gap {s['gap']:.1f} = a {s['a_extra_passes']:.1f} + b {s['b_skipped_exact_est']:.1f} "
              f"+ c {s['c_nn_feat']:.1f} + residual {s['residual_abc']:.1f}", flush=True)
    from . import perf_plots as PP
    try:
        pr = plot_rows(rows); p = os.path.join(out, 'csv', 'v2_plot_rows.csv'); _write(p, pr)
        PP.plot_cost_v1(p, os.path.join(out, 'v2'))
    except Exception as e: print(f'v2 plots FAILED: {type(e).__name__}: {e}', flush=True); rc = 1
    return max(rc, stage_comparator_plots(out, comparator_groups))

# ------------------------------------------------------------------ CLI ----------------------------------------------------------
def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='recost_v2_fullT')
    ap.add_argument('cmd', choices=('plan', 'prices', 'runs', 'summary', 'netprices', 'ref', 'cell'))
    ap.add_argument('args', nargs='*')
    ap.add_argument('--M', default=','.join(map(str, M_DEFAULT))); ap.add_argument('--with-2048', action='store_true')
    ap.add_argument('--picard-rates', default=','.join(map(str, PICARD_RATES)))
    ap.add_argument('--out', default=''); ap.add_argument('--price-dir', default='')
    ap.add_argument('--pool', type=int, default=int(os.environ.get('NSLOTS') or 1)); ap.add_argument('--repeats', type=int, default=REPEATS)
    ap.add_argument('--comparator-groups', default=''); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--comparators-only', action='store_true', help='summary: only the comparator plots / tables of --comparator-groups')
    a = ap.parse_args(argv)
    Ms = check_M(_list(a.M, int) + ([M_2048] if a.with_2048 and M_2048 not in _list(a.M, int) else []))
    prs = _list(a.picard_rates, float)
    out = os.path.abspath(a.out) if a.out else ''; pdir = os.path.abspath(a.price_dir) if a.price_dir else ''
    need = lambda *xs: [SystemExit(f'{a.cmd}: --{x} is required') for x in xs if not {'out': out, 'price-dir': pdir}[x]]
    if a.cmd == 'plan': print_plan(Ms, prs, out, pdir); return 0
    if a.cmd in ('prices', 'runs', 'cell'):
        e = need('out', 'price-dir')
        if e: raise e[0]
    if a.cmd == 'summary' and not out: raise SystemExit('summary: --out is required')
    if a.cmd == 'prices': return stage_prices(Ms, out, pdir, dry_run=a.dry_run)
    if a.cmd == 'runs': print_plan(Ms, prs, out, pdir); return stage_runs(Ms, prs, out, pdir, max(1, a.pool), a.repeats, dry_run=a.dry_run)
    if a.cmd == 'summary': return stage_summary(out, _list(a.comparator_groups), comparators_only=a.comparators_only)
    if a.cmd == 'netprices':
        if not pdir: raise SystemExit('netprices: --price-dir is required')
        F, M = a.args; check_M([M]); return netprices(F, int(M), pdir)
    if a.cmd == 'ref': F, M = a.args; check_M([M]); return ref(F, int(M))
    if a.cmd == 'cell':
        F, M, arm, pr, Nt = a.args; check_M([M])
        if arm not in ARMS: raise SystemExit(f'arm {arm!r}: one of {ARMS}')
        return cell(F, int(M), arm, float(pr), int(Nt), out, pdir, a.repeats)
    return 2

if __name__ == '__main__':
    for _v, _x in THREAD_ENV.items(): os.environ.setdefault(_v, _x)
    sys.exit(main(sys.argv[1:]))
