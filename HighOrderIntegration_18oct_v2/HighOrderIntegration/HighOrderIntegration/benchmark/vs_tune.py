"""benchmark/vs_tune.py — ML-2 lane VS (19-20 Oct): tuning of the variable-step SANAA-5 step-size controller on T7, check on
T1/T2. Base arm VS_BASE (default SANAA5-VS-v2: the deployed v2 nets, R18); tuned arm <base>-tuned.

The controller (Integrator.advance_adaptive, scheme option ctrl): safety, gain (kI, multiplier of the exponent 1/(p+1)),
kP (PI term, 0 = off), fac_min / fac_max (accepted-step ratio limits; fac_min also enters the start-rejection rule),
rej_max (rejected-step ratio cap), dead (dead band). The scheme, the nets and the variable-step weights do not move.

Search: stage 1 = c000 (no ctrl = the frozen controller) + a Latin-hypercube sample of SPACE; stage 2 = Gaussian
perturbations of the stage-1 top K (fixed at the stage-1 select: rank_stage1.json). Every candidate runs every T7 cell
(setting x M x tol). Currency (R13): the MEASURED C_5, PRICES['costm'], applied to each candidate's exact counters with the
measured weights (w_phi, w_NN, w_fft, w_feat) of THAT CELL'S c000 run, so timing noise does not rank candidates whose
differences are a few %. C_5 (PRICES['cost']) and C_1 are reported beside it. No fallback: a row without the v5 counters raises.
Scores: s_cell = mean over cells of ln(C/C_c000); s_fam = mean over families of the within-family mean (family-balanced);
s_C5 = s_cell in C_5. Constraint per cell: stable, err <= RHO max(err_c000, ERR_FLOOR). A non-default winner must be feasible,
complete, and have s_cell < 0, s_fam < 0 and s_C5 < 0; otherwise ctrl.json holds the defaults (verdict logged). The per-family
best is reported beside (the legs), plus the work-precision (error at fixed cost) table per cell.
T7 is the TUNING set: every row whose label is a tuning cell is IN-SAMPLE (this includes the T1 settings that equal T7 cells);
T1/T2 also carry family_in_tuning / nexp_in_tuning (transfer to F3, F6 and other n_exp is a stronger hold-out).

  python -m HighOrderIntegration.benchmark.vs_tune count   tune|tune2|check|check18   -> number of array tasks
  python -m HighOrderIntegration.benchmark.vs_tune list    tune|tune2|check|check18
  python -m HighOrderIntegration.benchmark.vs_tune run     tune|tune2|check|check18 <index>
  python -m HighOrderIntegration.benchmark.vs_tune missing tune|tune2                  -> task indices with missing (cfg, cell) rows
  python -m HighOrderIntegration.benchmark.vs_tune select    -> refuses on missing rows; rank + ctrl.json (<HOI_MODELS>/controller_vs_tuned_<base>/)
  python -m HighOrderIntegration.benchmark.vs_tune report check|check18                  -> full per-(group, family, M, tol) table
check   = <base> vs <base>-tuned on T7 (tuning Ms) + T1 + T2;  check18 = SANAA5-VS (18 Oct nets) vs SANAA5-VS-ctrlv2 (18 Oct nets,
the ctrl tuned on v2): the cross-net transfer of the v2-tuned controller.
Env: VS_BASE (SANAA5-VS-v2), VS_NCFG (128), VS_BLOCK (8), VS_M ('native,512,1024'), VS_TOLS (override), VS_RHO (2.0), VS_SEED (0),
VS_TOPK (4), VS_NPERT (8). References: the v5 cache (refcache) is installed when present; at M >= 512 a missing one is built
(atomic) and reused by every later task. Outputs (R7): results/training/{csv,json,md}/VS_tuning/<base>/,
results/testing/csv/rows/VS_<group>/, results/testing/{csv,md}/VS_check/."""
import os, sys, csv, json, math, time, hashlib, subprocess
import numpy as np
from ..ml.training import splits
from ..integrators.base import ADAPT_CTRL_DEFAULTS, adapt_ctrl
from ..integrators.sanaa.vs_ctrl import tuned_ctrl_path
from ..io.naming import run_label
from .protocols import run_adaptive, save_row
from .cost import PRICES, COUNTERS, reprice
from . import refcache
from .. import paths

TUNE_GROUP = 'T7'; CHECK_GROUPS = ('T7', 'T1', 'T2')
TOL_RANGE = (1e-9, 1e-3)                                     # Sanaa's spec: tune at tol 1e-3 ... 1e-9
CHECK_TOLS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9); F4_TOL_MIN = 1e-8   # T7 caps F4 at 1e-8; the check does the same
ERR_FLOOR = 1e-10                                             # below it errors are compared at the floor (reference noise, R8)
REF_BUILD_MMIN = 512
SPACE = dict(safety=(0.6, 0.98, 'lin'), gain=(0.5, 1.5, 'lin'), kP=(0.0, 0.6, 'lin'), fac_min=(0.1, 0.4, 'log'),
             fac_max=(1.25, 5.0, 'log'), rej_max=(0.3, 0.7, 'lin'), dead_lo=(0.7, 1.0, 'lin'), dead_hi=(1.0, 2.0, 'lin'))
BASE_ID = 'c000'
WEIGHTS = ('w_phi', 'w_NN', 'w_fft', 'w_feat')
CURRENCY = 'costm@c000'                                       # PRICES['costm'] with the cell's c000 measured weights
FIELDS = ('stage', 'cfg', 'ctrl', 'base', 'group', 'family', 'label', 'M', 'tol', 'err', 'stable', 'costm_own', 'cost', 'cost1d',
          'nsteps', 'nrej', 'nstartrej', 'nsubfb', 'nvarstep', 'nfail', 'wall', 'fail', 'n', 'w_ft') + COUNTERS + WEIGHTS
NUMERIC = ('err', 'costm_own', 'cost', 'cost1d', 'nsteps', 'nrej', 'nstartrej', 'n', 'w_ft') + COUNTERS + WEIGHTS

def _env(k, d): return os.environ.get(k, '').strip() or d
def rho(): return float(_env('VS_RHO', '2.0'))
def base_scheme(): return _env('VS_BASE', 'SANAA5-VS-v2')
def tuned_scheme(): return base_scheme() + '-tuned'
def arms(mode): return (base_scheme(), tuned_scheme()) if mode == 'check' else ('SANAA5-VS', 'SANAA5-VS-ctrlv2')

# ------------------------------------------------------------------------------------------------ candidates ---
def _ctrl_from(x):
    """a point of SPACE (dict) -> an admissible ctrl dict (rej_max >= fac_min enforced)"""
    c = dict(safety=x['safety'], gain=x['gain'], kP=x['kP'], fac_min=x['fac_min'], fac_max=x['fac_max'],
             rej_max=max(x['rej_max'], x['fac_min']), dead=(min(x['dead_lo'], 1.0), max(x['dead_hi'], 1.0)))
    c = {k: (tuple(round(float(v), 4) for v in c[k]) if k == 'dead' else round(float(c[k]), 4)) for k in c}
    adapt_ctrl({'ctrl': c}, 0.9, 3.0, 0.2, (0.85, 1.4)); return c       # raises if inadmissible

def candidates_stage1():
    n = int(_env('VS_NCFG', '128')); rng = np.random.default_rng(int(_env('VS_SEED', '0'))); m = n - 1
    out = [dict(id=BASE_ID, ctrl={})]                       # c000: no ctrl option at all = the frozen controller
    U = {k: (rng.permutation(m) + rng.random(m)) / m for k in SPACE}       # Latin hypercube in [0, 1)^8
    for i in range(m):
        x = {}
        for k, (lo, hi, sc) in SPACE.items():
            u = U[k][i]; x[k] = lo * (hi / lo) ** u if sc == 'log' else lo + (hi - lo) * u
        if i % 2 == 0: x['kP'] = 0.0                        # half the sample is pure integral control
        out.append(dict(id=f'c{i + 1:03d}', ctrl=_ctrl_from(x)))
    return out

def _sub(): return ('VS_tuning', base_scheme())
def rank_path(stage1=False, make=True): return paths.results_file('training', 'rank_stage1.json' if stage1 else 'rank.json', *_sub(), make=make)

def candidates_stage2():
    """VS_NPERT Gaussian perturbations of each of the stage-1 top VS_TOPK (from rank_stage1.json, frozen at the stage-1 select)"""
    K, P = int(_env('VS_TOPK', '4')), int(_env('VS_NPERT', '8')); p = rank_path(stage1=True, make=False)
    if not os.path.exists(p): raise SystemExit(f'tune2 needs the stage-1 ranking {p} (run select after tune)')
    rank = [r for r in json.load(open(p))['rank'] if r['stage'] == 1 and r['feasible'] and r['complete']][:K]
    rng = np.random.default_rng(1000 + int(_env('VS_SEED', '0'))); out = []
    for k, r in enumerate(rank):
        c0 = dict(ADAPT_CTRL_DEFAULTS, **{kk: (tuple(v) if kk == 'dead' else v) for kk, v in r['ctrl'].items()})
        for j in range(P):
            x = dict(safety=min(0.98, c0['safety'] * math.exp(0.05 * rng.standard_normal())), gain=c0['gain'] * math.exp(0.15 * rng.standard_normal()),
                     kP=min(0.6, max(0.0, c0['kP'] + 0.1 * rng.standard_normal())), fac_min=min(0.45, c0['fac_min'] * math.exp(0.15 * rng.standard_normal())),
                     fac_max=max(1.1, c0['fac_max'] * math.exp(0.15 * rng.standard_normal())), rej_max=min(0.8, max(0.2, c0['rej_max'] + 0.05 * rng.standard_normal())),
                     dead_lo=min(1.0, c0['dead'][0] + 0.05 * rng.standard_normal()), dead_hi=max(1.0, c0['dead'][1] + 0.05 * rng.standard_normal()))
            out.append(dict(id=f'r{k}{j:02d}_{r["cfg"]}', ctrl=_ctrl_from(x)))
    return out

def candidates(stage): return candidates_stage1() if stage == 1 else candidates_stage2()

# ------------------------------------------------------------------------------------------------ cells ---
def tune_Ms(native):
    out = []
    for tok in _env('VS_M', 'native,512,1024').split(','):
        M = int(native) if tok.strip() == 'native' else int(tok)
        if M not in out: out.append(M)
    return out

def tols_of(setting, group):
    fam, kw, lad = setting
    if _env('VS_TOLS', ''): T = tuple(float(x) for x in _env('VS_TOLS', '').split(','))
    elif group == TUNE_GROUP: T = tuple(float(x) for x in lad[1:])
    else: T = CHECK_TOLS
    if fam == 'F4': T = tuple(t for t in T if t >= F4_TOL_MIN)
    return tuple(t for t in T if TOL_RANGE[0] * (1 - 1e-9) <= t <= TOL_RANGE[1] * (1 + 1e-9))

def _group_units(group):
    """[(setting index, M)] of a tuning-style group: every setting x tune_Ms(native), each (physics, M) once. T7 itself was
    extended to M = 512, 1024 (splits, 880800b); those settings are the same physics at a new M, so (physics, M) is deduped and
    the first (native) setting's index is kept: the units and task indices equal the 3-setting T7 ones (integrator, 20 Oct)."""
    out, seen = [], set()
    for i, (fam, kw, lad) in enumerate(splits.settings(group)):
        phys = (fam, tuple(sorted((k, repr(v)) for k, v in kw.items() if k != 'M')), repr(lad))
        for M in tune_Ms(kw.get('M', 128)):
            if (phys, M) not in seen: seen.add((phys, M)); out.append((i, M))
    return out

def tune_units():
    """[(setting index, M)] of the tuning set"""
    return _group_units(TUNE_GROUP)

def _make(group, i, M):
    fam, kw, lad = splits.settings(group)[i]; kw = dict(kw, M=int(M)); return splits.make_equation(fam, kw), (fam, kw, lad)

def tuning_cells():
    """{label: (family, M, tol)} of every T7 tuning cell (the in-sample population)"""
    out = {}
    for si, M in tune_units():
        eq, st = _make(TUNE_GROUP, si, M)
        for tol in tols_of(st, TUNE_GROUP): out[run_label(eq, tol=tol)] = (st[0], M, tol)
    return out

def check_units(mode='check'):
    out = []
    for g in CHECK_GROUPS:
        units = _group_units(g) if g == TUNE_GROUP else [(i, int(st[1].get('M', 128))) for i, st in enumerate(splits.settings(g))]
        out += [(g, i, M, a) for i, M in units for a in arms(mode)]
    return out

def tasks(mode):
    if mode in ('check', 'check18'): return check_units(mode)
    stage = 1 if mode == 'tune' else 2
    B = int(_env('VS_BLOCK', '8')); C = candidates(stage); nb = (len(C) + B - 1) // B
    return [(stage, u, C[b * B:(b + 1) * B]) for u in tune_units() for b in range(nb)]

def _equation(group, i, M):
    """the equation with its reference from the v5 cache; at M >= REF_BUILD_MMIN a missing cache file is built (atomic) first"""
    eq, st = _make(group, i, M)
    if not refcache.install(eq) and int(M) >= REF_BUILD_MMIN:
        p, how = refcache.build(eq); print(f'  reference {p}: {how}', flush=True); refcache.install(eq)
    return eq, st

# ------------------------------------------------------------------------------------------------ cost ---
def price_at(row, weights, key='costm'):
    """PRICES[key] on row's exact counters; for costm the measured weights are `weights` (the cell's c000 run). Raises on any
    missing counter (no fallback: L010)."""
    r = {k: row[k] for k in COUNTERS + ('n', 'w_ft')}
    r.update({k: (weights[k] if key == 'costm' else row[k]) for k in WEIGHTS})
    return float(reprice(r, PRICES[key]))

def _run(eq, scheme, tol, ctrl):
    t0 = time.perf_counter()
    r = run_adaptive(eq, scheme, tol, opts=({'ctrl': dict(ctrl)} if ctrl else None))
    r['wall_run'] = time.perf_counter() - t0
    return r

# ------------------------------------------------------------------------------------------------ rows ---
def _read_csv(path):
    if not os.path.exists(path): return []
    with open(path, newline='') as fh: return list(csv.DictReader(fh))

def _valid(r):
    """a complete tuning row (a task killed mid-write leaves a truncated last line: dropped, its run is redone on resume)"""
    try:
        if r.get('stable') not in ('True', 'False') or not r.get('cfg') or not r.get('label'): return False
        for k in NUMERIC: float(r[k])
        json.loads(r['ctrl']); return True
    except (KeyError, TypeError, ValueError): return False

def tuning_dir(): return paths.results_dir('training', 'csv', *_sub())
def tuning_rows(verbose=True):
    d = tuning_dir(); rows = []; bad = 0
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.startswith('tune_s') and fn.endswith('.csv'):
                for r in _read_csv(os.path.join(d, fn)):
                    if _valid(r): rows.append(r)
                    else: bad += 1
    if bad and verbose: print(f'tuning rows: {bad} incomplete row(s) dropped (truncated writes); their runs are redone on resume', flush=True)
    return rows

def tune_file(stage, idx, make=True): return paths.results_file('training', f'tune_s{stage}_{idx:04d}.csv', *_sub(), make=make)

def run_tune(mode, idx):
    T = tasks(mode)
    if idx >= len(T): print(f'{mode}: index {idx} >= {len(T)} tasks (fewer stage-2 candidates than planned): nothing to do'); return None
    stage, (si, M), block = T[idx]
    eq, st = _equation(TUNE_GROUP, si, M); path = tune_file(stage, idx)
    done = {(r['cfg'], r['label']) for r in tuning_rows(verbose=False)}      # every file: a changed VS_BLOCK reuses finished runs
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: w.writeheader()
        for cand in block:
            for tol in tols_of(st, TUNE_GROUP):
                lab = run_label(eq, tol=tol)
                if (cand['id'], lab) in done: continue
                r = _run(eq, base_scheme(), tol, cand['ctrl'])
                row = dict(stage=stage, cfg=cand['id'], ctrl=json.dumps(cand['ctrl']), base=base_scheme(), group=TUNE_GROUP, family=st[0], label=lab, M=M,
                           tol=tol, err=r['err'], stable=r['stable'], costm_own=r['costm'], cost=r['cost'], cost1d=r['cost1d'], nsteps=r['nsteps'],
                           nrej=r['nrej'], nstartrej=r['nstartrej'], nsubfb=r['nsubfb'], nvarstep=r['nvarstep'], nfail=r['nfail'],
                           wall=round(r['wall_run'], 3), fail=r['fail'], n=r['n'], w_ft=r['w_ft'], **{k: r[k] for k in COUNTERS + WEIGHTS})
                w.writerow(row); fh.flush()
                print(f"  {cand['id']} {lab} err={r['err']:.2e} Cm={r['costm']:.0f} steps={r['nsteps']} rej={r['nrej']}+{r['nstartrej']} ({r['wall_run']:.1f}s)", flush=True)
    return path

def _missing(rows, stages):
    have = {(r['cfg'], r['label']) for r in rows}; miss = []
    for mode in stages:
        for idx, (stage, (si, M), block) in enumerate(tasks(mode)):
            eq, st = _make(TUNE_GROUP, si, M)
            for cand in block:
                for tol in tols_of(st, TUNE_GROUP):
                    if (cand['id'], run_label(eq, tol=tol)) not in have: miss.append((mode, idx, cand['id'], run_label(eq, tol=tol)))
    return miss

def _check_flags(eq, st, g, lab, cells):
    fam = st[0]; t7 = {s[0]: splits.make_equation(s[0], s[1]) for s in splits.settings(TUNE_GROUP)}
    ne = getattr(eq, 'n_exp', None); ne7 = getattr(t7[fam], 'n_exp', None) if fam in t7 else None      # the equation's actual exponent
    return dict(tuning_cell=lab in cells, family_in_tuning=fam in t7, nexp_in_tuning=bool(fam in t7 and ne == ne7))

def run_check(mode, idx):
    g, si, M, arm = check_units(mode)[idx]
    eq, st = _equation(g, si, M); group = f'VS_{g}'; os.makedirs(paths.rows_dir(group), exist_ok=True)
    cells = tuning_cells(); tuned_arm = arm != arms(mode)[0]
    for tol in tols_of(st, g):
        lab = run_label(eq, tol=tol); p = os.path.join(paths.rows_dir(group), f'{lab}__{arm}.csv')
        if os.path.exists(p): print(f'  {arm} {lab} (kept)', flush=True); continue
        r = _run(eq, arm, tol, None)               # the arm carries its controller (tuned arms: validated ctrl.json; base: none)
        f = _check_flags(eq, st, g, lab, cells)
        r.update(f, in_sample=bool(tuned_arm and f['tuning_cell']), tuning_set=TUNE_GROUP, ctrl_arm=tuned_arm)
        save_row(r, group)
        print(f"  {arm} {lab} err={r['err']:.2e} Cm={r['costm']:.0f} steps={r['nsteps']} rej={r['nrej']}+{r['nstartrej']} in_sample={r['in_sample']} ({r['wall_run']:.1f}s)", flush=True)

# ------------------------------------------------------------------------------------------------ select ---
def _f(x):
    try: return float(x)
    except (TypeError, ValueError): return math.nan

def score(cand_rows, base_rows, r_=None):
    """cand_rows / base_rows: {label: row} of one candidate and of c000. Costs in costm with the cell's c000 weights."""
    r_ = rho() if r_ is None else r_
    cells = sorted(base_rows); lr, lr5, fam, viol, worst, steps_c, steps_b = [], [], {}, [], 0.0, 0, 0
    complete = all(l in cand_rows for l in cells)
    for l in cells:
        b, c = base_rows[l], cand_rows.get(l)
        if c is None: continue
        bs, cs = b['stable'] == 'True', c['stable'] == 'True'
        if not cs: viol.append((l, 'unstable')); continue
        if not bs: continue                                  # the default failed here: no reference cost (stability is still required)
        eb, ec = max(_f(b['err']), ERR_FLOOR), max(_f(c['err']), ERR_FLOOR); worst = max(worst, ec / eb)
        if ec > r_ * eb: viol.append((l, f'err {ec:.2e} > {r_:g} x {eb:.2e}'))
        W = {k: _f(b[k]) for k in WEIGHTS}
        x = math.log(price_at(c, W) / price_at(b, W)); lr.append(x); fam.setdefault(b['family'], []).append(x)
        lr5.append(math.log(price_at(c, W, 'cost') / price_at(b, W, 'cost')))
        steps_c += int(c['nsteps']) + int(c['nrej']) + int(c['nstartrej']); steps_b += int(b['nsteps']) + int(b['nrej']) + int(b['nstartrej'])
    s = float(np.mean(lr)) if lr else math.inf
    sfam = float(np.mean([np.mean(v) for v in fam.values()])) if fam else math.inf
    return dict(complete=complete, feasible=complete and not viol, score=s, score_fam=sfam, score_C5=float(np.mean(lr5)) if lr5 else math.inf,
                score_by_family={k: float(np.mean(v)) for k, v in sorted(fam.items())}, cost_ratio_geo=math.exp(s) if lr else math.nan,
                steps_rej_ratio=(steps_c / steps_b) if steps_b else math.nan, n_cells=len(lr), n_viol=len(viol), viol=viol[:5], worst_err_ratio=worst)

def _commit():
    c = os.environ.get('HOI_COMMIT', '').strip()
    if c: return c
    try: return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=paths.PKG_ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception: return 'unknown'

def _nets(scheme):
    """the base arm's nets and their sha256 (the manifest records them: a new estimator means a re-tune)"""
    from ..integrators.registry import REGISTRY
    s = REGISTRY[scheme](splits.make_equation('F1', dict(M=32))); out = {}
    for k, name in (('est_model', s.opts.get('est_model')), ('pred_model', f"predictor3_{s.opts.get('pred_model')}" if s.opts.get('pred_model') else None)):
        if name: p = paths.model_path(name); out[k] = dict(name=name, sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest())
    return out

def _wp(base_rows, cand_rows):
    """work-precision per (family, M): the candidate's error AT THE c000 COST of each c000 cell (log-log interpolation over the
    candidate's own (costm, err) points of that (family, M); '' outside its cost range: no extrapolation)"""
    out = {}
    groups = {}
    for l, b in base_rows.items(): groups.setdefault((b['family'], b['M']), []).append(l)
    for key, labs in groups.items():
        W = {l: {k: _f(base_rows[l][k]) for k in WEIGHTS} for l in labs}
        pts = sorted((price_at(cand_rows[l], W[l]), max(_f(cand_rows[l]['err']), ERR_FLOOR)) for l in labs if l in cand_rows and cand_rows[l]['stable'] == 'True')
        for l in labs:
            b = base_rows[l]; c0 = price_at(b, W[l]); e = ''
            if len(pts) >= 2 and pts[0][0] <= c0 <= pts[-1][0] and b['stable'] == 'True':
                for (c1, e1), (c2, e2) in zip(pts, pts[1:]):
                    if c1 <= c0 <= c2:
                        t = 0.0 if c2 == c1 else (math.log(c0) - math.log(c1)) / (math.log(c2) - math.log(c1))
                        e = math.exp(math.log(e1) + t * (math.log(e2) - math.log(e1))); break
            out[l] = (e / max(_f(b['err']), ERR_FLOOR)) if e != '' else ''
    return out

def _cell_table(base_rows, by, ids):
    out = []
    wp = {i: _wp(base_rows, by[i]) for i in ids}
    for l in sorted(base_rows, key=lambda l: (base_rows[l]['family'], int(base_rows[l]['M']), -float(base_rows[l]['tol']))):
        b = base_rows[l]; W = {k: _f(b[k]) for k in WEIGHTS}
        r = dict(family=b['family'], M=b['M'], tol=b['tol'], err_c000=b['err'], costm_c000=price_at(b, W), C5_c000=b['cost'],
                 steps_c000=b['nsteps'], rej_c000=f"{b['nrej']}+{b['nstartrej']}")
        for i in ids[1:]:
            c = by[i].get(l)
            r.update({f'err_{i}': c['err'] if c else '', f'costm_ratio_{i}': (price_at(c, W) / price_at(b, W)) if c else '',
                      f'C5_ratio_{i}': (_f(c['cost']) / _f(b['cost'])) if c else '', f'steps_{i}': c['nsteps'] if c else '',
                      f'rej_{i}': f"{c['nrej']}+{c['nstartrej']}" if c else '', f'err_at_c000_cost_ratio_{i}': wp[i][l]})
        r['label'] = l; out.append(r)
    return out

TEXT = ('label', 'family', 'group', 'M', 'in_sample', 'tuning_cell', 'family_in_tuning', 'nexp_in_tuning', 'flag')
def _write_table(rows, stage, sub, stem, title, foot):
    if not rows: return None
    keys = list(dict.fromkeys(k for r in rows for k in r))
    p = paths.results_file(stage, f'{stem}.csv', *sub)
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    md = paths.results_file(stage, f'{stem}.md', *sub)
    def fmt(k, v):
        if k in TEXT or k.startswith(('steps', 'rej')): return str(v)
        x = _f(v); return str(v) if not math.isfinite(x) else f'{x:.3g}'
    with open(md, 'w') as fh:
        fh.write(f'# {title}\n\n| ' + ' | '.join(keys) + ' |\n|' + '---|' * len(keys) + '\n')
        for r in rows: fh.write('| ' + ' | '.join(fmt(k, r.get(k, '')) for k in keys) + ' |\n')
        fh.write('\n' + foot + '\n')
    return p, md

def select():
    rows = tuning_rows(); by = {}
    stages = ['tune'] + (['tune2'] if any(r['stage'] == '2' for r in rows) else [])
    miss = _missing(rows, stages)
    if miss:
        idx = sorted({(m, i) for m, i, _, _ in miss})
        raise SystemExit(f'select: {len(miss)} (candidate, cell) rows missing (e.g. {miss[:3]}); resubmit tasks {idx[:40]} (vs_tune missing <mode>)')
    for r in rows: by.setdefault(r['cfg'], {})[r['label']] = r
    base = by[BASE_ID]; stage_of = {r['cfg']: int(r['stage']) for r in rows}; ctrl_of = {r['cfg']: json.loads(r['ctrl']) for r in rows}
    assert {r['base'] for r in rows} == {base_scheme()}, 'tuning rows of another base arm in this folder'
    rank = []
    for cid, cr in by.items():
        v = score(cr, base); v.update(cfg=cid, stage=stage_of[cid], ctrl=ctrl_of[cid], currency=CURRENCY); rank.append(v)
    rank.sort(key=lambda v: (not (v['feasible'] and v['complete']), v['score']))
    ok = [v for v in rank if v['feasible'] and v['complete']]
    best = next((v for v in ok if v['score'] < 0.0 and v['score_fam'] < 0.0 and v['score_C5'] < 0.0), None)
    win = best or next(v for v in rank if v['cfg'] == BASE_ID)
    runner = next((v for v in ok if v['cfg'] not in (win['cfg'], BASE_ID)), None)
    fams = sorted({f for v in ok for f in v['score_by_family']})
    legs = {f: min(((v['score_by_family'].get(f, math.inf), v['cfg']) for v in ok), default=(math.inf, '')) for f in fams}
    verdict = ('tuned controller beats the default (cell mean, family-balanced and C_5 all < 0)' if best else
               'no feasible candidate beats the default on all three scores: the tuned arm = the default controller')
    D = ADAPT_CTRL_DEFAULTS
    ctrl = adapt_ctrl({'ctrl': win['ctrl']}, D['safety'], D['fac_max'], D['fac_min'], D['dead'])
    cells = sorted({(r['family'], int(r['M']), float(r['tol'])) for r in base.values()})
    manifest = dict(lane='ML2-VS', arm=tuned_scheme(), base_scheme=base_scheme(), nets=_nets(base_scheme()), commit=_commit(),
                    date=time.strftime('%Y-%m-%d %H:%M'), tuning_set=TUNE_GROUP, currency=CURRENCY,
                    in_sample_note='T7 is the tuning set of this arm: rows on T7 tuning cells (label match, incl. 3 T1 settings) are in-sample; the rest of T1/T2 is the held-out check',
                    Ms=sorted({c[1] for c in cells}), tols=sorted({c[2] for c in cells}), n_cells=len(base), rho=rho(), err_floor=ERR_FLOOR,
                    vs_tols_override=_env('VS_TOLS', ''), n_candidates=len(rank), n_feasible=len(ok), winner=win['cfg'], score=win['score'],
                    score_fam=win['score_fam'], score_C5=win['score_C5'], score_by_family=win['score_by_family'], cost_ratio_geo=win['cost_ratio_geo'],
                    steps_rej_ratio=win['steps_rej_ratio'], runner_up=runner['cfg'] if runner else None,
                    family_best={f: dict(cfg=c, score=s) for f, (s, c) in legs.items()}, verdict=verdict)
    os.makedirs(os.path.dirname(tuned_ctrl_path(base_scheme())), exist_ok=True)
    json.dump(dict(ctrl={k: (list(v) if k == 'dead' else v) for k, v in ctrl.items()}, manifest=manifest), open(tuned_ctrl_path(base_scheme()), 'w'), indent=1)
    json.dump(dict(manifest=manifest, rank=rank), open(rank_path(), 'w'), indent=1, default=str)
    if stages == ['tune']: json.dump(dict(manifest=manifest, rank=rank), open(rank_path(stage1=True), 'w'), indent=1, default=str)
    ids = [BASE_ID] + [i for i in (win['cfg'], runner['cfg'] if runner else None) if i and i != BASE_ID]
    if len(ids) == 1 and ok: ids += [v['cfg'] for v in ok if v['cfg'] != BASE_ID][:1]
    t = _cell_table(base, by, ids)
    legs_txt = ', '.join(f'{f}: {c} ({s:+.3f})' for f, (s, c) in legs.items())
    _write_table(t, 'training', _sub(), 'select_table', f'T7 tuning of {base_scheme()} (IN-SAMPLE), per (family, M, tol): c000 vs {", ".join(ids[1:])}',
                 f'err_at_c000_cost_ratio = candidate error at the c000 cost / c000 error (work precision; < 1 = more accurate at equal cost). '
                 f'Currency {CURRENCY}. Footnote (aggregates, after the full table): winner {win["cfg"]}: s_cell {win["score"]:+.4f}, s_fam '
                 f'{win["score_fam"]:+.4f}, s_C5 {win["score_C5"]:+.4f}, (steps + rejections) ratio {win["steps_rej_ratio"]:.3f}; per-family best {legs_txt}; '
                 f'{len(ok)}/{len(rank)} candidates feasible (rho = {rho():g}). {verdict}.')
    print(json.dumps(dict(manifest, ctrl=ctrl), indent=1, default=str))
    return manifest

# ------------------------------------------------------------------------------------------------ report ---
def _rows_of(group):
    d = paths.rows_dir(group); out = {}
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.csv'):
                lab, _, arm = fn[:-4].rpartition('__'); r = _read_csv(os.path.join(d, fn))
                if r: out[(lab, arm)] = r[0]
    return out

def report(mode='check'):
    a0, a1 = arms(mode); table, foot = [], []
    tune = {r['label']: r for r in tuning_rows() if r['cfg'] == BASE_ID} if mode == 'check' else {}
    mism = []
    for g in CHECK_GROUPS:
        R = _rows_of(f'VS_{g}'); labs = sorted({l for l, _ in R}); acc = {True: [], False: []}; worse = {True: 0, False: 0}
        for l in labs:
            b, c = R.get((l, a0)), R.get((l, a1))
            if b is None or c is None: continue
            ins = c.get('in_sample') == 'True'
            eb, ec = max(_f(b['err']), ERR_FLOOR), max(_f(c['err']), ERR_FLOOR)
            both = b['stable'] == 'True' and c['stable'] == 'True'
            W = {k: _f(b[k]) for k in WEIGHTS}
            cr = price_at(c, W) / price_at(b, W) if both else math.nan
            c5 = _f(c['cost']) / _f(b['cost']) if both else math.nan
            flag = 'unstable' if c['stable'] != 'True' else ('err worse' if ec > rho() * eb else '')
            worse[ins] += bool(flag)
            if math.isfinite(cr): acc[ins].append(math.log(cr))
            table.append(dict(group=g, family=b['family'], M=b['M'], tol=b['tol'], in_sample=ins, tuning_cell=c.get('tuning_cell', ''),
                              family_in_tuning=c.get('family_in_tuning', ''), nexp_in_tuning=c.get('nexp_in_tuning', ''),
                              err_base=b['err'], err_tuned=c['err'], err_ratio=ec / eb, costm_ratio=cr, C5_ratio=c5,
                              steps_base=b['nsteps'], rej_base=f"{b['nrej']}+{b['nstartrej']}", steps_tuned=c['nsteps'],
                              rej_tuned=f"{c['nrej']}+{c['nstartrej']}", flag=flag, label=l))
            t = tune.get(l)
            if g == TUNE_GROUP and t is not None:
                same = all(_f(t[k]) == _f(b[k]) for k in COUNTERS + ('nsteps', 'nrej', 'nstartrej')) and \
                       (math.isclose(_f(t['err']), _f(b['err']), rel_tol=1e-8) or _f(t['err']) == _f(b['err']))
                if not same: mism.append(l)                  # consistency: the c000 tuning run and the base-arm check run are the same run
        for ins, name in ((True, 'in-sample'), (False, 'held out')):
            if acc[ins]: foot.append(f'{g} {name}: geometric-mean costm ratio {math.exp(np.mean(acc[ins])):.3f} over {len(acc[ins])} cells, {worse[ins]} flagged')
    if mode == 'check': foot.append(f'Consistency (c000 tuning rows == {a0} check rows on T7: counters exact, err rtol 1e-8): {"OK" if not mism else "MISMATCH " + ", ".join(mism[:5])}')
    out = _write_table(table, 'testing', ('VS_check',), f'table_{mode}', f'{a0} vs {a1} per (group, family, M, tol); in_sample by tuning-cell label',
                       f'Currency {CURRENCY} (the base-arm run\'s measured weights per cell); C5_ratio beside. Footnotes (aggregates, after the full table): ' + '; '.join(foot))
    print('\n'.join(foot)); print(out)
    if mism: raise SystemExit(f'report: consistency check FAILED on {len(mism)} T7 cells (c000 vs {a0} rows differ)')

def main(argv):
    cmd = argv[1] if len(argv) > 1 else ''
    if cmd == 'count': print(len(tasks(argv[2])))
    elif cmd == 'list':
        for i, t in enumerate(tasks(argv[2])):
            print(i, t if argv[2] in ('check', 'check18') else (t[0], t[1], [c['id'] for c in t[2]]))
    elif cmd == 'run':
        mode, idx = argv[2], int(argv[3])
        if mode in ('check', 'check18'): run_check(mode, idx)
        else: print(run_tune(mode, idx))
    elif cmd == 'missing':
        m = _missing(tuning_rows(), [argv[2]]); print(','.join(str(i) for i in sorted({i for _, i, _, _ in m})) or 'none')
    elif cmd == 'select': select()
    elif cmd == 'report': report(argv[2] if len(argv) > 2 else 'check')
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv)
