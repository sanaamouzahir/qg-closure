"""benchmark/high_q_throughout.py -- the HIGH-q-THROUGHOUT test campaign (Sanaa approved 26 Oct 2026; plan
PLAN_1D_HIGH_Q_THROUGHOUT_20261025): settings whose Picard contraction rate q stays high (>= ~0.4) on EVERY rung of the step
ladder used for equal-error comparisons AND all through the run, so the NN2 cost gain (largest at high q) is measured where it
matters. Same nets, same rules as the g6 best arm: base_picard_no_net and inloop_net_Dk_stop_gate_q0p2 (n2_v3_loop1, D_k stop, gate
q_Phi > 0.2), rules_v g6_20261023, cost convention nofeat_nobk_arith_v1. No retraining.

MECHANISM (plan section 2). L = the exact conduction Jacobian at the iterate, so J - L is the remainder's Jacobian (transport +
reaction). With the conduction damping the transport (D = kappa h / dx^2 >~ 1) the slowest pass-map mode sits at theta* ~ D^(-1/2) and
    q ~ 0.6 sqrt(Pe_h),   Pe_h = a_max^2 h / kappa        (M-independent; falls only as sqrt(h): q in [0.4, 0.95] over ~5.6x in h)
when a front sharper than sqrt(kappa h) is present all through the run. A reaction gives q ~ 0.57 h|R'| (one octave only).

PREDICTED q per rung = the spectral radius of the linearised rHEM3 pass map A = E(hL)^-1 [EW1(hL) h (J-L) + EWd(hL) h^2 (J-L) J] at
the setting's u0 (HEM3 coefficients, the equation's own L and J; scratchpad qpass.py of the plan, reproduced by predicted_rho()).
Calibration (plan section 2): measured base q_map = rho to +-0.05 on Buckley-Leverett; 0.6-0.8 x rho on reactions and F4.

Groups: ml/training/splits.HQ_CASES (Q<name> M = 256 via the resolution-check path, Q<name>hiM M >= 512).

  python -m HighOrderIntegration.benchmark.high_q_throughout case-table          # cases, groups, ladders, predicted q
  python -m HighOrderIntegration.benchmark.high_q_throughout write-cells [PATH]   # the cell list (default benchmark/high_q_throughout_cells_20261026.json)
  python -m HighOrderIntegration.benchmark.high_q_throughout cases                # 'folder low|- high|- family M_low|- M_high,..' lines (job script)
  python -m HighOrderIntegration.benchmark.high_q_throughout arms                 # 'base=...;N2loop_Drate_gate20=...' with rules_v=g6_20261023
  python -m HighOrderIntegration.benchmark.high_q_throughout campaign [CASE]
  python -m HighOrderIntegration.benchmark.high_q_throughout refs --workers N
  python -m HighOrderIntegration.benchmark.high_q_throughout evaluate <evaluate.py arguments>      # the new groups admitted
  python -m HighOrderIntegration.benchmark.high_q_throughout trace-cells <fullT trace-cells arguments>
  python -m HighOrderIntegration.benchmark.high_q_throughout q-tables --rows DIR --trace DIR --case FOLDER --out DIR
  python -m HighOrderIntegration.benchmark.high_q_throughout plots --tables DIR --case FOLDER --root R --job-id J --run-date D --run-time HHMM --arms SPEC
"""
import os, sys, json, math, argparse, csv
import numpy as np

CAMPAIGN = 'high_q_throughout_test_cases'
CELLS_FILE = 'high_q_throughout_cells_20261026.json'
RULES = 'g6_20261023'
ARM_KEYS = ('base', 'N2loop_Drate_gate20')
THIRDS = ('first_third', 'middle_third', 'last_third')

# high group (or the low group when there is no high one) -> the case: folder (words), plain-English what, in/out of distribution,
# predicted q per (M, Nt) = rho of the pass map at u0 (predicted_rho(); computed 26 Oct, scratchpad predicted_rho.json of the plan lane)
CASES = {
    'QBLAhiM': dict(folder='buckley_leverett_dense_step_ladder', low='QBLA',
                    what='Buckley-Leverett (mobility a = 1, kappa0 = 0.05, T = 0.25), sustained shock + rarefaction fronts, dense ladder Nt 8 ... 40',
                    distribution='out of distribution: never-seen flux (velocity channel zeros for the v3 nets, the Burgers convention); the '
                                 'finest rungs (h < 0.0105) are below the transport families\' training h'),
    'QBLThiM': dict(folder='buckley_leverett_longer_time_window_T0p5', low=None,
                    what='Buckley-Leverett as case 1 run to T = 0.5 (same h values as case 1): does q hold over twice the time window',
                    distribution='out of distribution (as case 1)'),
    'QBLShiM': dict(folder='buckley_leverett_low_diffusion_sharp_fronts', low=None,
                    what='Buckley-Leverett with kappa0 = 0.02 and sharper start edges (k = 12): the high-q band moves to Nt 24 ... 64',
                    distribution='out of distribution; every h (0.0104 ... 0.0039) is below the transport families\' training h'),
    'QBBhiM': dict(folder='bistable_burgers_two_front_start', low='QBB',
                   what='bistable Burgers (r = 8, a = 1.5, kappa0 = 0.05, n = 1, T = 2) started from two fronts (u = 2 on (pi/2, 3pi/2)): '
                        'fronts from t = 0, kept alive by the reaction',
                   distribution='in distribution (family, r, a, kappa0, n, T, M all on the training grid); new: the two-front start; the '
                                'finest rungs are below F4\'s training h (inside F3\'s)'),
    'QBBDhiM': dict(folder='bistable_burgers_two_front_start_more_diffusive', low=None,
                    what='bistable Burgers as case 4 with kappa0 = 0.1, n = 0, front width 0.35: the band moves to coarser Nt 32 ... 128',
                    distribution='in distribution (as case 4)'),
    'QBShiM': dict(folder='burgers_steep_shock', low=None,
                   what='Burgers steep case (m = 1.1, a = 0.9, s = 3, kappa0 = 0.1, n = 0, T = 1): compressive front from t = 0, decays as an N-wave',
                   distribution='in distribution (the F3 steep training grid, kappa0 0.1 ... 0.3); q expected to drift down over the run'),
    'QZR': dict(folder='zeldovich_stiff_reaction_control', low='QZR',
                what='Zeldovich ignition r = 40 (T = 0.5): reaction-dominated NEGATIVE CONTROL (q falls ~ h, one octave >= 0.4; no gain expected)',
                distribution='out of distribution: reaction only (velocity zeros), never-seen family'),
}
PREDICTED = {   # 'group|M|Nt' -> rho(A) at u0 (predicted_rho(), evaluated 26 Oct on the laptop: single-state linear algebra, no time step)
    'QBLA|256|8': 0.94, 'QBLA|256|10': 0.833, 'QBLA|256|12': 0.75, 'QBLA|256|14': 0.683, 'QBLA|256|16': 0.628, 'QBLA|256|20': 0.54, 'QBLA|256|24': 0.475, 'QBLA|256|32': 0.382, 'QBLA|256|40': 0.319,
    'QBLAhiM|1024|8': 0.908, 'QBLAhiM|1024|10': 0.818, 'QBLAhiM|1024|12': 0.751, 'QBLAhiM|1024|14': 0.699, 'QBLAhiM|1024|16': 0.656, 'QBLAhiM|1024|20': 0.592, 'QBLAhiM|1024|24': 0.543, 'QBLAhiM|1024|32': 0.476, 'QBLAhiM|1024|40': 0.429,
    'QBLThiM|1024|16': 0.908, 'QBLThiM|1024|20': 0.818, 'QBLThiM|1024|24': 0.751, 'QBLThiM|1024|32': 0.656, 'QBLThiM|1024|48': 0.543, 'QBLThiM|1024|64': 0.476,
    'QBLShiM|1024|24': 0.879, 'QBLShiM|1024|32': 0.768, 'QBLShiM|1024|40': 0.69, 'QBLShiM|1024|48': 0.63, 'QBLShiM|1024|64': 0.542,
    'QBB|256|48': 0.849, 'QBB|256|64': 0.735, 'QBB|256|80': 0.658, 'QBB|256|96': 0.602, 'QBB|256|128': 0.52, 'QBB|256|160': 0.462, 'QBB|256|192': 0.417,
    'QBBhiM|1024|48': 0.83, 'QBBhiM|1024|64': 0.713, 'QBBhiM|1024|80': 0.635, 'QBBhiM|1024|96': 0.577, 'QBBhiM|1024|128': 0.498, 'QBBhiM|1024|160': 0.445, 'QBBhiM|1024|192': 0.406,
    'QBBDhiM|1024|32': 1.032, 'QBBDhiM|1024|48': 0.829, 'QBBDhiM|1024|64': 0.712, 'QBBDhiM|1024|96': 0.577, 'QBBDhiM|1024|128': 0.498,
    'QBShiM|512|24': 0.818, 'QBShiM|512|32': 0.706, 'QBShiM|512|48': 0.576, 'QBShiM|512|64': 0.5,
    'QBShiM|1024|24': 0.814, 'QBShiM|1024|32': 0.702, 'QBShiM|1024|48': 0.571, 'QBShiM|1024|64': 0.494,
    'QZR|256|16': 0.63, 'QZR|256|20': 0.493, 'QZR|256|24': 0.405, 'QZR|256|32': 0.298, 'QZR|256|48': 0.195,
}


def hq_cases():
    """[(case key, low group or None, high group or None, family, M_low or None, (M_high...), ladder)] in plan order"""
    from ..ml.training import splits
    out = []
    for lo, hi, fam, kw, mlo, mhi, lad in splits.HQ_CASES:
        key = hi or lo
        if key not in CASES: raise KeyError(f'high_q_throughout.CASES has no entry for {key} (splits.HQ_CASES)')
        if CASES[key]['low'] != lo: raise KeyError(f'{key}: CASES low group {CASES[key]["low"]!r} != splits {lo!r}')
        out.append((key, lo, hi, fam, mlo, tuple(mhi), tuple(lad)))
    if {c[0] for c in out} != set(CASES): raise KeyError(f'CASES {sorted(CASES)} != splits.HQ_CASES {sorted(c[0] for c in out)}')
    return out


def group_ms():
    """[(case folder, group, M)] of every (group, M) the campaign runs, plan order"""
    out = []
    for key, lo, hi, fam, mlo, mhi, lad in hq_cases():
        if lo: out.append((CASES[key]['folder'], lo, mlo))
        for m in mhi: out.append((CASES[key]['folder'], hi, m))
    return out


def all_groups(): return tuple(g for _, g, _ in group_ms())
def low_groups(): return tuple(lo for _, lo, _, _, _, _, _ in hq_cases() if lo)
def high_groups(): return tuple(dict.fromkeys(hi for _, _, hi, _, _, _, _ in hq_cases() if hi))


def campaign_path(case=None):
    from . import arm_tree as AT
    return AT.campaign_path(CAMPAIGN, case).replace(chr(92), '/')


def case_folders(): return [CASES[k]['folder'] for k, *_ in hq_cases()]


def install():
    """admit the new groups in THIS process only (no file of theirs edited): evaluate.GROUPS, evaluate.CHECK256_GROUPS (= the M = 256
    low groups of THIS campaign), arm_tree.GROUP_WORDS (folder words), figures.EQ / SHOW (F8 / F9 titles; the F4 two-front start shows
    ic / fw). Refuses when a table it extends is missing (upstream rename)."""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    from . import arm_tree as AT, figures as FG
    from ..equations import FAMILIES
    for mod, name in ((E, 'GROUPS'), (E, 'CHECK256_GROUPS'), (AT, 'GROUP_WORDS'), (FG, 'EQ'), (FG, 'SHOW')):
        if not hasattr(mod, name): raise AttributeError(f'high_q_throughout.install: {mod.__name__}.{name} is missing (renamed upstream?)')
    E.GROUPS = tuple(dict.fromkeys(tuple(E.GROUPS) + all_groups())); E.CHECK256_GROUPS = low_groups()
    for key, lo, hi, fam, *_ in hq_cases():
        for g in (lo, hi):
            if g: AT.GROUP_WORDS[g[:-3] if g.endswith('hiM') else g] = CASES[key]['folder']
        if fam not in FG.EQ: FG.EQ[fam] = FAMILIES[fam].TITLE; FG.SHOW[fam] = tuple(FAMILIES[fam].SHOW)
    if 'F4' in FG.SHOW and not any(k == 'ic' for k, _ in FG.SHOW['F4']):
        FG.SHOW['F4'] = tuple(FG.SHOW['F4']) + (('ic', None), ('fw', r'w_f'))
    return E


# ------------------------------------------------------------------------------------------------ arms
def arm_specs():
    """'base=...;N2loop_Drate_gate20=...' -- the table specs of benchmark/arm_tree.py with rules_v=g6_20261023 appended
    (rejected_regime_investigation.with_rules: refuses a spec that already sets rules_v)"""
    from . import arm_tree as AT
    from .rejected_regime_investigation import with_rules
    sp = []
    for k in ARM_KEYS:
        s = AT.ARMS[k]['spec']
        if s is None: raise ValueError(f'arm {k} is a placeholder in arm_tree.ARMS')
        sp.append(f'{k}={s}')
    return with_rules(';'.join(sp), RULES)


# ------------------------------------------------------------------------------------------------ cells
def predicted_rho(fam, kw, Nt):
    """rho of the linearised rHEM3 pass map at the setting's u0 (dense; cheap at M <= 1024)"""
    from ..ml.training import splits
    from ..integrators.sanaa.coefficients import HEM3
    eq = splits.make_equation(fam, kw); u = eq.u0(); n = u.size; h = eq.T / Nt
    L = eq.L(u)
    L = np.asarray(L.todense() if hasattr(L, 'todense') else (L.to_dense() if hasattr(L, 'to_dense') else L), float)
    J = eq.jac(u, 0.0); X = h * L; R = J - L
    def poly(c):
        out = np.zeros_like(X); P = np.eye(n)
        for ci in c: out += ci * P; P = P @ X
        return out
    A = np.linalg.solve(poly(HEM3['E']), poly(HEM3['EW1']) @ (h * R) + poly(HEM3['EWd']) @ (h * h * R @ J))
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def cells():
    from ..ml.training import splits
    from ..io.naming import run_label, physics_label
    out = []
    for key, lo, hi, fam, mlo, mhi, lad in hq_cases():
        for g, M in ([(lo, mlo)] if lo else []) + [(hi, m) for m in mhi]:
            for f, kw, ladder in splits.settings(g):
                if int(kw['M']) != int(M): continue
                eq = splits.make_equation(f, kw)
                for Nt in ladder:
                    q = PREDICTED.get(f'{g}|{M}|{Nt}')
                    out.append(dict(group=g, M=int(M), Nt=int(Nt), label=run_label(eq, Nt=Nt), family=f, setting=physics_label(eq),
                                    nsteps=int(Nt) - 3, case=CASES[key]['folder'], q_pred=q,
                                    why=f'{CASES[key]["folder"]}; predicted q (pass-map spectral radius at u0) '
                                        + (f'{q:.2f}' if q is not None else 'not tabulated')))
    return out


def case_table(echo=print):
    from ..ml.training import splits
    echo('| # | case folder | family | parameters | M | T | Nt ladder (predicted q) | distribution |')
    echo('|---|---|---|---|---|---|---|---|')
    for i, (key, lo, hi, fam, mlo, mhi, lad) in enumerate(hq_cases(), 1):
        kw = next(kw for lo_, hi_, f_, kw, *_ in splits.HQ_CASES if (hi_ or lo_) == key)
        eq = splits.make_equation(fam, dict(kw, M=(mhi or (mlo,))[0]))
        for g, M in ([(lo, mlo)] if lo else []) + [(hi, m) for m in mhi]:
            qs = ', '.join(f'{n}: ' + (f'{PREDICTED[f"{g}|{M}|{n}"]:.2f}' if f'{g}|{M}|{n}' in PREDICTED else '?') for n in lad)
            echo(f'| {i} | {CASES[key]["folder"]} | {fam} | {json.dumps(kw)} | {M} | {eq.T:g} | {qs} | {CASES[key]["distribution"]} |')


# ------------------------------------------------------------------------------------------------ references
def _ref_one(args):
    fam, kw = args
    from ..ml.training import splits
    from . import refcache
    eq = splits.make_equation(fam, kw); p, how = refcache.build(eq)
    m = refcache.install(eq)
    return f'{fam} M={kw["M"]}: {how} -> {p} (floor {m["floor"]:.2e})'


def refs(workers=1, echo=print):
    """every setting's Radau reference by refcache.build (the production path, as generalisation.refs), into HOI_REF_DIR"""
    from ..ml.training import splits
    todo = []
    for _, g, M in group_ms():
        todo += [(f, kw) for f, kw, _ in splits.settings(g) if int(kw['M']) == int(M)]
    echo(f'references: {len(todo)} settings -> {os.environ.get("HOI_REF_DIR", "(refcache default)")}', flush=True)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(min(workers, len(todo))) as pool:
            for s in pool.imap_unordered(_ref_one, todo): echo('  ' + s, flush=True)
    else:
        for t in todo: echo('  ' + _ref_one(t), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ q and equal-error tables
def _f(v):
    try: return float(v)
    except (TypeError, ValueError): return math.nan


def _truthy(v): return str(v).strip().lower() in ('1', 'true', 'yes')


def _read(p):
    with open(p, newline='', encoding='utf-8') as fh: return list(csv.DictReader(fh))


def q_thirds(passes, steps):
    """{(cell, arm): (q_all, [q_first, q_middle, q_last], [n steps per third])} from a trace's passes / steps rows: per main step the
    median over (attempts of the median over passes k >= 1 of |d_k| / |d_{k-1}|) -- the q_map definition (evaluate.Q_DEF) restricted
    to the steps whose time t_n / T falls in each third"""
    tmax = {}; tstep = {}
    for r in steps:
        key = (r['cell'], r['arm']); t = _f(r.get('trace_t'))
        tstep[(key, int(r['step']))] = t; tmax[key] = max(tmax.get(key, 0.0), t if math.isfinite(t) else 0.0)
    by = {}
    for r in passes:
        by.setdefault((r['cell'], r['arm'], int(r['step']), int(r['attempt'])), []).append((int(r['k']), _f(r.get('trace_d_norm'))))
    per_step = {}
    for (cell, arm, st, at), ks in by.items():
        ks.sort(); rr = [d / dp for (k, d), (_, dp) in zip(ks[1:], ks[:-1]) if k >= 1 and dp > 0 and math.isfinite(d)]
        if rr: per_step.setdefault((cell, arm, st), []).append(float(np.median(rr)))
    out = {}
    for (cell, arm, st), v in per_step.items():
        key = (cell, arm); t = tstep.get((key, st), math.nan); T = tmax.get(key, math.nan)
        ph = min(int(3 * t / T), 2) if (math.isfinite(t) and T > 0) else None
        o = out.setdefault(key, [[], [[], [], []]]); q = float(np.median(v)); o[0].append(q)
        if ph is not None: o[1][ph].append(q)
    return {k: (float(np.median(a)) if a else math.nan, [float(np.median(x)) if x else math.nan for x in th], [len(x) for x in th])
            for k, (a, th) in out.items()}


def q_tables(rows_dir, trace_dir, case, out_dir, echo=print):
    """per case: q_per_rung_and_time_thirds.csv (every cell x arm: predicted q, measured q_map (rows), q per time third (trace), passes,
    fallbacks, rejected regime, err, Cmeas) and equal_error_per_rung.csv (every base rung: the in-loop arm's Cmeas at the base error by
    log-log interpolation along its ladder (evaluate._cost_at, the job's own method) / base Cmeas; and at the same Nt). Per rung, never
    pooled; a .md copy of each table. Returns 0, or 3 when a case has no rows."""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    from ..ml.validation.fullT import cell_id
    import glob
    rows = []
    import re
    for p in sorted(glob.glob(os.path.join(rows_dir, 'rows_*.csv'))):
        m = re.match(r'^rows_(.+)_M(\d+)\.csv$', os.path.basename(p))
        if not m: continue
        for r in E.read_rows(p): r.setdefault('group', m.group(1)); rows.append(r)       # parsed as evaluate does; the rows carry no group: the file name does (rows_<group>_M<M>.csv)
    if not rows: echo(f'q-tables {case}: no rows in {rows_dir}'); return 3
    pc = os.path.join(trace_dir, 'csv')
    qt = q_thirds(_read(os.path.join(pc, 'passes.csv')), _read(os.path.join(pc, 'steps.csv'))) if os.path.isfile(os.path.join(pc, 'passes.csv')) else {}
    cl = {(c['group'], int(c['M']), int(c['Nt']), c['label']): c for c in cells()}
    qr = []
    for r in rows:
        g, M, Nt, lab = r.get('group'), int(_f(r.get('M'))), int(_f(r.get('Nt'))), r.get('label')
        c = cl.get((g, M, Nt, lab), {}); q = qt.get((cell_id(g, lab), r.get('arm')), (math.nan, [math.nan] * 3, [0, 0, 0]))
        qr.append(dict(case=case, group=g, family=r.get('family'), setting=r.get('setting'), M=M, Nt=Nt, dt=_f(r.get('dt')), arm=r.get('arm'),
                       q_predicted=c.get('q_pred'), q_map_measured=_f(r.get('q_map')), q_iter_measured=_f(r.get('q_iter')),
                       q_trace_all_steps=q[0], **{f'q_{n}': q[1][i] for i, n in enumerate(THIRDS)},
                       **{f'steps_{n}': q[2][i] for i, n in enumerate(THIRDS)},
                       passes_per_step=_f(r.get('passes_per_step')), net_calls=_f(r.get('nNN')), fallback_steps=_f(r.get('nsubfb')),
                       rejected_regime=_truthy(r.get('rejected_regime')), stable=_truthy(r.get('stable')), err=_f(r.get('err')), Cmeas=_f(r.get('Cmeas'))))
    qr.sort(key=lambda x: (x['group'], x['M'], x['setting'] or '', x['Nt'], x['arm'] != 'base'))
    ee = []
    keyf = lambda r: (r.get('group'), int(_f(r.get('M'))), r.get('setting'))
    sets = {}
    for r in rows: sets.setdefault(keyf(r), {}).setdefault(r.get('arm'), []).append(r)
    ok = lambda r: _truthy(r.get('stable')) and not _truthy(r.get('rejected_regime')) and _f(r.get('err')) > 0 and _f(r.get('Cmeas')) > 0
    for (g, M, st), arms in sorted(sets.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        base = sorted([r for r in arms.get('base', []) if ok(r)], key=lambda r: int(_f(r['Nt'])))
        for k, ar in arms.items():
            if k == 'base': continue
            good = [r for r in ar if ok(r)]; byN = {int(_f(r['Nt'])): r for r in ar}
            for b in base:
                Nt = int(_f(b['Nt'])); eb, cb = _f(b['err']), _f(b['Cmeas']); a = byN.get(Nt, {})
                ca = E._cost_at(good, eb, 'Cmeas')
                qb = next((x for x in qr if x['group'] == g and x['M'] == M and x['setting'] == st and x['Nt'] == Nt and x['arm'] == 'base'), {})
                ee.append(dict(case=case, group=g, M=M, setting=st, arm=k, Nt=Nt, base_err=eb, base_Cmeas=cb,
                               q_predicted=qb.get('q_predicted'), base_q_map=_f(b.get('q_map')),
                               **{f'base_q_{n}': qb.get(f'q_{n}', math.nan) for n in THIRDS},
                               arm_Cmeas_at_base_error=ca, cost_ratio_at_equal_error=(ca / cb if math.isfinite(ca) and cb > 0 else math.nan),
                               arm_err_same_Nt=_f(a.get('err')), err_ratio_same_Nt=(_f(a.get('err')) / eb if eb > 0 else math.nan),
                               cost_ratio_same_Nt=(_f(a.get('Cmeas')) / cb if cb > 0 else math.nan),
                               base_passes_per_step=_f(b.get('passes_per_step')), arm_passes_per_step=_f(a.get('passes_per_step')),
                               base_fallback_steps=_f(b.get('nsubfb')), arm_fallback_steps=_f(a.get('nsubfb')),
                               arm_rejected_regime=_truthy(a.get('rejected_regime')), arm_net_calls=_f(a.get('nNN'))))
    os.makedirs(out_dir, exist_ok=True)
    for name, t in (('q_per_rung_and_time_thirds', qr), ('equal_error_per_rung', ee)):
        cols = list(t[0]) if t else ['empty']
        with open(os.path.join(out_dir, name + '.csv'), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(t)
        fmt = lambda v: (f'{v:.3g}' if isinstance(v, float) and math.isfinite(v) else ('' if isinstance(v, float) else str(v)))
        with open(os.path.join(out_dir, name + '.md'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
            for r in t: fh.write('| ' + ' | '.join(fmt(r[c]) for c in cols) + ' |\n')
        echo(f'q-tables {case}: {name} {len(t)} rows -> {os.path.join(out_dir, name + ".csv")}', flush=True)
    if not qt: echo(f'q-tables {case}: WARNING no trace in {trace_dir}: the time-third columns are empty', flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ plots (generalisation's plot code)
NOTE = ('No comparator rows are used in this campaign: every canvas in this case is this arm against the base arm only (the base '
        'arm folder: base alone). Measured q per rung and per time third: csv/<campaign>/<case>/all_arms_side_by_side/<run>/.')


# the files THIS campaign's own stages write into csv/<C>/<case>/all_arms_side_by_side/<run>/ BEFORE the plot stage (job script: the
# ownership stamp, cost_convention_breakdown, q-tables). arm_plots.run refuses any existing run folder (never overwritten); job 1904083
# (26 Oct) failed every plot stage on exactly these files. plots() accepts that folder only when it holds nothing but these files and
# its stamp names the plotting job (or the job named by adopt_job), stashes it for arm_plots.run and puts the files back.
STAMP = 'written_by_job.txt'
OWN_SIDE_FILES = (STAMP, 'cost_breakdown_by_convention.csv', 'cost_breakdown_by_convention.md', 'q_per_rung_and_time_thirds.csv',
                  'q_per_rung_and_time_thirds.md', 'equal_error_per_rung.csv', 'equal_error_per_rung.md')
_XP = '\\\\?\\'


class OwnFolderError(ValueError): pass


def _xp(p):
    """file-operation path: extended-length prefix on Windows (the per-arm trees run past MAX_PATH in laptop tests)"""
    a = os.path.normpath(os.path.abspath(p))
    return (_XP + a) if os.name == 'nt' and not a.startswith(_XP) else a


def _files_under(d):
    return [os.path.join(r, f) for r, _, fs in os.walk(_xp(d)) for f in fs]


def own_folders_check(root, campaign, keys, run, job_id, adopt_job=None):
    """the pre-existing run folders of one case, judged BEFORE arm_plots.run: per-arm png / csv / json run folders must hold NO file
    (empty ones are removed so arm_plots can create them); the side-by-side csv run folder may hold only OWN_SIDE_FILES, stamped by
    job_id or by adopt_job (no stamp is accepted only with an explicit adopt_job: the job-side guards verified that job's identity).
    Returns the side-by-side folder to stash, or None. Raises OwnFolderError naming the offending path."""
    from . import arm_tree as AT
    import shutil
    for k in keys:
        for t in ('png', 'csv', 'json'):
            d = AT.arm_dir(root, t, campaign, k, run)
            if not os.path.exists(_xp(d)): continue
            fs = _files_under(d)
            if fs: raise OwnFolderError(f'{d} holds {len(fs)} file(s) (e.g. {fs[0]}): an earlier plot run, never overwritten')
            shutil.rmtree(_xp(d))                    # empty directories only (checked above)
    sb = AT.arm_dir(root, 'csv', campaign, AT.ALL_ARMS, run)
    if not os.path.exists(_xp(sb)): return None
    names = sorted(os.listdir(_xp(sb)))
    foreign = [n for n in names if n not in OWN_SIDE_FILES or os.path.isdir(os.path.join(_xp(sb), n))]
    if foreign: raise OwnFolderError(f"{sb} holds {foreign[:5]}: not files of this campaign's own stages, never overwritten")
    ok = {str(job_id)} | ({str(adopt_job)} if adopt_job else set())
    if STAMP in names:
        who = open(os.path.join(_xp(sb), STAMP), encoding='utf-8').read().split()
        if not who or who[0] not in ok: raise OwnFolderError(f'{sb}: stamped by job {who[:1]}, this plot run accepts only {sorted(ok)}')
    elif not adopt_job: raise OwnFolderError(f"{sb} has no {STAMP}: whose files these are is unknown (pass adopt_job after checking that job's identity)")
    return sb


def plots(tables, case, root, job_id, run_date, run_time, arms_spec, echo=print, adopt_job=None):
    """one case: arm_plots (the vs-base kinds of the unseen-equation campaign) + the base arm's files + generalisation.extra_kinds
    (order / largest-stable-step canvases), README note, outputs json per arm; exit 3 when an arm has rows and 0 PNG.
    The run folder may pre-exist only as own_folders_check allows (this campaign's own side-by-side files, empty per-arm folders);
    the own files are stashed while arm_plots.run writes and put back unchanged (a name clash is refused)."""
    install()
    from . import arm_plots as AP, arm_tree as AT, generalisation as G
    import inspect, shutil
    campaign = campaign_path(case)
    keys = AT.arm_keys(arms_spec); ml = [k for k in keys if k != AT.BASE]
    D = AP.load(tables)
    rules = next(iter(D['rules']), None); conv = next(iter(D['conv']), 'unknown')
    rn = G.run_folder(run_date, rules, run_time)
    sb = own_folders_check(root, campaign, keys, rn, job_id, adopt_job)
    stash = None
    if sb:
        stash = os.path.normpath(sb) + f'.own_files_stash_job_{job_id}'
        if os.path.exists(_xp(stash)): raise OwnFolderError(f'{stash} exists (an interrupted plot run): inspect it, move it back by hand')
        os.rename(_xp(sb), _xp(stash)); echo(f'plots: own side-by-side files of {sb} stashed while arm_plots writes', flush=True)
    kw = dict(run_time=run_time) if 'run_time' in inspect.signature(AP.run).parameters else {}
    try:
        rc, res = AP.run(tables, root, job_id, run_date, campaign, ml, None, 1, False, list(G.VS_BASE_KINDS), echo=echo, **kw)
    finally:
        if stash and os.path.exists(_xp(stash)):
            os.makedirs(_xp(sb), exist_ok=True)
            clash = [n for n in os.listdir(_xp(stash)) if os.path.exists(os.path.join(_xp(sb), n))]
            if clash: raise OwnFolderError(f'arm_plots wrote {clash} into {sb}: own files left in {stash}')
            for n in os.listdir(_xp(stash)): shutil.move(os.path.join(_xp(stash), n), os.path.join(_xp(sb), n))
            os.rmdir(_xp(stash)); echo(f'plots: own side-by-side files put back into {sb}', flush=True)
    if AT.BASE in keys: res = list(res) + [AP.do_arm(AT.BASE, D, root, campaign, rn, job_id, rules, conv, kinds=['none'])]
    bad = 0; lines = [f'OUTPUTS (case {case}):']
    for r in res:
        k = r['key']; ex = G.extra_kinds(k, D, root, campaign, rn)
        rd = os.path.join(AT.arm_dir(root, 'png', campaign, k), 'README.txt')
        with open(AP.lp(rd), 'a', encoding='utf-8', newline='\n') as fh: fh.write(NOTE + '\n')
        mp = AT.manifest_path(root, campaign, k, job_id, rn)
        doc = json.load(open(AP.lp(mp), encoding='utf-8')) if os.path.isfile(AP.lp(mp)) else dict(arm=k)
        files = set(doc.get('files', [])) | {os.path.abspath(p) for ps in ex.values() for p in ps}
        pk = dict(doc.get('png_by_kind', {})); pk.update({kd: len(ps) for kd, ps in ex.items()})
        doc.update(files=sorted(files), png_by_kind=pk, png_total=sum(pk.values()), note=NOTE)
        AP._write_text(mp, json.dumps(doc, indent=1))
        n = sum(1 for p in files if p.endswith('.png'))
        lines.append(f'  {AT.folder(k)}: {n} PNG  ' + ' '.join(f'{kd} {c}' for kd, c in sorted(pk.items())))
        for t in ('png', 'csv', 'json'): lines.append(f'    {AT.arm_dir(root, t, campaign, k, rn)}')
        if r.get('has_rows') and n == 0: lines.append(f'  ERROR: arm {k} has rows but 0 PNG'); bad = 3
    for s in lines: echo(s, flush=True)
    return rc or bad


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    from .generalisation import exit_code
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv: print(__doc__); return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == 'evaluate':
        E = install(); return exit_code(E.main(rest))
    if cmd == 'trace-cells':
        install(); from ..ml.validation import fullT as FT
        try: FT.main(['trace-cells'] + rest)
        except SystemExit as e:
            if isinstance(e.code, int) or e.code is None: return int(e.code or 0)
            print(e.code, flush=True); return 2
        return 0
    if cmd == 'arms': print(arm_specs()); return 0
    if cmd == 'campaign': print(campaign_path(rest[0] if rest else None)); return 0
    if cmd == 'cases':
        for key, lo, hi, fam, mlo, mhi, lad in hq_cases():
            print(CASES[key]['folder'], lo or '-', hi or '-', fam, mlo or '-', ','.join(str(m) for m in mhi) or '-')
        return 0
    if cmd == 'group-ms':
        for f, g, M in group_ms(): print(f, g, M)
        return 0
    if cmd == 'groups':
        print('high', ','.join(high_groups())); print('low', ','.join(low_groups())); return 0
    if cmd == 'price-needs':      # '<shared source> prices_<table>_M<M>.csv' per (family, M) the campaign needs (job: copy + --no-new-tables)
        from ..equations.reaction_transport import NEW_FAMILIES
        from ..ml.training import splits
        from . import group as BG
        need = sorted({(f, int(kw['M'])) for _, g, M in group_ms() for f, kw, _ in splits.settings(g) if int(kw['M']) == int(M)})
        for f, M in need: print('unseen' if f in NEW_FAMILIES else 'main', os.path.basename(BG.price_table_path('.', f, M)))
        return 0
    if cmd == 'case-table': case_table(); return 0
    if cmd == 'write-cells':
        p = rest[0] if rest else os.path.join(os.path.dirname(os.path.abspath(__file__)), CELLS_FILE)
        c = cells()
        with open(p, 'w', encoding='utf-8', newline='\n') as fh: json.dump(c, fh, indent=1); fh.write('\n')
        print(f'{len(c)} cells -> {p}'); return 0
    ap = argparse.ArgumentParser(prog='high_q_throughout ' + cmd)
    if cmd == 'refs':
        ap.add_argument('--workers', type=int, default=1); a = ap.parse_args(rest); return refs(a.workers)
    if cmd == 'q-tables':
        for o in ('--rows', '--trace', '--case', '--out'): ap.add_argument(o, required=True)
        a = ap.parse_args(rest)
        if a.case not in case_folders(): ap.error(f'--case {a.case}: not a case folder')
        return q_tables(a.rows, a.trace, a.case, a.out)
    if cmd == 'plots':
        for o in ('--tables', '--case', '--root', '--job-id', '--run-date', '--run-time', '--arms'): ap.add_argument(o, required=True)
        ap.add_argument('--adopt-job', default=None, help="accept the side-by-side own files of THAT job (its identity checked by the caller)")
        a = ap.parse_args(rest)
        if a.case not in case_folders(): ap.error(f'--case {a.case}: not a case folder')
        try: return plots(a.tables, a.case, a.root, a.job_id, a.run_date, a.run_time, a.arms, adopt_job=a.adopt_job)
        except OwnFolderError as e: print(f'plots: REFUSED: {e}', flush=True); return 2
    print(f'unknown command {cmd!r}\n' + __doc__); return 2


if __name__ == '__main__':
    sys.exit(main())
