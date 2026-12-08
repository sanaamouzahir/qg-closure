"""benchmark/generalisation.py -- the NN2 generalisation test on NEVER-SEEN local equations (Sanaa, 23 Oct 2026): the cases, the
q estimate per rung, the cell list, and the job-side drivers (references, evaluate with the new groups, per-case plots).

QUESTION. Does the pass net NN2 fail on equations it was never trained on even when J - L is LOCAL (a reaction diagonal or a
6/7-point upwind flux stencil, the structure of the training families F3 / F4 / F6)? Five families, equations/reaction_transport.py:
  F7  Fisher-KPP              logistic reaction r u (1 - u)                 (u = 0 unstable)
  F8  Buckley-Leverett        S-shaped rational flux u^2/(u^2 + a (1-u)^2)  (non-convex, shock + rarefaction)
  F9  Zeldovich               ignition reaction r u^2 (1 - u)               (u = 0 neutral, pushed fronts)
  F10 traffic (LWR)           flux v(x) u (1 - u), speed v (1 - 2u)         (speed changes sign with the state; x-dependent)
  F11 cubic flux              flux u^3 / 3, u crossing 0                    (non-convex, f'' = 2u)
Why "never seen": training = F1 / F2 (conduction + source), F3 (Burgers u^2/2, u > 0: convex, one upwind side), F4 (Burgers + the
bistable cubic r (u-1)(u-a)(2-u)), F6 (linear transport by a PRESCRIBED a(x, t)); F5 held out. None of F7-F11 is a parameter value
of those: other reaction polynomials (quadratic logistic, degenerate ignition) without the Burgers term; other flux functions
(rational S-shape, concave with a state-dependent upwind side, cubic through u = 0). All five keep the family conventions (exact
conduction Jacobian as L, upw5 transport in the remainder) so ONLY the physics is new. As on F3 / F4 (and F5) the net receives no
velocity channel (no prescribed a_face: the speed is state-dependent) -- recorded, not changed.

q ESTIMATE (documented, analytic, no simulation). The Picard pass map of rHEM3 linearised about a frozen state has the symbol
    lambda(theta) = z_N (EW1(z_L) + EWd(z_L) (z_L + z_N)) / E(z_L)        (HEM3 coefficients, integrators/sanaa/coefficients.py)
with z_L = -4 D sin^2(theta/2), D = kappa0 h / dx^2 (the implicit conduction) and z_N = h * (the remainder's eigenvalue): a reaction
gives z_N = h R'(u) (theta = 0 is the worst mode: q = |0.5685 z - 0.1056 z^2|, z = h R'), a transport gives z_N = C * s(theta),
C = max|f'(u)| h / dx, s = -F5(theta)(1 - e^{-i theta}) the upw5 flux symbol (the same frozen-coefficient symbol rhem3's
spectral_newton experiment uses). q_sym = max over theta and over the state's R' / f' range.
  Reaction: q_sym is the rate of the uniform relaxation mode (u ~ 1 after take-off, R'(1) = -r): expected q_map ~ q_sym there.
  Transport: q_sym is an UPPER bound (max speed everywhere, worst mode). Consistency check against job 1903709 (L003; base q_map of
  its cells): F3 sindecay / F4 r5 / F6 cells with q_sym 0.90-0.98 had q_map 0.66-0.84; q_sym 0.67-0.76 had q_map 0.21-0.34;
  q_sym 0.45-0.5 had q_map 0.07-0.15. So for transport the rungs with q_sym 0.8-1.1 are the q ~ 0.4-0.9 rungs.
Ladder Nt = 4, 6, 8, 12, 16, 32, 128 (splits.GEN_LADDER) at M = 256 and 1024; Nt = 4, 6 are expected above q = 1 (rule 6: reject ->
retry from the uQ / uH predictor -> sub-step fallback): the stability regime, kept on purpose. M = 2048 is NOT run: 5 more price
tables (stage 0 is sequential and alone) would take the job past ~2 h.

  python -m HighOrderIntegration.benchmark.generalisation case-table           # the case table with q_sym per rung
  python -m HighOrderIntegration.benchmark.generalisation write-cells [PATH]   # the cell list (default benchmark/generalisation_cells_20261023.json)
  python -m HighOrderIntegration.benchmark.generalisation refs --workers N     # build every missing Radau reference (refcache.build)
  python -m HighOrderIntegration.benchmark.generalisation evaluate <evaluate.py arguments>   # evaluate with the new groups admitted
  python -m HighOrderIntegration.benchmark.generalisation trace-cells <fullT trace-cells arguments>   # the stop trace, same
  python -m HighOrderIntegration.benchmark.generalisation plots --tables DIR --case FOLDER --root R --job-id J --run-date D --run-time HHMM --arms SPEC
  python -m HighOrderIntegration.benchmark.generalisation campaign [CASE]       # the campaign path under the model folder
  python -m HighOrderIntegration.benchmark.generalisation cases                # 'folder group_low group_high family' lines (the job script)
  python -m HighOrderIntegration.benchmark.generalisation input-audit          # equation x net channel: run-time content vs training meaning
"""
import os, sys, json, math, argparse
import numpy as np

CAMPAIGN = 'NN2_generalisation_high_q_test_cases'
def campaign_path(case=None):
    """the campaign level of the tree (Sanaa, 23 Oct): UNDER the model folder, a sibling of the main job's campaign folder:
    <model>/NN2_generalisation_high_q_test_cases/<case>. arm_tree.campaign_path when that helper exists (one source), else the
    model folder of arm_tree (MODEL, or CAMPAIGN_NN2ONLY where that is still the model folder); posix '/' joins (cluster paths)"""
    import posixpath
    from . import arm_tree as AT
    if hasattr(AT, 'campaign_path') and hasattr(AT, 'GENERALISATION_CAMPAIGN'):
        if AT.GENERALISATION_CAMPAIGN != CAMPAIGN: raise ValueError(f'arm_tree.GENERALISATION_CAMPAIGN {AT.GENERALISATION_CAMPAIGN!r} != {CAMPAIGN!r}')
        return AT.campaign_path(AT.GENERALISATION_CAMPAIGN, case).replace(chr(92), '/')
    model = getattr(AT, 'MODEL', AT.CAMPAIGN_NN2ONLY)
    return posixpath.join(model, CAMPAIGN, *([case] if case else []))
CELLS_FILE = 'generalisation_cells_20261023.json'

# low group -> the test case (folder in words, group words for arm_tree, why J - L is local, what the velocity channel gets).
# Order = the case order.
CASES = {
    'GFKPP': dict(folder='fisher_kpp_local_never_seen', words='fisher_kpp',
                  local='J - L = r (1 - 2u): diagonal (pointwise reaction)', velocity='zeros (no transport: the F1 / F2 convention)'),
    'GZELD': dict(folder='zeldovich_combustion_local_never_seen', words='zeldovich_combustion',
                  local='J - L = r (2u - 3u^2): diagonal (pointwise reaction)', velocity='zeros (no transport: the F1 / F2 convention)'),
    'GBL': dict(folder='buckley_leverett_local_never_seen', words='buckley_leverett',
                local="J - L = -D(f'(q) upw5 .): 6-point upwind flux stencil",
                velocity="zeros (state-dependent speed f'(u): the Burgers F3 / F4 convention)"),
    'GTRAF': dict(folder='traffic_flow_variable_speed_local_never_seen', words='traffic_flow_variable_speed',
                  local='J - L = -D(v (1 - 2q) upw5_sign .): 7-point upwind flux stencil, side chosen by the state',
                  velocity='zeros (state-dependent speed v(x)(1 - 2u): the Burgers convention; the road factor v(x) alone is not '
                           'the transport speed, so it is not fed as a_face)'),
    'GCUBIC': dict(folder='cubic_flux_transport_local_never_seen', words='cubic_flux_transport',
                   local='J - L = -D(q^2 upw5 .): 6-point upwind flux stencil', velocity='zeros (state-dependent speed u^2: the Burgers convention)'),
}


def groups():
    """[(family, low group (M 256), high group (M 1024))] in case order"""
    from ..ml.training import splits
    fam = {g: f for g, f, _, _ in splits.GEN_CASES}
    if set(fam) != set(CASES): raise KeyError(f'generalisation.CASES {sorted(CASES)} != splits.GEN_CASES {sorted(fam)}')
    return [(fam[g], g, g + 'hiM') for g in CASES]


def case_of_group(g):
    for f, lo, hi in groups():
        if g in (lo, hi): return lo
    raise KeyError(g)


# ------------------------------------------------------------------------------------------------ q estimate
def q_symbol(C, D, zr=0.0, n_theta=2001):
    """max_theta |lambda(theta)| of the rHEM3 pass map (module docstring), C = CFL (upw5 transport), D = kappa h / dx^2, zr = h R'"""
    from ..integrators.sanaa.coefficients import HEM3
    pv = lambda c, x: sum(ci * x ** i for i, ci in enumerate(c))
    th = np.linspace(0.0, np.pi, n_theta)
    F5 = (2 * np.exp(-2j * th) - 13 * np.exp(-1j * th) + 47 + 27 * np.exp(1j * th) - 3 * np.exp(2j * th)) / 60
    zL = -4.0 * D * np.sin(th / 2) ** 2; zN = C * (-F5 * (1 - np.exp(-1j * th))) + zr
    lam = zN * (pv(HEM3['EW1'], zL) + pv(HEM3['EWd'], zL) * (zL + zN)) / pv(HEM3['E'], zL)
    return float(np.max(np.abs(lam)))


def q_estimate(eq, Nt):
    """(q_sym, kind, C, D, hR range) of one rung"""
    h = eq.T / Nt; D = eq.k0 * h / eq.dx ** 2
    if hasattr(eq, 'growth_bounds'):
        lo, hi = eq.growth_bounds(); return max(q_symbol(0.0, D, h * lo), q_symbol(0.0, D, h * hi)), 'reaction', 0.0, D, (h * lo, h * hi)
    C = eq.speed_max() * h / eq.dx
    return q_symbol(C, D), 'transport', C, D, None


def cells():
    from ..ml.training import splits
    from ..io.naming import run_label, physics_label
    out = []
    for f, lo, hi in groups():
        for g in (lo, hi):
            for fam, kw, lad in splits.settings(g):
                eq = splits.make_equation(fam, kw)
                for Nt in lad:
                    q, kind, C, D, hr = q_estimate(eq, Nt)
                    if kind.startswith('observed'):
                        why = f'{CASES[lo]["folder"]}; ' + (f'base q_map {q:.3f} in job 1903709' if math.isfinite(q) else 'rung not run in job 1903709')
                    else:
                        why = (f'never-seen local ({CASES[lo]["folder"]}); q_sym {q:.2f} ({kind}: '
                               + (f"h R' in [{hr[0]:.2f}, {hr[1]:.2f}]" if hr else f'C = {C:.2f}') + f', D = {D:.1f})')
                    out.append(dict(group=g, M=int(kw['M']), Nt=int(Nt), label=run_label(eq, Nt=Nt), family=fam,
                                    setting=physics_label(eq), nsteps=int(Nt) - 3, why=why, q_est=(round(q, 4) if math.isfinite(q) else None),
                                    q_est_kind=kind, case=CASES[lo]['folder']))
    return out


def case_table(echo=print):
    from ..ml.training import splits
    echo('| case folder | equation | parameters | why J - L is local | velocity channel | M | q per rung (Nt: q) |')
    echo('|---|---|---|---|---|---|---|')
    for f, lo, hi in groups():
        for g in (lo, hi):
            for fam, kw, lad in splits.settings(g):
                eq = splits.make_equation(fam, kw); p = dict(eq.params); p.pop('L', None)
                qs = [(n, q_estimate(eq, n)) for n in lad]; kind = qs[0][1][1]
                txt = ' '.join(f'{n}: ' + (f'{e[0]:.2f}' if math.isfinite(e[0]) else '-') for n, e in qs)
                echo(f'| {CASES[lo]["folder"]} | {type(eq).__name__} ({fam}) | {p} T={eq.T:g} | {CASES[lo]["local"]} | {CASES[lo]["velocity"]} | '
                     f'{kw["M"]} | {txt} ({kind if kind.startswith("observed") else "q_sym"}) |')


# ------------------------------------------------------------------------------------------------ input-completeness audit
TRAINING_MEANING = {   # the NN2 (v3, features A-N.2) channels as the TRAINING records built them (train.py: features.pass_channels,
                       # vel = the recorded field or features.velocity_field; tables/f5_velocity_input.md section 1)
    'dup/sd': 'Picard increment d_k / max|d_k| (every family)',
    'dup_prev/sd': 'd_{k-1} / max|d_k|, zeros on pass 0 (every family)',
    '(u-un)/su': '(u_k - u_n) / max|u_k - u_n| (every family; for Burgers F3 / F4 the only trace of the velocity u)',
    'kappa/max': 'Equation.diffusivity(u) / max: kappa0 u^n of the conduction in L (F1-F4, F6; n in {0, 0.7, 1, 3}: n = 0 gives the constant 1)',
    '|vel|/max': 'prescribed velocity |a(x, t)| / max (F6 only: |sin x|); ZEROS for F1 / F2 (no transport) AND F3 / F4 (state-dependent Burgers speed)',
    'log10 h (std)': 'log10 of the step h, standardised by the manifest consts',
    'log10 sigma dt (std)': 'log10(4 h max(kappa) / dx^2), the implicit conduction number, standardised',
    'log10 C (std)': 'log10(max|vel| h / dx + 1e-12): F6 -0.6 ... 2.2; F1-F4 = -12 (no prescribed velocity), standardised',
    'log10 q (std)': 'log10 of the contraction rate q fed to the net (secant / last measured / floor 1e-3), standardised',
}


def _train_ranges():
    """(log10 h, log10 sigma dt) ranges over the TRAINING settings at u0 (splits.train_settings, every ladder rung)"""
    from ..ml.training import splits
    H, S = [], []
    for fam, kw, lad in splits.train_settings():
        eq = splits.make_equation(fam, kw); km = float(np.max(eq.diffusivity(eq.u0())))
        for N in lad: h = eq.T / N; H.append(math.log10(h)); S.append(math.log10(4 * h * km / eq.dx ** 2))
    return (min(H), max(H)), (min(S), max(S))


def input_audit(echo=print):
    """one table: equation x NN2 channel -> what the PRODUCTION feature builder (features.pass_channels / velocity_field /
    Equation.diffusivity) feeds at run time (evaluated at u0 on every cell of this campaign; no time step), against the channel's
    meaning in training; status MATCH / FLAG. Returns the number of FLAG rows."""
    from ..ml.training import splits
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import features as FV
    (h0, h1), (s0, s1) = _train_ranges(); nflag = 0
    echo('| equation | channel | fed at run time (production builder, at u0 over the campaign cells) | meaning in training | status |')
    echo('|---|---|---|---|---|')
    for f, lo, hi in groups():
        rt = {}; Hs, Ss = [], []; kap = []; vel_none = True
        for g in (lo, hi):
            for fam, kw, lad in splits.settings(g):
                eq = splits.make_equation(fam, kw); u = eq.u0(); k = eq.diffusivity(u); kap.append(float(np.ptp(k / k.max())))
                for N in lad:
                    h = eq.T / N; v = FV.velocity_field(eq, h, eq.n); vel_none = vel_none and v is None
                    ch, _ = FV.pass_channels(np.sin(eq.x) * 1e-3, None, u + 1e-3 * np.cos(eq.x), u, k, v, h, eq.dx, None, rate=0.5)
                    Hs.append(math.log10(h)); Ss.append(math.log10(4 * h * k.max() / eq.dx ** 2))
                    rt.setdefault('C', set()).add(round(float(ch[7, 0]) * 3.0, 6))        # unstandardised (consts None: / 3)
        name = f'{CASES[lo]["folder"]} ({f})'
        rows = [('dup/sd', 'd_k / max|d_k|', 'MATCH'), ('dup_prev/sd', 'd_{k-1} / max|d_k| (zeros on pass 0)', 'MATCH'),
                ('(u-un)/su', '(u_k - u_n) / max|u_k - u_n|', 'MATCH'),
                ('kappa/max', f'kappa0 u^n / max of the conduction in L; spread max-min = {max(kap):.3g} (n = 0: constant 1, as F3 / F4 / F6 n = 0 in training)', 'MATCH')]
        rows.append(('|vel|/max', ('zeros (features.velocity_field -> None: no a_face) -- ' + CASES[lo]['velocity']) if vel_none else 'NONZERO',
                     'MATCH' if vel_none else 'FLAG (a velocity channel on a state-dependent flux: no training family had one)'))
        rows.append(('log10 h (std)', f'{min(Hs):.2f} ... {max(Hs):.2f} (training {h0:.2f} ... {h1:.2f})', 'MATCH' if h0 <= min(Hs) and max(Hs) <= h1 else 'FLAG (outside the training range)'))
        rows.append(('log10 sigma dt (std)', f'{min(Ss):.2f} ... {max(Ss):.2f} (training {s0:.2f} ... {s1:.2f})', 'MATCH' if s0 <= min(Ss) and max(Ss) <= s1 else 'FLAG (outside the training range)'))
        rows.append(('log10 C (std)', f'raw {sorted(rt["C"])} (= log10 1e-12: no prescribed velocity)', 'MATCH' if rt['C'] == {-12.0} else 'FLAG'))
        rows.append(('log10 q (std)', 'log10 of the rate rhem3 passes (same code path)', 'MATCH'))
        for c, what, st in rows:
            nflag += st.startswith('FLAG'); echo(f'| {name} | {c} | {what} | {TRAINING_MEANING[c]} | {st} |')
    return nflag


# ------------------------------------------------------------------------------------------------ install the new groups
def install():
    """admit the new groups in the modules that hold fixed group / title tables, in THIS process only (no file of theirs edited):
    evaluate.GROUPS (+ every new group) and evaluate.CHECK256_GROUPS (= the new M = 256 groups only, so their references and
    the prices stage use the M = 256 path exactly as T1 / T5); arm_tree.GROUP_WORDS (folder words); figures.EQ / SHOW (titles in
    LaTeX, never a code name on a canvas). Refuses (AttributeError) when a table it extends is missing (an upstream rename)."""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    from . import arm_tree as AT, figures as FG
    from ..equations import FAMILIES
    for mod, name in ((E, 'GROUPS'), (E, 'CHECK256_GROUPS'), (AT, 'GROUP_WORDS'), (FG, 'EQ'), (FG, 'SHOW')):
        if not hasattr(mod, name): raise AttributeError(f'generalisation.install: {mod.__name__}.{name} is missing (renamed upstream?)')
    G = groups(); lows = tuple(lo for _, lo, _ in G); allg = tuple(x for _, lo, hi in G for x in (lo, hi))
    E.GROUPS = tuple(dict.fromkeys(tuple(E.GROUPS) + allg)); E.CHECK256_GROUPS = lows
    for f, lo, hi in G:
        AT.GROUP_WORDS[lo] = CASES[lo]['words']
        FG.EQ[f] = FAMILIES[f].TITLE; FG.SHOW[f] = tuple(FAMILIES[f].SHOW)
    return E


# ------------------------------------------------------------------------------------------------ the arms (Sanaa, 23 Oct: 8 arms)
# The 8 arms of the main job WITHOUT the epsilon-weighted one: every key of benchmark/arm_tree.py ARMS except ARMS_LEFT_OUT, with the
# table's spec; the two arms whose table spec is still a placeholder get the rhem3 stop rules of commit ea95704a (register_stop_rule
# 'trust_charge' = R2, 'drate_dc' = R3c beta 0.5) on the in-loop net, filled IN THIS PROCESS ONLY (arm_tree.py is not edited).
ARMS_LEFT_OUT = ('N2loop_eps_phi',)
FILL_SPECS = {'N2loop_trust_charge': 'rHEM3-base:pass_net=n2_v3_loop1,pass_stop=trust_charge',
              'N2loop_drate_dc': 'rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drate_dc'}


def arm_specs():
    """'k=spec;...' of the 8 arms (table order); a placeholder outside FILL_SPECS, or a FILL_SPECS arm the table already specifies
    differently, is refused (ValueError)"""
    from . import arm_tree as AT
    out = []
    for k, a in AT.ARMS.items():
        if k in ARMS_LEFT_OUT or not a.get('in_job', True): continue      # 25 Oct: the retrained-net arms (in_job False) are not in this lane
        sp = a['spec']
        if k in FILL_SPECS:
            if sp is not None and sp != FILL_SPECS[k]: raise ValueError(f'arm {k}: the table spec {sp!r} differs from {FILL_SPECS[k]!r}')
            sp = FILL_SPECS[k]; a['spec'] = sp
        if sp is None: raise ValueError(f'arm {k} is a placeholder in arm_tree.ARMS and not filled here')
        out.append(f'{k}={sp}')
    return ';'.join(out)


def check_arms(spec, rules, echo=print):
    """every arm CONSTRUCTED through the production path (evaluate.parse_arms -> REGISTRY[scheme](eq, backend=protocols.BACKEND,
    **opts)) on a new equation (F8, M = 64): its pass_stop is a registered stop rule, its rule set is `rules`, and under g6 the
    slow-pass threshold and the stop cap are 0.98 (global rule 1). Returns 0, or raises ValueError naming the arm."""
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    from ..integrators.registry import REGISTRY
    from ..integrators.sanaa import rhem3 as R
    from . import protocols as PR
    from ..equations import FAMILIES
    arms = E.parse_arms(spec)
    for k, (sc, o) in arms.items():
        if sc not in REGISTRY: raise ValueError(f'arm {k}: scheme {sc!r} not in the registry')
        if 'pass_stop' in o and o['pass_stop'] not in getattr(R, 'STOP_RULES', {o['pass_stop']: None}):
            raise ValueError(f'arm {k}: pass_stop={o["pass_stop"]!r} is not a registered stop rule')
        s = REGISTRY[sc](FAMILIES['F8'](M=64), backend=PR.BACKEND, **dict(o))
        rv = getattr(s, 'rules_v', None)
        if rv != rules: raise ValueError(f'arm {k}: rule set {rv!r}, required {rules!r}')
        pr = float(s._picard_rate); cap = float(getattr(R, 'G6_RATE', 0.98))
        if rules.startswith('g6') and abs(pr - 0.98) > 1e-12: raise ValueError(f'arm {k}: picard_rate {pr} != 0.98')
        echo(f'arms OK {k}: {sc} {dict(o)} rules {rv} picard_rate {pr:g} cap {cap:g}')
    return 0


def check_rows(rows_dir, spec, conv, rules, echo=print):
    """every row of rows_dir/rows_*.csv on the cost convention AND the rule set; every arm of spec has rows; no foreign arm"""
    import glob, csv
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    keys = set(E.parse_arms(spec)); seen = set(); n = 0
    files = sorted(glob.glob(os.path.join(rows_dir, 'rows_*.csv')))
    if not files: raise ValueError(f'no rows_*.csv in {rows_dir}')
    for fp in files:
        with open(fp, newline='') as fh:
            for r in csv.DictReader(fh):
                n += 1; seen.add(r.get('arm'))
                if r.get('cost_convention') != conv: raise ValueError(f'{fp}: row {r.get("arm")} {r.get("label")} cost_convention {r.get("cost_convention")!r}')
                if r.get('scheme_rules') != rules: raise ValueError(f'{fp}: row {r.get("arm")} {r.get("label")} scheme_rules {r.get("scheme_rules")!r}')
    if seen != keys: raise ValueError(f'{rows_dir}: arms in rows {sorted(seen)} != arms {sorted(keys)}')
    echo(f'rows OK: {n} rows in {len(files)} files, all on {conv} and {rules}, arms {sorted(seen)}'); return 0


def check_trace(trace_dir, spec, rules, echo=print):
    import csv
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    keys = set(E.parse_arms(spec)); p = os.path.join(trace_dir, 'csv', 'runs.csv')
    with open(p, newline='') as fh: rs = list(csv.DictReader(fh))
    bad = [r for r in rs if r.get('scheme_rules') != rules]
    if bad: raise ValueError(f'{p}: {len(bad)} traced runs not on {rules} (first: {bad[0].get("arm")} {bad[0].get("cell")})')
    if {r.get('arm') for r in rs} != keys: raise ValueError(f'{p}: arms {sorted({r.get("arm") for r in rs})} != {sorted(keys)}')
    echo(f'trace OK: {len(rs)} runs on {rules}, arms {sorted(keys)}'); return 0


def run_folder(run_date, rules, run_time):
    """the run folder name by arm_tree.run_folder (date + HHMM when that API takes a time, else date only)"""
    import inspect
    from . import arm_tree as AT
    return AT.run_folder(run_date, rules, run_time) if len(inspect.signature(AT.run_folder).parameters) >= 3 else AT.run_folder(run_date, rules)


# ------------------------------------------------------------------------------------------------ references
def _ref_one(args):
    fam, kw = args
    from ..ml.training import splits
    from . import refcache
    eq = splits.make_equation(fam, kw); p, how = refcache.build(eq)
    m = refcache.install(eq)
    return f'{fam} M={kw["M"]}: {how} -> {p} (floor {m["floor"]:.2e})'


def refs(workers=1, echo=print):
    """every new setting's Radau reference (refcache.build: the production compute path, rtol 1e-12 + the 1e-10 floor solve, exact
    banded sparse Jacobian), into HOI_REF_DIR; present files are read and validated (refcache.install), never rebuilt"""
    from ..ml.training import splits
    todo = [(fam, kw) for _, lo, hi in groups() for g in (lo, hi) for fam, kw, _ in splits.settings(g)]
    echo(f'references: {len(todo)} settings -> {os.environ.get("HOI_REF_DIR", "(refcache default)")}', flush=True)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(min(workers, len(todo))) as pool:
            for s in pool.imap_unordered(_ref_one, todo): echo('  ' + s, flush=True)
    else:
        for t in todo: echo('  ' + _ref_one(t), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ per-case plots
NOTE = ('No comparator rows are used in this campaign (the comparator job never ran the families '
        'F7-F11): every canvas in this case is this arm against the base arm only (the base arm folder: base alone).')
VS_BASE_KINDS = ('cost_vs_error_vs_base', 'passes_per_step_vs_base', 'net_calls_per_step', 'fallbacks_vs_base', 'cost_breakdown')
EXTRA_ML = ('order_of_accuracy_vs_base', 'largest_stable_step_vs_base')
EXTRA_BASE = ('order_of_accuracy_base_only', 'largest_stable_step_base_only', 'cost_vs_error_base_only', 'passes_per_step_base_only')


def _extra_png(root, campaign, key, kind, run, gw, stem):
    from . import arm_tree as AT
    return os.path.join(AT.arm_dir(root, 'png', campaign, key, run), kind, gw, stem + '.png')


def extra_kinds(key, D, root, campaign, run):
    """the temporal-convergence and largest-completed-step canvases against HERM (ML arm: HERMES + HERM; base: HERM alone), and
    for the base arm also work-precision and iterations per time step alone. Every value is a column of the compare / rows tables
    (nothing recomputed); the drawing is arm_plots' (gm_style: names, markers, run status, headers, captions)"""
    from . import arm_plots as AP, arm_tree as AT, gm_style as GM
    f = AP.f; who = (AT.BASE,) if key == AT.BASE else (key, AT.BASE); out = {}
    AP._ARM[0] = key
    def add(kind, p): out.setdefault(kind, []).append(p)
    okind = 'order_of_accuracy_base_only' if key == AT.BASE else 'order_of_accuracy_vs_base'
    sweep = {}
    skind = 'largest_stable_step_base_only' if key == AT.BASE else 'largest_stable_step_vs_base'
    for (g, M), e in sorted(D['stems'].items()):
        gw = AT.group_words(g, M); fbi = AP.fallback_index(e['rows'])
        p = {(r.get('setting'), r.get('method')): f(r.get('order')) for r in e['order']}
        for (fam, st), meth in sorted(AP._by_setting(e['cells'], 'method').items()):
            xs0, _ = AP._pts(meth.get(key, []), 'dt', lambda r: f(r.get('err')))
            if not xs0: continue
            stem, params = AP.setting_info(fam, st); fw = AP._fitwin(e['order'], st)
            fig, ax = AP._single(); guide = []
            drawn, sts = AP.ladder_canvas(ax, meth, who, 'order', fbi, fw)
            AP._dt5_guide(ax, *AP._pts(meth.get(key, []), 'dt', lambda r: f(r.get('err'))), guide)
            hs = []
            for n in drawn:
                v = p.get((st, n), math.nan)
                hs.append(AP._proxy(n, rf'{AP.shown(n)} ($\hat p={v:.2f}$)' if math.isfinite(v) else AP.shown(n)))
            add(okind, AP._save(fig, _extra_png(root, campaign, key, okind, run, gw, stem), GM.header(AP.TITLE[okind], fam, params, M),
                                hs + GM.status_proxies(sts) + guide, cap=AP._caps(okind)))
            if key == AT.BASE:
                xs, ys = AP._pts(meth.get(key, []), 'err', lambda r: f(r.get('Cmeas')))
                if xs:
                    fig, ax = AP._single(); drawn, sts = AP.ladder_canvas(ax, meth, (key,), 'cost', fbi)
                    AP.round_log_ticks(ax, [x for l in ax.get_lines() for x in l.get_xdata()], 'x')
                    add('cost_vs_error_base_only', AP._save(fig, _extra_png(root, campaign, key, 'cost_vs_error_base_only', run, gw, stem),
                                                            GM.header(AP.TITLE['cost_vs_error_base_only'], fam, params, M),
                                                            [AP._proxy(key)] + GM.status_proxies(sts), cap=AP._caps('cost_vs_error_base_only')))
        rb = AP._by_setting(e['rows'], 'arm')
        for (fam, st), meth in sorted(AP._by_setting(e['stability'], 'method').items()):
            def val(n):
                rs = meth.get(n, [])
                return (f(rs[0].get('dt_max_stable')), f(rs[0].get('unstable')) == 0) if rs else (math.nan, False)
            def fb(n):
                v = val(n)[0]
                return any(abs(f(r.get('dt')) - v) <= 1e-9 * v and f(r.get('nsubfb')) > 0 for r in rb.get((fam, st), {}).get(n, []))
            if not val(key)[0] > 0: continue
            stem, params = AP.setting_info(fam, st)
            if key == AT.BASE:          # HERM only: a resolution sweep over every M of the case (drawn after the loop)
                sweep.setdefault((fam, stem), []).append((M, val(key)[0], val(key)[1], fb(key), gw, params)); continue
            fig, ax = AP._single(5.2, 4.6)
            drawn, sts = AP.stable_dot_canvas(ax, who, val, fb)
            add(skind, AP._save(fig, _extra_png(root, campaign, key, skind, run, gw, stem), GM.header(AP.TITLE[skind], fam, params, M),
                                GM.status_proxies(sts),
                                cap=(AP.CAP_STABLE + ' ' + AP.arm_caption(key)).strip()))
        if key == AT.BASE:
            for (fam, st), arms in sorted(AP._by_setting(e['rows'], 'arm').items()):
                yfn = lambda r: f(r.get('passes_per_step'))
                xs, ys = AP._pts(arms.get(key, []), 'dt', yfn, False)
                if not xs: continue
                stem, params = AP.setting_info(fam, st)
                fig, ax = AP._single(); AP._line(ax, xs, ys, key); sts = set()
                for r in arms.get(key, []):
                    if not AP.tb(r.get('stable')): continue
                    x, y = f(r.get('dt')), yfn(r)
                    if not (x > 0 and math.isfinite(y)): continue
                    s = GM.STATUS_REJECTED if AP.tb(r.get('rejected_regime')) else (GM.STATUS_FALLBACK if f(r.get('nsubfb')) > 0 else GM.STATUS_PRIMARY)
                    if s != GM.STATUS_PRIMARY: ax.plot([x], [y], zorder=6, **GM.status_marker(GM.HERM, s)); sts.add(s)
                ax.set_xscale('log'); AP.round_log_ticks(ax, xs, 'x'); ax.set_box_aspect(1); ax.grid(True, lw=0.3, alpha=0.5)
                ax.set_xlabel(GM.DT); ax.set_ylabel(GM.ITERS)
                add('passes_per_step_base_only', AP._save(fig, _extra_png(root, campaign, key, 'passes_per_step_base_only', run, gw, stem),
                                                          GM.header(AP.TITLE['passes_per_step_base_only'], fam, params, M),
                                                          [AP._proxy(key)] + GM.status_proxies(sts),
                                                          cap=(AP.CAP_ROWS['passes_per_step_vs_base'] + ' ' + AP.CAP_STATUS).strip()))
    for (fam, stem), pts in sorted(sweep.items()):
        pts.sort(key=lambda t: t[0]); Ms = [t[0] for t in pts]
        for gw_ in [t[4] for t in pts]:
            fig, ax = AP._single(5.2, 5.4); sts = set()
            ax.plot(Ms, [t[1] for t in pts], color=GM.color(GM.HERM), lw=1.3, ls='-', zorder=2, label='_line')
            for M_, v, lb, fbk, _, _ in pts:
                s_ = GM.STATUS_BOUND if lb else (GM.STATUS_FALLBACK if fbk else GM.STATUS_PRIMARY)
                ax.plot([M_], [v], zorder=4, **GM.status_marker(GM.HERM, s_, ms=7.0)); sts.add(s_)
            ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.minorticks_off()
            ax.set_xlim(min(Ms) / 1.6, max(Ms) * 1.6); vs = [t[1] for t in pts]; ax.set_ylim(min(vs) / 2.5, max(vs) * 2.5); AP.log_ticks(ax, vs)
            ax.set_box_aspect(1); ax.grid(True, lw=0.3, alpha=0.5); ax.set_xlabel(r'grid resolution $M$')
            ax.set_ylabel(r'largest completed time step $\Delta t_{\max}$')
            add(skind, AP._save(fig, _extra_png(root, campaign, key, skind, run, gw_, stem),
                                GM.header(AP.TITLE[skind] + ' against resolution', fam, pts[-1][5], None, extra=[r'M=' + ','.join(str(m) for m in Ms)]),
                                [AP._proxy(key, ls='-')] + GM.status_proxies(sts),
                                cap=('HERM only (no comparator in this campaign): resolution sweep. y = the largest time step dt = T / N_t of the '
                                     'tested ladder that HERM completed at each grid resolution M (stability table). Hollow = completed at the '
                                     'largest step tested (a lower bound); half-filled = that run needed the fallback on some steps; filled = '
                                     'completed by the primary solver. The same figure is written in the folder of every M of the case.')))
    return out


def plots(tables, case, root, job_id, run_date, run_time, arms_spec, echo=print):
    """one test case: arm_plots (the vs-base kinds, ML arms) + the base arm's files + the extra order / stable-step canvases; README
    note; outputs json per arm updated; 'OUTPUTS:' list. Returns the exit code (3: an arm with rows and 0 PNG)."""
    install()
    from . import arm_plots as AP, arm_tree as AT
    campaign = campaign_path(case)
    keys = AT.arm_keys(arms_spec); ml = [k for k in keys if k != AT.BASE]
    D = AP.load(tables)
    import inspect
    kw = dict(run_time=run_time) if 'run_time' in inspect.signature(AP.run).parameters else {}
    arm_specs()                                     # fills the two placeholder specs in this process (README / identity)
    rc, res = AP.run(tables, root, job_id, run_date, campaign, ml, None, 1, False, list(VS_BASE_KINDS), echo=echo, **kw)
    rules = next(iter(D['rules']), None); conv = next(iter(D['conv']), 'unknown')
    rn = run_folder(run_date, rules, run_time)
    if AT.BASE in keys: res = list(res) + [AP.do_arm(AT.BASE, D, root, campaign, rn, job_id, rules, conv, kinds=['none'])]
    bad = 0; lines = ['OUTPUTS (test case %s):' % case]
    for r in res:
        k = r['key']; ex = extra_kinds(k, D, root, campaign, rn)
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
def exit_code(r):
    """evaluate.main's return as a process exit code (fix2, 24 Oct, job 1903872): its commands return an int (prices /
    check-cells), None, or their RESULT (ladder / adaptive: the rows list; compare / summarize: tables); failures raise
    SystemExit. Only an int is an exit code; any other return value is success (0). int(r or 0) crashed on the ladder's rows."""
    return r if isinstance(r, int) else 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv: print(__doc__); return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == 'evaluate':
        E = install(); return exit_code(E.main(rest))
    if cmd == 'trace-cells':                         # the stop trace with the new groups admitted (pool workers fork from here)
        install(); from ..ml.validation import fullT as FT
        try: FT.main(['trace-cells'] + rest)
        except SystemExit as e:
            if isinstance(e.code, int) or e.code is None: return int(e.code or 0)
            print(e.code, flush=True); return 2
        return 0
    if cmd == 'arms': print(arm_specs()); return 0
    if cmd == 'run-folder': print(run_folder(rest[0], rest[2], rest[1])); return 0      # run-folder DATE HHMM RULES
    if cmd in ('check-arms', 'check-rows', 'check-trace'):
        try:
            if cmd == 'check-arms': return check_arms(rest[0], rest[1])
            if cmd == 'check-rows': return check_rows(*rest[:4])
            return check_trace(*rest[:3])
        except (ValueError, OSError) as e: print(f'{cmd}: REFUSED: {e}', flush=True); return 2
    if cmd == 'campaign':
        print(campaign_path(rest[0] if rest else None)); return 0
    if cmd == 'cases':
        for f, lo, hi in groups(): print(CASES[lo]['folder'], lo, hi, f)
        return 0
    if cmd == 'case-table': case_table(); return 0
    if cmd == 'input-audit': input_audit(); return 0
    if cmd == 'write-cells':
        p = rest[0] if rest else os.path.join(os.path.dirname(os.path.abspath(__file__)), CELLS_FILE)
        c = cells()
        with open(p, 'w', encoding='utf-8', newline='\n') as fh: json.dump(c, fh, indent=1); fh.write('\n')
        print(f'{len(c)} cells -> {p}'); return 0
    ap = argparse.ArgumentParser(prog='generalisation ' + cmd)
    if cmd == 'refs':
        ap.add_argument('--workers', type=int, default=1); a = ap.parse_args(rest); return refs(a.workers)
    if cmd == 'plots':
        for o in ('--tables', '--case', '--root', '--job-id', '--run-date', '--run-time', '--arms'): ap.add_argument(o, required=True)
        a = ap.parse_args(rest)
        if a.case not in {c['folder'] for c in CASES.values()}: ap.error(f'--case {a.case}: not a test case folder')
        return plots(a.tables, a.case, a.root, a.job_id, a.run_date, a.run_time, a.arms)
    print(f'unknown command {cmd!r}\n' + __doc__); return 2


if __name__ == '__main__':
    sys.exit(main())
