"""ml3d/g7/families.py -- the 3-D physics FAMILIES of the g7 port (Sanaa's rulings of 27 Oct, rounds 2 and 3).

Round 3 (BINDING; supersedes the round-2 corner designs, the developed-window spin-up and the window fractions):
  * every family is designed by its DIMENSIONLESS numbers, with a space-filling Latin-hypercube design of N_TRAIN points
    (more than 2 levels per parameter) and N_VAL validation points INTERIOR to the train points in every parameter;
  * every run is the WHOLE simulation, from the initial condition at t = 0 to the case's end time T_end (no RK3 spin-up);
    records are stored every n_dt steps, n_dt = max(1, round(N_formula / S_STORE[family])), so ~S_STORE stored steps cover
    the early transient, the development and the late phase; the draw is stratified by time thirds (data.py).  n_dt is
    FINAL since 28 Oct (the GPU probe 27083625, PLAN 1.3): S_STORE = KH 30, TGV 45, SLABp 60, HOT 30, and every rung must
    hold >= MIN_STORED_PER_THIRD stored formula steps in each time third of [0, T_end], else its Nt is raised (dt = T_end /
    Nt shrinks; only the hot bump's top rung, whose ~7 steps left the first third with the ramp only).
A point is a case JSON made from the family's VALIDATED base case (P3 / P1 setup files of this tree, bytes unchanged except
the initial condition and the conductivity law), built at 64^3 by the S5 context builder experiments/S5_3d/code/ctx16.py
(the JAX-Fluids residual + e6_core operators of every E31 context: linear upwind-5, positivity limiters, exact heat
Jacobian L; h_RK3 = 0.9 x 2.51 / |lambda_max(J(u0))| by power iteration), started at t = 0 from its initial condition.

Families (design variables -> the case parameters; chi = kappa(T)/(rho c_v) at the hottest point of the initial state,
c = sqrt(gamma p / rho) = sqrt(T) since gamma R = 1):
  KH    dU in [0.6, 1.4], a in [0.02, 0.04], Pe = dU a / chi_max in [0.01, 0.3] (log)  -> kappa0 = 0.9 dU a / (Th^4 Pe)
        (Th = 4: chi_max = kappa0 Th^4 (R/p) / c_v, R/p = 1); also reported: Mach dU / c_cold (c_cold = 1)
        tau = L / dU (L = 1, the eddy turnover), T_end = 2 tau (the P3 horizon: two crossing times)
  TGV   V0 in [0.2, 0.5], Pe = V0 L / chi_max in [0.05, 1] (log), L = 1/(2 pi)  -> kappa0 = V0 L / (Tmax^4 Pe / 0.9),
        Tmax = 1.5; also Mach V0 / 1;   tau = L / V0 (= t_c of P3), T_end = 9.9 tau (the P3 horizon 4.5 at V0 = 0.35)
  SLABp Ts in [0.7, 1.4], w in [0.035, 0.07], R = chi_max / (w c) = tau_acoustic / tau_diffusion in [2, 100] (log)
        -> kappa0 = 0.9 R w sqrt(Ts) / Ts^3 (rho = 1);   tau = w^2 / chi_max, T_end = 0.72 / sqrt(Ts) (the P3 horizon:
        the two shocks meet near t = 0.76 at Ts = 1, shock speed ~ c)
  HOT   A in [2, 10], sigma in [0.05, 0.11], R = chi_max / (sigma c) in [0.3, 300] (log): from near-balanced acoustic /
        conduction (R ~ 1) to conduction-dominated  -> kappa0 = 0.9 R sigma sqrt(1 + A) / (1 + A)^4;
        tau = sigma^2 / chi_max, T_end = 10 tau (the bump has diffused)
Rungs (absolute dt): dt = CFL min dx / max(|v| + c) at t = 0 with CFL in (0.7, 1.0, 1.4) (KH, TGV, SLABp: the 3-D eval's
Picard band, the top rung near its wall: divergent passes are KEPT, round-3 ruling 1); HOT: dt = min(f tau,
CFL dx / c_max) with (f, CFL) in ((0.25, 0.7), (0.6, 1.0), (1.5, 1.4)).  Nt = max(4, round(T_end / dt)), dt = T_end / Nt.
Env G7_SMOKE='{"max_steps": 2}' caps the run length (the CPU smoke and the laptop tests only)."""
import copy
import json
import math
import os
import socket
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.join(SI, 'experiments')
P3C = os.path.join(EXP, 'P3_physics_variety', 'cases')
P1C = os.path.join(EXP, 'P1_hotspots_thermal_wave', 'cases')
P3CODE = os.path.join(EXP, 'P3_physics_variety', 'shared_code')
S5CODE = os.path.join(EXP, 'S5_3d', 'code')
N_GRID = int(os.environ.get("G7_N_GRID", "64"))     # 64^3 only: the 3-D scope ruling (Sanaa 22 Oct, six linear-weight
#                                                     cases at 64^3); the env override is for the laptop tests only
# n_dt (FINAL, 28 Oct; PLAN 1.3, from each family's time scale and the GPU probe 27083625's q over time):
#   KH    30 stored steps over T_end = 2 tau: one every ~tau/15; the probe's q moves on ~0.17 tau (median per twelfth of
#         the run 0.71 -> 0.88 -> 0.64 -> 0.91, q > 1 in 3-41 % of the passes per twelfth), so ~2.5 stored steps per change
#   TGV   45 over 9.9 tau: one every ~0.22 tau; q rises from ~0.65 to > 1 between 2 and 4.5 tau (eddy formation) and stays
#         1.1-1.3 after: ~11 stored steps across the rise, 15 per third
#   SLABp 60 (= every formula step at every rung: N_formula 30-63): the front / shock launch sits in the first third
#         (q median 1.23 at t ~ 0.12 T_end, every sub-step fallback in the first half), so no step is skipped
#   HOT   30: every formula step of the flux-limited points (N_formula <= 38), every 3rd-6th step of the acoustic-limited
#         point (N_formula 87-177, ~0.3 tau apart); the diffusion front is the first ~2-3 tau
S_STORE = {'KH': 30, 'TGV': 45, 'SLABp': 60, 'HOT': 30}
MIN_STORED_PER_THIRD = 2        # every time third of [0, T_end] holds >= 2 stored formula steps (the draw takes 6 per third)
N_RAMP = 3                      # the ramp start covers [0, 3 dt]; formula step i (i = 0 .. Nt - 4) starts at t = (3 + i) dt
N_TRAIN, N_VAL = 6, 2           # per family: a 6-point Latin hypercube (6 levels per variable) + 2 interior points
SMOKE = json.loads(os.environ.get('G7_SMOKE', '{}'))
CV, GAMMA = 0.9, 5.0 / 3.0
GAS_R, GAS_P0 = 0.6, 0.6        # P1 / P3 gas constant and the hot bump's uniform pressure (P1: p = 0.6, rho = 1/T)
CFL_RUNGS = (0.7, 1.0, 1.4)
HOT_RUNGS = ((0.25, 0.7), (0.6, 1.0), (1.5, 1.4))

# the design variables: (name, low, high, 'lin' | 'log')
FAMILIES = {
    'KH': dict(base=(P3C, 'KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6', 'N64_t2.0', 'case_KH_k2_64.json'),
               p3='KH', params=('dU', 'a', 'kappa0'), base_params=dict(dU=1.0, a=0.03, kappa0=3e-3),
               design=(('dU', 0.6, 1.4, 'lin'), ('a', 0.02, 0.04, 'lin'), ('Pe', 0.01, 0.3, 'log')), seed=11),
    'TGV': dict(base=(P3C, 'TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6', 'N64_t4.5', 'case_TGV_k2_64.json'),
                p3='TGV', params=('V0', 'kappa0'), base_params=dict(V0=0.35, kappa0=0.05),
                design=(('V0', 0.2, 0.5, 'lin'), ('Pe', 0.05, 1.0, 'log')), seed=12),
    'SLABp': dict(base=(P3C, 'SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6', 'N64_t0.72', 'case_SLABp_k2_64.json'),
                  p3='SLAB_pres', params=('Ts', 'w', 'kappa0'), base_params=dict(Ts=1.0, w=0.05, kappa0=0.648),
                  design=(('Ts', 0.7, 1.4, 'lin'), ('w', 0.035, 0.07, 'lin'), ('R', 2.0, 100.0, 'log')), seed=13),
    'HOT': dict(base=(P1C, 'hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7', 'N64_t2.0',
                      'case_10k0_64.json'),
                p3=None, params=('A', 'sigma', 'kappa0'), base_params=dict(A=9.0, sigma=0.08, kappa0=4.5e-6),
                design=(('A', 2.0, 10.0, 'lin'), ('sigma', 0.05, 0.11, 'lin'), ('R', 0.3, 300.0, 'log')), seed=14),
}
VAL_FRACTIONS = ((0.35, 0.6, 0.45), (0.6, 0.4, 0.6))     # the two val points, as fractions of each design range


def _map(f, lo, hi, kind):
    return lo + f * (hi - lo) if kind == 'lin' else math.exp(math.log(lo) + f * (math.log(hi) - math.log(lo)))


def _lhs(n, d, seed):
    """an n-point Latin hypercube in [0, 1]^d (cell centres, one point per row and column bin; numpy default_rng(seed))"""
    rng = np.random.default_rng(seed)
    return np.stack([(rng.permutation(n) + 0.5) / n for _ in range(d)], axis=1)


def params_of(fam, dv):
    """the case parameters (and the dimensionless numbers) of one design vector dv {name: value}"""
    if fam == 'KH':
        k0 = CV * dv['dU'] * dv['a'] / (4.0 ** 4 * dv['Pe'])
        return dict(dU=dv['dU'], a=dv['a'], kappa0=k0), dict(Pe=float(dv['Pe']), Mach=float(dv['dU']) / 1.0)
    if fam == 'TGV':
        L = 1.0 / (2.0 * math.pi)
        k0 = CV * dv['V0'] * L / (1.5 ** 4 * dv['Pe'])
        return dict(V0=dv['V0'], kappa0=k0), dict(Pe=float(dv['Pe']), Mach=float(dv['V0']) / 1.0)
    if fam == 'SLABp':
        k0 = CV * dv['R'] * dv['w'] * math.sqrt(dv['Ts']) / dv['Ts'] ** 3
        return dict(Ts=dv['Ts'], w=dv['w'], kappa0=k0), dict(R=float(dv['R']))
    if fam == 'HOT':
        T = 1.0 + dv['A']
        k0 = CV * dv['R'] * dv['sigma'] * math.sqrt(T) / T ** 4
        return dict(A=dv['A'], sigma=dv['sigma'], kappa0=k0), dict(R=float(dv['R']))
    raise KeyError(fam)


def design(fam):
    """{'train': [(params, numbers)], 'val': [...]} of a family (deterministic)"""
    F = FAMILIES[fam]
    D = F['design']
    X = _lhs(N_TRAIN, len(D), F['seed'])
    tr = [params_of(fam, {nm: _map(x[j], lo, hi, kd) for j, (nm, lo, hi, kd) in enumerate(D)}) for x in X]
    va = [params_of(fam, {nm: _map(fr[j], lo, hi, kd) for j, (nm, lo, hi, kd) in enumerate(D)})
          for fr in VAL_FRACTIONS[:N_VAL]]
    return dict(train=tr, val=va)


def _fmt(v):
    return ('%.4g' % float(v)).replace('+', '')


ALIAS = {'kappa0': 'k', 'sigma': 's'}


def point_id(fam, params):
    return fam + '_' + '_'.join('%s%s' % (ALIAS.get(k, k), _fmt(params[k])) for k in FAMILIES[fam]['params'])


_PTS = {}


def points(split):
    """[(point id, family, params)] of a split (train = the Latin-hypercube points, val = the interior points)"""
    if split not in _PTS:
        out = []
        for fam in sorted(FAMILIES):
            for p, _ in design(fam)[split]:
                out.append((point_id(fam, p), fam, dict(p)))
        _PTS[split] = sorted(out)
    return _PTS[split]


def numbers(fam, params):
    """the dimensionless numbers of a point (from its parameters)"""
    for p, nb in design(fam)['train'] + design(fam)['val']:
        if all(abs(p[k] - params[k]) <= 1e-12 * max(1.0, abs(p[k])) for k in p):
            return nb
    return {}


def find_point(pid):
    for sp in ('train', 'val'):
        for q, fam, p in points(sp):
            if q == pid:
                return fam, p
    raise KeyError(pid)


# ------------------------------------------------------------------------------------------------ case JSONs
def _p3():
    if P3CODE not in sys.path:
        sys.path.insert(0, P3CODE)
    import p3_cases
    return p3_cases


def _base_files(fam):
    root, case, run, fn = FAMILIES[fam]['base']
    d = os.path.join(root, case, 'runs', run, 'setup')
    with open(os.path.join(d, fn)) as fh:
        c = json.load(fh)
    with open(os.path.join(d, 'numerical_setup.json')) as fh:
        n = json.load(fh)
    return c, n, d


def ic_strings(fam, params):
    """the JAX-Fluids initial-condition lambda strings of a point.  P3 families: p3_cases' own string builders (the single
    source of the P3 ICs) with the family's parameter dict patched for this call only; HOT: one central Gaussian bump."""
    if fam == 'HOT':
        A, s = float(params['A']), float(params['sigma'])
        T = "(1.0 + %r*jnp.exp(-((x-0.5)**2+(y-0.5)**2+(z-0.5)**2)/%r))" % (A, 2.0 * s * s)
        return {'rho': 'lambda x, y, z: %r/(%r*%s)' % (GAS_P0, GAS_R, T), 'u': 0.0, 'v': 0.0, 'w': 0.0, 'p': GAS_P0}
    P = _p3()
    name = {'KH': 'KH', 'TGV': 'TGV', 'SLAB_pres': 'SLAB'}[FAMILIES[fam]['p3']]
    d = getattr(P, name)
    keep = dict(d)
    try:
        for k, v in params.items():
            if k != 'kappa0':
                assert k in d, (fam, k)
                d[k] = float(v)
        return P.FAMILIES[FAMILIES[fam]['p3']]['strings']()
    finally:
        d.clear()
        d.update(keep)


def kappa_string(kappa0):
    return 'lambda T: %r * T**3' % float(kappa0)


def case_json(fam, params):
    """(case dict, numerical setup dict) of a point: the base case with its initial condition and conductivity replaced"""
    c, n, _ = _base_files(fam)
    c = copy.deepcopy(c)
    c['initial_condition'] = {k: v for k, v in ic_strings(fam, params).items() if k in ('rho', 'u', 'v', 'w', 'p')}
    c['material_properties']['transport']['thermal_conductivity'] = {'model': 'CUSTOM', 'value': kappa_string(params['kappa0'])}
    c['general']['case_name'] = 'g7_' + point_id(fam, params)
    af = n.get('active_forcings')
    if isinstance(af, dict):
        assert not any(v is True for v in af.values()), ('a forcing is on in the base setup', af)
    return c, copy.deepcopy(n)


# ------------------------------------------------------------------------------------------------ contexts
def build_context(pid, setup_dir, N=None):
    """the point's case context at N^3, t = 0 (S5 ctx16 builder: the setup JSONs are written to setup_dir and registered)"""
    fam, params = find_point(pid)
    c, n = case_json(fam, params)
    os.makedirs(setup_dir, exist_ok=True)
    fn = 'case_%s.json' % pid
    for name, obj in ((fn, c), ('numerical_setup.json', n)):
        # atomic (29 Oct, jobs 2N / 2P run at the same time on one root): a private tmp, then os.replace, so a concurrent
        # reader (ctx16 below, in the other job) never sees a truncated file; the bytes written are the same as before
        dst = os.path.join(setup_dir, name)
        tmp = '%s.tmp.%s.%d' % (dst, socket.gethostname(), os.getpid())
        with open(tmp, 'w', newline='\n') as fh:
            json.dump(obj, fh, indent=2)
        os.replace(tmp, dst)
    if S5CODE not in sys.path:
        sys.path.insert(0, S5CODE)
    import ctx16
    ctx16.CASES16[pid] = {'dir': setup_dir, 'case': fn, 'family': fam, 'name': pid}
    import jax
    jax.config.update('jax_enable_x64', True)
    cx = ctx16.make_ctx(pid, N=int(N_GRID if N is None else N))
    from integrators.rhs import jaxfluids_heat as JH
    from ml3d.fields3d import Fields
    prob = JH.Prob3D(cx, cx.norm_weights)
    return cx, prob, Fields.from_context(cx, prob.w)


def time_scale(fam, params, fields, u):
    """tau: KH L/dU (L = 1); TGV L/V0, L = 1/(2 pi); heat families l^2 / chi_max(u), l = w (slab) or sigma (bump)"""
    if fam == 'KH':
        return 1.0 / float(params['dU'])
    if fam == 'TGV':
        return 1.0 / (2.0 * math.pi * float(params['V0']))
    chi = float(np.max(np.asarray(fields.kappa(u))))
    return float(params['w' if fam == 'SLABp' else 'sigma']) ** 2 / chi


def end_time(fam, params, tau):
    """T_end: the whole simulation (the case's horizon)"""
    return {'KH': 2.0 * tau, 'TGV': 9.9 * tau, 'SLABp': 0.72 / math.sqrt(float(params.get('Ts', 1.0))),
            'HOT': 10.0 * tau}[fam]


def run_plan(fam, params, fields, u, h_rk3, dx, cfl_ext=()):
    """per rung: dt (absolute), Nt, n_dt, stored steps; tau, T_end (from t = 0).  cfl_ext (3-D NN2 retrain, ml3d/g7/n2rt.py;
    () = exactly as before): extra CFL rungs appended after CFL_RUNGS (rungs r3, r4, ...), same rule; not for HOT"""
    tau = time_scale(fam, params, fields, u)
    T = end_time(fam, params, tau)
    smax = float(np.max(np.asarray(fields.speed(u))))
    if fam == 'HOT':
        if cfl_ext:
            raise ValueError('run_plan: extra CFL rungs are for the CFL-rung families (KH, TGV, SLABp), not HOT')
        dts = [min(f * tau, c * min(dx) / smax) for f, c in HOT_RUNGS]
        vals = list(HOT_RUNGS)
    else:
        dts = [c * min(dx) / smax for c in tuple(CFL_RUNGS) + tuple(cfl_ext)]
        vals = list(CFL_RUNGS) + [float(c) for c in cfl_ext]
    out = []
    for r, (v, d0) in enumerate(zip(vals, dts)):
        Nt, n_dt, per_third, Nt0 = rung_steps(fam, T, d0)
        dt = T / Nt
        if SMOKE.get('max_steps'):
            Nt = min(Nt, int(SMOKE['max_steps']) + 3)       # + the 3 ramp levels
            n_dt = 1
            per_third = None                                # the smoke run is truncated: thirds of the full T_end
        out.append(dict(rung='r%d' % r, rung_value=v, dt=dt, Nt=Nt, n_dt=n_dt, acoustic_cfl=dt * smax / min(dx),
                        stored_steps=len(range(0, max(Nt - 3, 0), n_dt)), stored_per_third=per_third,
                        Nt_design=Nt0, dt_design=T / Nt0, M_rk3=dt / h_rk3))
    return dict(tau=tau, T_end=T, t0=0.0, numbers=numbers(fam, params), rungs=out)


def stored_per_third(Nt, n_dt):
    """stored formula steps per time third of [0, T_end] (T_end = Nt dt): step i = 0 .. Nt - 4 starts at t = (3 + i) dt
    (data.third_of of its t_step) and is stored when i % n_dt == 0 (data.generate_run: istep % n_dt).  A step within 1e-9
    of a third's boundary counts for neither third (its float t_step may fall on either side)."""
    c = [0, 0, 0]
    for i in range(0, max(Nt - N_RAMP, 0), n_dt):
        x = 3.0 * (N_RAMP + i) / Nt
        if abs(x - round(x)) <= 1e-9 and 0 < round(x) < 3:
            continue
        c[min(2, max(0, int(x)))] += 1
    return c


def rung_steps(fam, T, d0):
    """(Nt, n_dt, stored per third, design Nt) of one rung: Nt = max(4, round(T / d0)), n_dt = max(1, round((Nt - 3) /
    S_STORE[fam])); while a time third holds fewer than MIN_STORED_PER_THIRD stored formula steps, Nt += 1 (dt = T / Nt)"""
    Nt0 = max(4, int(round(T / d0)))
    Nt = Nt0
    while True:
        n_dt = max(1, int(round((Nt - N_RAMP) / S_STORE[fam])))
        pt = stored_per_third(Nt, n_dt)
        if min(pt) >= MIN_STORED_PER_THIRD:
            return Nt, n_dt, pt, Nt0
        Nt += 1
        if Nt > 4 * Nt0 + 64:
            raise RuntimeError('%s: no step count gives %d stored formula steps per third (Nt0 %d)' % (
                fam, MIN_STORED_PER_THIRD, Nt0))
