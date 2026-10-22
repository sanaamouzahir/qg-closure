"""ml3d/laptop.py -- problem factories for laptop wiring runs, with the signature of ml3d.v3.data.make_problem:
factory(setting, M, max_steps) -> (prob, fields, u0, t0, dt, t_end, start rule, info).

  ctx16_factory  a real JAX-Fluids case on a 16^3 grid: experiments/S5_3d/code/ctx16.py (the case setup of a P3 folder scaled
                 to 16 cells per axis, initial condition at t = 0, h from the spectral radius of J(u0)) wrapped in the
                 production adapter integrators/rhs/jaxfluids_heat.Prob3D with the scheme norm; settings 'TGV16' / 'SLAB16'
  toy_factory    the synthetic gas test bed ml3d/toy3d.py (no JAX-Fluids), settings 'toy' (kappa0 from the setting)
Wiring only: never a reported number (the states are not the production states, the grids are tiny)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(HERE)
CTX16_DIR = os.path.join(SI, 'experiments', 'S5_3d', 'code')
_CTX = {}
# a second Taylor-Green 16^3 context at kappa0 = 0.025 (the validation setting of the 16^3 wiring split), registered in
# ctx16.CASES16 at run time (ctx16.py itself is not edited): same family / setup layout as its TGV16 (kappa0 = 0.05)
EXTRA16 = {'TGV16k025': ('TGV_M0.35_dT0.5_g1.667_kappa0.025T3_mu1e-6', 'N32_t4.5', 'case_TGV_k1_64.json',
                         'Taylor-Green (Mach 0.35, kappa 0.025 T^3)')}


def _window(h, M, max_steps, cend=None):
    """dt and the window length: Nt = floor(c_end / M) (the S5 window) capped by max_steps; at least 4 intervals"""
    n = int(cend // M) if cend else None
    if max_steps:
        n = int(max_steps) if n is None else min(n, int(max_steps))
    nsteps = max(4, n or 4)
    return M * h, nsteps * M * h


def toy_factory(s, M, max_steps=6):
    from ml3d.toy3d import ToyProb3D
    P = ToyProb3D(N=int(s['N']), kappa0=float(s['kappa0']))
    h = P.h_explicit()
    dt, span = _window(h, M, max_steps, s.get('cend'))
    info = dict(case_id='toy', h_unit=float(h), t0=0.0, M=M, dt=float(dt), t_end=float(span), source='ml3d/toy3d.py')
    return P, P.fields(), P.u0, 0.0, dt, span, s['start'], info


def ctx16_factory(s, M, max_steps=6):
    if CTX16_DIR not in sys.path:
        sys.path.insert(0, CTX16_DIR)
    import jax
    jax.config.update('jax_enable_x64', True)
    import ctx16
    for k, (folder, run, case, nm) in EXTRA16.items():
        ctx16.CASES16.setdefault(k, {'dir': os.path.join(ctx16.P3, folder, 'runs', run, 'setup'), 'case': case,
                                     'family': 'taylor_green', 'name': nm})
    from integrators.rhs import jaxfluids_heat as JH
    from ml3d.fields3d import Fields
    name = s['ref']
    from ml3d import ctxguard
    if name not in _CTX:
        _CTX[name] = ctx16.make_ctx(name, N=int(s['N']))
    cx = _CTX[name]
    ctxguard.fresh_context_caches(cx.ops)
    u0, t0, h = cx.S.u, float(cx.S.t), float(cx.S.h_rk3)
    prob = JH.Prob3D(cx, cx.norm_weights)
    fields = Fields.from_context(cx, prob.w)
    dt, span = _window(h, M, max_steps, s.get('cend'))
    acfl = JH.acoustic_cfl(ctx16.smax_fn(cx), u0, dt, cx.ops.sc.dx)
    info = dict(case_id=name, h_rk3=h, t0=t0, M=M, dt=float(dt), t_end=float(t0 + span), acoustic_cfl_u0=float(acfl),
                acfl_max=JH.ACFL_MAX, ctx=cx.info, source='experiments/S5_3d/code/ctx16.py')
    if acfl > JH.ACFL_MAX:
        info['not_run'] = 'outside_envelope_acoustic_cfl'
    return prob, fields, u0, t0, dt, t0 + span, s['start'], info


def factory_for(s):
    return {'toy': toy_factory, 'ctx16': ctx16_factory}.get(s['source'])
