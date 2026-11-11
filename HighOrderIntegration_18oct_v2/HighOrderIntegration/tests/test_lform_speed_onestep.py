"""one-step A/B of the 10 Nov L-form speed-up (equations/operators.py LFORM_MODE) through the PRODUCTION schemes:
HERMES (ml/hermes_1d_rerun/hermes_scheme.make_hermes: rHEM3-base, g7, halves), HERM (HERMES + the deployed 1-D in-loop net
n2_v3_loop1, pass_stop corrected_rate, gate q > 0.2: arm_tree N2loop_Drate_gate20 under g7) and ARK3 (registry), on three
representative rerun cases at M = 256 (F1 heater n = 3, F8 Buckley-Leverett, F4 two-front bistable). Each run = the ramp start
+ ONE main step (counters nsteps == 1).
  'vec' vs 'legacy'     : the final state byte for byte AND every ledger count identical (item 1 is bit-identical)
  'analytic' vs 'legacy': max |u_new - u_old| / max |u_old| <= 1e-12 (item 2 is round-off), ledger counts reported
Run alone (laptop RAM): python -m pytest -q -s tests/test_lform_speed_onestep.py"""
import os, sys, numpy as np, pytest
from HighOrderIntegration.equations import operators as op

HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.join(HERE, '..', 'HighOrderIntegration', 'ml', 'hermes_1d_rerun')
if RERUN not in sys.path: sys.path.insert(0, RERUN)
NET = 'n2_v3_loop1'
HERM_OPTS = dict(pass_net=NET, pass_stop='corrected_rate', pass_gate=0.2)      # arm_tree N2loop_Drate_gate20 (rules g7 from HERMES_DEFAULTS)
CASES = (('F1_n3__M256', 16), ('F8_buckley_leverett__M256', 12), ('F4_two_front__M256', 48))
SCHEMES = ('HERMES', 'HERM', 'ARK3')
TOL_ROUNDOFF = 1e-12


def _case(cid):
    import hermes_cases as HC
    c = [x for x in HC.all_cases() if x['case_id'] == cid][0]
    return HC.make_eq(c)


def _run(cid, Nt, scheme, mode):
    import hermes_scheme as HS
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.benchmark import protocols as PR
    old = op.set_lform_mode(mode)
    try:
        eq = _case(cid); dt = eq.T / Nt
        if scheme == 'ARK3': s = REGISTRY['ARK3'](eq, backend=PR.BACKEND); nst = 2          # one-step ramp start covers 1 step
        else: s = HS.make_hermes(eq, backend=PR.BACKEND, **(HERM_OPTS if scheme == 'HERM' else {})); nst = 4   # rHEM3 practical start covers 3 steps
        u = s.advance(eq.u0(), dt, nst * dt, start=PR.START)
        assert u is not None and np.all(np.isfinite(u)), f'{scheme} {cid} {mode}: run failed'
        assert int(s.c.nsteps) == 1, f'{scheme}: {s.c.nsteps} main steps, expected 1'
        return u, dict(s.c.led.counts), (int(s.c.nnewton), int(s.c.nNN))
    finally:
        op.set_lform_mode(old)


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('cid,Nt', CASES)
def test_one_step_old_vs_new(cid, Nt, scheme):
    uL, cL, kL = _run(cid, Nt, scheme, 'legacy')
    uV, cV, kV = _run(cid, Nt, scheme, 'vec')
    assert uV.tobytes() == uL.tobytes(), f'{scheme} {cid}: vec state differs from legacy'
    assert cV == cL, f'{scheme} {cid}: vec ledger differs from legacy'
    uA, cA, kA = _run(cid, Nt, scheme, 'analytic')
    r = float(np.max(np.abs(uA - uL)) / np.max(np.abs(uL)))
    print(f'\n{scheme:6s} {cid:28s} Nt={Nt:3d} passes,net calls={kL}  vec: identical state + ledger;  analytic: max rel diff {r:.2e}, '
          f'ledger {"identical" if cA == cL else "DIFFERS"} (passes {kA})')
    assert r <= TOL_ROUNDOFF, f'{scheme} {cid}: analytic state differs by {r:.3e}'
