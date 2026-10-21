"""Cost lane B4b (Ledger API v1.1): the comparator schemes' per-step counting is COUNTING ONLY.
For every scheme of comparators.COMP (and instrument.PHI_SCHEMES) on tiny-M runs of three base families (F1 Heater1D,
F3 BurgersConduction1D, F5 LowMachHeatedGas1D; built directly, not through the M >= 512 v3 guard) on the production
back-end protocols.BACKEND:
  * ledger active vs inactive -> bit-identical u(T) and identical old Counters FIELDS;
  * ledger totals reproduce the old integer counters: f + f_stiff == nf, jv + jv_stiff == nJ, f_t == nft, L_apply == nL
    (when the base primitives charge them: lane B1);
  * the vector-op / operator keys this lane adds are charged (axpy[n=..] etc.) and every count is a non-negative int."""
import contextlib, numpy as np, pytest
from HighOrderIntegration.benchmark import ledger as LG
from HighOrderIntegration.benchmark import protocols
from HighOrderIntegration.benchmark.instrument import PHI_SCHEMES
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators import COMP
from HighOrderIntegration.equations import Heater1D, BurgersConduction1D, LowMachHeatedGas1D

SCHEMES = list(dict.fromkeys(list(COMP) + list(PHI_SCHEMES)))
FAMILIES = {'F1': lambda: Heater1D(M=32), 'F3': lambda: BurgersConduction1D(M=32), 'F5': lambda: LowMachHeatedGas1D(M=16)}
NT = {'SSPRK3': 4096}           # explicit: inside its stability limit at M = 32
NT_DEFAULT = 32
EXCLUDED = set()                 # none: F5 x EXPRB43 runs too (the dense augmented-Jacobian path)
TIMING = set(Counters.TIMERS) | {'wall'}

def _run(name, fam, active, monkeypatch=None):
    p = FAMILIES[fam](); s = REGISTRY[name](p, backend=protocols.BACKEND); N = NT.get(name, NT_DEFAULT); dt = p.T / N
    led = getattr(s.c, 'led', None)
    led = led if isinstance(led, LG.Ledger) else LG.Ledger()
    if active:
        with LG.activate(led): u = s.advance(p.u0(), dt, p.T, start='ramp')
    else:
        with monkeypatch.context() as m:
            m.setattr(LG, 'active', lambda: None); m.setattr(LG, 'activate', lambda l: contextlib.nullcontext(l))
            m.setattr(LG, '_ACTIVE', [None])
            u = s.advance(p.u0(), dt, p.T, start='ramp')
    return u, s.c, led

@pytest.mark.parametrize('fam', sorted(FAMILIES))
@pytest.mark.parametrize('name', SCHEMES)
def test_counting_is_bit_identical_and_reproduces_counters(name, fam, monkeypatch):
    if (name, fam) in EXCLUDED: pytest.skip('excluded pair')
    u0, c0, _ = _run(name, fam, False, monkeypatch)
    u1, c1, led = _run(name, fam, True)
    assert (u0 is None) == (u1 is None), (name, fam)
    if u0 is not None:
        assert np.array_equal(u0, u1), f'{name} {fam}: u(T) differs with the ledger active'
    for k in Counters.FIELDS:
        if k in TIMING: continue
        assert getattr(c0, k) == getattr(c1, k), (name, fam, k, getattr(c0, k), getattr(c1, k))
    if u1 is None: return
    tot = led.totals_by_key()
    for (comp, key), n in led.counts.items():
        assert type(n) is int and n >= 0, (comp, key, n)
    if 'f' in tot or 'f_stiff' in tot:                   # base primitives instrumented (lane B1)
        assert tot.get('f', 0) + tot.get('f_stiff', 0) == c1.nf, (name, fam, tot.get('f'), tot.get('f_stiff'), c1.nf)
        assert tot.get('jv', 0) + tot.get('jv_stiff', 0) == c1.nJ, (name, fam, tot.get('jv'), tot.get('jv_stiff'), c1.nJ)
        assert tot.get('f_t', 0) == c1.nft, (name, fam, tot.get('f_t'), c1.nft)
        assert tot.get('L_apply', 0) == c1.nL, (name, fam, tot.get('L_apply'), c1.nL)
    n = FAMILIES[fam]().n
    assert any(k.startswith('axpy[n=') for k in tot), (name, fam, sorted(tot))
    if name in ('ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4', 'SSPRK3'):
        assert all(int(k.split('n=')[1].rstrip(']')) in (n, n + 1) for k in tot if k.startswith(('axpy[', 'scale[', 'vop[', 'norm[')) and 'n=' in k)

def test_ssprk3_exact_vector_count():
    """SSPRK3: exactly 5 axpy per step (u1: 1, u2: 2, u_{n+1}: 2), nothing else from the scheme body"""
    p = Heater1D(M=32); s = REGISTRY['SSPRK3'](p, backend=protocols.BACKEND); N = 4096
    s.advance(p.u0(), p.T / N, p.T, start='exact')
    assert s.c.led.totals_by_key().get(f'axpy[n={p.n}]', 0) == 5 * s.c.nsteps
