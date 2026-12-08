"""Cost lane B4a (Ledger API v1.1): rHEM2 / rHEM3 per-step counting is COUNTING ONLY.
Tiny-M runs of base families (F1 Heater1D, F3 BurgersConduction1D; built directly, not through the M >= 512 v3 guard), no
data, no stored nets (the v3 ML arm uses tiny randomly initialised torch nets built here):
  * ledger active vs inactive -> bit-identical u(T) and identical old Counters FIELDS;
  * ledger totals reproduce the old integer counters (f == nf, jv == nJ, L_apply == nL, f_t == nft, nn[*] == nNN);
  * every count is a non-negative int; the scheme's vector algebra is charged (axpy in 'newton'; the stop / rate-test norms in the
    bookkeeping component 'bk', Sanaa ruling 22 Oct)."""
import contextlib, numpy as np, pytest
from HighOrderIntegration.benchmark import ledger as LG
from HighOrderIntegration.benchmark import protocols
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.equations import Heater1D, BurgersConduction1D

FAMILIES = {'F1': lambda: Heater1D(M=32), 'F3': lambda: BurgersConduction1D(M=32)}
TIMING = set(Counters.TIMERS) | {'wall'}
N_STEPS = 24
CASES = [('rHEM3', {}), ('rHEM3-base', {}), ('rHEM3-quintic', {}), ('rHEM3-newton', {}), ('SANAA5-num', {}),
         ('rHEM3-base', {'anderson': 2}), ('rHEM3-base', {'spectral_newton': True}), ('rHEM3-base', {'ndot': 'analytic', 'L_at': 'iterate'}),
         ('rHEM2-E3', {}), ('SANAA-quartic', {}), ('abl-Eform', {})]

def _mk(name, fam, kw, tweak=None):
    p = FAMILIES[fam](); s = REGISTRY[name](p, backend=protocols.BACKEND, **kw)
    if tweak is not None: tweak(s)
    return p, s

def _run(name, fam, kw, active, monkeypatch=None, tweak=None, adaptive=False):
    p, s = _mk(name, fam, kw, tweak)
    go = (lambda: s.advance_adaptive(p.u0(), p.T, 1e-4)) if adaptive else (lambda: s.advance(p.u0(), p.T / N_STEPS, p.T, start='ramp'))
    if active: u = go()
    else:
        with monkeypatch.context() as m:
            m.setattr(LG, 'active', lambda: None); m.setattr(LG, 'activate', lambda l: contextlib.nullcontext(l)); m.setattr(LG, '_ACTIVE', [None])
            u = go()
    return u, s.c

def _check(name, fam, kw, monkeypatch, tweak=None, adaptive=False):
    u0, c0 = _run(name, fam, kw, False, monkeypatch, tweak, adaptive)
    u1, c1 = _run(name, fam, kw, True, None, tweak, adaptive)
    assert (u0 is None) == (u1 is None), (name, fam, kw)
    if u0 is not None: assert np.array_equal(u0, u1), f'{name} {fam} {kw}: u(T) differs with the ledger active'
    for k in Counters.FIELDS:
        if k in TIMING: continue
        assert getattr(c0, k) == getattr(c1, k), (name, fam, kw, k, getattr(c0, k), getattr(c1, k))
    led = c1.led; tot = led.totals_by_key()
    for (comp, key), n in led.counts.items(): assert type(n) is int and n >= 0, (comp, key, n)
    assert tot.get('f', 0) == c1.nf, (name, fam, kw, tot.get('f'), c1.nf)
    assert tot.get('jv', 0) == c1.nJ, (name, fam, kw, tot.get('jv'), c1.nJ)
    assert tot.get('L_apply', 0) == c1.nL, (name, fam, kw, tot.get('L_apply'), c1.nL)
    assert tot.get('f_t', 0) == c1.nft, (name, fam, kw)
    assert sum(v for k, v in tot.items() if k.startswith('nn[')) == c1.nNN, (name, fam, kw)
    n = FAMILIES[fam]().n
    byc = led.totals_by_comp()
    assert byc.get('newton', {}).get(f'axpy[n={n}]', 0) > 0, (name, fam, kw, sorted(byc))
    # the stop / rate-test norms are bookkeeping (Sanaa ruling 22 Oct): booked under 'bk' (ledger.bookkeeping), so the norm total is
    # newton + bk, the bk component holds norms, and the per-key total over ALL components is what the scheme charged
    nk = f'norm[n={n}]'
    assert byc.get('bk', {}).get(nk, 0) > 0, (name, fam, kw, sorted(byc), byc.get('bk'))
    assert byc.get('newton', {}).get(nk, 0) + byc.get('bk', {}).get(nk, 0) > 0
    assert tot.get(nk, 0) == sum(d.get(nk, 0) for d in byc.values()), (name, fam, kw)
    if c1.nnewton: assert byc.get('pass', {}).get('f', 0) > 0 or name in ('abl-Eform', 'rHEM3-newton'), (name, fam, sorted(byc))
    return c1

@pytest.mark.parametrize('fam', sorted(FAMILIES))
@pytest.mark.parametrize('name,kw', CASES, ids=[f'{a}{"-" + "-".join(map(str, b)) if b else ""}' for a, b in CASES])
def test_rhem_counting_is_bit_identical(name, kw, fam, monkeypatch):
    if kw.get('ndot') and fam == 'F1': kw = dict(kw)       # F1: ndot mode 'zero' (no tangent) -- runs too
    _check(name, fam, kw, monkeypatch)

def test_rhem3_adaptive_regrid_counting(monkeypatch):
    c = _check('rHEM3-base', 'F3', {}, monkeypatch, adaptive=True)
    assert c.nregrid >= 0

def test_rhem3_v3_ml_arm_tiny_random_nets(monkeypatch):
    """the v3 N_2 (pass net) and N_3 (estimator) path with tiny randomly initialised torch nets (no stored weights)"""
    torch = pytest.importorskip('torch')
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as M
    def tweak(s):
        torch.manual_seed(0); n2 = M.build('N2', 'tiny', 9, 1).double().float(); n3 = M.build('N3', cin=9); n2.eval(); n3.eval()
        s.opts['pass_net'] = 'random_N2'; s._ml_pass = (n2, dict(consts=None, macs_per_point=n2.macs_per_point())); s._v3_pass = True; s._pass_rules = True
        s.opts['est'] = 'ml'; s.opts['est_check'] = 4; s._ml_est = (n3, dict(mu=np.zeros(9), sd=np.ones(9), macs=n3.macs())); s._v3_est = True
    c = _check('rHEM3-base', 'F3', {}, monkeypatch, tweak=tweak)
    tot = c.led.totals_by_key()
    assert any(k.startswith('nn[') for k in tot) and c.nNN > 0
    assert tot.get(f'fft[n={c.led and FAMILIES["F3"]().n}]', 0) > 0 and tot.get(f'rfft[n={FAMILIES["F3"]().n}]', 0) > 0
    assert any(k.startswith('feat[') for k in tot)
