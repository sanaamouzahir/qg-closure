"""cost lane (Ledger API v1): ledger semantics, price_run fail-loud, Cmeas arithmetic on a hand table, and the
counters' ledger agreeing with the legacy integer counters on a tiny run."""
import math, os, tempfile
import numpy as np, pytest
from HighOrderIntegration.benchmark import ledger as L
from HighOrderIntegration.benchmark.ledger import Ledger, price_run, load_prices, coverage


def test_charge_component_nesting_and_default_main():
    led = Ledger(); led.charge('f'); led.charge('f', 2)
    with led.component('gmres'):
        led.charge('dot[n=8]')
        with led.component('phi'): led.charge('L_apply')
        led.charge('axpy[n=8]')
    led.charge('jv')
    assert led.counts == {('main', 'f'): 3, ('gmres', 'dot[n=8]'): 1, ('phi', 'L_apply'): 1, ('gmres', 'axpy[n=8]'): 1, ('main', 'jv'): 1}
    assert led.totals_by_key() == {'f': 3, 'dot[n=8]': 1, 'L_apply': 1, 'axpy[n=8]': 1, 'jv': 1}
    assert led.totals_by_comp()['gmres'] == {'dot[n=8]': 1, 'axpy[n=8]': 1}


def test_atomic_suppresses_nested_and_restores():
    led = Ledger()
    with led.atomic('f'):
        led.charge('L_apply')
        with led.atomic('jv'): led.charge('bsolve[bw=1,r]')
        with led.component('gmres'): led.charge('dot[n=4]')
    led.charge('L_apply')
    assert led.counts == {('main', 'f'): 1, ('main', 'L_apply'): 1}
    with pytest.raises(RuntimeError):
        with led.atomic('f'): raise RuntimeError('x')
    led.charge('jv'); assert led.counts[('main', 'jv')] == 1     # suppression unwound after an exception
    snap = led.snapshot(); led.charge('jv'); assert snap[('main', 'jv')] == 1


def test_charge_rejects_bad_counts():
    led = Ledger()
    with pytest.raises(ValueError): led.charge('f', -1)
    with pytest.raises(ValueError): led.charge('f', 1.5)


def test_module_level_noop_without_active_and_forwarding():
    assert L.active() is None
    L.charge('f')
    with L.component('gmres'):
        with L.atomic('jv'): L.charge('f')
    led = Ledger()
    with L.activate(led):
        assert L.active() is led
        with L.component('phi'):
            with L.atomic('expm_phi[m=3,k=2]'): L.charge('dot[n=3]')
            L.charge('L_apply')
        inner = Ledger()
        with L.activate(inner): L.charge('f')
        assert L.active() is led
    assert L.active() is None
    assert led.counts == {('phi', 'expm_phi[m=3,k=2]'): 1, ('phi', 'L_apply'): 1} and inner.counts == {('main', 'f'): 1}


def test_price_run_hand_table():
    prices = {'f': 2e-3, 'jv': 1e-3, 'L_apply': 5e-4, 'dot[n=8]': 1e-5, 'axpy[n=8]': 2e-5, 'bsolve[bw=1,r]': 4e-4}
    led = Ledger(); led.charge('f', 10); led.charge('jv', 4)
    with led.component('gmres'):
        led.charge('L_apply', 6); led.charge('dot[n=8]', 21); led.charge('axpy[n=8]', 21); led.charge('bsolve[bw=1,r]', 6)
    with led.component('phi'): led.charge('L_apply', 3)
    r = price_run(led, prices)
    T_main = 10 * 2e-3 + 4 * 1e-3; T_gm = 6 * 5e-4 + 21 * 1e-5 + 21 * 2e-5 + 6 * 4e-4; T_phi = 3 * 5e-4
    T = T_main + T_gm + T_phi
    assert math.isclose(r['T_model'], T, rel_tol=1e-14) and math.isclose(r['Cmeas'], T / 2e-3, rel_tol=1e-14)
    assert math.isclose(r['C_main'], T_main / 2e-3, rel_tol=1e-14) and math.isclose(r['T_gmres'], T_gm, rel_tol=1e-14)
    assert math.isclose(r['C_gmres_bookkeeping'], (21 * 1e-5 + 21 * 2e-5) / 2e-3, rel_tol=1e-14)
    assert math.isclose(r['C_phi_internal'], T_phi / 2e-3, rel_tol=1e-14)
    assert r['n_L_apply'] == 9 and r['n_f'] == 10 and r['C_start'] == 0.0
    assert math.isclose(sum(r[f'T_{c}'] for c in L.COMPONENTS), r['T_model'], rel_tol=1e-14)
    # flat {key: n} counts are accepted (component main)
    assert math.isclose(price_run({'f': 3}, prices)['Cmeas'], 3.0, rel_tol=1e-15)
    assert math.isclose(coverage(r['T_model'], 2 * T), 0.5) and math.isnan(coverage(1.0, 0.0))


def test_price_run_fails_loudly():
    prices = {'f': 1e-3, 'jv': 1e-3}
    with pytest.raises(ValueError, match=r"L_apply"): price_run({('main', 'L_apply'): 1}, prices)
    with pytest.raises(ValueError, match=r"'jv'"): price_run({('main', 'jv'): float('nan')}, prices)
    with pytest.raises(ValueError, match=r"'jv'"): price_run({('main', 'jv'): 1}, {'f': 1e-3, 'jv': float('inf')})
    with pytest.raises(ValueError, match=r"'f'"): price_run({('main', 'jv'): 1}, {'jv': 1e-3})
    with pytest.raises(ValueError, match=r"'f'"): price_run({}, {'f': float('nan')})


def test_load_prices_roundtrip_and_guards():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'csv'))
        hdr = 'key,median_s,min_s,max_s,q25_s,q75_s,K_per_batch,n_trials,n_warm,node\n'
        with open(os.path.join(d, 'csv', 'prices_F1_M64.csv'), 'w') as fh:
            fh.write(hdr + 'f,1e-4,1e-4,2e-4,1e-4,1e-4,100,10,3,x\n"bsolve[bw=1,r]",3e-5,3e-5,3e-5,3e-5,3e-5,100,10,3,x\n')
        assert load_prices('F1', 64, d) == {'f': 1e-4, 'bsolve[bw=1,r]': 3e-5}
        with open(os.path.join(d, 'csv', 'prices_F1_M32.csv'), 'w') as fh: fh.write(hdr + 'f,nan,0,0,0,0,1,1,1,x\n')
        with pytest.raises(ValueError, match="'f'"): load_prices('F1', 32, d)
        with pytest.raises(FileNotFoundError): load_prices('F2', 64, d)


def test_keys_net_and_feat():
    class Net:
        def __init__(self, shapes): self._p = [np.zeros(s) for s in shapes]
        def params(self): return self._p
    a, b = Net([(3, 4)]), Net([(5, 4)])
    assert L.net_key(a) != L.net_key(b) and L.net_key(a).startswith('nn[Net:') and L.net_key(a) == L.net_key(a)
    class Named: name = 'est'
    assert L.net_key(Named()) == 'nn[est]'
    def pred_channels(x): return x
    assert L.feat_key(pred_channels) == 'feat[pred_channels]'
    assert L.feat_key(lambda: pred_channels(1)) == 'feat[pred_channels]'


@pytest.mark.parametrize('name', ['ARK3', 'BDF2', 'SANAA5-ML'])
def test_counters_ledger_matches_legacy_counts_on_tiny_run(name):
    """the counters' ledger on a tiny real run: f (+f_stiff) / L_apply / nn / feat totals equal the legacy nf / nL / nNN /
    nfeat; the start is attributed to 'start'; led_start is set; no ledger stays active; rows unchanged"""
    from HighOrderIntegration.equations import Heater1D
    from HighOrderIntegration.integrators.registry import REGISTRY
    p = Heater1D(M=32); s = REGISTRY[name](p); s.advance(p.u0(), p.T / 16, p.T, start='ramp'); c = s.c
    tot = c.led.totals_by_key()
    assert tot.get('f', 0) + tot.get('f_stiff', 0) == c.nf
    assert tot.get('L_apply', 0) == c.nL
    assert sum(v for k, v in tot.items() if k.startswith('nn[')) == c.nNN
    assert sum(v for k, v in tot.items() if k.startswith('feat[')) == c.nfeat
    assert c.led_start is not None and L.active() is None
    if s.nhist == 0: assert 'start' in c.led.totals_by_comp()     # the ramp substeps of a one-step scheme
    assert 'led' not in c.as_dict() and 'led_start' not in c.as_dict()
