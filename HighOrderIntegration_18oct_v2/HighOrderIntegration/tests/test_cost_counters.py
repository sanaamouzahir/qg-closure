"""v5 merge rule (Sanaa, 19 Oct): every cost is computed from the counters MEASURED in the run, through PRICES / reprice;
nothing is a predefined count. reprice reproduces every stored currency (and every start currency) from the stored
counters exactly, also after a CSV round trip, and a row or price missing a key raises instead of defaulting."""
import csv, io, math, numpy as np, pytest
from HighOrderIntegration.equations import Heater1D, BurgersConduction1D, LowMachHeatedGas1D
from HighOrderIntegration.benchmark.protocols import run_one, run_adaptive
from HighOrderIntegration.benchmark.cost import PRICES, START_KEY, COUNTERS, reprice, steady_rows
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.equations import operators as op

CASES = [(lambda: Heater1D(M=32), 'SANAA5-ML', 16), (lambda: Heater1D(M=32), 'ARK3', 32), (lambda: BurgersConduction1D(M=32), 'EXPRB43', 16),
         (lambda: Heater1D(M=32), 'BDF4', 16), (lambda: LowMachHeatedGas1D(M=16), 'ARK3', 32)]

def _csv_roundtrip(row):
    fh = io.StringIO(); w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row); fh.seek(0)
    return next(csv.DictReader(fh))

@pytest.mark.parametrize('mk,name,N', CASES)
def test_reprice_reproduces_every_stored_currency(mk, name, N):
    p = mk(); r = run_one(p, name, N)
    for k in COUNTERS + ('n',): assert k in r and isinstance(r[k], (int, np.integer)) and r[k] >= 0, (k, r[k])   # raw INTEGER counters stored
    assert r['w_ft'] == getattr(p, 'ft_cost', 1.0)                                                # f_t price on the row
    for key, price in PRICES.items():
        assert reprice(r, price) == r[key], (key, reprice(r, price), r[key])                     # bit-identical
        assert reprice(_csv_roundtrip(r), price) == r[key]                                       # from the stored CSV fields
    for k in COUNTERS: assert f'{k}_start' in r and 0 <= r[f'{k}_start'] <= r[k]
    for key, price in PRICES.items(): assert reprice(r, price, suffix='_start') == r[START_KEY[key]]

def test_ml_row_prices_the_mac_term():
    r = run_one(Heater1D(M=32), 'SANAA5-ML', 16); assert r['nMAC'] > 0
    import math
    assert r['nrfft'] > 0 and r['nfft'] == 2 * r['nrfft']                                       # est_features: fft + ifft + rfft per ML estimate
    fft = (5.0 * r['nfft'] + 2.5 * r['nrfft']) * math.log2(r['n'])
    assert r['cost3d'] < r['cost'] and r['cost'] - r['cost3d'] == pytest.approx((2.0 * r['nMAC'] / r['n'] + fft) * (1 / 30.0 - 1 / 3000.0), rel=1e-12)

def test_mac_count_is_the_network_forward_pass():
    from HighOrderIntegration.integrators.registry import REGISTRY
    s = REGISTRY['SANAA5-ML'](Heater1D(M=32)); net, meta = s._ml_est
    if hasattr(net, 'macs'): assert meta['macs'] == net.macs()                                 # Dense layers: W.size MACs each
    netp, metap = s._ml_pred
    if hasattr(netp, 'macs_per_point'): assert metap['macs_per_point'] == netp.macs_per_point()

def test_adaptive_rows_priced_from_counters():
    p = Heater1D(M=32); r = run_adaptive(p, 'ARK3', 1e-4)
    for key, price in PRICES.items(): assert reprice(r, price) == r[key]

def test_missing_counter_or_price_raises():
    r = run_one(Heater1D(M=32), 'ARK3', 32)
    for k in COUNTERS + ('n', 'w_ft'):
        with pytest.raises(KeyError): reprice({kk: v for kk, v in r.items() if kk != k}, PRICES['cost'])
        with pytest.raises(KeyError): reprice(dict(r, **{k: ''}), PRICES['cost'])               # empty CSV cell = missing
    for k in PRICES['cost']:
        with pytest.raises(KeyError): reprice(r, {kk: v for kk, v in PRICES['cost'].items() if kk != k})
    with pytest.raises(ValueError): reprice(dict(r, nS=float('nan')), PRICES['cost'])
    s = REGISTRY['ARK3'](Heater1D(M=32))
    with pytest.raises(KeyError): s.c.priced({kk: v for kk, v in PRICES['cost'].items() if kk != 'r_heat'}, n=32)

def test_steady_rows_never_assume_a_start():
    base = dict(stable=True, err=1e-3, dt=0.1, N=10, cost=100.0, nsteps=8)
    assert steady_rows([base], key='cost') == []                                                  # no start field, no counters: dropped (was: start = 0)
    assert steady_rows([dict(base, cost3d=90.0, nMAC=0, cost_start=20.0)], key='cost3d') == []     # was: derived from cost_start
    r = dict(base, n=32, w_ft=0.1, nf_start=4, nft_start=10, nJ_start=0, nL_start=2, nS_start=3, nphi_start=0, nNN_start=0, nMAC_start=0, nfft_start=0, nrfft_start=0, nfeat_start=0)
    s = steady_rows([r], key='cost'); assert s[0]['cost'] == pytest.approx((100.0 - (4 + 0.1 * 10 + 0.5 * 2 + 5 * 3)) * 10 / 8, rel=1e-14)

def test_jacobian_charges_the_tangents_actually_evaluated():
    p = Heater1D(M=32); s = REGISTRY['BDF2'](p); u = p.u0(); calls = []
    orig = p.jvp; p.jvp = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try: n0 = s.c.nJ; s._jac(u, 0.0); assert s.c.nJ - n0 == len(calls) == op.comb_period(p.n, p.jac_bw)
    finally: del p.jvp
    p5 = LowMachHeatedGas1D(M=16); s5 = REGISTRY['BDF2'](p5); n0 = s5.c.nJ; s5._jac(p5.u0(), 0.0); assert s5.c.nJ - n0 == p5.n   # dense: n jvp calls, counted

def test_nmac_is_network_layers_only_no_fft_allowance():
    """follow-up (R13, 20 Oct): n_MAC = estimator MLP MACs per estimate + predictor CNN MACs per point x M per prediction,
    exactly; the estimator FFTs are their own counters (nfft, nrfft) with a measured w_fft, never a '+12 M' constant in n_MAC"""
    from HighOrderIntegration.integrators.registry import REGISTRY
    p = Heater1D(M=32); s = REGISTRY['SANAA5-ML'](p); s.advance(p.u0(), p.T / 16, p.T, start='ramp'); c = s.c
    (_, me), (_, mp) = s._ml_est, s._ml_pred
    n_est = c.nrfft; n_pred = c.nNN - n_est                                          # one rfft per estimate; every other forward is a prediction
    assert n_est > 0 and n_pred > 0 and c.nMAC == me['macs'] * n_est + mp['macs_per_point'] * p.n * n_pred
    assert c.nfft == 2 * n_est and c.t_fft > 0 and c.measured_weights()['w_fft'] > 0
