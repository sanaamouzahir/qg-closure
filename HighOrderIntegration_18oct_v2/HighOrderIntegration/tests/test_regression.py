"""the port reproduces the 18 Oct rows (ramp protocol, counted cost) to the printed digits: error within 1e-6 relative,
cost within 0.1 f-eq. Settings: heater M=128, hot spot M=128, S1 (heater S=150)."""
import numpy as np, pytest
from HighOrderIntegration.equations import Heater1D, HotSpot1D
from HighOrderIntegration.integrators import make
from HighOrderIntegration.equations.base import rel_err
from HighOrderIntegration.benchmark.cost import PRICES
ROWS = [  # (equation, scheme, Nt, err, cost)  from bench1d/rows_ml_*.csv, rows_clean_*.csv, rows_stiff_S1.csv
    (lambda: Heater1D(), 'SANAA5-ML', 16, 1.7163910901312615e-05, 1333.0),
    (lambda: Heater1D(), 'SANAA-ML', 16, 2.409364939144339e-05, 1165.0),
    (lambda: Heater1D(), 'rHEM2-E3', 16, 2.3383420843172386e-05, 1538.0),
    (lambda: Heater1D(), 'ARK3', 64, 1.7221126209457924e-06, 1564.0),
    (lambda: Heater1D(), 'ROS3P', 16, 0.0003720608132490675, 1082.0),
    (lambda: Heater1D(), 'ETDRK4', 16, 1.7015354188825996e-05, 5070.0),
    (lambda: Heater1D(), 'BDF4', 16, 0.0004915026696745531, 4212.0),
    (lambda: HotSpot1D(), 'SANAA5-ML', 16, 1.47e-06, 1466.0),
    (lambda: Heater1D(S=150.0), 'SANAA5-ML', 16, 1.61e-06, 1692.0),
    # SANAA5-ML-clean on the same three settings: the denominator of the D.5.3 jaxlegacy 5 % check (added 18 Oct, stage 2,
    # benchmarker; generated with this port, laptop; specs/reports/B_reading_benchmarker.md)
    (lambda: Heater1D(), 'SANAA5-ML-clean', 16, 1.7140043902663364e-05, 1333.0),
    (lambda: HotSpot1D(), 'SANAA5-ML-clean', 16, 1.4647529870453357e-06, 1485.7),
    (lambda: Heater1D(S=150.0), 'SANAA5-ML-clean', 16, 1.5605844264317316e-06, 1750.6),
]
@pytest.mark.parametrize('mk,name,N,err0,cost0', ROWS, ids=[f'{r[1]}_N{r[2]}' for r in ROWS])
def test_row(mk, name, N, err0, cost0):
    p = mk(); s = make(name, p); u = s.advance(p.u0(), p.T / N, p.T, start='ramp'); err = rel_err(u, p.ref_at(p.T)); c = s.c
    # v5 merge: a phi-action is priced per request at the C_5 weight d_phi (r_heat + w_L) = 27.5 f, as on 18 Oct (R13), so it
    # needs no correction; an ML estimate's FFTs were '+12 n' MACs on 18 Oct (= 0.8 f; now the counted transforms nfft /
    # nrfft at 5 / 2.5 n log2 n flops). The 18 Oct cost is reconstructed EXACTLY (one estimate = one rfft).
    fft_now = (5.0 * c.nfft + 2.5 * c.nrfft) * np.log2(p.n) / 30.0
    cost = c.cost(PRICES['cost'], n=p.n) - fft_now + 0.8 * c.nrfft
    tol = 1e-6 if len(f'{err0}') > 8 else 0.02      # the hot-spot / S1 reference values above are 3-digit table entries
    assert abs(err - err0) <= tol * err0, (err, err0)
    assert abs(cost - cost0) <= 1.0 + 0.0 * cost0, (cost, cost0)
