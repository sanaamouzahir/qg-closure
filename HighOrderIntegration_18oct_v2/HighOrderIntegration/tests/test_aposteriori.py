"""lane 4 (Sanaa R8): a-posteriori validation simulations, ML scheme vs SANAA-5 without ML, Krylov back-end."""
import os, csv, json, tempfile, math, numpy as np, pytest
from HighOrderIntegration import paths
from HighOrderIntegration.equations import Heater1D
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.benchmark.protocols import run_one
from HighOrderIntegration.ml.validation import aposteriori as AP

ML = 'SANAA5-ML'          # 18 Oct nets (the v2 nets do not exist yet)

def test_noml_twin_has_no_network_and_same_options():
    p = Heater1D(M=64); a, b = REGISTRY['SANAA5-noML'](p), REGISTRY[ML](p)
    assert not hasattr(a, '_ml_pred') and not hasattr(a, '_ml_est') and hasattr(b, '_ml_pred') and hasattr(b, '_ml_est')
    for k in ('solver', 'L_at', 'est_check', 'first_step', 'E1'): assert a.opts[k] == b.opts[k]

def test_row_matches_protocol_and_reports_every_quantity():
    p = Heater1D(M=64); r = AP.one(p, 'F1', 16, ML, 'SANAA5-noML')
    ref = run_one(p, ML, 16, backend=KrylovRational); ref0 = run_one(p, 'SANAA5-noML', 16, backend=KrylovRational)
    assert r['err_ml'] == ref['err'] and r['cost_ml'] == ref['cost'] and r['cost1d_ml'] == ref['cost1d']         # production ML run = the protocol row
    assert r['err_noml'] == ref0['err'] and r['cost_noml'] == ref0['cost'] and r['backend'] == ref['backend']
    assert r['stable_ml'] and r['stable_noml'] and r['diag_same_traj']                                        # est_check = 1 does not move the trajectory
    assert r['est_n'] >= r['n_records'] - 1 > 0 and np.isfinite(r['est_rms_log']) and r['pred_n'] == r['n_records'] and r['pred_used'] > 0
    assert 0 < r['d_final'] < 1e-3 and r['d_max_t'] >= 0 and r['n_common_t'] == r['n_records']

def test_same_scheme_gives_zero_difference_and_no_network_rows():
    p = Heater1D(M=64); r = AP.one(p, 'F1', 8, 'SANAA5-noML', 'SANAA5-noML')
    assert r['d_final'] == 0.0 and r['d_max_t'] == 0.0 and r['est_n'] == 0 and r['pred_n'] == 0 and math.isnan(r['est_rms_log'])

def test_run_and_full_table_written_in_R7_layout(monkeypatch):
    monkeypatch.setattr(paths, 'RESULTS', tempfile.mkdtemp())
    monkeypatch.setattr(AP.splits, 'settings', lambda split: [('F1', dict(M=64), (8, 16))])
    p, rows = AP.run(0, ML, 'SANAA5-noML'); assert len(rows) == 2 and os.path.dirname(p) == os.path.join(paths.RESULTS, 'validation', 'csv', 'aposteriori', ML)
    outs = AP.table(ML)
    for ext in ('csv', 'md', 'json'): assert os.path.dirname(outs[ext]) == os.path.join(paths.RESULTS, 'validation', ext, 'aposteriori', ML)
    assert len(list(csv.DictReader(open(outs['csv'])))) == 2 and len(json.load(open(outs['json']))) == 2
    md = open(outs['md'], encoding='utf-8').read(); assert md.count('\n| F1 | 64 |') == 2
