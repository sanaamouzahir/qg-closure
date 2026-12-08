"""22 Oct lane: (A) the v3 fullT order / largest-stable-step figures = perf_plots.fig_order + fig_D (the comparator set's own
functions) with the v3 arms added; (B) the training-artefacts v3 data root (job 1903680 loaded 0 records: HOI_DATA empty ->
paths.DATA = <bundle>/data, the v3 records live in <bundle>/data/Step1_NoML_Step2_NNcorrection_Step3_NNest). Synthetic only."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import pytest
from HighOrderIntegration import paths
from HighOrderIntegration.benchmark import perf_plots as PP
from HighOrderIntegration.io.naming import run_label
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import fullT_plots as FP
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import training_artefacts as TA

KW = dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0)
ARMS = ('base', 'est', 'NE', 'NEloop'); COMPS = ('ARK3', 'rHEM3')

def _cells(sigma=True):
    eq = splits.make_equation('F3', KW); out = []
    for j, m in enumerate(ARMS + COMPS):
        for Nt in (4, 8, 16, 32):
            c = dict(family='F3', setting=json.dumps(KW), M=32, Nt=Nt, dt=eq.T / Nt, method=m, kind='comparator' if m in COMPS else 'v3_arm',
                     label=run_label(eq, Nt=Nt), err=(j + 1) * 1e-2 * (4.0 / Nt) ** 3, stable=Nt > 4 or m != 'ARK3', rejected_regime=False,
                     Cmeas=10.0 * Nt, Cmeas_def='ledger_v1', Cmeas_source='synthetic', wall=1e-3 * Nt)
            if sigma and m in COMPS: c.update(sigma=123.0, dt_cap=np.nan, ref_floor=1e-14, git_hash='abc')
            out.append(c)
    return out, eq

def test_od(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'RESULTS', str(tmp_path / 'res'))
    cells, eq = _cells(); lab = run_label(eq, Nt=8); phys = lab[:lab.find('__')]
    for sc, v in (('ARK3', 0.05), ('rHEM3', 0.2)):                      # the comparators' bisection files (cost.dt_max reads them)
        p = PP.COST.limit_path('T1', phys, 32, sc); os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(dict(label=lab, dt_max=v, capped=False), open(p, 'w'))
    calls = {}
    for fn in ('fig_order', 'fig_D'):
        real = getattr(PP, fn)
        def spy(*a, _real=real, _fn=fn, **k): calls[_fn] = k.get('view'); return _real(*a, **k)
        monkeypatch.setattr(PP, fn, spy)
    png = tmp_path / 'T' / FP.PKG / 'png'
    files = FP.compare_plots(cells, 'c', str(png), str(tmp_path / 'T' / FP.PKG / 'pdf'), group='T1')
    root = tmp_path / 'T' / 'order_dt_max' / FP.PKG / 'c'
    assert set(calls) == {'fig_order', 'fig_D'}                          # THE comparator-set functions draw them
    assert (root / 'png' / f'order_{phys}__N32.png').exists() and (root / 'png' / 'F-D_F3.png').exists()
    assert (root / 'pdf' / 'F-D_F3.pdf').exists() and all(f.endswith('.png') for f in os.listdir(root / 'png'))
    assert str(root / 'png' / 'F-D_F3.png') in [os.path.normpath(f) for f in files] or any(f.endswith('F-D_F3.png') for f in files)
    # legend p = cost_v1_order.csv (single source); arm dt_max = cost_v1_stability.csv dt_max_stable; comparators = bisection
    order = list(csv.DictReader(open(tmp_path / 'T' / FP.PKG / 'cost_v1' / 'c' / 'csv' / 'cost_v1_order.csv')))
    p_base = float(next(r['order'] for r in order if r['method'] == 'SANAA exact'))
    v = calls['fig_order']; st = PP._setting_of({'label': lab})
    assert v['label'](phys, 32, 'SANAA exact') == f'SANAA exact ($p={p_base:.2f}$)'
    fd = {r['scheme']: r for r in csv.DictReader(open(root / 'csv' / 'F-D_F3.csv'))}
    assert float(fd['ARK3']['dt_max']) == 0.05 and float(fd['SANAA exact, comparator run']['dt_max']) == 0.2
    assert float(fd['SANAA exact']['dt_max']) == pytest.approx(eq.T / 4) and fd['SANAA exact']['note'] == FP.DTMAX_RUNG_NOTE
    assert st

def test_no_sigma_draws_order_only(tmp_path):
    cells, eq = _cells(sigma=False)
    FP.compare_plots(cells, 'c', str(tmp_path / 'r' / FP.PKG / 'png'))
    root = tmp_path / 'r' / 'order_dt_max' / FP.PKG / 'c' / 'png'
    assert any(f.startswith('order_') for f in os.listdir(root)) and not any(f.startswith('F-D_') for f in os.listdir(root))

def test_v2_fig_order_default_unchanged(tmp_path, monkeypatch):
    """view=None: the v2 output path and names (results/testing/png/<RUN_NAME>/<group>/order_*.png)"""
    monkeypatch.setattr(paths, 'RESULTS', str(tmp_path))
    cells, eq = _cells(); pr, kws = FP.to_plot_rows(cells); T = FP.perf_rows(pr, kws)
    outs, _, _ = PP.fig_order('T1', T)
    assert outs and all(os.path.normpath(o).startswith(os.path.normpath(os.path.join(str(tmp_path), 'testing', 'png', PP.RUN_NAME, 'T1'))) for o in outs)

# ------------------------------------------------------------------------------------------------ (B) the v3 data root
def _fake_model(tmp_path, monkeypatch):
    d = tmp_path / 'models' / 'n2_v3'; d.mkdir(parents=True)
    json.dump(dict(kind='N2', data=dict(train='train', val='val', families=None, M=[32], per_run=6, kmax=6)), open(d / 'manifest.json', 'w'))
    (d / 'weights.pt').write_bytes(b'x')
    monkeypatch.setattr(TA, 'model_files', lambda name: (str(d), str(d / 'manifest.json'), str(d / 'weights.pt')))

def _runs(root):
    for sp in ('train', 'val'):
        r = root / sp / 'F1' / 'run1'; r.mkdir(parents=True)
        json.dump(dict(M=32, family='F1'), open(r / 'meta.json', 'w')); (r / 'passes.npz').write_bytes(b'')

def test_default_data_root_is_the_v3_root(tmp_path, monkeypatch):
    """job 1903680: HOI_DATA empty -> paths.DATA = <bundle>/data -> 0 runs. The default root is now <bundle>/data/<PKG>"""
    _fake_model(tmp_path, monkeypatch); _runs(tmp_path / 'data' / TA.PKG)
    monkeypatch.delenv('HOI_DATA', raising=False); monkeypatch.setattr(paths, 'ROOT', str(tmp_path)); monkeypatch.setattr(paths, 'DATA', str(tmp_path / 'data'))
    assert TA.preflight(['n2_v3'], log=lambda *a: None) == {('n2_v3', 'train'): 0, ('n2_v3', 'val'): 0}   # the old root: empty
    assert TA.data_root() == os.path.abspath(str(tmp_path / 'data' / TA.PKG))
    paths.DATA = TA.data_root()
    assert TA.preflight(['n2_v3'], log=lambda *a: None) == {('n2_v3', 'train'): 1, ('n2_v3', 'val'): 1}
    monkeypatch.setenv('HOI_DATA', str(tmp_path / 'elsewhere')); assert TA.data_root() == os.path.abspath(str(tmp_path / 'elsewhere'))
    assert TA.data_root(str(tmp_path / 'x')) == os.path.abspath(str(tmp_path / 'x'))

def test_zero_records_fail_loudly_before_any_plot(tmp_path, monkeypatch):
    _fake_model(tmp_path, monkeypatch); (tmp_path / 'empty').mkdir(); msgs = []
    rc = TA.run(['n2_v3'], device='cpu', root=str(tmp_path / 'out'), log=msgs.append, data=str(tmp_path / 'empty'))
    assert rc == 2 and any('PREFLIGHT FAILED' in m and 'n2_v3/train' in m for m in msgs)
    assert not (tmp_path / 'out').exists()                                 # nothing plotted / written
