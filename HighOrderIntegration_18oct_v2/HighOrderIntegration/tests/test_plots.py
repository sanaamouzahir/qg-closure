"""ml/validation/plots.py on tiny synthetic inputs: training curves (per model + overlay), the per-cell evaluation figures
and markdown table (no pooled value: every cell is a row), the D.5 acceptance picture with and without the one-ulp control;
non-finite values are dropped and counted, an all-non-finite input raises."""
import os, csv, json, tempfile, subprocess, sys, numpy as np
from HighOrderIntegration.ml.validation import plots

def _model(d, name, kind, n=12, best=5, bad=False):
    m = os.path.join(d, name); os.makedirs(m)
    tr = list(np.geomspace(1.0, 1e-3, n)); va = [v * 1.3 for v in tr]
    if bad: va[3] = float('nan')
    with open(os.path.join(m, 'history.json'), 'w') as fh: json.dump(dict(train_val_mse=[[a, b] for a, b in zip(tr, va)]), fh)
    with open(os.path.join(m, 'manifest.json'), 'w') as fh: json.dump(dict(name=name, kind=kind, best_epoch=best), fh)
    return m

def P(root, stage, name, stem, ext): return os.path.join(root, stage, ext, name, f'{stem}.{ext}')      # R7 layout
def _files(root, stage, name, stem): return all(os.path.exists(P(root, stage, name, stem, e)) for e in ('png', 'pdf', 'csv', 'txt'))

def test_curves_per_model_and_overlay():
    with tempfile.TemporaryDirectory() as d:
        a = _model(d, 'est_v2', 'estimator'); b = _model(d, 'est_abl', 'estimator', bad=True); c = _model(d, 'pred_v2', 'predictor3')
        root = os.path.join(d, 'fig'); outs = plots.curves([a, b, c], root=root)
        assert len(outs) == 4                                              # 3 single + 1 overlay (estimator kind only)
        for nm in ('est_v2', 'est_abl', 'pred_v2'): assert _files(root, 'training', nm, 'curves')
        assert _files(root, 'training', 'overlay_estimator', 'curves_overlay')
        cap = open(P(root, 'training', 'est_abl', 'curves', 'txt'), encoding='utf-8').read()
        assert '1 non-finite' in cap and 'e* = 5' in cap
        rows = list(csv.DictReader(open(P(root, 'training', 'est_abl', 'curves', 'csv'))))
        assert len(rows) == 12 + 11                                       # the nan epoch is not a row

def test_curves_skips_missing_history_and_raises_on_none():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'nohist'))
        try: plots.curves([os.path.join(d, 'nohist')], root=d); raise AssertionError('should raise')
        except ValueError: pass

def test_curves_all_nonfinite_raises():
    with tempfile.TemporaryDirectory() as d:
        m = os.path.join(d, 'x'); os.makedirs(m)
        json.dump(dict(train_val_mse=[[float('nan'), float('inf')]] * 3), open(os.path.join(m, 'history.json'), 'w'))
        try: plots.curves([m], root=d); raise AssertionError('should raise')
        except ValueError: pass

def _eval_csv(path, models=('estimator3_v2', 'estimator3_jaxlegacy')):
    rows = []
    for m in models:
        for fam in ('F1', 'F3'):
            for M in (128, 512):
                for Nt in (4, 8, 16, 32):
                    rows.append(dict(split='val', kind='estimator', model=m, family=fam, M=M, Nt=Nt, rms_log=0.05 * Nt ** 0.1, max_log=0.3,
                                     count=10, skipped=0))
                    rows.append(dict(split='val', kind='predictor', model=m.replace('estimator', 'predictor'), family=fam, M=M, Nt=Nt,
                                     med_ratio=0.4, max_ratio=2.0 if Nt != 8 else 'nan', med_quintic_ratio=1.5, count=10, skipped=1))
    rows.append(dict(split='val', kind='estimator', model=models[0], family='F1', M=1024, Nt=64, rms_log=0.1, max_log=0.2, count=3, skipped=0))  # isolated point
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
    return rows

def test_eval_figures_and_full_table():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'ev.csv'); rows = _eval_csv(f); root = os.path.join(d, 'fig')
        outs = plots.evaluation([f], name='ev', root=root)
        assert len(outs) == 3                                              # F1, F3 figures + table
        for fam in ('F1', 'F3'): assert _files(root, 'validation', 'ev', f'eval_val_{fam}')
        tab = open(P(root, 'validation', 'ev', 'table', 'md'), encoding='utf-8').read()
        n_rows = sum(1 for ln in tab.splitlines() if ln.startswith('| val |'))
        assert n_rows == len(rows)                                         # every cell is a row, nothing pooled
        assert 'nan' in tab
        cap = open(P(root, 'validation', 'ev', 'eval_val_F1', 'txt'), encoding='utf-8').read()
        assert 'without a finite value' in cap and 'nothing is pooled' in cap
        c = list(csv.DictReader(open(P(root, 'validation', 'ev', 'eval_val_F1', 'csv'))))
        assert any(r['M'] == '1024' for r in c)

def test_eval_legacy_ratio_csv_falls_back_to_ratio_panels():
    """a CSV written before R16 (no tolq_* column) still plots, with the ratio panels, and the caption says so"""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'ev.csv'); _eval_csv(f); root = os.path.join(d, 'fig'); plots.evaluation([f], name='ev', root=root)
        cap = open(P(root, 'validation', 'ev', 'eval_val_F1', 'txt'), encoding='utf-8').read(); assert 'written before R16' in cap
        c = list(csv.DictReader(open(P(root, 'validation', 'ev', 'eval_val_F1', 'csv')))); assert {r['metric'] for r in c} >= {'med_ratio', 'max_ratio'}

def test_eval_adopted_metric_panels_and_dropped_models():
    """R16: predictor panels draw q = |u_ML - u_1| / (0.1 e_prev) (median, p95, fraction < 1 on a linear axis, max later and
    start-up); rows of the 'clean' 18 Oct nets are dropped from figures and table, and counted"""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'ev.csv'); rows = []
        for m in ('predictor3_v2', 'predictor3_small_h3_clean'):
            for M in (128, 512):
                for Nt in (8, 16, 32):
                    rows.append(dict(split='val', kind='predictor', model=m, family='F2', M=M, Nt=Nt, med_ratio=2.0, max_ratio=5.0, med_quintic_ratio=4.0,
                                     count=10, skipped=0, tolq_n=8, tolq_med=300.0, tolq_p95=900.0, tolq_frac_lt1=0.0 if Nt < 32 else 0.25,
                                     tolq_max_start=2e3, tolq_max_later=1e3, tolq_n_start=2, tolq_n_later=6, tolq_n_no_eprev=1, tolq_n_excl_00=1,
                                     rat_tolq_med=150.0, rat_tolq_frac_lt1=0.0))
        with open(f, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        root = os.path.join(d, 'fig'); plots.evaluation([f], name='ev', root=root)
        c = list(csv.DictReader(open(P(root, 'validation', 'ev', 'eval_val_F2', 'csv'))))
        assert {r['metric'] for r in c} == {'tolq_med', 'tolq_p95', 'tolq_frac_lt1', 'tolq_max_later', 'tolq_max_start'}
        assert {r['model'] for r in c} == {'predictor3_v2'}
        assert sum(1 for r in c if r['metric'] == 'tolq_frac_lt1' and float(r['value']) == 0.0) == 4      # zeros kept (linear axis)
        cap = open(P(root, 'validation', 'ev', 'eval_val_F2', 'txt'), encoding='utf-8').read()
        assert '0.1 e_prev' in cap and "{'predictor3_small_h3_clean': 6}" in cap
        tab = open(P(root, 'validation', 'ev', 'table', 'md'), encoding='utf-8').read()
        assert sum(1 for ln in tab.splitlines() if ln.startswith('| val |')) == 6 and 'tolq_max_start' in tab and 'small_h3_clean' not in tab.split('Dropped')[0]

def test_eval_estimator_only_csv():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'e.csv')
        with open(f, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['split', 'kind', 'model', 'family', 'M', 'Nt', 'rms_log', 'max_log', 'count', 'skipped'])
            for Nt in (4, 8): w.writerow(['T1', 'estimator', 'e', 'F2', 256, Nt, 0.1, 0.4, 5, 0])
        outs = plots.evaluation([f], root=d); assert len(outs) == 2 and os.path.normpath(outs[0]) == os.path.normpath(P(d, 'testing', 'e', 'eval_T1_F2', 'png'))
        assert os.path.exists(P(d, 'testing', 'e', 'table', 'md'))

def _fixed_epoch_csv(path, n=10, ctrl=False, zero_first=True):
    """ctrl=True: the trainer's exact format (acceptance_jax.fixed_epoch, commit e9aba3bd); ctrl=False: the pre-R1 format"""
    e = np.arange(n); tr = np.geomspace(1.0, 1e-2, n); va = tr * 1.2; g = np.geomspace(1e-16, 1e-8, n)
    with open(path, 'w') as fh:
        if ctrl:
            fh.write('epoch,numpy_train,jax_train,numpy_val,jax_val,ctrl_train,ctrl_val,rel_gap_train,rel_gap_val,ctrl_gap_train,ctrl_gap_val\n')
            for k in e:
                fh.write(','.join([str(k)] + [f'{x:.17e}' for x in (tr[k], tr[k] * (1 + g[k]), va[k], va[k] * (1 + g[k]), tr[k] * (1 + 3 * g[k]),
                                                                  va[k] * (1 + 5 * g[k]), g[k], g[k], 3 * g[k], 5 * g[k])]) + '\n')
            return
        fh.write('epoch,numpy_train,jax_train,rel_train,numpy_val,jax_val,rel_val\n')
        for k in e:
            rt = 0.0 if (zero_first and k == 0) else g[k]
            fh.write(','.join(f'{x:.17e}' for x in (k, tr[k], tr[k] * (1 + rt), rt, va[k], va[k] * (1 + g[k]), g[k])) + '\n')

def _series_epochs(path):
    s = {}
    for r in csv.DictReader(open(path)): s.setdefault(r['series'], []).append(int(r['epoch']))
    return s

def test_accept_onset_bound_and_control():
    with tempfile.TemporaryDirectory() as d:
        _fixed_epoch_csv(os.path.join(d, 'D5_fixed_epoch_est.csv')); _fixed_epoch_csv(os.path.join(d, 'D5_fixed_epoch_pred.csv'), ctrl=True)
        json.dump(dict(nets=dict(est=dict(curve_rule=dict(onset_epoch=None)), pred=dict(tol=1e-12, curve_rule=dict(onset_epoch=4, tol=1e-12, ratio=10.0)))), open(os.path.join(d, 'D5_fixed_epoch.json'), 'w'))
        lk = os.path.join(d, 'lock.json')
        json.dump(dict(epochs=[dict(ep=k, val_np=1.0, val_jax=1.0 + 1e-15 * 10 ** k, val_ctrl=1.0 + 5e-15 * 10 ** k) for k in range(5)], steps=[]), open(lk, 'w'))
        root = os.path.join(d, 'fig'); outs = plots.accept(d, [lk], root=root)
        assert len(outs) == 2
        ce = open(P(root, 'training', 'D5_acceptance', 'accept_est', 'txt'), encoding='utf-8').read()
        cp = open(P(root, 'training', 'D5_acceptance', 'accept_pred', 'txt'), encoding='utf-8').read()
        assert 'no control column' in ce and '1 zero' in ce and 'never exceeded' in ce and 'rule default 1e-12' in ce
        assert 'CONTROL gap' in cp and 'up to the onset epoch 4' in cp and 'max(10 x the control gap, 1e-12)' in cp and 'lockstep' in cp
        s = _series_epochs(P(root, 'training', 'D5_acceptance', 'accept_pred', 'csv'))
        assert {'ctrl_gap_train', 'ctrl_gap_val', 'lockstep_rel_jax_ctrl', 'lockstep_rel_np_jax'} <= set(s)
        assert max(s['bound_pre_onset']) == 3 and min(s['bound_ctrl_gap_val']) == 4 and min(s['bound_ctrl_gap_train']) == 4
        rows = [r for r in csv.DictReader(open(P(root, 'training', 'D5_acceptance', 'accept_pred', 'csv'))) if r['series'] == 'bound_ctrl_gap_val']
        g = np.geomspace(1e-16, 1e-8, 10)
        assert all(abs(float(r['value']) - 50 * g[int(r['epoch'])]) <= 1e-12 * 50 * g[int(r['epoch'])] for r in rows)   # 10 x (5 g)
        assert 'bound_pre_onset' in _series_epochs(P(root, 'training', 'D5_acceptance', 'accept_est', 'csv'))
        assert max(_series_epochs(P(root, 'training', 'D5_acceptance', 'accept_est', 'csv'))['bound_pre_onset']) == 9   # whole run

def test_accept_tolerant_columns_and_missing():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'D5_fixed_epoch_est.csv'), 'w') as fh:     # no rel_* columns: recomputed from the curves
            fh.write('Epoch,NUMPY_TRAIN,jax_train,numpy_val,jax_val\n0,1.0,1.0000001,2.0,2.0000002\n1,0.5,0.5000001,1.0,1.0000003\n')
        outs = plots.accept(d, root=d); assert len(outs) == 1
        series = {r['series'] for r in csv.DictReader(open(P(d, 'training', 'D5_acceptance', 'accept_est', 'csv')))}
        assert {'rel_train', 'rel_val'} <= series
    with tempfile.TemporaryDirectory() as d:
        try: plots.accept(d, root=d); raise AssertionError('should raise')
        except FileNotFoundError: pass

def test_cli_curves_under_hoi_root():
    with tempfile.TemporaryDirectory() as d:
        m = _model(d, 'cli_net', 'estimator'); env = dict(os.environ, HOI_ROOT=d); env.pop('HOI_RESULTS', None)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        r = subprocess.run([sys.executable, '-m', 'HighOrderIntegration.ml.validation.plots', 'curves', m], cwd=here, env=env, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr
        assert _files(os.path.join(d, 'results'), 'training', 'cli_net', 'curves')

def test_stage_of_split_and_mixed_eval_tables():
    assert plots.stage_of_split('val') == 'validation' and plots.stage_of_split('legacy_val_clean,legacy_burgers_val') == 'validation'
    assert plots.stage_of_split('T1') == 'testing' and plots.stage_of_split('train') == 'training'
    try: plots.stage_of_split('val,T1'); raise AssertionError('should raise')
    except ValueError: pass
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'm.csv')
        with open(f, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['split', 'kind', 'model', 'family', 'M', 'Nt', 'rms_log', 'max_log', 'count', 'skipped'])
            for sp in ('val', 'T2'): w.writerow([sp, 'estimator', 'e', 'F1', 128, 4, 0.1, 0.4, 5, 0]); w.writerow([sp, 'estimator', 'e', 'F1', 128, 8, 0.1, 0.4, 5, 0])
        plots.evaluation([f], name='mix', root=d)
        tv = open(P(d, 'validation', 'mix', 'table', 'md'), encoding='utf-8').read(); tt = open(P(d, 'testing', 'mix', 'table', 'md'), encoding='utf-8').read()
        assert '| val |' in tv and '| T2 |' not in tv and '| T2 |' in tt and '| val |' not in tt
        assert _files(d, 'validation', 'mix', 'eval_val_F1') and _files(d, 'testing', 'mix', 'eval_T2_F1')
        for ext in ('png', 'pdf', 'csv', 'txt', 'md'):                   # nothing mixed: every type folder holds one extension
            for st in ('validation', 'testing'):
                for root_, _, fs in os.walk(os.path.join(d, st, ext)):
                    assert all(x.endswith('.' + ext) for x in fs), (root_, fs)

def test_accept_reads_r7_location():
    with tempfile.TemporaryDirectory() as d:
        saved = plots.paths.RESULTS; plots.paths.RESULTS = d
        try:
            cd = os.path.join(d, 'training', 'csv', 'D5'); jd = os.path.join(d, 'training', 'json', 'D5'); os.makedirs(cd); os.makedirs(jd)
            _fixed_epoch_csv(os.path.join(cd, 'D5_fixed_epoch_pred.csv'), ctrl=True)
            json.dump(dict(nets=dict(pred=dict(curve_rule=dict(onset_epoch=2, tol=1e-12, ratio=10.0)))), open(os.path.join(jd, 'D5_fixed_epoch.json'), 'w'))
            outs = plots.accept(None, root=d); assert len(outs) == 1
            assert 'up to the onset epoch 2' in open(P(d, 'training', 'D5_acceptance', 'accept_pred', 'txt'), encoding='utf-8').read()
        finally: plots.paths.RESULTS = saved
