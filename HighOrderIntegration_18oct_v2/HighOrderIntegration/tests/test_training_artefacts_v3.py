"""Synthetic test of ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/training_artefacts.py (vis lane, Deliverable B, v3).
A tiny fake data tree (passes.npz / records.npz / meta.json in data.py's layout, 2 runs per split, M = 32), tiny N_2 / N_3 nets
trained and saved by the package's own train_n2 / train_n3 (so the manifest band_table comes from train.band_table), then
`run` on the CPU: outputs exist, the band-table assert passes, resume skips, an absent model is skipped, a tampered band table
fails with exit code 1 and a diff json, --device cuda without a GPU exits 3.  python tests/test_training_artefacts_v3.py"""
import os, sys, json, glob, types, tempfile, shutil, numpy as np

TMP = tempfile.mkdtemp(prefix='ta_v3_')
os.environ.update(HOI_DATA=os.path.join(TMP, 'data'), HOI_MODELS=os.path.join(TMP, 'models'), HOI_RESULTS=os.path.join(TMP, 'results'), HOI_GIT_HASH='testhash')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from HighOrderIntegration import paths
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.io.naming import run_label, physics_label
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import data as D, train as TR, training_artefacts as TA

N = 32

def fake_run(split, family, kw, Nt, seed):
    rng = np.random.default_rng(seed); eq = splits.make_equation(family, {**kw, 'M': N}); lab = run_label(eq, Nt=Nt)
    d = os.path.join(paths.data_dir(split, family), lab); os.makedirs(d, exist_ok=True); x = (np.arange(N) + 0.5) / N
    P = {k: [] for k in D.PASS_KEYS}
    for s in range(6):
        for k in range(4):
            u = np.sin(2 * np.pi * x + s) + 0.1 * rng.standard_normal(N); dup = 1e-3 * rng.standard_normal(N); q = float(rng.uniform(0.0, 0.9))
            row = dict(t=0.01 * s, k=k, u=u, dup=dup, dup_prev=1e-3 * rng.standard_normal(N), rate=q, delta=dup, corr=np.zeros(N), scale=q * np.abs(dup).max(),
                       bound=1e-6, thr=1e-7, refreshed=0, t_pass=1e-4, h=0.01, t_step=0.01 * s, ustar=u + dup + q * dup * rng.standard_normal(N), un=u - 0.01,
                       kappa=0.1 + 0.05 * rng.random(N), dx=1.0 / N, npass=4, e_prev=1e-6, vel=np.zeros(N), crate_start=0.5, q_in=q)
            for kk in D.PASS_KEYS: P[kk].append(np.asarray(row[kk]))
    np.savez_compressed(os.path.join(d, 'passes.npz'), **{k: np.stack(v) for k, v in P.items()})
    S = []
    for s in range(30):
        a = rng.standard_normal(N) * 10 ** rng.uniform(-8, -5); eb = 0.3 * 0.01 * np.linalg.norm(a)
        S.append(dict(h=0.01, t=0.01 * s, un=np.zeros(N), um=np.zeros(N), uq=np.zeros(N), fn=np.zeros(N), fm=np.zeros(N), fq=np.zeros(N), uP=np.zeros(N), u1=np.zeros(N),
                      alpha=a, e_sharp=eb * 10 ** rng.uniform(-2, 0), e_bound=eb, kappa=0.1 + 0.05 * rng.random(N), upp=np.zeros(N), dx=1.0 / N, ncorr=2, Jf1=1))
    np.savez_compressed(os.path.join(d, 'records.npz'), **{k: np.stack([np.asarray(r[k]) for r in S]) for k in S[0]})
    json.dump(dict(label=lab, split=split, family=family, kwargs={**kw, 'M': N}, M=N, n=N, Nt=Nt, T=eq.T, finished=True, record_fields=dict(kind=family, N=Nt, label=lab)),
              open(os.path.join(d, 'meta.json'), 'w'), default=str)
    return physics_label(eq), eq.T

# ------------------------------------------------------------------------------------------- N_2 nets (agent A, vis lane v2 layout)
N2_FORBIDDEN = ('n2_v3', 'n2_', 'loop1', 'v3', 'v2', 'rHEM3', 'ch0', 'T1hiM', 'q[', 'band', 'dup', 'kappa/max')
CMP = 'compare_n2_v3_vs_n2_v3_loop1'

def _n2_setup():
    """fake F3 runs (2 train, 2 val, 1 val_loop; M = 32) + tiny n2_v3 / n2_v3_loop1 nets trained by the package's train_n2;
    the representative-subset module stubbed with one physics key"""
    kw = next(kw for f, kw, l in splits.settings('train') if f == 'F3'); keys = []
    for split, base in (('train', 0), ('val', 10)):
        for j, Nt in enumerate((40, 80)): keys.append(fake_run(split, 'F3', kw, Nt, base + j))
    fake_run('val_loop', 'F3', kw, 40, 20)                               # in-loop records: val_loop only (train_loop absent -> loud skip)
    stub = types.ModuleType('HighOrderIntegration.benchmark.reference_fields'); stub.subset_physics_keys = lambda sf=None: {keys[0]}
    import HighOrderIntegration.benchmark as B
    if not hasattr(B, 'reference_fields') or not hasattr(getattr(B, 'reference_fields'), 'subset_physics_keys'):
        sys.modules['HighOrderIntegration.benchmark.reference_fields'] = stub; B.reference_fields = stub
    null = open(os.devnull, 'w')
    TR.train_n2('n2_v3', Ms=[N], per_run=6, kmax=6, epochs=3, rate_weight=True, device='cpu', log=null)
    TR.train_n2('n2_v3_loop1', Ms=[N], per_run=6, kmax=6, epochs=3, rate_weight=True, loop=True, device='cpu', log=null)

def _spy(AV):
    """wrap artefact_vis.titled_save: record every figure's texts (titles, axis labels, ticks, legends, suptitle) per path"""
    seen = {}; orig = AV.titled_save
    def spy(fig, path, model, split=None, dpi=110):
        axs = [a for a in fig.axes if a.get_visible()]; r = orig(fig, path, model, split, dpi)
        seen[os.path.normpath(path)] = dict(sup=fig._suptitle.get_text() if fig._suptitle else None, titles=[a.get_title() for a in axs],
                          ylabels=[a.get_ylabel() for a in axs], xlabels=[a.get_xlabel() for a in axs],
                          ticks=[t.get_text() for a in axs for t in a.get_xticklabels() + a.get_yticklabels()],
                          legends=[t.get_text() for a in axs if a.get_legend() for t in a.get_legend().get_texts()])
        return r
    return spy, orig, seen

def _no_code(p, texts):
    from HighOrderIntegration.ml import artefact_vis as AV
    for t in texts:
        AV.check_label(t)
        for bad in N2_FORBIDDEN: assert bad not in t, (p, t, bad)
        assert not any(w in ('F3', 'F4', 'M32') for w in t.replace('$', ' ').replace(',', ' ').split()), (p, t)

def test_n2_artefacts_layout_titles_labels():
    from HighOrderIntegration.ml import artefact_vis as AV
    import matplotlib.image as mpimg, torch
    _n2_setup(); spy, orig, seen = _spy(AV); AV.titled_save = spy; logs = []; log = lambda s: (logs.append(s), print(s))
    try:
        if not torch.cuda.is_available(): assert TA.run(['n2_v3'], device='cuda', log=log) == 3
        assert TA.run(['n2_v3', 'n2_v3_loop1'], device='cpu', dry=True, log=log) == 0
        assert TA.run(['n2_v3', 'n2_v3_loop1', 'n2_absent'], device='cpu', K=4, log=log) == 0
        assert any('n2_absent: ABSENT' in s for s in logs)
        ad = lambda ext, m, *s: os.path.normpath(AV.artefact_dir(ext, m, *s, make=False))
        for m in ('n2_v3', 'n2_v3_loop1'):
            # training curves: history folder, legend, the loss with its formula
            p = os.path.join(ad('png', m, 'history'), 'training_curves.png'); s = seen[p]
            assert s['sup'] == AV.step_title(m) and s['ylabels'] == [TA.LOSS_TEX['N2w']] and s['xlabels'] == ['epoch'], s
            assert s['legends'] == ['training loss', 'validation loss', 'best epoch'], s['legends']; _no_code(p, s['ylabels'] + s['legends'])
            assert os.path.exists(os.path.join(ad('md', m, 'history'), 'captions.md'))
            assert os.path.exists(os.path.join(ad('json', m), 'provenance.json'))
            for split, words in (('train', 'training records'), ('val', 'validation records')):
                sup = AV.step_title(m, split); assert sup.endswith(', ' + words)
                # network inputs: results/validation/png/network_inputs/N2/<split>/<model>__<tag>.png
                di = os.path.normpath(AV.inputs_dir(m, split, make=False))
                assert di.split(os.sep)[-5:] == ['validation', 'png', 'network_inputs', 'N2', split], di
                assert {os.path.splitext(f)[1] for f in os.listdir(di)} == {'.png'}                      # PNG-only folder
                pngs = sorted(glob.glob(os.path.join(di, m + '__*.png'))); assert 1 <= len(pngs) <= 4, pngs
                assert os.path.exists(os.path.join(AV.inputs_md_dir(m, split, make=False), m + '__captions.md'))
                for p in pngs:
                    s = seen[os.path.normpath(p)]
                    assert s['titles'] == [f'channel {j}' for j in range(9)] + ['target'], s['titles']
                    assert s['ylabels'] == list(TA.N2_CHANNEL_TEX) + [TA.N2_TARGET_TEX], s['ylabels']
                    assert set(s['xlabels']) == {TA.X_TEX} and s['sup'] == sup, (s['xlabels'], s['sup'])
                    for lab in s['ylabels']: AV.check_label(lab)
                    _no_code(p, s['titles'] + s['ylabels'] + s['xlabels'] + s['legends'] + s['ticks']); assert mpimg.imread(p).size > 0
                # training artefacts: every PNG through titled_save with the split's suptitle, no code names on canvas
                da = ad('png', m, split); got = sorted(os.path.normpath(p) for p in glob.glob(os.path.join(da, '*.png')))
                assert {os.path.splitext(f)[1] for f in os.listdir(da)} == {'.png'}
                for f in ('channel_histograms.png', 'target_histogram.png', 'relL2_histogram.png', 'relL2_vs_q.png', 'relL2_by_family.png',
                          'relL2_by_M.png', 'explained_variance_M_by_band.png'):
                    assert os.path.join(da, f) in got, (f, got)
                assert any(os.path.basename(p).startswith('pred_vs_true__') for p in got)
                assert not any(os.path.basename(p).startswith('inputs_') or (os.path.basename(p).startswith('target_') and os.path.basename(p) != 'target_histogram.png') for p in got), got         # replaced by network_inputs
                for p in got:
                    s = seen[p]; assert s['sup'] == sup, (p, s['sup']); assert mpimg.imread(p).size > 0
                    _no_code(p, s['titles'] + s['ylabels'] + s['xlabels'] + s['legends'] + s['ticks'])
                pv = seen[[p for p in got if os.path.basename(p).startswith('pred_vs_true__')][0]]
                assert pv['legends'] == [r'true $y$', r'prediction $\hat y$'], pv['legends']
                ch = seen[os.path.join(da, 'channel_histograms.png')]
                assert ch['titles'] == [f'channel {j}' for j in range(9)] and ch['xlabels'] == list(TA.N2_CHANNEL_TEX), ch
                ev = seen[os.path.join(da, 'explained_variance_M_by_band.png')]
                assert ev['legends'] == [AV.EV_UNCENTRED, AV.EV_CENTRED] and TA.band_tex(2) in ev['ticks'] and r'$M = 32$' in ev['titles'], ev
                assert AV.family_words('F3', short=True) in seen[os.path.join(da, 'relL2_by_family.png')]['ticks']
                assert r'$M = 32$' in seen[os.path.join(da, 'relL2_by_M.png')]['ticks']
                hdr = open(os.path.join(ad('csv', m, split), 'metrics.csv')).readline().strip()
                assert hdr.endswith('explained_variance,explained_variance_centred'), hdr
                assert os.path.exists(os.path.join(ad('md', m, split), 'captions.md')) and os.path.exists(os.path.join(ad('json', m, split), 'done.json'))
                assert os.path.exists(os.path.join(ad('json', m, split), 'band_table_centred.json'))
        rv = json.load(open(os.path.join(ad('json', 'n2_v3', 'val'), 'result.json')))
        assert rv['band_assert'] == 'pass' and rv['n_match'] and rv['val_loss_rel_diff'] < 1e-4, rv
        assert json.load(open(os.path.join(ad('json', 'n2_v3', 'train'), 'result.json')))['consts_match']
        rl = json.load(open(os.path.join(ad('json', 'n2_v3_loop1', 'val'), 'result.json'))); assert rl['band_assert'] == 'pass' and rl['n_records'] == 18, rl
        # offline vs in-loop comparison: training_artefacts/compare_n2_v3_vs_n2_v3_loop1/<population>/
        for pop in ('val', 'val_loop', 'train'):
            c = open(os.path.join(ad('csv', CMP, pop), 'compare.csv')).read().splitlines()
            assert c[0] == 'population,model,M,band,n,ev,relL2_med,relL2_p90,ev_centred' and {l.split(',')[1] for l in c[1:]} == {'n2_v3', 'n2_v3_loop1'}, c[:3]
            p = os.path.join(ad('png', CMP, pop), 'explained_variance_compare.png'); s = seen[p]
            assert s['sup'] == AV.step_title(CMP, pop) and 'trained offline vs trained in the loop' in s['sup'], s['sup']
            assert s['legends'] == ['trained offline', 'trained in the loop'] * 2, s['legends']
            assert s['ylabels'][0].endswith(AV.EV_UNCENTRED) and s['ylabels'][1].endswith(AV.EV_CENTRED), s['ylabels']
            _no_code(p, s['titles'] + s['ylabels'] + s['xlabels'] + s['legends'] + s['ticks'])
        assert any('train_loop: NO RECORDS' in s for s in logs)
        logs.clear(); assert TA.run(['n2_v3'], device='cpu', log=log) == 0 and sum('-> skip' in s for s in logs) == 2   # resume
        mp = os.path.join(os.environ['HOI_MODELS'], 'n2_v3', 'manifest.json'); mm = json.load(open(mp))
        k0 = next(iter(mm['band_table']['all'])); mm['band_table']['all'][k0][0] = (mm['band_table']['all'][k0][0] or 0) + 0.5; json.dump(mm, open(mp, 'w'))
        assert TA.run(['n2_v3'], device='cpu', force=True, log=log) == 1 and os.path.exists(os.path.join(ad('json', 'n2_v3', 'val'), 'band_table_diff.json'))
    finally:
        AV.titled_save = orig


# ------------------------------------------------------------------------------------------- N_3 estimator figures (agent B)
N3_SUP = 'Step 3: ML error estimate, with the ML increment correction (Step 2)'
N3_FORBIDDEN = ('n3_v3', 'n3_', 'estimator3', 'v3', 'v2', 'rHEM3', 'ch0', 'T1hiM', 'loop1', 'q[')

def _n3_setup():
    """fake F3 runs (2 train, 2 val, M = 32, step records with t) + a tiny n3_v3 net trained by the package's train_n3"""
    kw = next(kw for f, kw, l in splits.settings('train') if f == 'F3'); keys = []
    for split, base in (('train', 0), ('val', 10)):
        for j, Nt in enumerate((40, 80)): keys.append(fake_run(split, 'F3', kw, Nt, base + j))
    TR.train_n3('n3_v3', Ms=[N], per_run=40, epochs=3, device='cpu', log=open(os.devnull, 'w'))
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as Mo
    d, mp, wp = TA.model_files('n3_v3'); net, _ = Mo.load_net(d); meta = json.load(open(mp))
    return net, meta, {(ph, round(float(T), 9)) for ph, T in keys}

def _n3_spy(AV):
    """wrap artefact_vis.titled_save: record every figure's texts (titles, axis labels, ticks, legends, suptitle) per path"""
    seen = {}; orig = AV.titled_save
    def spy(fig, path, model, split=None, dpi=110):
        r = orig(fig, path, model, split, dpi); axs = [a for a in fig.axes if a.get_visible()]
        seen[path] = dict(sup=fig._suptitle.get_text() if fig._suptitle else None, titles=[a.get_title() for a in axs],
                          ylabels=[a.get_ylabel() for a in axs], xlabels=[a.get_xlabel() for a in axs],
                          ticks=[t.get_text() for a in axs for t in a.get_xticklabels() + a.get_yticklabels()],
                          legends=[t.get_text() for a in axs if a.get_legend() for t in a.get_legend().get_texts()])
        return r
    return spy, orig, seen

def test_n3_network_inputs_and_artefacts():
    from HighOrderIntegration.ml import artefact_vis as AV
    import matplotlib.image as mpimg
    net, meta, keys = _n3_setup(); spy, orig, seen = _n3_spy(AV); AV.titled_save = spy; logs = []
    try:
        top = None
        for split, words in (('train', 'training records'), ('val', 'validation records')):
            res, cap, top = TA.run_n3_split('n3_v3', meta, net, split, 'cpu', 4, keys, None, logs.append, top)
            assert res['n_records'] > 0 and res['n_match'], res
            # network inputs: layout, one PNG per sampled run, 'channel #' + 'target' titles, exact ylabels, t axis, suptitle
            di = AV.inputs_dir('n3_v3', split)
            assert os.path.normpath(di).split(os.sep)[-5:] == ['validation', 'png', 'network_inputs', 'estimator', split], di
            pngs = sorted(glob.glob(os.path.join(di, 'n3_v3__*.png'))); assert pngs and len(pngs) == len(res['network_inputs']) <= 4, (pngs, res)
            assert {os.path.splitext(f)[1] for f in os.listdir(di)} == {'.png'}                      # PNG-only folder
            assert os.path.exists(os.path.join(AV.inputs_md_dir('n3_v3', split), 'n3_v3_captions.md'))
            for p in pngs:
                s = seen[p]; assert s['titles'] == [f'channel {j}' for j in range(9)] + ['target'], s['titles']
                assert s['ylabels'] == list(TA.N3_YLABELS) + [TA.N3_TARGET], s['ylabels']
                for lab in s['ylabels']: AV.check_label(lab)
                assert set(s['xlabels']) == {r'$t$'}, s['xlabels']                                    # fake records carry t
                assert s['sup'] == N3_SUP + ', ' + words, s['sup']
                assert mpimg.imread(p).size > 0
            # training artefacts: layout + every PNG through titled_save with the suptitle; no code names on canvas
            da = AV.artefact_dir('png', 'n3_v3', split)
            got = sorted(glob.glob(os.path.join(da, '*.png')))
            for f in ('pred_vs_true.png', 'residual_hist.png', 'abs_error_by_family.png', 'abs_error_by_M.png', 'features_hist_all.png',
                      'features_pairs_all.png', 'target_hist_all.png', 'features_hist_family_F3.png', 'features_hist_M32.png'):
                assert os.path.join(da, f) in got, (f, got)
            assert os.path.exists(os.path.join(AV.artefact_dir('csv', 'n3_v3', split), 'metrics.csv'))
            hdr = open(os.path.join(AV.artefact_dir('csv', 'n3_v3', split), 'metrics.csv')).readline().strip()
            assert hdr.endswith('ev_centred,ev_uncentred'), hdr
            for p in got + pngs:
                s = seen[p]; assert s['sup'] == N3_SUP + ', ' + words, (p, s['sup']); assert mpimg.imread(p).size > 0
                for t in s['titles'] + s['ylabels'] + s['xlabels'] + s['legends'] + s['ticks']:
                    AV.check_label(t)
                    for bad in N3_FORBIDDEN: assert bad not in t, (p, t, bad)
                    assert not any(w == 'F3' for w in t.replace('$', ' ').split()), (p, t)
            pv = seen[os.path.join(da, 'pred_vs_true.png')]; assert len(pv['legends']) == 2, pv['legends']
            fam = seen[os.path.join(da, 'abs_error_by_family.png')]['ticks']; assert AV.family_words('F3', short=True) in fam, fam
            assert r'$M = 32$' in seen[os.path.join(da, 'abs_error_by_M.png')]['ticks']
        # no subset -> loud fallback, still figures
        logs.clear(); res, _, _ = TA.run_n3_split('n3_v3', meta, net, 'val', 'cpu', 2, None, None, logs.append, top)
        assert any('no subset' in s for s in logs) and 1 <= len(res['network_inputs']) <= 2, (logs, res)
    finally:
        AV.titled_save = orig

def main():
    test_n2_artefacts_layout_titles_labels(); print('PASS N_2 artefacts')
    if 'test_n3_network_inputs_and_artefacts' in globals(): test_n3_network_inputs_and_artefacts(); print('PASS N_3 artefacts')
    shutil.rmtree(TMP, ignore_errors=True); print('ALL PASS')

if __name__ == '__main__':
    main()
