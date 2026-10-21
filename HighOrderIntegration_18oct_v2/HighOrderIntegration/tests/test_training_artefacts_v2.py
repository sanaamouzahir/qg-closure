"""synthetic test of ml/Step1_NNpred_Step2_NoML_Step3_NNest/training_artefacts.py (vis lane, Deliverable B v2 half):
a tiny fake data tree in the v2 datasets layout (2 runs per split, io/records.write_records), tiny random nets saved in the
package's own pickle format (models.Net.save), manifests whose subsample / val metrics come from the same data; run; assert
outputs, the manifest checks, the selection identity, resume markers and dry-run."""
import os, sys, json, types, shutil, tempfile, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from HighOrderIntegration import paths
from HighOrderIntegration.ml.training import datasets
from HighOrderIntegration.ml.training.train_predictor import build as pbuild
from HighOrderIntegration.ml.training.train_estimator import build as ebuild
from HighOrderIntegration.ml.models import Net, Conv1dP, Dense
from HighOrderIntegration.io.records import write_records
from HighOrderIntegration.io.naming import parse_label

H = 0.01
RUNS = {'train': [('F1', 'F1_heater_S50_tau0.05_w0.4_kappa1T3_diff2_arith_Lexact__N16_Nt8_t0.3', 16, 8, 1),
                  ('F2', 'F2_hotspot_A3_w0.4_kappa1T3_diff2_arith_Lexact__N32_Nt16_t0.1', 32, 16, 2)],
        'val':   [('F1', 'F1_heater_S60_tau0.05_w0.4_kappa1T3_diff2_arith_Lexact__N16_Nt8_t0.3', 16, 8, 3),
                  ('F2', 'F2_hotspot_A4_w0.4_kappa1T3_diff2_arith_Lexact__N32_Nt16_t0.1', 32, 16, 4)]}

def _rec(j, n, rng):
    un = 1.0 + 0.1 * rng.standard_normal(n); um = un - 0.01 * rng.standard_normal(n); uq = um - 0.01 * rng.standard_normal(n)
    return dict(h=H, t=j * H, un=un, um=um, uq=uq, fn=0.1 * rng.standard_normal(n), fm=0.1 * rng.standard_normal(n), fq=0.1 * rng.standard_normal(n),
                uP=un + 0.004 * rng.standard_normal(n), u1=un + 0.003 * rng.standard_normal(n), alpha=rng.standard_normal(n),
                e_sharp=1e-5 * (1 + rng.random()), e_bound=3e-5, kappa=1.0 + 0.1 * rng.random(n), upp=rng.standard_normal(n), dx=2 * np.pi / n, ncorr=0)

def _data(tmp):
    roots = {}
    for sp, runs in RUNS.items():
        root = os.path.join(tmp, f'data_{sp}'); roots[sp] = root; paths.DATA = root
        for fam, lab, n, Nt, seed in runs:
            rng = np.random.default_rng(seed); recs = [_rec(j, n, rng) for j in range(6)]
            write_records(os.path.join(paths.data_dir(sp, fam), lab), recs, dict(label=lab, split=sp, family=fam, M=n, Nt=Nt, finished=True, nrecords=len(recs),
                          kwargs={}, record_fields=dict(kind=fam, N=Nt, label=lab)))
    return roots

def _collect(sp, root, K=None):
    paths.DATA = root; st, info, bal = datasets.load_for_training(sp, None, K, 0, 'redistribute', role='train' if sp == 'train' else 'val')
    return list(st), info, bal

def _nets_and_manifests(roots):
    rng = np.random.default_rng(7)
    pn = Net([Conv1dP(10, 4, 3, rng), Conv1dP(4, 4, 3, rng), Conv1dP(4, 1, 3, rng, act='none')])
    en = Net([Dense(9, 16, rng), Dense(16, 16, rng), Dense(16, 1, rng, act='none')])
    tr, tinfo, tbal = _collect('train', roots['train'], K=7)
    va, vinfo, _ = _collect('val', roots['val'])
    Xt, _ = ebuild(tr, ewom=0.3); mu, sd = Xt.mean(0), Xt.std(0) + 1e-12
    for name, net, meta in (('predictor3_v2', pn, dict(macs_per_point=pn.macs_per_point(), arch='small', version=3, channels=list(range(10)))),
                            ('estimator3_v2', en, dict(mu=mu, sd=sd, macs=en.macs(), arch='9-16-16-1 tanh'))):
        os.makedirs(os.path.dirname(paths.model_path(name)), exist_ok=True); net.save(paths.model_path(name), meta=meta)
    sub = dict(max_records=7, policy='redistribute', seed=0, n_available=tinfo['n_available'], n_selected=tinfo['n_selected'], n_buckets=tinfo['n_buckets'])
    X, Y = pbuild(va); per_n = {}
    for x, y in zip(X, Y):
        p = pn.forward(x[None])[0]; q = per_n.setdefault(str(y.shape[1]), [0.0, 0]); q[0] += float(np.sum((p - y) ** 2)); q[1] += y.size
    mse = {k: v[0] / v[1] for k, v in per_n.items()}
    pm = dict(name='predictor3_v2', kind='predictor3', size='small', n_train=7, n_val=len(X), subsample=sub, balance=tbal, val_mse_per_n=mse,
              val_residual_rms=float(np.sqrt(np.mean(list(mse.values())))), best_epoch=3, epochs_run=5)
    Xv, Yv = ebuild(va, ewom=0.3); out = en.forward((Xv - mu) / sd)
    em = dict(name='estimator3_v2', kind='estimator', n_train=7, n_val=len(Xv), subsample=sub, balance=tbal, val_rms_log=float(np.sqrt(np.mean((out - Yv) ** 2))),
              val_max_log=float(np.abs(out - Yv).max()), val_rms_log_clipped=float(np.sqrt(np.mean((np.minimum(out, 0.0) - Yv) ** 2))), best_epoch=2, epochs_run=4)
    for name, m in (('predictor3_v2', pm), ('estimator3_v2', em)):
        with open(os.path.join(os.path.dirname(paths.model_path(name)), 'manifest.json'), 'w') as fh: json.dump(m, fh)

def _stub_subset():
    """the subset = the physics of the first train run only (patched on the real module, or a stub module when absent);
    returns a restore callable"""
    d = parse_label(RUNS['train'][0][1]); f = lambda settings_file=None: {(d['physics'], float(d['t']))}
    try:
        from HighOrderIntegration.benchmark import reference_fields as RF
        old = RF.subset_physics_keys; RF.subset_physics_keys = f
        def restore(): RF.subset_physics_keys = old
        return restore
    except ImportError: pass
    import HighOrderIntegration.benchmark as B
    m = types.ModuleType('HighOrderIntegration.benchmark.reference_fields'); m.subset_physics_keys = f
    sys.modules[m.__name__] = m; B.reference_fields = m
    def restore(): sys.modules.pop(m.__name__, None)
    return restore

def test_training_artefacts_v2():
    from HighOrderIntegration.ml.Step1_NNpred_Step2_NoML_Step3_NNest import training_artefacts as TA
    tmp = tempfile.mkdtemp(prefix='hoi_ta2_'); old = (paths.DATA, paths.MODELS, os.environ.get('HOI_RESULTS'))
    restore = _stub_subset(); stubbed = True
    try:
        paths.MODELS = os.path.join(tmp, 'models'); os.environ['HOI_RESULTS'] = os.path.join(tmp, 'results')
        roots = _data(tmp); _nets_and_manifests(roots)
        kw = dict(data_train=roots['train'], data_val=roots['val'], device='cuda')
        assert TA.run(dry_run=True, **kw) == 0
        assert TA.run(strict=True, **kw) == 0
        base = os.path.join(tmp, 'results', 'validation')
        for name in TA.MODELS_DEFAULT:
            for sp in TA.SPLITS:
                c = json.load(open(os.path.join(base, 'json', TA.SCHEME_PKG, 'training_artefacts', name, sp, 'check.json')))
                if sp == 'val': assert c['ok'], c
                else: assert c['selection']['selection_identical'], c['selection']
                assert os.path.getsize(os.path.join(base, 'csv', TA.SCHEME_PKG, 'training_artefacts', name, sp, 'metrics_by_family_M.csv')) > 0
                assert os.path.isfile(os.path.join(base, 'md', TA.SCHEME_PKG, 'training_artefacts', name, sp, 'captions.md'))
                pngs = os.listdir(os.path.join(base, 'png', TA.SCHEME_PKG, 'training_artefacts', name, sp)); assert pngs and all(f.endswith('.png') for f in pngs)
                if name.startswith('predictor'): assert {'inputs_profiles.png', 'pred_vs_true_profiles.png', 'explained_variance_per_M.png'} <= set(pngs)
                else: assert {'pred_vs_true__all.png', 'features_pairs__all.png', 'residual_hist__family-F1.png'} <= set(pngs)
            p = json.load(open(os.path.join(base, 'json', TA.SCHEME_PKG, 'training_artefacts', name, 'provenance.json')))
            assert p['sha256']['weights'] and 'GPU not used' in p['forward']
            assert 'skipped' in open(os.path.join(base, 'md', TA.SCHEME_PKG, 'training_artefacts', name, 'curves', 'training_curves.md')).read()
        cap = open(os.path.join(base, 'md', TA.SCHEME_PKG, 'training_artefacts', 'predictor3_v2', 'train', 'captions.md')).read()
        if stubbed: assert 'representative subset' in cap and 'F1_heater_S50' in cap and 'F2_hotspot' not in cap.split('inputs_profiles.png')[1].split('targets_profiles')[0]
        vcap = open(os.path.join(base, 'md', TA.SCHEME_PKG, 'training_artefacts', 'predictor3_v2', 'val', 'captions.md')).read()
        if stubbed: assert 'FULL pool' in vcap          # val has no subset record -> loud fallback
        assert TA.run(**kw) == 0                       # resume: done markers -> skipped
        # a wrong manifest metric is reported (not fatal), --strict exits 1
        mp = os.path.join(paths.MODELS, 'estimator3_v2', 'manifest.json'); m = json.load(open(mp)); m['val_rms_log'] += 1e-3; json.dump(m, open(mp, 'w'))
        assert TA.run(models=('estimator3_v2',), force=True, **kw) == 0
        assert TA.run(models=('estimator3_v2',), force=True, strict=True, **kw) == 1
    finally:
        paths.DATA, paths.MODELS = old[0], old[1]
        if old[2] is None: os.environ.pop('HOI_RESULTS', None)
        else: os.environ['HOI_RESULTS'] = old[2]
        restore()
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == '__main__':
    test_training_artefacts_v2(); print('test_training_artefacts_v2 OK')
