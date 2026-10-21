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

def main():
    kw = next(kw for f, kw, l in splits.settings('train') if f == 'F3')
    keys = []
    for split, base in (('train', 0), ('val', 10)):
        for j, Nt in enumerate((40, 80)): keys.append(fake_run(split, 'F3', kw, Nt, base + j))
    fake_run('val_loop', 'F3', kw, 40, 20)                               # in-loop records: val_loop only (train_loop absent -> loud skip)
    # stub of the representative-subset module (written in parallel); one physics key = every run here
    stub = types.ModuleType('HighOrderIntegration.benchmark.reference_fields'); stub.subset_physics_keys = lambda sf=None: {keys[0]}
    import HighOrderIntegration.benchmark as B
    if not hasattr(B, 'reference_fields') or not hasattr(getattr(B, 'reference_fields'), 'subset_physics_keys'):
        sys.modules['HighOrderIntegration.benchmark.reference_fields'] = stub; B.reference_fields = stub
    null = open(os.devnull, 'w')
    TR.train_n2('n2_v3', Ms=[N], per_run=6, kmax=6, epochs=3, rate_weight=True, device='cpu', log=null)
    TR.train_n2('n2_v3_loop1', Ms=[N], per_run=6, kmax=6, epochs=3, rate_weight=True, loop=True, device='cpu', log=null)
    TR.train_n3('n3_v3', Ms=[N], per_run=40, epochs=3, device='cpu', log=null)
    logs = []; log = lambda s: (logs.append(s), print(s))
    import torch
    if not torch.cuda.is_available(): assert TA.run(['n2_v3'], device='cuda', log=log) == 3; print('PASS no-GPU exit 3')
    assert TA.run(list(TA.MODELS), device='cpu', dry=True, log=log) == 0; print('PASS dry-run')
    rc = TA.run(list(TA.MODELS), device='cpu', K=4, log=log); assert rc == 0, rc
    R = os.environ['HOI_RESULTS']; base = lambda ext, m, s: paths.results_dir('validation', ext, TA.PKG, 'training_artefacts', m, s)
    for m in ('n2_v3', 'n3_v3'):
        for s in ('train', 'val'):
            assert glob.glob(os.path.join(base('png', m, s), '*.png')), (m, s)
            assert os.path.exists(os.path.join(base('csv', m, s), 'metrics.csv')) and os.path.exists(os.path.join(base('md', m, s), 'captions.md'))
            assert os.path.exists(os.path.join(base('json', m, s), 'done.json'))
        assert os.path.exists(os.path.join(base('png', m, 'history'), 'training_curves.png'))
        assert os.path.exists(os.path.join(paths.results_dir('validation', 'json', TA.PKG, 'training_artefacts', m), 'provenance.json'))
    rv = json.load(open(os.path.join(base('json', 'n2_v3', 'val'), 'result.json')))
    assert rv['band_assert'] == 'pass' and rv['n_match'] and rv['val_loss_rel_diff'] < 1e-4, rv
    assert json.load(open(os.path.join(base('json', 'n2_v3', 'train'), 'result.json')))['consts_match']
    rl = json.load(open(os.path.join(base('json', 'n2_v3_loop1', 'val'), 'result.json'))); assert rl['band_assert'] == 'pass' and rl['n_records'] == 18, rl   # val,val_loop
    for pop in ('val', 'val_loop', 'train'):
        c = open(os.path.join(base('csv', 'compare_n2_v3_vs_n2_v3_loop1', pop), 'compare.csv')).read().splitlines()
        assert c[0] == 'population,model,M,band,n,ev,relL2_med,relL2_p90' and {l.split(',')[1] for l in c[1:]} == {'n2_v3', 'n2_v3_loop1'}, c[:3]
        assert os.path.exists(os.path.join(base('png', 'compare_n2_v3_vs_n2_v3_loop1', pop), 'explained_variance_compare.png'))
    assert any('train_loop: NO RECORDS' in s for s in logs); assert any('pred_vs_true_' in f for f in os.listdir(base('png', 'n2_v3', 'val')))
    print('PASS outputs + band assert + absent skip; val loss rel diff', rv['val_loss_rel_diff'])
    logs.clear(); assert TA.run(['n2_v3'], device='cpu', log=log) == 0 and sum('-> skip' in s for s in logs) == 2; print('PASS resume skip')
    mp = os.path.join(os.environ['HOI_MODELS'], 'n2_v3', 'manifest.json'); m = json.load(open(mp))
    k0 = next(iter(m['band_table']['all'])); m['band_table']['all'][k0][0] = (m['band_table']['all'][k0][0] or 0) + 0.5; json.dump(m, open(mp, 'w'))
    assert TA.run(['n2_v3'], device='cpu', force=True, log=log) == 1 and os.path.exists(os.path.join(base('json', 'n2_v3', 'val'), 'band_table_diff.json')); print('PASS band mismatch -> exit 1 + diff json')
    shutil.rmtree(TMP, ignore_errors=True); print('ALL PASS')

if __name__ == '__main__':
    main()
