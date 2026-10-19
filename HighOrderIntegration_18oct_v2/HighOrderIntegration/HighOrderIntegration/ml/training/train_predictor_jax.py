"""ml/training/train_predictor_jax.py — the JAX version of train_predictor.py (spec D.1/D.2): periodic CNN on the 10 channels
of pred_channels3, target (u_{n+1} - u_Q)/s_Q per cell (train_predictor.build: the numpy code path, s_Q floor 1e-300
unchanged), per-cell MSE, Adam (coupled L2 1e-6), lr 2e-3 then x0.3 after epoch index 80, batches of 32 fields inside
one resolution group at a time (groups in first-appearance order), <= 400 epochs, early stopping on the UNWEIGHTED mean
over resolution groups of the per-group val MSE (patience 50), best weights restored and checkpointed at each improvement.
One numpy Generator(seed) draws the init and then every permutation, exactly as the numpy script.

  python -m HighOrderIntegration.ml.training.train_predictor_jax <name> [--size small|tiny2|tiny|small3|mid] [--train a,b]
        [--val c,d] [--families ...] [--exclude-M 1024[,512]] [--max-records K] [--balance redistribute|equal] [--seed S] [--epochs E]
        [--no-gate]   (startup gate as in train_estimator_jax: --no-gate only for legacy acceptance runs, recorded)
The registry loads models/predictor3_<tag>/: name the net predictor3_<tag>."""
import sys, os, time, numpy as np
from ... import paths
from .. import models_jax as mj
from . import datasets
from .train_predictor import build, _stack
from .train_estimator_jax import git_info, leak_check, write_json

PATIENCE, BATCH, LR, WD, LR_DROP_EPOCH = 50, 32, 2e-3, 1e-6, 80

def load_groups(split, families, max_records=None, seed=0, policy='redistribute', exclude_M=None):
    stream, info, bal = datasets.load_for_training(split, families, max_records, seed, policy, exclude_M=exclude_M)
    X, Y = [], []
    for recs in datasets.by_folder(stream):
        x, y = build(recs); X += x; Y += y
    if not X: raise SystemExit(f'no usable records in {split}')
    # finite guard: build() has no filter (s_Q is floored at 1e-300, so a flat history gives huge or inf values). We do not
    # filter either (that would be a behaviour change); we stop and say where.
    bad = [i for i, (x, y) in enumerate(zip(X, Y)) if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)))]
    if bad: raise SystemExit(f'{split}: {len(bad)} of {len(X)} fields have non-finite channels or targets (first record index {bad[0]}); aborting')
    ymax = float(max(np.abs(y).max() for y in Y))
    G = _stack(X, Y)
    return G, dict(info, n_fields=len(X), target_rms=float(np.sqrt(np.mean(np.concatenate([y.ravel() for y in Y]) ** 2))), target_absmax=ymax,
                   fields_per_n={int(n): int(len(A)) for n, (A, B) in G.items()}), bal

def main(name, size='small', train_split='train', val_split='val', families=None, epochs=400, seed=0, max_records=None, policy='redistribute', no_gate=False,
         exclude_M=None):
    from .acceptance_jax import gate
    t0 = time.time(); g = gate(train_split, val_split, no_gate); audit = leak_check(train_split, val_split); print(audit, flush=True)
    G, sub, bal = load_groups(train_split, families, max_records, seed, policy, exclude_M=exclude_M)
    Gv, vinfo, _ = load_groups(val_split, families, exclude_M=exclude_M)   # val is never subsampled; same M filter
    cin = next(iter(G.values()))[0].shape[1]
    rng = np.random.default_rng(seed); spec = mj.arch(size, cin); params = mj.init(spec, rng)
    print(f"train {sub['n_fields']} fields ({sorted(G)} cells) val {vinfo['n_fields']}; target rms {sub['target_rms']:.3f}; MACs/pt {mj.macs(spec)}", flush=True)
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True)
    meta = dict(macs_per_point=mj.macs(spec), arch=size, version=3, channels=list(range(cin)))
    man = dict(name=name, kind='predictor3', size=size, train=train_split, val=val_split, families=families, exclude_M=sorted(exclude_M or []), n_train=int(sub['n_fields']), n_val=int(vinfo['n_fields']),
               macs_per_point=mj.macs(spec), framework='jax', jax_version=mj.jax.__version__, x64=True, seed=int(seed), subsample=sub, balance=bal, val_info=vinfo,
               val_metric='unweighted mean over resolution groups of the per-group MSE', optimiser=dict(adam='coupled L2', lr=LR, wd=WD, batch=BATCH, lr_drop=0.3,
               lr_drop_after_epoch=LR_DROP_EPOCH, patience=PATIENCE, max_epochs=epochs), leak_audit=audit, gate=g, git=git_info(), complete=False)
    def ckpt(p, info):
        mj.save(paths.model_path(name), p, meta, spec)
        write_json(os.path.join(d, 'manifest.json'), dict(man, best_epoch=info['epoch'], best_val_mse=info['val'], date=time.strftime('%Y-%m-%d %H:%M')))
    groups = list(G.values()); vgroups = list(Gv.values())
    params, info = mj.fit(params, spec, groups, vgroups, rng, BATCH, epochs=epochs, lr=LR, wd=WD, patience=PATIENCE, lr_drop_epoch=LR_DROP_EPOCH,
                          on_improve=ckpt, log=sys.stdout)
    rms = float(np.sqrt(info['best_val'])); per_n = dict(zip([int(n) for n in Gv], mj.group_mse(mj.to_device(params), vgroups, mj.make_sse(spec))))
    print(f"CNN ({size}): val mse {info['best_val']:.4e}, residual rms {rms:.4f}  [jax; best epoch {info['best_epoch']}, {info['epochs_run']} epochs]")
    mj.save(paths.model_path(name), params, meta, spec)
    write_json(paths.results_file('training', 'history.json', name), dict(train_val_mse=info['history']))      # R7: results/training/json/<name>/
    write_json(os.path.join(d, 'manifest.json'), dict(man, val_residual_rms=rms, val_mse_per_n=per_n, best_epoch=info['best_epoch'], epochs_run=info['epochs_run'],
               adam_steps=info['steps'], wall=time.time() - t0, date=time.strftime('%Y-%m-%d %H:%M'), complete=True))
    print('saved', paths.model_path(name))
    return dict(val_residual_rms=rms, **{k: info[k] for k in ('best_epoch', 'epochs_run', 'history')})

def _cli(a):
    from .train_estimator_jax import parse_M
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None); K = opt('--max-records', None)
    return dict(name=a[0], size=opt('--size', 'small'), train_split=opt('--train', 'train'), val_split=opt('--val', 'val'),
                families=fam.split(',') if fam else None, epochs=int(opt('--epochs', 400)), seed=int(opt('--seed', 0)),
                max_records=int(float(K)) if K else None, policy=opt('--balance', 'redistribute'), exclude_M=parse_M(opt('--exclude-M', None)))

if __name__ == '__main__':
    a = sys.argv[1:]; main(**_cli(a), no_gate='--no-gate' in a)
