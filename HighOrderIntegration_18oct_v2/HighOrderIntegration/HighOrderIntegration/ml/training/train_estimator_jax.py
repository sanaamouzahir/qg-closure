"""ml/training/train_estimator_jax.py — the JAX version of train_estimator.py (spec D.1/D.2): MLP 9 -> 16 -> 16 -> 1 (tanh) on
est_features(alpha, h, kappa, dx, ewom=0.3), target log10(e_sharp / e_bound), per-element MSE, Adam (coupled L2 1e-6),
lr 2e-3 then x0.3 after epoch index 80, batch 64, <= 400 epochs, early stopping on val MSE (patience 40), best weights
restored. Features and targets come from train_estimator.build (the numpy code path, unchanged). Weights are written in
the numpy format (models.Net.load reads them); best weights are checkpointed at every improvement.

  python -m HighOrderIntegration.ml.training.train_estimator_jax <name> [--train a,b] [--val c,d] [--families F1,F2]
        [--exclude-M 1024[,512]] [--max-records K] [--balance redistribute|equal] [--seed S] [--epochs E] [--numpy-perm] [--no-gate]
        [--resume | --fresh]
--resume: continue <models>/<name>/train_state.pkl (written at the end of EVERY epoch: params, Adam m/v/t, lr, next epoch,
patience counter, best weights/val/epoch, per-epoch history, numpy Generator state); bit-identical to an uninterrupted run.
No state -> starts from scratch. Finished state + complete manifest -> nothing to do. State saved under another
config or other data -> refused (ResumeMismatch). --fresh: move an existing state aside (train_state.pkl.replaced-<date>)
and start over. Neither flag while a state exists -> refused (a resubmission never silently restarts a net).
--exclude-M: drop every run with that grid size M from train AND val (spec D.4 ablation 3, resolution transfer); recorded.
--loss mse|asym [--under-weight W] (ML-2b, 19 Oct): default mse = the v2 loss, bit-identical. asym = the squared log-ratio
log10(e_hat/e)^2 with weight W (default 3) on underestimates (e_hat < e, i.e. net < target), used for training AND for the
val early-stopping metric; recorded in the manifest (key 'loss', written only when not mse).
Startup gate (acceptance_jax.gate): ensemble runs need the on-disk leak audit green and a valid D.5 marker for this
code/data; --no-gate is accepted only when every split is legacy_* (acceptance runs) and is recorded in the manifest.
--numpy-perm: draw the batch permutations from default_rng(0) whatever the seed, as numpy train_estimator does
(models.train is called without seed=); needed for a same-seed numpy-vs-JAX comparison. Default: permutations from --seed."""
import sys, os, json, time, subprocess, numpy as np
from ... import paths
from .. import models_jax as mj
from . import datasets
from .train_estimator import build

PATIENCE, BATCH, LR, WD, LR_DROP_EPOCH = 40, 64, 2e-3, 1e-6, 80

from .acceptance_jax import git_info          # numpy-only module: marker checks run without jax

def leak_check(train_csv, val_csv):
    """definition-level audit of the splits used (train / val / every test group); refuses to train on any overlap"""
    from ..validation import leak_audit
    from . import splits
    names = datasets._split_list(train_csv) + datasets._split_list(val_csv) + sorted(splits.test_settings())
    tr = set(datasets._split_list(train_csv))
    bad = [b for b in leak_audit.audit(names, verbose=False) if not (b[0] in tr and b[1] in tr)]   # two train splits may share nothing harmful
    if bad: raise SystemExit('leak audit FAILED: ' + '; '.join(f'{a} & {b}: {len(x)} settings, e.g. {x[:2]}' for a, b, x in bad))
    return f'leak audit green over {len(names)} splits: ' + ', '.join(names)

def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh: json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)

STATE = 'train_state.pkl'

def resume_setup(d, resume=False, fresh=False):
    """-> (state path, manifest if the run is already complete else None). Policy: module docstring (--resume / --fresh)."""
    if resume and fresh: raise SystemExit('--resume and --fresh are exclusive')
    st = os.path.join(d, STATE)
    if os.path.exists(st):
        if fresh:
            aside = st + '.replaced-' + time.strftime('%Y%m%d-%H%M%S'); os.replace(st, aside); print('fresh start: old state moved to', aside, flush=True)
        elif not resume: raise SystemExit(f'REFUSED: {st} exists (a run in progress or finished). Pass --resume to continue it, --fresh to start over.')
        else:
            try:
                with open(os.path.join(d, 'manifest.json')) as fh: m = json.load(fh)
            except (OSError, ValueError): m = {}
            if m.get('complete') is True and mj.load_state(st).get('finished') is True:
                print(f'resume: {d} is already complete (finished state, complete manifest); nothing to do', flush=True); return st, m
    elif resume: print(f'resume: no state at {st}; starting from scratch', flush=True)
    return st, None

def resume_config(loss, uw, seed, perm_seed):
    """R20a: the estimator options that change training, stored in the resume state's config (a resume with any other
    value raises ResumeMismatch): loss kind, under_weight, init seed, permutation seed"""
    return dict(loss=str(loss), under_weight=None if uw is None else float(uw), seed=int(seed), perm_seed=int(perm_seed))

from .acceptance_jax import CARRY_NOT_COVERED as D5_SCOPE_OPTIONS     # R20a: the ML2 opt-ins the carry does NOT cover

def d5_scope(**used):
    """R20a: the D.5 carry covers the DEFAULT trainer path only. used = {option: value or None}; every option not None
    gives one manifest line 'D.5 scope: default path; option <x> not acceptance-tested'. '' when all are default."""
    bad = set(used) - set(D5_SCOPE_OPTIONS)
    if bad: raise ValueError(f'd5_scope: unknown option(s) {sorted(bad)} (known: {D5_SCOPE_OPTIONS})')
    xs = [f'{k}={v}' for k, v in used.items() if v is not None]
    return '; '.join(f'D.5 scope: default path; option {x} not acceptance-tested' for x in xs)

def history_writer(name):
    """per-epoch history.json (R7: results/training/json/<name>/), complete=False until the final write"""
    f = paths.results_file('training', 'history.json', name)
    return lambda e: write_json(f, dict(train_val_mse=[list(h) for h in e['history']], epochs_done=len(e['history']), complete=False))

def load_xy(split, families, max_records=None, seed=0, policy='redistribute', exclude_M=None):
    stream, info, bal = datasets.load_for_training(split, families, max_records, seed, policy, exclude_M=exclude_M)
    X, Y, n = [], [], 0
    for recs in datasets.by_folder(stream):
        x, y = build(recs, ewom=0.3)           # EWom(0) of rHEM3; est_features' own default (7/48, rHEM2) would shift the target
        n += len(recs)
        if len(x): X.append(x); Y.append(y)
    if not X: raise SystemExit(f'no usable records in {split}')
    X, Y = np.concatenate(X), np.concatenate(Y); info = dict(info, n_records=n, n_used=len(X))
    return X, Y, info, bal

def main(name, train_split='train', val_split='val', families=None, epochs=400, seed=0, max_records=None, policy='redistribute', numpy_perm=False, no_gate=False,
         exclude_M=None, loss='mse', under_weight=3.0, resume=False, fresh=False):
    from .acceptance_jax import gate
    uw = loss_under_weight(loss, under_weight)
    t0 = time.time(); g = gate(train_split, val_split, no_gate); audit = leak_check(train_split, val_split); print(audit, flush=True)
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True); state, done = resume_setup(d, resume, fresh)
    if done: return dict(val_rms_log=done.get('val_rms_log'), val_max_log=done.get('val_max_log'), best_epoch=done.get('best_epoch'), epochs_run=done.get('epochs_run'), history=None)
    X, Y, sub, bal = load_xy(train_split, families, max_records, seed, policy, exclude_M=exclude_M)
    Xv, Yv, vinfo, _ = load_xy(val_split, families, exclude_M=exclude_M)   # val is never subsampled; same M filter
    mu, sd = X.mean(0), X.std(0) + 1e-12
    print(f"train {X.shape} val {Xv.shape}; bound-form rms log-error (val) {np.sqrt(np.mean(Yv ** 2)):.3f}", flush=True)
    spec = mj.arch('estimator'); params = mj.init(spec, np.random.default_rng(seed))
    perm_seed = 0 if numpy_perm else seed
    meta = dict(mu=mu, sd=sd, macs=mj.macs(spec), arch='9-16-16-1 tanh')
    man = dict(name=name, kind='estimator', train=train_split, val=val_split, families=families, exclude_M=sorted(exclude_M or []), n_train=int(len(X)), n_val=int(len(Xv)),
               macs=mj.macs(spec), framework='jax', jax_version=mj.jax.__version__, x64=True, seed=int(seed), perm_seed=int(perm_seed),
               numpy_perm=bool(numpy_perm), subsample=sub, balance=bal, val_info=vinfo, optimiser=dict(adam='coupled L2', lr=LR, wd=WD, batch=BATCH,
               lr_drop=0.3, lr_drop_after_epoch=LR_DROP_EPOCH, patience=PATIENCE, max_epochs=epochs), leak_audit=audit, gate=g, git=git_info(),
               standardisation='mu, sd fitted on the training records actually used (after the subsample), ddof 0, +1e-12', complete=False)
    sc = d5_scope(**{'loss/under_weight': None if uw is None else f'{loss} (under_weight {uw})'})
    if sc: man['d5_scope'] = sc; print(sc, flush=True)
    if uw is not None: man['loss'] = dict(kind='asym', under_weight=uw, target='log10(e_hat/e)', val_metric='same weighted loss', lane='ML-2b',
                                note='best_val_mse holds the WEIGHTED loss under asym (also written as best_val_loss); not comparable with an MSE manifest')
    def ckpt(p, info):
        mj.save(paths.model_path(name), p, meta, spec)
        write_json(os.path.join(d, 'manifest.json'), dict(man, best_epoch=info['epoch'], best_val_mse=info['val'], **({} if uw is None else dict(best_val_loss=info['val'])), date=time.strftime('%Y-%m-%d %H:%M')))
    params, info = mj.fit(params, spec, [((X - mu) / sd, Y)], [((Xv - mu) / sd, Yv)], np.random.default_rng(perm_seed), BATCH, epochs=epochs, lr=LR, wd=WD,
                          patience=PATIENCE, lr_drop_epoch=LR_DROP_EPOCH, on_improve=ckpt, log=sys.stdout, state_path=state, resume=resume,
                          on_epoch=history_writer(name), config_extra=resume_config(loss, uw, seed, perm_seed),
                          **({} if uw is None else dict(under_weight=uw)))
    out = np.asarray(mj.forward(mj.to_device(params), mj.jnp.asarray((Xv - mu) / sd), spec))
    rms = float(np.sqrt(np.mean((out - Yv) ** 2))); mx = float(np.abs(out - Yv).max())          # unclipped: the numpy trainer's metric
    rms_c = float(np.sqrt(np.mean((np.minimum(out, 0.0) - Yv) ** 2)))                            # clipped as at inference (evaluate.py)
    print(f"MLP (val): rms log-error {rms:.3f}, max |log-error| {mx:.2f}; MACs {mj.macs(spec)}  [jax; best epoch {info['best_epoch']}, {info['epochs_run']} epochs]")
    mj.save(paths.model_path(name), params, meta, spec)
    write_json(paths.results_file('training', 'history.json', name), dict(train_val_mse=info['history'], complete=True))      # R7: results/training/json/<name>/
    write_json(os.path.join(d, 'manifest.json'), dict(man, val_rms_log=rms, val_max_log=mx, val_rms_log_clipped=rms_c, best_epoch=info['best_epoch'],
               epochs_run=info['epochs_run'], adam_steps=info['steps'], resume=dict(state=state, resumed_from=info['resumed_from'], segments=info['segments']),
               wall=time.time() - t0, date=time.strftime('%Y-%m-%d %H:%M'), complete=True))
    print('saved', paths.model_path(name))
    return dict(val_rms_log=rms, val_max_log=mx, **{k: info[k] for k in ('best_epoch', 'epochs_run', 'history')})

def _cli(a):
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None); K = opt('--max-records', None)
    return dict(name=a[0], train_split=opt('--train', 'train'), val_split=opt('--val', 'val'), families=fam.split(',') if fam else None,
                epochs=int(opt('--epochs', 400)), seed=int(opt('--seed', 0)), max_records=int(float(K)) if K else None, policy=opt('--balance', 'redistribute'),
                exclude_M=parse_M(opt('--exclude-M', None)), loss=opt('--loss', 'mse'), under_weight=float(opt('--under-weight', 3.0)))

def loss_under_weight(loss, under_weight):
    """'mse' -> None (the v2 path); 'asym' -> the underestimate weight (> 0, finite)"""
    if loss == 'mse': return None
    if loss != 'asym': raise SystemExit(f'--loss must be mse or asym, got {loss!r}')
    w = float(under_weight)
    if not (np.isfinite(w) and w > 0): raise SystemExit(f'--under-weight must be finite and > 0, got {under_weight!r}')
    return w

def parse_M(v):
    """'1024' / '512,1024' -> [1024] / [512, 1024]; None or '' -> None"""
    return sorted(int(x) for x in v.split(',') if x.strip()) if v else None

if __name__ == '__main__':
    a = sys.argv[1:]; main(**_cli(a), numpy_perm='--numpy-perm' in a, no_gate='--no-gate' in a, resume='--resume' in a, fresh='--fresh' in a)
