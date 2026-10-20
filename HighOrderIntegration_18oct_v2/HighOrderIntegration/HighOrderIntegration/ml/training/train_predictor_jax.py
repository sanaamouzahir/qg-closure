"""ml/training/train_predictor_jax.py — the JAX version of train_predictor.py (spec D.1/D.2): periodic CNN on the 10 channels
of pred_channels3, target (u_{n+1} - u_Q)/s_Q per cell (train_predictor.build: the numpy code path, s_Q floor 1e-300
unchanged), per-cell MSE, Adam (coupled L2 1e-6), lr 2e-3 then x0.3 after epoch index 80, batches of 32 fields inside
one resolution group at a time (groups in first-appearance order), <= 400 epochs, early stopping on the UNWEIGHTED mean
over resolution groups of the per-group val MSE (patience 50), best weights restored and checkpointed at each improvement.
One numpy Generator(seed) draws the init and then every permutation, exactly as the numpy script.

  python -m HighOrderIntegration.ml.training.train_predictor_jax <name> [--size small|tiny2|tiny|small3|mid|s24|s8|s180|s60] [--train a,b]
        [--val c,d] [--families ...] [--exclude-M 1024[,512]] [--max-records K] [--balance redistribute|equal] [--seed S] [--epochs E]
        [--no-gate]   (startup gate as in train_estimator_jax: --no-gate only for legacy acceptance runs, recorded)
        [--features reg]   (ML-1c, arm SANAA5-ML-reg: + 3 regime channels C, D, log10(e_prev/|u_n|), ml/features.pred_inputs3;
                            normalisation fitted on the train split only, stored in meta (reg_mu, reg_sd) and the manifest)
        [--e-prev-est NAME|exact]  (with --features reg: the estimate that feeds the e_prev channel, default estimator3_v2 = the
                            estimator SANAA5-ML-reg runs with, so train and run time see the same quantity; 'exact' = e_sharp)
        [--target u1|u1_tight]   (ML-1e: u1_tight = the tight fixed-point target from paths.DATA_TIGHT, tight_targets.py;
                                  train AND val; default u1 = the production target, code path unchanged)
        [--resume | --fresh]   (true resume as in train_estimator_jax; the one Generator is SET to the saved state)
Size sweep (ML round 2, lane ML-1d): --size also takes the arm suffixes of models_jax.SIZE_SWEEP (s180 = small = the
default and the v2 net; s60 = tiny2; s24, s8 = new stacks). macs_per_point in the weights file is MEASURED on the traced
forward pass (models_jax.measured_macs, R13) and must equal the count from the parameter arrays; a stack the scheme does
not know by name also gets meta['layers'] (rhem3 builds it from there). Legacy-name nets keep the v2 meta exactly.
The registry loads models/predictor3_<tag>/: name the net predictor3_<tag>."""
import sys, os, time, numpy as np
from ... import paths
from .. import models_jax as mj
from . import datasets
from .train_predictor import build, _stack
from ..features import REG_FEATURES, REG_NAMES, reg_normalise, fit_reg_norm
from .train_estimator_jax import git_info, leak_check, write_json, resume_setup, history_writer, d5_scope

PATIENCE, BATCH, LR, WD, LR_DROP_EPOCH = 50, 32, 2e-3, 1e-6, 80

E_PREV_EST_DEFAULT = 'estimator3_v2'      # ML-1c: the arm SANAA5-ML-reg's estimator (registry)

def load_groups(split, families, max_records=None, seed=0, policy='redistribute', exclude_M=None, target='u1', features=None, reg_norm=None, e_prev_est=E_PREV_EST_DEFAULT):
    """features None: the v2 channels (unchanged). features 'reg' (ML-1c): + the 3 regime channels; reg_norm None = fit
    (mu, sd) on THIS split (the train split only), else apply the given (mu, sd) (val). target (ML-1e): 'u1' (default) or
    'u1_tight'. Returns (groups, info, balance)."""
    tk = {} if target == 'u1' else dict(target=target)          # default: exactly the production calls
    reg = features == REG_FEATURES
    if features is not None and not reg: raise ValueError(f'unknown --features {features!r} (known: {REG_FEATURES!r})')
    ek = dict(e_prev_source=e_prev_est) if reg else {}           # ML-1c: passed only when set (default call unchanged)
    stream, info, bal = datasets.load_for_training(split, families, max_records, seed, policy, exclude_M=exclude_M, **tk, **ek)
    X, Y = [], []; fm = dict(features=REG_FEATURES, reg_mu=None, reg_sd=None) if reg else None
    for recs in datasets.by_folder(stream):
        x, y = build(recs, fm, **tk) if reg else build(recs, **tk); X += x; Y += y
    if not X: raise SystemExit(f'no usable records in {split}')
    if reg:
        n0 = X[0].shape[0] - len(REG_NAMES)
        n_ep_missing = int(sum(not np.isfinite(x[-1, 0]) for x in X))
        if reg_norm is None: reg_norm = fit_reg_norm([x[n0:] for x in X])
        for x in X: x[n0:] = reg_normalise(x[n0:], *reg_norm)
        info = dict(info, features=REG_FEATURES, reg_norm=dict(names=list(REG_NAMES), mu=[float(v) for v in reg_norm[0]], sd=[float(v) for v in reg_norm[1]]),
                    n_e_prev_missing=n_ep_missing, e_prev_est=e_prev_est)
    # finite guard: build() has no filter (s_Q is floored at 1e-300, so a flat history gives huge or inf values). We do not
    # filter either (that would be a behaviour change); we stop and say where.
    bad = [i for i, (x, y) in enumerate(zip(X, Y)) if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)))]
    if bad: raise SystemExit(f'{split}: {len(bad)} of {len(X)} fields have non-finite channels or targets (first record index {bad[0]}); aborting')
    ymax = float(max(np.abs(y).max() for y in Y))
    G = _stack(X, Y)
    return G, dict(info, n_fields=len(X), target_rms=float(np.sqrt(np.mean(np.concatenate([y.ravel() for y in Y]) ** 2))), target_absmax=ymax,
                   fields_per_n={int(n): int(len(A)) for n, (A, B) in G.items()}), bal

def resume_config(size_req, size, features, e_prev_est, target, seed):
    """R20a: the predictor options that change training, stored in the resume state's config (a resume with any other
    value raises ResumeMismatch; the layer spec itself is in fit's config too): size (requested and resolved), features,
    e_prev_est (only with features), target, seed"""
    return dict(size=str(size_req), arch=str(size), features=None if features is None else str(features),
                e_prev_est=str(e_prev_est) if features else None, target=str(target), seed=int(seed))

def predictor_meta(size, spec, params, cin):
    """the weights-file meta and the MAC cross-check. macs_per_point = MACs measured on the traced forward pass, which must
    equal the count from the parameter arrays and from the layer spec. For the arch names the scheme knows (v2: 'small')
    the meta is the v2 meta exactly (same keys, same order, same values); any other stack also gets meta['layers']."""
    mac = mj.measured_macs(params, spec); chk = dict(measured_jaxpr=mac, from_params=mj.params_macs(params), from_spec=mj.macs(spec))
    if len(set(chk.values())) != 1: raise SystemExit(f'MAC count mismatch for {size}: {chk}')
    meta = dict(macs_per_point=mac, arch=size, version=3, channels=list(range(cin)))
    if size not in mj.NAMED_IN_SCHEME: meta['layers'] = [list(l) for l in spec]     # rhem3 builds an unnamed stack from this
    return meta, chk

def main(name, size='small', train_split='train', val_split='val', families=None, epochs=400, seed=0, max_records=None, policy='redistribute', no_gate=False,
         exclude_M=None, target='u1', features=None, e_prev_est=E_PREV_EST_DEFAULT, resume=False, fresh=False):
    from .acceptance_jax import gate
    t0 = time.time(); g = gate(train_split, val_split, no_gate); audit = leak_check(train_split, val_split); print(audit, flush=True)
    if target not in ('u1', 'u1_tight'): raise SystemExit(f"--target must be u1 or u1_tight, got {target!r}")
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True); state, done = resume_setup(d, resume, fresh)
    if done: return dict(val_residual_rms=done.get('val_residual_rms'), best_epoch=done.get('best_epoch'), epochs_run=done.get('epochs_run'), history=None)
    G, sub, bal = load_groups(train_split, families, max_records, seed, policy, exclude_M=exclude_M, target=target, features=features, e_prev_est=e_prev_est)
    rn = (np.array(sub['reg_norm']['mu']), np.array(sub['reg_norm']['sd'])) if features else None     # ML-1c: the TRAIN normalisation, applied to val
    Gv, vinfo, _ = load_groups(val_split, families, exclude_M=exclude_M, target=target, features=features, reg_norm=rn, e_prev_est=e_prev_est)   # val is never subsampled; same M filter, same target
    cin = next(iter(G.values()))[0].shape[1]
    size_req = size; size = mj.SIZE_SWEEP.get(size, size)                  # ML-1d arm suffix -> arch (identity for arch names)
    rng = np.random.default_rng(seed); spec = mj.arch(size, cin); params = mj.init(spec, rng)
    meta, mac_chk = predictor_meta(size, spec, params, cin); mac = meta['macs_per_point']
    print(f"train {sub['n_fields']} fields ({sorted(G)} cells) val {vinfo['n_fields']}; target rms {sub['target_rms']:.3f}; MACs/pt {mac} (measured)", flush=True)
    if features: meta.update(features=features, reg_mu=rn[0], reg_sd=rn[1], reg_names=list(REG_NAMES), e_prev_est=e_prev_est)   # read by rhem3 / evaluate via pred_inputs3
    man = dict(name=name, kind='predictor3', size=size, size_requested=size_req, macs_check=mac_chk, train=train_split, val=val_split, families=families, exclude_M=sorted(exclude_M or []), n_train=int(sub['n_fields']), n_val=int(vinfo['n_fields']),
               macs_per_point=mac, framework='jax', jax_version=mj.jax.__version__, x64=True, seed=int(seed), subsample=sub, balance=bal, val_info=vinfo,
               val_metric='unweighted mean over resolution groups of the per-group MSE', optimiser=dict(adam='coupled L2', lr=LR, wd=WD, batch=BATCH, lr_drop=0.3,
               lr_drop_after_epoch=LR_DROP_EPOCH, patience=PATIENCE, max_epochs=epochs), leak_audit=audit, gate=g, git=git_info(), complete=False)
    if target != 'u1': man.update(target=target, data_tight=paths.DATA_TIGHT, lane='ML-1e')     # ML-1e: the target field and its root
    if features: man.update(features=features, lane='ML-1c', arm='SANAA5-ML-reg', reg_norm=sub['reg_norm'], reg_norm_fitted_on=train_split, e_prev_est=e_prev_est,
                   macs_note='small: 3 (4 cin + 20) -> 216/pt vs v2 180 (+36); v5 counted incl. ML-2 MLP at M=128: 219.25 vs 183.25')
    sc = d5_scope(**{'features/e_prev_est': None if not features else f'{features} (e_prev_est {e_prev_est})',
                     'target': None if target == 'u1' else target, 'predictor sizes': None if size == 'small' else size_req})
    if sc: man['d5_scope'] = sc; print(sc, flush=True)
    def ckpt(p, info):
        mj.save(paths.model_path(name), p, meta, spec)
        write_json(os.path.join(d, 'manifest.json'), dict(man, best_epoch=info['epoch'], best_val_mse=info['val'], date=time.strftime('%Y-%m-%d %H:%M')))
    groups = list(G.values()); vgroups = list(Gv.values())
    params, info = mj.fit(params, spec, groups, vgroups, rng, BATCH, epochs=epochs, lr=LR, wd=WD, patience=PATIENCE, lr_drop_epoch=LR_DROP_EPOCH,
                          on_improve=ckpt, log=sys.stdout, state_path=state, resume=resume, on_epoch=history_writer(name),
                          config_extra=resume_config(size_req, size, features, e_prev_est, target, seed))
    rms = float(np.sqrt(info['best_val'])); per_n = dict(zip([int(n) for n in Gv], mj.group_mse(mj.to_device(params), vgroups, mj.make_sse(spec))))
    print(f"CNN ({size}): val mse {info['best_val']:.4e}, residual rms {rms:.4f}  [jax; best epoch {info['best_epoch']}, {info['epochs_run']} epochs]")
    mj.save(paths.model_path(name), params, meta, spec)
    write_json(paths.results_file('training', 'history.json', name), dict(train_val_mse=info['history'], complete=True))      # R7: results/training/json/<name>/
    write_json(os.path.join(d, 'manifest.json'), dict(man, val_residual_rms=rms, val_mse_per_n=per_n, best_epoch=info['best_epoch'], epochs_run=info['epochs_run'],
               adam_steps=info['steps'], resume=dict(state=state, resumed_from=info['resumed_from'], segments=info['segments']), wall=time.time() - t0, date=time.strftime('%Y-%m-%d %H:%M'), complete=True))
    print('saved', paths.model_path(name))
    return dict(val_residual_rms=rms, **{k: info[k] for k in ('best_epoch', 'epochs_run', 'history')})

def _cli(a):
    from .train_estimator_jax import parse_M
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None); K = opt('--max-records', None)
    return dict(name=a[0], size=opt('--size', 'small'), train_split=opt('--train', 'train'), val_split=opt('--val', 'val'),
                families=fam.split(',') if fam else None, epochs=int(opt('--epochs', 400)), seed=int(opt('--seed', 0)),
                max_records=int(float(K)) if K else None, policy=opt('--balance', 'redistribute'), exclude_M=parse_M(opt('--exclude-M', None)),
                features=opt('--features', None), e_prev_est=opt('--e-prev-est', E_PREV_EST_DEFAULT),
                **({} if opt('--target', 'u1') == 'u1' else dict(target=opt('--target', 'u1'))))

if __name__ == '__main__':
    a = sys.argv[1:]; main(**_cli(a), no_gate='--no-gate' in a, resume='--resume' in a, fresh='--fresh' in a)
