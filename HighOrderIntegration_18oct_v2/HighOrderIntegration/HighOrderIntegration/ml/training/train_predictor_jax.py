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
        [--variant yscaled|hinge [--hinge-lambda LAM]]   (F3, Sanaa 20 Oct; default none = v2, unchanged. Same net and the
                            same 10 v2 channels; only the target or the loss changes. Both need the PREVIOUS record of the same
                            run (datasets.iter_records(prev_link=True), predmetric's one predecessor rule): records without one
                            (first record of a run, the record after a redone step) are EXCLUDED from train and val, counted
                            per (family, M, Nt) in the manifest; the scheme uses the rational predictor on those steps anyway.
                            yscaled: target y' = (u1 - u_Q) / e_b,prev (e_b,prev = previous record's e_bound = 0.3 h ||alpha||),
                            per-cell MSE; inference u_P = u_Q + e_b,prev CNN (meta target_scale = 'e_bound_prev').
                            hinge (ML-1b): loss per record max(0, ||u_ML - u1|| / (0.1 e_prev) - 1)^2 + LAM * v2 per-cell MSE
                            (LAM default 1.0, ml2_1b README), e_prev = previous record's e_sharp; inference = v2.)
Size sweep (ML round 2, lane ML-1d): --size also takes the arm suffixes of models_jax.SIZE_SWEEP (s180 = small = the
default and the v2 net; s60 = tiny2; s24, s8 = new stacks). macs_per_point in the weights file is MEASURED on the traced
forward pass (models_jax.measured_macs, R13) and must equal the count from the parameter arrays; a stack the scheme does
not know by name also gets meta['layers'] (rhem3 builds it from there). Legacy-name nets keep the v2 meta exactly.
The registry loads models/predictor3_<tag>/: name the net predictor3_<tag>."""
import sys, os, time, numpy as np
from ... import paths
from .. import models_jax as mj
from . import datasets
from .train_predictor import build, _stack, VARIANTS, HINGE_TOL_FACTOR
from ..features import REG_FEATURES, REG_NAMES, reg_normalise, fit_reg_norm
from .train_estimator_jax import git_info, leak_check, write_json, resume_setup, history_writer, d5_scope

PATIENCE, BATCH, LR, WD, LR_DROP_EPOCH = 50, 32, 2e-3, 1e-6, 80

E_PREV_EST_DEFAULT = 'estimator3_v2'      # ML-1c: the arm SANAA5-ML-reg's estimator (registry)

PREV_FIELD = {'yscaled': '_ebprev', 'hinge': '_eprev'}      # the predecessor field each F3 variant needs (datasets._prev_link)
FIRST_STEP_NOTE = ('records with no previous record in their run (the first record of a run, or the record after a redone step: '
                   'predmetric.linked fails) have no e_prev / e_b,prev and are EXCLUDED from training and validation, counted per '
                   '(family, M, Nt); the scheme uses the rational predictor on exactly those steps (rhem3.py: the net runs only when '
                   'an estimate e_prev exists, never on the first step after the start or after a redone step)')

def load_groups(split, families, max_records=None, seed=0, policy='redistribute', exclude_M=None, target='u1', features=None, reg_norm=None, e_prev_est=E_PREV_EST_DEFAULT,
                variant=None):
    """features None: the v2 channels (unchanged). features 'reg' (ML-1c): + the 3 regime channels; reg_norm None = fit
    (mu, sd) on THIS split (the train split only), else apply the given (mu, sd) (val). target (ML-1e): 'u1' (default) or
    'u1_tight'. Returns (groups, info, balance)."""
    tk = {} if target == 'u1' else dict(target=target)          # default: exactly the production calls
    reg = features == REG_FEATURES
    if features is not None and not reg: raise ValueError(f'unknown --features {features!r} (known: {REG_FEATURES!r})')
    ek = dict(e_prev_source=e_prev_est) if reg else {}           # ML-1c: passed only when set (default call unchanged)
    if variant is not None:                                       # F3: v2 channels, u1 target only
        if variant not in VARIANTS: raise SystemExit(f'--variant must be one of {VARIANTS}, got {variant!r}')
        if features is not None or target != 'u1': raise SystemExit('--variant combines with neither --features nor --target')
        ek = dict(prev_link=True)
    stream, info, bal = datasets.load_for_training(split, families, max_records, seed, policy, exclude_M=exclude_M, **tk, **ek)
    X, Y = [], []; fm = dict(features=REG_FEATURES, reg_mu=None, reg_sd=None) if reg else None; excl = {}
    for recs in datasets.by_folder(stream):
        if variant is not None:
            f = PREV_FIELD[variant]; kept = []
            for r in recs:
                if np.isfinite(r[f]): kept.append(r)
                else: b = f"{r['kind']}|M{int(r['M'])}|Nt{int(r['N'])}"; excl[b] = excl.get(b, 0) + 1
            if kept: x, y = build(kept, variant=variant); X += x; Y += y
            continue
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
    Yt = Y
    if variant is not None:
        info = dict(info, variant=variant, prev_field=PREV_FIELD[variant], prev_excluded=dict(sorted(excl.items())), n_prev_excluded=int(sum(excl.values())),
                    prev_rule='predmetric.linked on the raw run order of each run folder (datasets._prev_link)', first_step_note=FIRST_STEP_NOTE)
        if variant == 'hinge':                                    # target statistics: the y row only (c is a per-record constant)
            Yt = [y[:1] for y in Y]; info['hinge_c'] = dict(median=float(np.median([y[1, 0] for y in Y])), max=float(max(y[1, 0] for y in Y)))
        else:                                                     # yscaled: the spread of |y'| per field (tiny e_b,prev -> huge y')
            m = np.array([float(np.abs(y).max()) for y in Y]); info['yscaled_absmax_per_field'] = {q: float(np.percentile(m, float(q))) for q in ('50', '90', '99', '100')}
    ymax = float(max(np.abs(y).max() for y in Yt))
    G = _stack(X, Y)
    return G, dict(info, n_fields=len(X), target_rms=float(np.sqrt(np.mean(np.concatenate([y.ravel() for y in Yt]) ** 2))), target_absmax=ymax,
                   fields_per_n={int(n): int(len(A)) for n, (A, B) in G.items()}), bal

def resume_config(size_req, size, features, e_prev_est, target, seed, variant=None, hinge_lambda=None):
    """R20a: the predictor options that change training, stored in the resume state's config (a resume with any other
    value raises ResumeMismatch; the layer spec itself is in fit's config too): size (requested and resolved), features,
    e_prev_est (only with features), target, seed"""
    c = dict(size=str(size_req), arch=str(size), features=None if features is None else str(features),
             e_prev_est=str(e_prev_est) if features else None, target=str(target), seed=int(seed))
    if variant is not None: c.update(variant=str(variant), hinge_lambda=None if hinge_lambda is None else float(hinge_lambda))   # F3: only when set
    return c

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
         exclude_M=None, target='u1', features=None, e_prev_est=E_PREV_EST_DEFAULT, resume=False, fresh=False, variant=None, hinge_lambda=1.0):
    from .acceptance_jax import gate
    t0 = time.time(); g = gate(train_split, val_split, no_gate); audit = leak_check(train_split, val_split); print(audit, flush=True)
    if target not in ('u1', 'u1_tight'): raise SystemExit(f"--target must be u1 or u1_tight, got {target!r}")
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True); state, done = resume_setup(d, resume, fresh)
    if done: return dict(val_residual_rms=done.get('val_residual_rms'), best_epoch=done.get('best_epoch'), epochs_run=done.get('epochs_run'), history=None)
    vk = {} if variant is None else dict(variant=variant)          # F3; default call unchanged
    hl = float(hinge_lambda) if variant == 'hinge' else None
    G, sub, bal = load_groups(train_split, families, max_records, seed, policy, exclude_M=exclude_M, target=target, features=features, e_prev_est=e_prev_est, **vk)
    rn = (np.array(sub['reg_norm']['mu']), np.array(sub['reg_norm']['sd'])) if features else None     # ML-1c: the TRAIN normalisation, applied to val
    Gv, vinfo, _ = load_groups(val_split, families, exclude_M=exclude_M, target=target, features=features, reg_norm=rn, e_prev_est=e_prev_est, **vk)   # val is never subsampled; same M filter, same target
    cin = next(iter(G.values()))[0].shape[1]
    size_req = size; size = mj.SIZE_SWEEP.get(size, size)                  # ML-1d arm suffix -> arch (identity for arch names)
    rng = np.random.default_rng(seed); spec = mj.arch(size, cin); params = mj.init(spec, rng)
    meta, mac_chk = predictor_meta(size, spec, params, cin); mac = meta['macs_per_point']
    print(f"train {sub['n_fields']} fields ({sorted(G)} cells) val {vinfo['n_fields']}; target rms {sub['target_rms']:.3f}; MACs/pt {mac} (measured)", flush=True)
    if features: meta.update(features=features, reg_mu=rn[0], reg_sd=rn[1], reg_names=list(REG_NAMES), e_prev_est=e_prev_est)   # read by rhem3 / evaluate via pred_inputs3
    if variant == 'yscaled': meta.update(variant='yscaled', target_scale='e_bound_prev')     # u_P = u_Q + e_b,prev CNN (rhem3 refuses it: not wired)
    if variant == 'hinge': meta.update(variant='hinge', loss='hinge', hinge_lambda=hl, hinge_tol_factor=HINGE_TOL_FACTOR)   # inference = v2
    man = dict(name=name, kind='predictor3', size=size, size_requested=size_req, macs_check=mac_chk, train=train_split, val=val_split, families=families, exclude_M=sorted(exclude_M or []), n_train=int(sub['n_fields']), n_val=int(vinfo['n_fields']),
               macs_per_point=mac, framework='jax', jax_version=mj.jax.__version__, x64=True, seed=int(seed), subsample=sub, balance=bal, val_info=vinfo,
               val_metric='unweighted mean over resolution groups of the per-group MSE', optimiser=dict(adam='coupled L2', lr=LR, wd=WD, batch=BATCH, lr_drop=0.3,
               lr_drop_after_epoch=LR_DROP_EPOCH, patience=PATIENCE, max_epochs=epochs), leak_audit=audit, gate=g, git=git_info(), complete=False)
    if target != 'u1': man.update(target=target, data_tight=paths.DATA_TIGHT, lane='ML-1e')     # ML-1e: the target field and its root
    if features: man.update(features=features, lane='ML-1c', arm='SANAA5-ML-reg', reg_norm=sub['reg_norm'], reg_norm_fitted_on=train_split, e_prev_est=e_prev_est,
                   macs_note='small: 3 (4 cin + 20) -> 216/pt vs v2 180 (+36); v5 counted incl. ML-2 MLP at M=128: 219.25 vs 183.25')
    if variant is not None:
        man.update(variant=variant, lane='F3 ' + ('rescaled target' if variant == 'yscaled' else 'loss in the stop unit (ML-1b)'), first_step_note=FIRST_STEP_NOTE,
                   prev_excluded_train=sub['prev_excluded'], n_prev_excluded_train=sub['n_prev_excluded'], prev_excluded_val=vinfo['prev_excluded'],
                   n_prev_excluded_val=vinfo['n_prev_excluded'], prev_field=PREV_FIELD[variant],
                   selection_note='pass 1 = the v2 K selection (same seed, same balance); the records without a previous record are dropped AFTER it')
        if variant == 'yscaled': man.update(target="y' = (u1 - u_Q) / e_b,prev (e_b,prev = previous record's e_bound in run order)", target_scale='e_bound_prev',
                                            inference='u_P = u_Q + e_b,prev * CNN', val_metric="unweighted mean over resolution groups of the per-group MSE of y'")
        else: man.update(loss=f'mean over records of max(0, ||u_ML - u1||_2 / ({HINGE_TOL_FACTOR} e_prev) - 1)^2 + {hl} * v2 per-cell MSE (y = (u1 - u_Q)/s_Q)',
                         hinge_lambda=hl, hinge_tol_factor=HINGE_TOL_FACTOR, e_prev="previous record's e_sharp in run order (the generator's stop-test estimate)",
                         val_metric='unweighted mean over resolution groups of the per-group mean over records of the training loss (hinge + lambda MSE)')
    sc = d5_scope(**{'predictor variant': None if variant is None else (variant if variant == 'yscaled' else f'hinge (lambda {hl})'),
                     'features/e_prev_est': None if not features else f'{features} (e_prev_est {e_prev_est})',
                     'target': None if target == 'u1' else target, 'predictor sizes': None if size == 'small' else size_req})
    if sc: man['d5_scope'] = sc; print(sc, flush=True)
    def ckpt(p, info):
        mj.save(paths.model_path(name), p, meta, spec)
        write_json(os.path.join(d, 'manifest.json'), dict(man, best_epoch=info['epoch'], best_val_mse=info['val'], date=time.strftime('%Y-%m-%d %H:%M')))
    groups = list(G.values()); vgroups = list(Gv.values())
    params, info = mj.fit(params, spec, groups, vgroups, rng, BATCH, epochs=epochs, lr=LR, wd=WD, patience=PATIENCE, lr_drop_epoch=LR_DROP_EPOCH,
                          on_improve=ckpt, log=sys.stdout, state_path=state, resume=resume, on_epoch=history_writer(name),
                          config_extra=resume_config(size_req, size, features, e_prev_est, target, seed, **({} if variant is None else dict(variant=variant, hinge_lambda=hl))),
                          **({} if hl is None else dict(hinge_lambda=hl)))
    rms = float(np.sqrt(info['best_val']))
    if variant == 'yscaled': man['val_residual_rms_note'] = "in y' = (u1 - u_Q)/e_b,prev units: not comparable with v2's (u1 - u_Q)/s_Q units"
    if hl is None: per_n = dict(zip([int(n) for n in Gv], mj.group_mse(mj.to_device(params), vgroups, mj.make_sse(spec))))
    else:          # hinge: the selection loss per group, and the v2 per-cell MSE of its y row separately
        P = mj.to_device(params)
        per_n = dict(zip([int(n) for n in Gv], mj.group_mse(P, vgroups, mj.make_sse(spec, hinge_lambda=hl), per_record=True)))
        man['val_mse_y_per_n'] = dict(zip([int(n) for n in Gv], mj.group_mse(P, [(A, B[:, :1]) for A, B in vgroups], mj.make_sse(spec))))
        man.update(val_loss=float(info['best_val']), val_loss_per_n=per_n, val_residual_rms_note='hinge: val_residual_rms = sqrt(unweighted group mean of the v2 per-cell MSE of y) at the best params; val_loss = the selection loss')
        rms = float(np.sqrt(np.mean(list(man['val_mse_y_per_n'].values()))))
        per_n = man['val_mse_y_per_n']                             # val_mse_per_n stays an MSE (of y); the loss is in val_loss_per_n
    print(f"CNN ({size}{', ' + variant if variant else ''}): val {'loss' if hl is not None else 'mse'} {info['best_val']:.4e}, residual rms {rms:.4f}  [jax; best epoch {info['best_epoch']}, {info['epochs_run']} epochs]")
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
                **({} if opt('--variant', None) is None else dict(variant=opt('--variant', None), hinge_lambda=float(opt('--hinge-lambda', 1.0)))),
                **({} if opt('--target', 'u1') == 'u1' else dict(target=opt('--target', 'u1'))))

if __name__ == '__main__':
    a = sys.argv[1:]; main(**_cli(a), no_gate='--no-gate' in a, resume='--resume' in a, fresh='--fresh' in a)
