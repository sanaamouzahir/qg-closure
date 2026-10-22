"""ml3d/v2/train_pred.py -- the Step-1 ML predictor in 3-D (v2 'SANAA5-ML' predictor: u_P = u_Q + s_Q net).  Port of HOI
ml/training/train_predictor_jax.py (+ train_predictor.build, ml/features.pred_channels3, models_jax true resume):
periodic 3-D CNN (models3d Conv3dNet kind 'P1', default arch 'small' = the v2 stack, 32 field channels + 7 FiLM constants)
on features3d.pred_channels3, target (u_{n+1} - u_Q) / s_Q per cell and field, per-cell MSE (unweighted), Adam (coupled L2
1e-6), lr 2e-3 then x0.3 after epoch index 80 ('drop80'), batch 32, <= 400 epochs, early stopping on the unweighted mean
over shape groups of the val MSE (patience 50), best weights restored; TRUE RESUME (fit3d).
Data: the step records' FULL fields on the 1-in-5 subsample (ml3d/v3/data.py): the channels and the target are built on the
full field (so every scale is the full-field one, as at run time), then `ncrop` random periodic crop^3 windows per record
are the samples (seeded).  u_{n+1} is the generating run's tight fixed point (the data lane's u1; 1-D ML-1e 'u1_tight').
Not ported (1-D ML round-2 options, port on request): --features reg, --variant yscaled | hinge, --target u1 (production
target: the 3-D lane writes the tight target only), the size sweep.

  python -B -m ml3d.v2.train_pred <name> --root DATA --models MODELS [--arch small] [--variant full|sep] [--train train]
        [--val val] [--ncrop 4] [--crop 32] [--epochs 400] [--seed 0] [--device auto] [--resume | --fresh]"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d import features3d as F  # noqa: E402
from ml3d import io3d, leak3d  # noqa: E402

PATIENCE, BATCH, LR, WD, SCHEDULE = 50, 32, 2e-3, 1e-6, 'drop80'


def build_p1(groups, ncrop=4, crop=32, seed=0, dropped=None):
    """(X list (32, c, c, c), C list (7,), Y list (5, c, c, c)) from step field records"""
    from ml3d.v3.train import _cast32
    rng = np.random.default_rng(seed)
    X, C, Y = [], [], []
    nbad = 0
    for m, S, fl in groups:
        if fl is None:
            continue
        for i, f in enumerate(fl):
            if f is None or 'd_u1' not in f:
                continue
            g = {k: np.asarray(v, dtype=np.float64) for k, v in f.items()}
            h = float(S['h'][i])
            dx = tuple(S['dx'][i])
            z = np.zeros_like(g['d_uq'])                     # every state relative to u_n (stored differences, float64-formed)
            x, c, sQ = F.pred_channels3(g['d_uq'], g['d_um'], z, g['fq'], g['fm'], g['fn'], h, g['kappa'], g.get('vel'),
                                        dx, xp=np)
            uQ = F.quintic_u(g['d_uq'], g['d_um'], z, g['fq'], g['fm'], g['fn'], h)     # = u_Q - u_n (weights sum to 1)
            y = F.p1_target(g['d_u1'], uQ, sQ, xp=np)
            N = x.shape[-3:]
            cs = min(crop, *N)
            for o in io3d.random_origins(rng, N, ncrop):
                x32, c32, y32 = _cast32(io3d.crop(x, o, cs)), _cast32(c), _cast32(io3d.crop(y, o, cs))
                if x32 is None or c32 is None or y32 is None:
                    nbad += 1
                    continue
                X.append(x32)
                C.append(c32)
                Y.append(y32)
    if dropped is not None:
        dropped['nonfinite'] = dropped.get('nonfinite', 0) + nbad
    return X, C, Y


def main(name, root, models, arch='small', variant='full', train_split='train', val_split='val', cases=None, Ns=None,
         ncrop=4, crop=32, epochs=400, seed=0, device='auto', resume=False, fresh=False, log=sys.stdout):
    from ml3d import fit3d, models3d
    from ml3d.v3.train import load_steps, _model_dir
    print(leak3d.check_training(train_split, val_split), file=log, flush=True)
    dtr, dva = {}, {}
    X, C, Y = build_p1(load_steps(train_split, root, cases, Ns, None, seed, True), ncrop, crop, seed, dtr)
    Xv, Cv, Yv = build_p1(load_steps(val_split, root, cases, Ns, None, seed, True), ncrop, crop, seed + 1, dva)
    if not X or not Xv:
        raise ValueError('P1 %s: empty training (%d) or validation (%d) set' % (name, len(X), len(Xv)))
    net = models3d.build('P1', arch, X[0].shape[0], 5, variant, nconst=len(F.P1_CONSTS), seed=seed, name=name)
    d = _model_dir(models, name)
    st, done = fit3d.resume_setup(d, resume, fresh)
    if done is not None:
        return None, done
    os.makedirs(d, exist_ok=True)
    print('P1 %s (%s/%s, %d MAC/cell): train %d crops, val %d' % (name, arch, variant, net.meta['macs_per_point'], len(X),
                                                                  len(Xv)), file=log, flush=True)
    one = lambda n: np.ones(n, np.float32)              # noqa: E731
    info = fit3d.fit(net, fit3d.group_by_shape(X, C, Y, one(len(X))), fit3d.group_by_shape(Xv, Cv, Yv, one(len(Xv))),
                     epochs, lr=LR, wd=WD, batch=BATCH, patience=PATIENCE, schedule=SCHEDULE, seed=seed, log=log,
                     device=device, state_path=st, resume=resume,
                     config_extra=dict(kind='P1', arch=arch, variant=variant, ncrop=ncrop, crop=crop))
    meta = dict(kind='P1', arch=arch, variant=variant, cin=int(X[0].shape[0]), cout=5, nconst=len(F.P1_CONSTS),
                features_version=F.FEATURES_VERSION['P1'], channels=list(F.P1_CHANNELS), const_names=F.P1_CONSTS,
                consts=None, macs_per_point=net.meta['macs_per_point'], target='(u_{n+1} - u_Q)/s_Q per field',
                loss='mse', data=dict(train=train_split, val=val_split, cases=cases, N=Ns, ncrop=ncrop, crop=crop,
                                      n_train=len(X), n_val=len(Xv), n_dropped_train=dtr.get('nonfinite', 0),
                                      n_dropped_val=dva.get('nonfinite', 0), root=root, target_kind='u1_tight'),
                epochs=epochs, best_epoch=info['best_epoch'], best_val=info['best_val'], history=info['history'], seed=seed,
                train_device=info['device'], xla_flags=info['xla_flags'], tf32=dict(note='JAX/XLA: no TF32 switch; XLA_FLAGS recorded', xla_flags=info['xla_flags']), schedule=SCHEDULE, generation='v2',
                date=time.strftime('%Y-%m-%d %H:%M'), complete=True)
    models3d.save_net(d, net, meta)
    print('P1 %s: val %.4e at epoch %d; saved %s' % (name, info['best_val'], info['best_epoch'], d), file=log, flush=True)
    return net, meta


def _cli(a):
    if not a or a[0] in ('-h', '--help') or '--help' in a:
        print(__doc__)
        raise SystemExit(0)
    from ml3d import fit3d
    fit3d.deterministic_env()
    name = a[0]

    def opt(k, d, f=str):
        return f(a[a.index(k) + 1]) if k in a else d
    main(name, opt('--root', os.environ.get('ML3D_DATA')), opt('--models', os.environ.get('ML3D_MODELS')),
         arch=opt('--arch', 'small'), variant=opt('--variant', 'full'), train_split=opt('--train', 'train'),
         val_split=opt('--val', 'val'), ncrop=opt('--ncrop', 4, int), crop=opt('--crop', 32, int),
         epochs=opt('--epochs', 400, int), seed=opt('--seed', 0, int), device=opt('--device', 'auto'),
         resume='--resume' in a, fresh='--fresh' in a)


if __name__ == '__main__':
    _cli(sys.argv[1:])
