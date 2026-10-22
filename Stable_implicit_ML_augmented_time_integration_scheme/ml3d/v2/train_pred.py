"""ml3d/v2/train_pred.py -- the Step-1 ML predictor in 3-D (v2 'SANAA5-ML' predictor: u_P = u_Q + s_Q net).  Port of HOI
ml/training/train_predictor_jax.py (+ train_predictor.build, ml/features.pred_channels3, models_jax true resume):
periodic 3-D CNN (models3d Conv3dNet kind 'P1', default arch 'small' = the v2 stack, 32 field channels + 7 FiLM constants)
on features3d.pred_channels3, target (u_{n+1} - u_Q) / s_Q per cell and field, per-cell MSE (unweighted), Adam (coupled L2
1e-6), lr 2e-3 then x0.3 after epoch index 80 ('drop80'), batch 32, <= 400 epochs, early stopping on the unweighted mean
over shape groups of the val MSE (patience 50), best weights restored; TRUE RESUME (fit3d).
Data: the step records' FULL fields on the 1-in-5 subsample (ml3d/v3/data.py): the channels and the target are built on the
full field (so every scale is the full-field one, as at run time); one sample = one saved step over the FULL periodic
grid (no crops, Sanaa 2026-10-22; ml3d/lazy3d.StepSamples builds it when its batch is drawn).  u_{n+1} is the generating run's tight fixed point (the data lane's u1; 1-D ML-1e 'u1_tight').
Not ported (1-D ML round-2 options, port on request): --features reg, --variant yscaled | hinge, --target u1 (production
target: the 3-D lane writes the tight target only), the size sweep.

  python -B -m ml3d.v2.train_pred <name> --root DATA --models MODELS [--arch small] [--variant full|sep] [--train train]
        [--val val] [--epochs 400] [--seed 0] [--device auto] [--resume | --fresh]"""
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


def load_step_refs(splits_csv, root, cases=None, Ns=None):
    """the SAVED steps (field rows) of the splits as small dicts for ml3d/lazy3d.StepSamples: _dir, field_row, h, dx, N"""
    from ml3d.v3.train import load_steps
    refs = []
    for m, S, _ in load_steps(splits_csv, root, cases, Ns, None, 0, False):
        for i, fr in enumerate(S['field_row']):
            if fr >= 0:
                refs.append(dict(_dir=m['_dir'], field_row=int(fr), h=float(S['h'][i]), dx=tuple(S['dx'][i]),
                                 N=m.get('setting', {}).get('N'), label=m.get('label')))
    return refs


def main(name, root, models, arch='small', variant='full', train_split='train', val_split='val', cases=None, Ns=None,
         epochs=400, seed=0, device='auto', resume=False, fresh=False, log=sys.stdout):
    """the Step-1 predictor on FULL periodic fields (one sample = one saved step; no crops, Sanaa 2026-10-22)"""
    from ml3d import fit3d, models3d
    from ml3d.lazy3d import StepSamples, by_shape
    from ml3d.v3.train import _model_dir
    print(leak3d.check_training(train_split, val_split), file=log, flush=True)
    G = by_shape(StepSamples, load_step_refs(train_split, root, cases, Ns))
    Gv = by_shape(StepSamples, load_step_refs(val_split, root, cases, Ns))
    n_tr, n_va = sum(len(g) for g in G), sum(len(g) for g in Gv)
    if not n_tr or not n_va:
        raise ValueError('P1 %s: empty training (%d) or validation (%d) set' % (name, n_tr, n_va))
    cin = G[0].sample(0)[0].shape[0]
    net = models3d.build('P1', arch, cin, 5, variant, nconst=len(F.P1_CONSTS), seed=seed, name=name)
    d = _model_dir(models, name)
    st, done = fit3d.resume_setup(d, resume, fresh)
    if done is not None:
        return None, done
    os.makedirs(d, exist_ok=True)
    print('P1 %s (%s/%s, %d MAC/cell): train %d full-field steps, val %d' % (name, arch, variant,
                                                                           net.meta['macs_per_point'], n_tr, n_va),
          file=log, flush=True)
    info = fit3d.fit(net, G, Gv, epochs, lr=LR, wd=WD, batch=BATCH, patience=PATIENCE, schedule=SCHEDULE, seed=seed,
                     log=log, device=device, state_path=st, resume=resume,
                     config_extra=dict(kind='P1', arch=arch, variant=variant, full_fields=True))
    meta = dict(kind='P1', arch=arch, variant=variant, cin=int(cin), cout=5, nconst=len(F.P1_CONSTS),
                features_version=F.FEATURES_VERSION['P1'], channels=list(F.P1_CHANNELS), const_names=F.P1_CONSTS,
                consts=None, macs_per_point=net.meta['macs_per_point'], target='(u_{n+1} - u_Q)/s_Q per field',
                loss='mse', data=dict(train=train_split, val=val_split, cases=cases, N=Ns, full_fields=True,
                                      n_train=n_tr, n_val=n_va, n_dropped_train=sum(g.n_dropped for g in G),
                                      n_dropped_val=sum(g.n_dropped for g in Gv), root=root, target_kind='u1_tight'),
                epochs=epochs, best_epoch=info['best_epoch'], best_val=info['best_val'], history=info['history'], seed=seed,
                train_device=info['device'], xla_flags=info['xla_flags'],
                tf32=dict(note='JAX/XLA: no TF32 switch; XLA_FLAGS recorded', xla_flags=info['xla_flags']),
                schedule=SCHEDULE, generation='v2', date=time.strftime('%Y-%m-%d %H:%M'), complete=True)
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
         val_split=opt('--val', 'val'),
         epochs=opt('--epochs', 400, int), seed=opt('--seed', 0, int), device=opt('--device', 'auto'),
         resume='--resume' in a, fresh='--fresh' in a)


if __name__ == '__main__':
    _cli(sys.argv[1:])
