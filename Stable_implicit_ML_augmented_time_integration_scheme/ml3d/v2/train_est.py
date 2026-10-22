"""ml3d/v2/train_est.py -- the v2 estimator (Step 1 package: NN predictor + NN estimator) in 3-D.  Port of HOI
ml/training/train_estimator_jax.py: MLP 9 -> 16 -> 16 -> 1 (tanh) on features3d.est_features(alpha, h, kappa, dx, w,
ewom=0.3), target log10(e_sharp / e_bound), per-element MSE, Adam (coupled L2 1e-6), lr 2e-3 then x0.3 after epoch index 80
('drop80'), batch 64, <= 400 epochs, early stopping on the val MSE (patience 40), best weights restored, TRUE RESUME
(ml3d/fit3d.py: atomic per-epoch state, ResumeMismatch, --resume / --fresh policy).  The 9 features and the target are the
SAME as the v3 N_3 (1-D: both generations use E-9); only the schedule constants differ, so this is ml3d/v3/train.train_n3
with the v2 constants (one code path for features, targets and the fit).  The 1-D ML-2b asymmetric loss option is not
ported (decision: port on request).

  python -B -m ml3d.v2.train_est <name> --root DATA --models MODELS [--train train] [--val val] [--per-run 40]
        [--epochs 400] [--seed 0] [--recompute] [--device auto] [--resume | --fresh]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

PATIENCE, BATCH, LR, WD, SCHEDULE = 40, 64, 2e-3, 1e-6, 'drop80'


def main(name, root, models, **kw):
    from ml3d.v3 import train as T3
    kw.setdefault('schedule', SCHEDULE)
    return T3.train_n3(name, root, models, batch=BATCH, patience=PATIENCE, generation='v2', **kw)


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
         train_split=opt('--train', 'train'), val_split=opt('--val', 'val'), per_run=opt('--per-run', 40, int),
         epochs=opt('--epochs', 400, int), seed=opt('--seed', 0, int), recompute='--recompute' in a,
         device=opt('--device', 'auto'), resume='--resume' in a, fresh='--fresh' in a)


if __name__ == '__main__':
    _cli(sys.argv[1:])
