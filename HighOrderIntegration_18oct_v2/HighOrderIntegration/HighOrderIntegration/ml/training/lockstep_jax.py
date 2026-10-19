"""ml/training/lockstep_jax.py — step-by-step (lockstep) numpy vs JAX predictor training on the legacy data (ruling 18 Oct
evening: needed when the fixed-epoch curves do not agree to 1e-10). Adapted from the S3 reviewer's lockstep_pred.py.

Both frameworks start from the same init and take the SAME batches in the same order (the numpy and JAX permutation
streams are asserted equal). After EVERY Adam step it records max |param_numpy - param_jax|; per epoch it records both
val MSEs. A CONTROL arm runs JAX against JAX with the init moved by one ulp (np.nextafter): if the numpy-vs-JAX gap grows
like the control gap, the gap is round-off amplification by the training dynamics, not a port difference; a jump at one
step that the control does not show is a bug.

  python -m HighOrderIntegration.ml.training.lockstep_jax <seed> <epochs> <out.json>   (needs HOI_DATA_LEGACY)"""
import sys, json, time, numpy as np
from .. import models_jax as mj
from ..models import Adam
from . import datasets
from .train_predictor import build, _stack

TR = 'legacy_train_small,legacy_train_small2,legacy_burgers_small'; VA = 'legacy_val_clean,legacy_burgers_val'

def main(seed, E, out):
    t0 = time.time(); tr = datasets.clean(datasets.load_many(TR)); va = datasets.clean(datasets.load_many(VA))
    X, Y = build(tr); Xv, Yv = build(va); G, Gv = _stack(X, Y), _stack(Xv, Yv); del tr, va, X, Y, Xv, Yv
    spec = mj.arch('small', 10); sse = mj.make_sse(spec); step = mj.make_step(spec, wd=1e-6)
    rn = np.random.default_rng(seed); net = mj.numpy_net(spec)
    for q, v in zip(net.params(), mj.init(spec, rn)): q[...] = v                       # numpy arm (train_predictor.main order)
    rj = np.random.default_rng(seed); pj = mj.to_device(mj.init(spec, rj))              # jax arm
    rc = np.random.default_rng(seed); pc = mj.to_device([np.nextafter(p, np.inf) for p in mj.init(spec, rc)])   # control arm: 1 ulp
    opt = Adam(net.params(), lr=2e-3, wd=1e-6); sj, sc = mj.adam_init(pj), mj.adam_init(pc); t = 0; lr = 2e-3
    steps, epochs = [], []
    for ep in range(E):
        for n, (A, B) in G.items():
            perm = rn.permutation(len(A)); assert np.array_equal(perm, rj.permutation(len(A))) and np.array_equal(perm, rc.permutation(len(A)))
            for i in range(0, len(A), 32):
                idx = perm[i:i + 32]; o = net.forward(A[idx]); d = o - B[idx]; net.backward(2 * d / d.size); opt.step(net.grads()); t += 1
                xb, yb = mj.jnp.asarray(A[idx]), mj.jnp.asarray(B[idx])
                pj, sj['m'], sj['v'], _ = step(pj, sj['m'], sj['v'], mj.jnp.float64(t), mj.jnp.float64(lr), xb, yb)
                pc, sc['m'], sc['v'], _ = step(pc, sc['m'], sc['v'], mj.jnp.float64(t), mj.jnp.float64(lr), xb, yb)
                dnj = max(float(np.abs(a - np.asarray(b)).max()) for a, b in zip(net.params(), pj))
                djc = max(float(np.abs(np.asarray(a) - np.asarray(b)).max()) for a, b in zip(pj, pc))
                steps.append((ep, t, dnj, djc))
        vn = float(np.mean([np.mean((net.forward(A) - B) ** 2) for A, B in Gv.values()]))
        vj = float(np.mean(mj.group_mse(pj, list(Gv.values()), sse))); vc = float(np.mean(mj.group_mse(pc, list(Gv.values()), sse)))
        epochs.append(dict(ep=ep, val_np=vn, val_jax=vj, val_ctrl=vc, rel_np_jax=abs(vn - vj) / vn, rel_jax_ctrl=abs(vj - vc) / vj,
                           max_dparam_np_jax=steps[-1][2], max_dparam_jax_ctrl=steps[-1][3]))
        print(json.dumps(epochs[-1]), flush=True)
        if ep == 80: opt.lr *= 0.3; lr *= 0.3
        with open(out, 'w') as fh: json.dump(dict(seed=seed, epochs=epochs, steps=steps, wall=time.time() - t0), fh)
    return epochs

if __name__ == '__main__':
    a = sys.argv[1:]; main(int(a[0]), int(a[1]), a[2])
