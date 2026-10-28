"""ml3d/g7/train.py -- THE training code of the 3-D g7 port (JAX): N_2, EXACT port of the 1-D v3 trainer (HOI ml/
Step1_NoML_Step2_NNcorrection_Step3_NNest/train.py at a6643741 = e26e4d3e (byte-identical): build_n2 57-72, _consts_n2
74-85, _groups 87-91, fit 93-127, band_table 129-140, train_n2 142-161, CLI 197-202), spec NN2_3d_g7port_spec.md v3.
Deployed commands (ref_1d_mseas/FETCH_NOTES.md): `train N2 n2_v3 --arch dil2t --train train --val val --rate-weight
--per-run 6 --kmax 6 --epochs 120 --M 512,1024,2048 --device cuda` and the same `--loop` for n2_v3_loop1.

N_2  target per cell and field  y = (u* - u^(k) - dup_k) / s  [variant 'picard', the 1-D target],
                                y = (x_N - dup_k) / s,  x_N = (I - Phi'(u_k))^-1 dup_k  [variant 'newton', spec v3 1b],
     s = max(q, 1e-3) max|dup_k| per field (features.pass_channels); left out: the placeholder records (pass 0 before any
     measured contraction rate: the explicit flag of spec v4 1c, replacing v3's q >= 0.999 value filter), records without
     a root (has_target 0), and the one-step sub-step records (ruling f, 27 Oct: saved for reporting and grouping only; training
     uses the original-dt records, rejected and divergent attempts included); loss mean over cells and fields of w (net - y)^2, w = min(1, max(q, 1e-2)) / mean over the training
     records (--rate-weight); validation mse weighted the same way; Adam(lr 2e-3, weight_decay 1e-6 coupled), StepLR
     (x 0.3 every epochs // 3 epochs), batch 32, 120 epochs, early stopping patience 40 on the validation loss, best state
     kept; init seed 0.  --loop: the '<split>_loop' records are added to both training and validation; the net is trained
     from a fresh init (1-D train.py:153), the trained out-of-loop net enters through the loop records it made.
The optimizer is torch.optim.Adam re-written in JAX operation for operation (torch/optim/adam.py _single_tensor_adam:
grad + wd p; m.lerp_(g, 1 - b1); v = v b2 + (1 - b2) g g; step = lr / (1 - b1^t); denom = sqrt(v) / sqrt(1 - b2^t) + eps;
p -= step m / denom), float32 state, python-float scalars; StepLR chained (lr *= 0.3 at every multiple of step_size).
RESUME (spec 4.4, preemption): the whole loop state is written after every epoch (params, Adam m / v / t, lr, epoch,
best, patience counter, history, the batch generator state); a resumed fit is the uninterrupted fit (test (c)).

  python -B -m ml3d.g7.train N2 <name> --root DATA --models MODELS --variant picard|newton [--loop --after OOF_MODEL]
         [--arch dil2t] [--train train] [--val val] [--rate-weight] [--per-run 6] [--kmax 6] [--epochs 120] [--seed 0]"""
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d.g7 import features as F  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402

BANDS = ((0.0, 1e-2), (1e-2, 1e-1), (1e-1, 0.4), (0.4, 1.0))       # 1-D train.py:28
_F32 = float(np.finfo(np.float32).max)
B1, B2, EPS = 0.9, 0.999, 1e-8                                       # torch.optim.Adam defaults (train.py:101 passes none)
GAMMA = 0.3                                                          # train.py:102


def _cast32(a):
    """float64 array -> float32, or None when the float64 values are non-finite or exceed the float32 range (train.py:33-37)"""
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)) or (a.size and float(np.abs(a).max()) > _F32):
        return None
    return a.astype(np.float32)


# ------------------------------------------------------------------------------------------------ the two targets
def target_of(r, s, variant):
    """the training target of one record (the ONLY variant-dependent line of the port, spec v3 1b):
    'picard'  (u* - u^(k) - dup) / s                                     (1-D train.py:68)
    'newton' (x_N - dup) / s = (I - Phi')^-1 Phi' dup / s               (x_N = (I - Phi')^-1 dup, the Newton increment)
    None when the Newton increment did not reach its tolerance (counted, as a non-finite record)"""
    if variant == 'picard':
        return F.target(r['ustar'], r['u'], r['dup'], s, xp=np)
    if variant == 'newton':
        if float(r.get('newton_ok', 0.0)) != 1.0 or 'xN' not in r:   # unconverged, or L not at the iterate
            return None
        return (r['xN'] - r['dup']) / np.asarray(s)[:, None, None, None]
    raise ValueError(variant)


# ------------------------------------------------------------------------------------------------ N_2 (train.py:57-91)
SUBSTEPS = [False]                   # ruling f (27 Oct): sub-step records are NOT trained on (reporting only); --with-substeps = ablation switch, off


def record_weight(Q):
    """w = min(1, max(q, 1e-2)) before the normalisation by the training mean (ruling d, 27 Oct; v3: max(q, 1e-2))"""
    return np.minimum(1.0, np.maximum(np.asarray(Q, dtype=np.float64), 1e-2))


class _Count:
    """a record stream that counts what it yields and the data rules it saw"""

    def __init__(self, it):
        self.it, self.n, self.rules = it, 0, set()

    def __iter__(self):
        for r in self.it:
            self.n += 1
            self.rules.add(r.get('data_rule'))
            yield r


def keep_record(r, kmax):
    """the record filter (spec v4 1c): k <= kmax, not the placeholder, a root found; sub-steps per SUBSTEPS"""
    if kmax is not None and int(r['k']) > kmax:
        return False
    if int(r.get('placeholder', 0)) == 1 or not int(r.get('has_target', 1)) or 'ustar' not in r:
        return False
    return SUBSTEPS[0] or r.get('kind', 'three') == 'three'


def build_n2(recs, consts=None, kmax=None, dropped=None, variant='picard'):
    """(X list of (23, N, N, N), Y list of (5, N, N, N), q array, N array) from pass records; records with non-finite (or
    float32-overflowing) inputs / targets are dropped and counted in dropped['nonfinite'] (newton: unconverged x_N in
    dropped['newton_unconverged'])"""
    X, Y, Q, Ms = [], [], [], []
    nbad = nnc = 0
    for r in recs:
        if not keep_record(r, kmax):
            continue
        q = float(r['rate'])
        h = float(r['h'])
        n = int(np.shape(r['u'])[-1])
        ch, s = F.pass_channels(r['dup'], r['dup_prev'], r['u'], r['un'], r['kappa'], float(r['gamma']), h,
                                tuple(r['dx']), consts, rate=q, xp=np)
        y = target_of(r, s, variant)
        if y is None:
            nnc += 1
            continue
        x32 = _cast32(ch)
        y32 = _cast32(y)
        if x32 is None or y32 is None:
            nbad += 1
            continue
        X.append(x32)
        Y.append(y32)
        Q.append(q)
        Ms.append(n)
    if dropped is not None:
        dropped['nonfinite'] = dropped.get('nonfinite', 0) + nbad
        if variant == 'newton':
            dropped['newton_unconverged'] = dropped.get('newton_unconverged', 0) + nnc
    return X, Y, np.array(Q), np.array(Ms)


def _consts_n2(recs, kmax):
    """(mu, sd) of the four constant channels over the training records (raw values, before standardisation)"""
    C = []
    for r in recs:
        if not keep_record(r, kmax):
            continue
        h = float(r['h'])
        vel = F.axis_speeds(r['u'], float(r['gamma']), np)
        C.append(np.asarray(F.raw_consts(h, float(np.max(r['kappa'])), vel, tuple(r['dx']), max(float(r['rate']), 1e-3), np)))
    C = np.array(C, dtype=np.float64)
    if not len(C):
        raise ValueError('N2: no training pass records (after the kmax / placeholder / target filters): check --train and that data generate ran')
    C = C[np.all(np.isfinite(C), axis=1)]
    if not len(C):
        raise ValueError('N2: every training record has a non-finite constant channel')
    return C.mean(0), C.std(0) + 1e-12


def _groups(X, Y, W, consume=False):
    """records grouped by grid size n -> {n: (X[N,c,...], Y[N,cout,...], w[N])} (insertion order = first appearance);
    the same arrays as np.array(list) (1-D train.py:87-91).  consume=True (memory only, RULED budget LOG.md section 10):
    the arrays are preallocated and the list entries released as they are copied (peak RAM one set, not two)"""
    idx = {}
    for i, x in enumerate(X):
        idx.setdefault(x.shape[-1], []).append(i)
    out = {}
    for n, ii in idx.items():
        A = np.empty((len(ii),) + X[ii[0]].shape, dtype=X[ii[0]].dtype)
        B = np.empty((len(ii),) + Y[ii[0]].shape, dtype=Y[ii[0]].dtype)
        for j, i in enumerate(ii):
            A[j], B[j] = X[i], Y[i]
            if consume:
                X[i] = Y[i] = None
        out[n] = (A, B, np.array([W[i] for i in ii], dtype=np.float32))
    return out


# ------------------------------------------------------------------------------------------------ fit (train.py:93-127)
def adam_scalars(t, lr):
    """the host-side (python float64) scalars of torch Adam step t: (step_size = lr / (1 - b1^t), sqrt(1 - b2^t))"""
    return lr / (1.0 - B1 ** t), (1.0 - B2 ** t) ** 0.5


def _adam_step(P, M, V, G, step_size, bc2s, wd):
    """torch.optim.Adam(weight_decay=wd), one step, every leaf (torch/optim/adam.py _single_tensor_adam / the foreach
    twin, amsgrad off; the python scalars enter the float32 ops as float32, as torch casts them)"""
    import jax.numpy as jnp
    out = []
    for (p, m, v, g) in zip(P, M, V, G):
        g = g + wd * p                                   # grad.add(param, alpha=weight_decay)
        m = m + (1.0 - B1) * (g - m)                     # exp_avg.lerp_(grad, 1 - beta1)
        v = v * B2 + (1.0 - B2) * (g * g)                # exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        denom = jnp.sqrt(v) / bc2s + EPS                 # (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
        p = p - step_size * (m / denom)                  # param.addcdiv_(exp_avg, denom, value=-step_size)
        out.append((p, m, v))
    return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]


def _flat(P):
    return [a for W, b in P for a in (W, b)]


def _unflat(L):
    return [(L[2 * i], L[2 * i + 1]) for i in range(len(L) // 2)]


def fit(net, G, Gv, epochs, lr=2e-3, wd=1e-6, batch=32, patience=40, seed=0, log=sys.stdout, vchunk=256,
        state_path=None, stop_after=None):
    """Adam on the weighted mse; the weights of G/Gv are per record; returns (best validation loss, best epoch, history).
    The returned net holds the best state.  state_path: per-epoch resume state (stop_after: test hook, leave after that
    epoch as a preempted job would)."""
    import jax
    import jax.numpy as jnp
    if not G or not sum(len(v[0]) for v in G.values()):
        raise ValueError('fit: empty training set')
    if not Gv or not sum(len(v[0]) for v in Gv.values()):
        raise ValueError('fit: empty validation set (early stopping needs one)')
    rng = np.random.default_rng(seed)
    spec, d, form = net.spec, net.d, net.form

    def loss_fn(Pf, a, b, w):
        out = Mo.forward(_unflat(Pf), a, spec, d, form)
        return jnp.mean(w.reshape((-1,) + (1,) * (a.ndim - 1)) * (out - b) ** 2)

    vg = jax.jit(jax.value_and_grad(loss_fn))
    upd = jax.jit(_adam_step)

    @jax.jit
    def vsum(Pf, a, b, w):
        e = w.reshape((-1,) + (1,) * (a.ndim - 1)) * (Mo.forward(_unflat(Pf), a, spec, d, form) - b) ** 2
        return jnp.sum(e)

    Pf = [jnp.asarray(a, jnp.float32) for a in _flat(net.params)]
    Mm = [jnp.zeros_like(a) for a in Pf]
    Vv = [jnp.zeros_like(a) for a in Pf]
    t = 0
    lr_cur = float(lr)
    step_size = max(epochs // 3, 1)
    best = (np.inf, -1, None)
    bad = 0
    hist = []
    ep0 = 0
    done = False
    cfg = dict(epochs=int(epochs), lr=float(lr), wd=float(wd), batch=int(batch), patience=int(patience), seed=int(seed),
               shapes=[list(np.shape(a)) for a in Pf], data=_digest(G, Gv))
    if state_path is not None and os.path.exists(state_path):
        with open(state_path, 'rb') as fh:
            S = pickle.load(fh)
        if S['cfg'] != cfg:
            raise RuntimeError('fit resume: %s was written under another configuration' % state_path)
        Pf = [jnp.asarray(a) for a in S['P']]
        Mm = [jnp.asarray(a) for a in S['M']]
        Vv = [jnp.asarray(a) for a in S['V']]
        t, lr_cur, bad, hist, ep0, done = S['t'], S['lr'], S['bad'], [tuple(h) for h in S['hist']], S['next_ep'], S['done']
        best = (S['best'][0], S['best'][1], None if S['best'][2] is None else [jnp.asarray(a) for a in S['best'][2]])
        rng.bit_generator.state = S['rng']
        print('  resumed %s at epoch %d (best %s at %d, patience counter %d)' % (state_path, ep0, best[0], best[1], bad),
              file=log, flush=True)

    def vloss():
        per = []
        for A, B, w in Gv.values():
            tot = 0.0
            nel = 0
            for i in range(0, len(A), vchunk):
                a, b, ww = A[i:i + vchunk], B[i:i + vchunk], w[i:i + vchunk]
                tot += float(vsum(Pf, jnp.asarray(a), jnp.asarray(b), jnp.asarray(ww)))
                nel += int(np.prod(b.shape))
            per.append(tot / max(nel, 1))
        return float(np.mean(per))

    def save_state(next_ep, fin):
        if state_path is None:
            return
        S = dict(cfg=cfg, P=[np.asarray(a) for a in Pf], M=[np.asarray(a) for a in Mm], V=[np.asarray(a) for a in Vv], t=t,
                 lr=lr_cur, bad=bad, hist=[list(h) for h in hist], next_ep=next_ep, done=fin,
                 best=(best[0], best[1], None if best[2] is None else [np.asarray(a) for a in best[2]]),
                 rng=rng.bit_generator.state)
        tmp = state_path + '.tmp'
        with open(tmp, 'wb') as fh:
            pickle.dump(S, fh, protocol=4)
        os.replace(tmp, state_path)

    for ep in range(ep0, epochs):
        if done:
            break
        tl = 0.0
        cnt = 0
        for n, (A, B, W) in G.items():
            perm = rng.permutation(len(A))
            for i in range(0, len(A), batch):
                idx = perm[i:i + batch]
                loss, gr = vg(Pf, jnp.asarray(A[idx]), jnp.asarray(B[idx]), jnp.asarray(W[idx]))
                t += 1
                ss, b2s = adam_scalars(t, lr_cur)
                Pf, Mm, Vv = upd(Pf, Mm, Vv, gr, jnp.float32(ss), jnp.float32(b2s), jnp.float32(wd))
                tl += float(loss) * len(idx)
                cnt += len(idx)
        if (ep + 1) % step_size == 0:                    # sched.step(): StepLR, lr *= gamma at every step_size epochs
            lr_cur = lr_cur * GAMMA
        vl = vloss()
        hist.append((ep, tl / max(cnt, 1), vl))
        stop = False
        if vl < best[0] - 1e-12:
            best = (vl, ep, [a for a in Pf])
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                stop = True
        save_state(ep + 1, stop or ep + 1 >= epochs)
        if stop:
            break
        if ep % 10 == 0:
            print('  epoch %4d train %.3e val %.3e' % (ep, tl / max(cnt, 1), vl), file=log, flush=True)
        if stop_after is not None and ep >= stop_after:
            return None
    if best[2] is None:
        raise RuntimeError('fit: no finite validation loss in %d epochs (last: %s); nothing to save' % (len(hist), hist[-1] if hist else None))
    net.set_params(_unflat([np.asarray(a) for a in best[2]]))
    return best[0], best[1], hist


def zero_net_loss(Gv):
    """the validation functional of fit (mean over groups of the group's weighted mse) at net output 0"""
    return float(np.mean([float(np.sum(w.astype(np.float64)[:, None] * B.reshape(len(B), -1).astype(np.float64) ** 2))
                          / max(B.size, 1) for A, B, w in Gv.values()]))


def _digest(G, Gv):
    h = hashlib.sha256()
    for D in (G, Gv):
        for n, (a, b, w) in D.items():
            for x in (a, b, w):
                h.update(repr((np.shape(x), str(np.asarray(x).dtype))).encode())
                h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def band_table(net, X, Y, Q, Ms):
    """explained variance of the N_2 target by contraction-rate band (and by grid size N): the 1-D screening test"""
    res = np.array([float(np.mean((net.infer(x) - y) ** 2)) for x, y in zip(X, Y)])
    tot = np.array([float(np.mean(y ** 2)) for y in Y])
    out = {}
    for M in sorted(set(Ms.tolist())) + ['all']:
        m0 = (Ms == M) if M != 'all' else np.ones(len(Ms), bool)
        row = {}
        for lo, hi in BANDS:
            m = m0 & (Q >= lo) & (Q < hi)
            den = float(tot[m].mean()) if m.sum() else 0.0
            row["q[%s,%s)" % (lo, hi)] = (float(1 - res[m].mean() / den) if m.sum() and den > 0 and np.isfinite(den) else None, int(m.sum()))
        out[str(M)] = row
    return out


def _sha(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def require_after(root, splits, after, variant):
    """the in-loop round's precondition (test (d)): the out-of-loop model is complete, of this variant, and every
    '<split>_loop' run was made with exactly its weights in the loop"""
    if after is None:
        raise SystemExit('REFUSED: --loop needs --after <the trained out-of-loop model of this variant>')
    mp = os.path.join(after, 'manifest.json')
    if not os.path.exists(mp):
        raise SystemExit('REFUSED: %s has no manifest (the out-of-loop net is not trained)' % after)
    m = Mo.load_manifest(after)
    if m.get('complete') is not True or m.get('variant') != variant or m.get('data', {}).get('loop'):
        raise SystemExit('REFUSED: %s is not a complete out-of-loop %s model' % (after, variant))
    w = _sha(os.path.join(after, 'weights.pkl'))
    from ml3d.g7 import data as D
    n = 0
    for sp in splits:
        if not sp.endswith('_loop'):
            continue
        for case, lab, dd, mm in D.runs(root, sp) or []:
            ln = mm.get('loop_net') or {}
            if ln.get('weights_sha256') != w:
                raise SystemExit('REFUSED: %s was made with loop net %s, not %s' % (dd, ln.get('weights_sha256'), w))
            n += 1
    if n == 0:
        raise SystemExit('REFUSED: no in-loop runs under %s' % root)
    return w


def train_n2(name, root, models, arch='dil2t', train_split='train', val_split='val', per_run=None, kmax=6, epochs=120,
             rate_weight=True, loop=False, seed=0, variant='picard', after=None, log=sys.stdout, stop_after=None,
             warm_start=None):
    """warm_start (OFF by default; Sanaa 27 Oct, ruling 4: prepared for a later rerun, not used by this campaign): the
    directory of a trained model of the same shape whose weights replace the fresh init; None = the 1-D fresh init
    (train.py:153), bit-identical to the code without the option"""
    from ml3d.g7 import data as D
    D.set_variant(variant)                               # the record folders n2_v3_3d_<variant>_{base,loop1}
    tr_s = ','.join([train_split] + ([train_split + '_loop'] if loop else []))
    va_s = ','.join([val_split] + ([val_split + '_loop'] if loop else []))
    after_sha = require_after(root, tr_s.split(',') + va_s.split(','), after, variant) if loop else None
    d = os.path.join(models, name)
    mp = os.path.join(d, 'manifest.json')
    if os.path.exists(mp) and Mo.load_manifest(d).get('complete') is True:
        print('N2 %s: complete model exists (%s); nothing to do' % (name, d), file=log, flush=True)
        return Mo.load_net(d), Mo.load_manifest(d)
    per_run = D.PER_RUN if per_run is None else per_run
    # the records are STREAMED from disk (D.iter_passes, the same records in the same order as load_passes): pass 1 the
    # constants, pass 2 the float32 channels; only the channels are held (memory: v4 records carry both targets)
    consts = _consts_n2(D.iter_passes(tr_s, root, None, per_run, kmax, seed), kmax)
    dtr, dva = {}, {}
    tr, va = _Count(D.iter_passes(tr_s, root, None, per_run, kmax, seed)), _Count(D.iter_passes(va_s, root, None, per_run, kmax, seed))
    X, Y, Q, M_ = build_n2(tr, consts, kmax, dtr, variant)
    Xv, Yv, Qv, Mv = build_n2(va, consts, kmax, dva, variant)
    print('N2 %s: dropped records: train %s, val %s' % (name, dtr, dva), file=log, flush=True)
    if not X:
        raise ValueError('N2 %s: empty training set (%d pass records read from %s, %s dropped)' % (name, tr.n, tr_s, dtr))
    if not Xv:
        raise ValueError('N2 %s: empty validation set (%d pass records read from %s, %s dropped)' % (name, va.n, va_s, dva))
    # the record weight (ruling d, 27 Oct: capped at 1, a ruled departure from v3's max(q, 1e-2), T1:152): divergent
    # records (q > 1, kept by spec v4 1c) weigh no more than a q = 1 record; normalised by the training mean as before
    W = record_weight(Q) if rate_weight else np.ones(len(Q))
    Wv = record_weight(Qv) if rate_weight else np.ones(len(Qv))
    Wv = Wv / W.mean()
    W = W / W.mean()
    net = Mo.build('N2', arch, X[0].shape[0], Y[0].shape[0], d=3, seed=seed, name=name)
    warm = None
    if warm_start is not None:                           # ruling 4 switch (off by default)
        Pw = Mo.load_params(warm_start)
        if [tuple(np.shape(a)) for a in _flat(Pw)] != [tuple(np.shape(a)) for a in _flat(net.params)]:
            raise SystemExit('REFUSED: --warm-start %s has another shape' % warm_start)
        net.set_params(Pw)
        warm = dict(dir=warm_start, weights_sha256=_sha(os.path.join(warm_start, 'weights.pkl')))
    print('N2 %s (%s, %d MAC/cell): train %d records (n = %s) val %d; target rms %.3f; loop=%s rate_weight=%s variant=%s' % (
        name, arch, net.macs_per_point(), len(X), sorted(set(M_.tolist())), len(Xv),
        np.sqrt(np.mean(np.concatenate([y.ravel() for y in Y]).astype(np.float64) ** 2)), loop, rate_weight, variant),
        file=log, flush=True)
    os.makedirs(os.path.join(d, 'state'), exist_ok=True)
    Gv = _groups(Xv, Yv, Wv)
    r = fit(net, _groups(X, Y, W, consume=True), Gv, epochs, seed=seed, log=log,
            state_path=os.path.join(d, 'state', 'fit_state.pkl'), stop_after=stop_after)
    if r is None:
        return None, None
    best, ep, hist = r
    bt = band_table(net, Xv, Yv, Qv, Mv)
    print('N2 %s: val loss %.4e at epoch %d; band table (all): %s' % (name, best, ep,
          [(k, None if v[0] is None else round(v[0], 2)) for k, v in bt['all'].items()]), file=log, flush=True)
    zero_val = zero_net_loss(Gv)                          # the do-nothing (net = 0) value of the same functional
    meta = dict(kind='N2', arch=arch, cin=int(net.meta['cin']), cout=int(net.meta['cout']), features_version=F.FEATURES_VERSION,
                channels=F.N2_CHANNELS, consts=(consts[0].tolist(), consts[1].tolist()), macs_per_point=net.macs_per_point(),
                variant=variant,
                target=('(u*-u^(k)-dup)/s' if variant == 'picard' else '(x_N-dup)/s, x_N = (I-Phi\')^-1 dup') +
                ', s = max(q,1e-3) max|dup| per field',
                loss=('mse weighted by max(q,1e-2)' if rate_weight else 'mse'),
                data=dict(train=tr_s, val=va_s, root=root, per_run=per_run, kmax=kmax, loop=loop, substeps=SUBSTEPS[0],
                          data_rule=sorted(map(str, tr.rules)), n_read_train=tr.n, n_read_val=va.n, n_train=len(X),
                          n_val=len(Xv), dropped_train=dtr, dropped_val=dva, loop_after=after, loop_after_weights_sha256=after_sha),
                warm_start=warm, form=net.form,
                epochs=epochs, best_epoch=ep, best_val=best, zero_net_val=zero_val, history=hist, band_table=bt, seed=seed,
                optimizer=dict(name='Adam (torch semantics)', lr=2e-3, weight_decay=1e-6, betas=[B1, B2], eps=EPS),
                schedule=dict(name='StepLR', step_size=max(epochs // 3, 1), gamma=GAMMA), batch=32, patience=40,
                precision='float32 params / forward (lax.Precision.HIGHEST), float64 features', date=time.strftime('%Y-%m-%d %H:%M'),
                complete=True)
    Mo.save_net(d, net, meta)
    print('saved', d, file=log, flush=True)
    return net, meta


def check_model(d, variant, loop):
    """a training stage is done only if its model is complete, loadable, of the variant / round asked, with a finite best
    validation loss below the zero net's and a non-empty training and validation set"""
    mp = os.path.join(d, 'manifest.json')
    if not os.path.exists(mp):
        return False, 'no manifest'
    m = Mo.load_manifest(d)
    try:
        Mo.load_net(d)
    except Exception as e:                               # noqa: BLE001
        return False, 'weights do not load: %s' % e
    probs = []
    if m.get('complete') is not True:
        probs.append('not complete')
    if m.get('variant') != variant:
        probs.append('variant %r' % m.get('variant'))
    if bool(m.get('data', {}).get('loop')) != bool(loop):
        probs.append('loop %r' % m.get('data', {}).get('loop'))
    bv, zv = float(m.get('best_val', float('nan'))), float(m.get('zero_net_val', float('nan')))
    if not (np.isfinite(bv) and np.isfinite(zv)):
        probs.append('non-finite best/zero val')
    elif not bv < zv:
        probs.append('best val %.4g is not below the zero net %.4g' % (bv, zv))
    if not (m.get('data', {}).get('n_train') and m.get('data', {}).get('n_val')):
        probs.append('empty train / val')
    return not probs, '; '.join(probs)


def _cli(a):
    if not a or '--help' in a or '-h' in a:
        print(__doc__)
        return 0
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
    kind, name = a[0], a[1]
    if kind == 'check':                                  # the stage gate of a training stage: exit 0 = a valid model
        ok, why = check_model(name, a[a.index('--variant') + 1], a[a.index('--loop') + 1] == '1')
        print('check %s: %s' % (name, 'ok' if ok else 'FAILED: ' + why), flush=True)
        return 0 if ok else 2

    def opt(k, dflt, f=str):
        return f(a[a.index(k) + 1]) if k in a else dflt
    if kind != 'N2':
        raise SystemExit('train: kind must be N2 (the 3-D port has no N3 here), got %r' % kind)
    if '--with-substeps' in a:                        # 28 Oct: sub-step records live in the separate s_<j>.npz draw
        raise SystemExit('--with-substeps: the training files (r_<j>.npz) hold original-dt records only since 28 Oct; '
                         'the sub-step draw (s_<j>.npz) is not loadable for training')
    root, models = opt('--root', None), opt('--models', None)
    if not root or not models:
        raise SystemExit('--root and --models are required')
    train_n2(name, root, models, opt('--arch', 'dil2t'), opt('--train', 'train'), opt('--val', 'val'), opt('--per-run', None, int),
             opt('--kmax', 6, int), opt('--epochs', 120, int), '--rate-weight' in a, '--loop' in a, opt('--seed', 0, int),
             opt('--variant', 'picard'), opt('--after', None), warm_start=opt('--warm-start', None))
    return 0


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
