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
     kept; init seed 0.  --loop: the '<split>_loop' records are added to both training and validation; the net is
     WARM-STARTED from the variant's trained out-of-loop net (--after; Sanaa 28 Oct, for cost: replaces v3's fresh init,
     1-D train.py:153), with the parent's constant-channel normaliser; same recipe as out of loop.
The optimizer is torch.optim.Adam re-written in JAX operation for operation (torch/optim/adam.py _single_tensor_adam:
grad + wd p; m.lerp_(g, 1 - b1); v = v b2 + (1 - b2) g g; step = lr / (1 - b1^t); denom = sqrt(v) / sqrt(1 - b2^t) + eps;
p -= step m / denom), float32 state, python-float scalars; StepLR chained (lr *= 0.3 at every multiple of step_size).
RESUME (spec 4.4, preemption): the whole loop state is written after every epoch (params, Adam m / v / t, lr, epoch,
best, patience counter, history, the batch generator state); a resumed fit is the uninterrupted fit (test (c)).

  python -B -m ml3d.g7.train N2 <name> --root DATA --models MODELS --variant picard|newton [--loop --after OOF_MODEL]
         [--arch dil2t] [--train train] [--val val] [--rate-weight] [--per-run 6] [--kmax 6] [--epochs 120] [--seed 0]
         [--exclude-families SLABp (the DEFAULT since 30 Oct) | none | F1,F2]
FAMILY FILTER (Sanaa 30 Oct, ruling (i); ml3d/g7/famfilter.py): records of the excluded families (default SLABp, the
slab removed from the 3-D lane) are dropped from every pass (constants, train, val) BEFORE every other filter; the
exclusion and the per (split, family) read counts are written into the manifest (data.family_filter) and, when it is
not empty, into fit's resume cfg ('none' leaves the cfg exactly as before).  `check --exclude-families X` also asserts
the model's recorded filter."""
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

from ml3d.g7 import famfilter as FF  # noqa: E402
from ml3d.g7 import features as F  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402

BANDS = ((0.0, 1e-2), (1e-2, 1e-1), (1e-1, 0.4), (0.4, 1.0))       # 1-D train.py:28
BANDS_ALL = BANDS + ((1.0, float('inf')),)   # audit 6 (28 Oct): every band table also shows q >= 1 (divergent secants)
_F32 = float(np.finfo(np.float32).max)
B1, B2, EPS = 0.9, 0.999, 1e-8                                       # torch.optim.Adam defaults (train.py:101 passes none)
GAMMA = 0.3                                                          # train.py:102
LR = 2e-3                                                            # train.py:101 (the full recipe)
# the in-loop WARM-STAGE recipe (28 Oct night, supervisor default unless Sanaa overrides; the 1-D nn23 warm-stage
# convention as ONE run instead of its sweep): lr = lr* / 3, epochs = E* / 2, StepLR x0.3 at the same relative points
# (every epochs // 3), patience 40, batch 32, wd 1e-6 unchanged
WARM_LR_DIV, WARM_EPOCH_DIV = 3.0, 2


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
    """the record filter (spec v4 1c): k <= kmax, not the placeholder, a root found; sub-steps per SUBSTEPS.  The placeholder
    flag must be PRESENT (L026: a missing flag used to default to 0 = trained); the loader (data.iter_passes) gives the
    rebuilt flag (Job 2 fixes spec, ruling 1)"""
    if kmax is not None and int(r['k']) > kmax:
        return False
    if 'placeholder' not in r:
        raise ValueError('keep_record: a record without its placeholder flag (k %s, %s/%s pos %s)' % (
            r.get('k'), r.get('case'), r.get('label'), r.get('pos')))
    if int(r['placeholder']) == 1 or not int(r.get('has_target', 1)) or 'ustar' not in r:
        return False
    if r.get('data_rule') == 'g7' and int(r['k']) == 0 and r.get('kind', 'three') == 'three' and 'q_in_unknown' not in r:
        raise ValueError('keep_record: a g7 pass-0 record not passed through the loader rebuild (no q_in_unknown; L026)')
    if int(r.get('q_in_unknown', 0)) == 1:             # the loader's flag (data.apply_rebuild): the pass-0 q_in = min(1, p)
        return False                                    # cannot be rebuilt (p undecidable after a NaN event, defect 1)
    return SUBSTEPS[0] or r.get('kind', 'three') == 'three'


def record_q(r):
    """THE q of a training record: its `q_in` (the value rhem3.g7_q_in fed / would have fed the net), never `rate`; a
    training record without it is refused (L026)"""
    if r.get('q_in') is None:
        raise ValueError('record without q_in (k %s, %s/%s pos %s): the trainer reads q_in only' % (
            r.get('k'), r.get('case'), r.get('label'), r.get('pos')))
    return float(r['q_in'])


def _rid(r):
    """a record's identity in a load (the population check of _consts_n2 against build_n2)"""
    return (r.get('split'), r.get('case'), r.get('label'), r.get('pos'), int(r['k']))


def n2_record(r, consts, kmax, variant):
    """ONE record through the trainer's filters: ('keep', x32, y32, q, n) or (reason,), reason 'skip' (keep_record),
    'newton_unconverged', 'nonfinite' (non-finite or float32-overflowing channels / target).  The ONE definition of the
    trained population: build_n2 and _consts_n2 both call it (audit 5, lesson 1).  q = record_q(r) = the record's `q_in`
    (rhem3.g7_q_in at write time = the q the net is fed online; ruling 3 as clarified 28 Oct); a NaN q gives NaN channels
    (features.pass_channels: max(nan, 1e-3) = nan -- NaN FIRST is load-bearing) and the record is dropped as 'nonfinite'."""
    if not keep_record(r, kmax):
        return ('skip',)
    if r.get('data_rule') == 'tight':                    # spec v2 low item: refuse loudly
        raise SystemExit('REFUSED: records of the tight data rule (the v3 ablation off switch) carry no net-fed q (q_in is '
                         'NaN there: no net, no g7 gate secant); the trainer reads q_in only (spec v2, item 3 prime), so tight '
                         'records cannot be trained on.  Use --data-rule g7 records.')
    q = record_q(r)
    h = float(r['h'])
    n = int(np.shape(r['u'])[-1])
    ch, s = F.pass_channels(r['dup'], r['dup_prev'], r['u'], r['un'], r['kappa'], float(r['gamma']), h,
                            tuple(r['dx']), consts, rate=q, xp=np)
    y = target_of(r, s, variant)
    if y is None:
        return ('newton_unconverged',)
    x32 = _cast32(ch)
    y32 = _cast32(y)
    if x32 is None or y32 is None:
        return ('nonfinite',)
    return ('keep', x32, y32, q, n)


def build_n2(recs, consts=None, kmax=None, dropped=None, variant='picard', ids=None, tally=None):
    """(X list of (23, N, N, N), Y list of (5, N, N, N), q array, N array) from pass records; records with non-finite (or
    float32-overflowing) inputs / targets are dropped and counted in dropped['nonfinite'] (newton: unconverged x_N in
    dropped['newton_unconverged']).  ids: a list that receives the kept records' identities; tally: {split/case/label:
    [read, trained]} per run (audit 7)"""
    X, Y, Q, Ms = [], [], [], []
    nbad = nnc = 0
    for r in recs:
        o = n2_record(r, consts, kmax, variant)
        if tally is not None:
            t_ = tally.setdefault('%s/%s/%s' % (r.get('split'), r.get('case'), r.get('label')), [0, 0])
            t_[0] += 1
            t_[1] += int(o[0] == 'keep')
        if o[0] == 'skip':
            continue
        if o[0] == 'newton_unconverged':
            nnc += 1
            continue
        if o[0] == 'nonfinite':
            nbad += 1
            continue
        _, x32, y32, q, n = o
        X.append(x32)
        Y.append(y32)
        Q.append(q)
        Ms.append(n)
        if ids is not None:
            ids.append(_rid(r))
    if dropped is not None:
        dropped['nonfinite'] = dropped.get('nonfinite', 0) + nbad
        if variant == 'newton':
            dropped['newton_unconverged'] = dropped.get('newton_unconverged', 0) + nnc
    return X, Y, np.array(Q), np.array(Ms)


def _consts_n2(recs, kmax, variant='picard', ids=None):
    """(mu, sd) of the four constant channels over EXACTLY the records build_n2 trains on (audit 5, lesson 1: the same
    n2_record filter -- keep_record, a target of this variant, finite float32 channels and target; the channels are tested
    with the fixed divisor: standardising finite constants keeps them finite), raw values before standardisation.
    ids: a list that receives the identities of those records (train_n2 checks that build_n2 kept the same list)."""
    C = []
    for r in recs:
        if n2_record(r, None, kmax, variant)[0] != 'keep':
            continue
        h = float(r['h'])
        vel = F.axis_speeds(r['u'], float(r['gamma']), np)
        C.append(np.asarray(F.raw_consts(h, float(np.max(r['kappa'])), vel, tuple(r['dx']), max(record_q(r), 1e-3), np)))
        if ids is not None:
            ids.append(_rid(r))
    C = np.array(C, dtype=np.float64)
    if not len(C):
        raise ValueError('N2: no training pass records (after the kmax / placeholder / target / finiteness filters): check --train and that data generate ran')
    if not np.all(np.isfinite(C)):                       # cannot happen: n2_record keeps finite constant channels only
        raise ValueError('N2: a kept training record has a non-finite constant channel')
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


_VSUM = {}


def _vsum_fn(spec, d, form):
    """the jitted per-chunk sum of the weighted squared error (fit's validation functional), one per net shape"""
    key = (tuple(tuple(s) for s in spec), int(d), form)
    if key not in _VSUM:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def vsum(Pf, a, b, w):
            e = w.reshape((-1,) + (1,) * (a.ndim - 1)) * (Mo.forward(_unflat(Pf), a, spec, d, form) - b) ** 2
            return jnp.sum(e)
        _VSUM[key] = vsum
    return _VSUM[key]


def val_loss(Pf, Gv, spec, d, form, vchunk=256):
    """THE validation functional (fit's early-stopping loss): mean over grid groups of the group's weighted mse, float32
    forward in chunks of vchunk records; Pf = the flat float32 parameter list"""
    import jax.numpy as jnp
    vsum = _vsum_fn(spec, d, form)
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


def net_val_loss(net, Gv, vchunk=256):
    """val_loss of a net's current parameters (the in-loop parent's epoch-0 record)"""
    import jax.numpy as jnp
    return val_loss([jnp.asarray(a, jnp.float32) for a in _flat(net.params)], Gv, net.spec, net.d, net.form, vchunk)


def fit(net, G, Gv, epochs, lr=2e-3, wd=1e-6, batch=32, patience=40, seed=0, log=sys.stdout, vchunk=256,
        state_path=None, stop_after=None, parent_sha=None, init_kind=None, family_exclude=()):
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
    if parent_sha is not None:                           # the in-loop warm start: a state file of another parent's run
        cfg['parent_weights_sha256'] = str(parent_sha)   # must not resume (28 Oct); None = the cfg as before
    if init_kind is not None:                            # in-loop: 'warm' | 'fresh' -- a state of the other kind refuses
        cfg['init_kind'] = str(init_kind)
    if family_exclude:                                   # the family filter (30 Oct): () = the cfg as before
        cfg['family_exclude'] = sorted(map(str, family_exclude))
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
        return val_loss(Pf, Gv, spec, d, form, vchunk)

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
    """sha256 of the train + val arrays (fit's resume cfg).  The bytes are fed through the buffer protocol (a zero-copy
    memoryview), never via x.tobytes(): tobytes() copied the whole group (2525 x 23 x 64^3 float32 = 57 GiB for the
    in-loop Picard train set) and pushed Job 2P (27285019) past --mem=192G (OOM, DIAG_20261030_2P_OOM.md).  The hashed
    byte stream is identical, so the digest -- and every fit_state.pkl cfg written under it -- is unchanged."""
    h = hashlib.sha256()
    for D in (G, Gv):
        for n, (a, b, w) in D.items():
            for x in (a, b, w):
                h.update(repr((np.shape(x), str(np.asarray(x).dtype))).encode())
                x = np.ascontiguousarray(x)              # a no-op (no copy) for _groups' arrays, which are C-contiguous
                h.update(memoryview(x).cast('B') if (x.ndim and x.size) else x.tobytes())   # 0-d / empty: tiny
    return h.hexdigest()


def band_table(net, X, Y, Q, Ms):
    """explained variance of the N_2 target by contraction-rate band (and by grid size N): the 1-D screening test; the
    bands are BANDS_ALL = the 1-D bands + q[1.0,inf) (audit 6: q >= 1 records are shown, not left out)"""
    res = np.array([float(np.mean((net.infer(x) - y) ** 2)) for x, y in zip(X, Y)])
    tot = np.array([float(np.mean(y ** 2)) for y in Y])
    out = {}
    for M in sorted(set(Ms.tolist())) + ['all']:
        m0 = (Ms == M) if M != 'all' else np.ones(len(Ms), bool)
        row = {}
        for lo, hi in BANDS_ALL:
            m = m0 & (Q >= lo) & (Q < hi)
            den = float(tot[m].mean()) if m.sum() else 0.0
            row["q[%s,%s)" % (lo, hi)] = (float(1 - res[m].mean() / den) if m.sum() and den > 0 and np.isfinite(den) else None, int(m.sum()))
        out[str(M)] = row
    return out


def _sha(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def warm_parent(after, variant):
    """the in-loop round's warm start (Sanaa 28 Oct): the variant's trained out-of-loop net at `after` -> (params,
    (mu, sd), info).  Refused unless its manifest is complete, of this variant, out of loop, and names the sha256 of its
    weights file, which must match the bytes on disk (no default, L026)"""
    if after is None or not os.path.exists(os.path.join(after, 'manifest.json')) or \
            not os.path.exists(os.path.join(after, 'weights.pkl')):
        raise SystemExit('REFUSED: the in-loop training warm-starts from the out-of-loop checkpoint: %s has no '
                         'manifest / weights.pkl' % after)
    m = Mo.load_manifest(after)
    if m.get('complete') is not True or m.get('variant') != variant or m.get('data', {}).get('loop'):
        raise SystemExit('REFUSED: %s is not a complete out-of-loop %s model' % (after, variant))
    want, got = m.get('weights_sha256'), _sha(os.path.join(after, 'weights.pkl'))
    if not want or want != got:
        raise SystemExit('REFUSED: %s: weights.pkl sha256 %s, its manifest says %s' % (after, got, want))
    if not m.get('consts'):
        raise SystemExit('REFUSED: %s: no constant-channel normaliser in its manifest' % after)
    consts = (np.asarray(m['consts'][0], dtype=np.float64), np.asarray(m['consts'][1], dtype=np.float64))
    return Mo.load_params(after), consts, dict(parent=after, parent_name=m.get('name'), weights_sha256=got,
                                               parent_best_val=m.get('best_val'), parent_best_epoch=m.get('best_epoch'),
                                               consts='parent', init='warm from the out-of-loop best checkpoint')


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
             warm_start=None, init='warm', exclude_families=None):
    """loop=True (in-loop round, Sanaa 28 Oct): ALWAYS warm-started from `after` (warm_parent: the out-of-loop best
    checkpoint, sha-checked), with the parent's (mu, sd) for the four constant channels; no fresh-init in-loop run.
    warm_start (out-of-loop only; OFF by default, ruling 4 of 27 Oct): a trained model of the same shape whose weights
    replace the fresh init; None = the 1-D fresh init (train.py:153), bit-identical to the code without the option.
    init (loop only): 'warm' (the default: the warm-stage recipe lr = LR / 3, epochs // 2) | 'fresh' (the ruled
    fallback of train_loop_stage: fresh init seed 0, the full recipe, the run's own constants)
    exclude_families: famfilter.parse input (None = the default, SLABp out; 'none' = every family)"""
    from ml3d.g7 import data as D
    excl = FF.parse(exclude_families)
    D.set_variant(variant)                               # the record folders n2_v3_3d_<variant>_{base,loop1}
    tr_s = ','.join([train_split] + ([train_split + '_loop'] if loop else []))
    va_s = ','.join([val_split] + ([val_split + '_loop'] if loop else []))
    after_sha = require_after(root, tr_s.split(',') + va_s.split(','), after, variant) if loop else None
    parent = None
    if init not in ('warm', 'fresh') or (init == 'fresh' and not loop):
        raise ValueError('train_n2: init %r (fresh is the in-loop fallback only)' % (init,))
    warm_loop = loop and init == 'warm'
    lr_run = LR / WARM_LR_DIV if warm_loop else LR
    epochs_run = max(int(epochs) // WARM_EPOCH_DIV, 1) if warm_loop else int(epochs)
    recipe = dict(kind=('in-loop warm stage' if warm_loop else ('in-loop fresh fallback' if loop else 'out of loop')),
                  init=('warm' if warm_loop else 'fresh'), lr=lr_run, epochs=epochs_run, step_size=max(epochs_run // 3, 1),
                  gamma=GAMMA, patience=40, batch=32, weight_decay=1e-6,
                  rule=('lr* / 3, E* / 2, StepLR x0.3 every epochs // 3 (1-D nn23 warm-stage convention, one run)'
                        if warm_loop else 'v3: lr 2e-3, StepLR x0.3 every epochs // 3'))
    if loop and warm_start is not None:
        raise SystemExit('REFUSED: --warm-start with --loop: the in-loop round warm-starts from --after only')
    if warm_loop:
        parent = warm_parent(after, variant)            # (params, consts, info); refuses before any data is read
        if parent[2]['weights_sha256'] != after_sha:
            raise SystemExit('REFUSED: the loop records were made with %s, the parent checkpoint is %s' % (
                after_sha, parent[2]['weights_sha256']))
    d = os.path.join(models, name)
    mp = os.path.join(d, 'manifest.json')
    if os.path.exists(mp) and Mo.load_manifest(d).get('complete') is True:
        if loop and not warm_loop and (Mo.load_manifest(d).get('data') or {}).get('loop_after_weights_sha256') != after_sha:
            raise SystemExit('REFUSED: %s exists but was trained on loop records of another net (move it aside)' % d)
        if parent is not None:                           # an existing in-loop model must come from THIS parent
            ws_ = Mo.load_manifest(d).get('warm_start') or {}
            if ws_.get('weights_sha256') != parent[2]['weights_sha256']:
                raise SystemExit('REFUSED: %s exists but was warm-started from %s, the current --after is %s (move it '
                                 'aside to redo)' % (d, ws_.get('weights_sha256'), parent[2]['weights_sha256']))
        if not FF.same((Mo.load_manifest(d).get('data') or {}).get('family_filter'), excl):
            raise SystemExit('REFUSED: %s exists but was trained under family filter %s, asked exclude %s (move it aside)' % (
                d, (Mo.load_manifest(d).get('data') or {}).get('family_filter'), list(excl)))
        print('N2 %s: complete model exists (%s); nothing to do' % (name, d), file=log, flush=True)
        return Mo.load_net(d), Mo.load_manifest(d)
    per_run = D.PER_RUN if per_run is None else per_run
    # the records are STREAMED from disk (D.iter_passes, the same records in the same order as load_passes): pass 1 the
    # constants, pass 2 the float32 channels; only the channels are held (memory: v4 records carry both targets)
    ids_c, ids_t = [], []
    fcount = {}                                         # the family filter's read counts (build pass only)
    consts = _consts_n2(FF.filtered(D.iter_passes(tr_s, root, None, per_run, kmax, seed), excl), kmax, variant, ids_c)
    consts_own = consts
    if parent is not None:                               # the warm start keeps the parent's standardisation (the warm
        consts = parent[1]                               # weights were trained on it; 1-D nn23 warm stages do the same);
    #                                                      the in-loop population's own (mu, sd) is still computed on
    #                                                      exactly the trained records (ids check below) and recorded
    dtr, dva = {}, {}
    ptr, pva = {}, {}
    tr = _Count(FF.filtered(D.iter_passes(tr_s, root, None, per_run, kmax, seed), excl, fcount))
    va = _Count(FF.filtered(D.iter_passes(va_s, root, None, per_run, kmax, seed), excl, fcount))
    X, Y, Q, M_ = build_n2(tr, consts, kmax, dtr, variant, ids_t, ptr)
    Xv, Yv, Qv, Mv = build_n2(va, consts, kmax, dva, variant, None, pva)
    if ids_c != ids_t:                                   # audit 5: the constants' population IS the trained population
        raise ValueError('N2 %s: the constant-channel normaliser saw %d records, training kept %d (or another set)' % (
            name, len(ids_c), len(ids_t)))
    print('N2 %s: family filter: exclude %s; drawn records read per split/family: kept %s, excluded %s' % (
        name, list(excl) or 'none', fcount.get('kept'), fcount.get('excluded')), file=log, flush=True)
    print('N2 %s: dropped records: train %s, val %s' % (name, dtr, dva), file=log, flush=True)
    for lab_, P_ in (('train', ptr), ('val', pva)):      # audit 7: per run, drawn records read vs trained
        for k_ in sorted(P_):
            print('N2 %s: %s run %s: %d drawn records read, %d trained' % (name, lab_, k_, P_[k_][0], P_[k_][1]),
                  file=log, flush=True)
    rebuild = {k_: {a: b for a, b in v.items() if a != '_flags'} for k_, v in D.REBUILD_LOG.items()}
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
    if parent is not None:                               # the in-loop warm start (Sanaa 28 Oct)
        Pw = parent[0]
        if [tuple(np.shape(a)) for a in _flat(Pw)] != [tuple(np.shape(a)) for a in _flat(net.params)]:
            raise SystemExit('REFUSED: the out-of-loop parent %s has another shape' % after)
        net.set_params(Pw)
        pm_ = Mo.load_manifest(after)
        drift = (np.abs(consts_own[0] - parent[1][0]) / parent[1][1]).tolist()   # |mu_inloop - mu_parent| / sd_parent
        warm = dict(parent[2], consts_inloop_population=(consts_own[0].tolist(), consts_own[1].tolist()),
                    consts_drift=drift, consts_drift_rule='|mu_inloop - mu_parent| / sd_parent per constant (record only)',
                    consts_population_parent=(pm_.get('data') or {}).get('consts_population'),
                    consts_population_parent_splits=(pm_.get('data') or {}).get('train'))
    if warm_start is not None:                           # ruling 4 switch (off by default; out of loop only)
        Pw = Mo.load_params(warm_start)
        if [tuple(np.shape(a)) for a in _flat(Pw)] != [tuple(np.shape(a)) for a in _flat(net.params)]:
            raise SystemExit('REFUSED: --warm-start %s has another shape' % warm_start)
        net.set_params(Pw)
        warm = dict(dir=warm_start, weights_sha256=_sha(os.path.join(warm_start, 'weights.pkl')))
    print('N2 %s: recipe %s' % (name, json.dumps(recipe)), file=log, flush=True)
    # target rms (a log line only): a running float64 sum of squares over the records -- no concatenated float64 copy
    # of the whole target set (61.7 GiB transient in the 2525-record in-loop round, DIAG_20261030_2P_OOM.md section 6)
    ssq = sum(float(np.sum(np.square(y, dtype=np.float64))) for y in Y)
    nel = sum(int(y.size) for y in Y)
    print('N2 %s (%s, %d MAC/cell): train %d records (n = %s) val %d; target rms %.3f; loop=%s rate_weight=%s variant=%s' % (
        name, arch, net.macs_per_point(), len(X), sorted(set(M_.tolist())), len(Xv),
        np.sqrt(ssq / max(nel, 1)), loop, rate_weight, variant),
        file=log, flush=True)
    os.makedirs(os.path.join(d, 'state'), exist_ok=True)
    Gv = _groups(Xv, Yv, Wv)
    if parent is not None:                               # record only (no gate): the parent itself on the in-loop val set
        warm['parent_val_epoch0'] = net_val_loss(net, Gv)
        warm['parent_val_epoch0_set'] = va_s
        print('N2 %s: warm parent %s: val loss %.4e at epoch 0 on %s (before training); constant drift |mu_inloop - '
              'mu_parent| / sd_parent = %s' % (name, after, warm['parent_val_epoch0'], va_s,
                                               ['%.3g' % x for x in warm['consts_drift']]), file=log, flush=True)
    r = fit(net, _groups(X, Y, W, consume=True), Gv, epochs_run, lr=lr_run, seed=seed, log=log,
            state_path=os.path.join(d, 'state', 'fit_state.pkl'), stop_after=stop_after,
            parent_sha=(parent[2]['weights_sha256'] if parent is not None else after_sha),
            init_kind=(recipe['init'] if loop else None), family_exclude=excl)
    if r is None:
        return None, None
    best, ep, hist = r
    bt = band_table(net, Xv, Yv, Qv, Mv)
    if parent is not None:
        print('N2 %s: best val %.4e (epoch %d) vs the warm parent %.4e at epoch 0 (record only, no gate)' % (
            name, best, ep, warm['parent_val_epoch0']), file=log, flush=True)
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
                          n_val=len(Xv), dropped_train=dtr, dropped_val=dva, loop_after=after, loop_after_weights_sha256=after_sha,
                          per_run_train=ptr, per_run_val=pva, placeholder_rebuild=rebuild,
                          # the population the APPLIED constants come from (in loop: the parent's, recorded beside the
                          # in-loop records' own count; the ids check covers the in-loop (mu, sd) of warm_start)
                          consts_source='parent' if parent is not None else 'own',
                          consts_population=(len(ids_c) if parent is None else None),
                          consts_population_parent=(None if parent is None else warm['consts_population_parent']),
                          consts_population_inloop=(len(ids_c) if parent is not None else None),
                          family_filter=FF.stamp(excl, fcount)),
                warm_start=warm, form=net.form,
                epochs=epochs_run, best_epoch=ep, best_val=best, zero_net_val=zero_val, history=hist, band_table=bt, seed=seed,
                optimizer=dict(name='Adam (torch semantics)', lr=lr_run, weight_decay=1e-6, betas=[B1, B2], eps=EPS),
                schedule=dict(name='StepLR', step_size=max(epochs_run // 3, 1), gamma=GAMMA), batch=32, patience=40,
                recipe=recipe, init_kind=(recipe['init'] if loop else None),
                precision='float32 params / forward (lax.Precision.HIGHEST), float64 features', date=time.strftime('%Y-%m-%d %H:%M'),
                complete=True)
    Mo.save_net(d, net, meta)
    print('saved', d, file=log, flush=True)
    return net, net.meta                                 # = the saved manifest (incl. weights_sha256, name)


def select_after_fallback(pv, bv, fbv):
    """the selection after the fresh fallback ran (Sanaa 28 Oct; pv = the parent's epoch-0 val, bv / fbv = the warm /
    fresh best val, all by val_loss on the same in-loop val set): fresh passes (fbv < pv) -> fresh, event
    'warm_worse_than_parent'; fresh fails too (fbv >= pv) -> the LOWER best val of warm and fresh (warm on a tie),
    event 'both_worse_than_parent'; no extra training.  Returns (selected 'warm' | 'fresh', event, reason)"""
    pv, bv, fbv = float(pv), float(bv), float(fbv)
    if not all(np.isfinite(x) for x in (pv, bv, fbv)):
        raise RuntimeError('select_after_fallback: non-finite parent %r / warm %r / fresh %r' % (pv, bv, fbv))
    if fbv < pv:
        return 'fresh', 'warm_worse_than_parent', 'warm best val %.6g >= parent val %.6g; fresh %.6g < parent' % (bv, pv, fbv)
    which = 'warm' if bv <= fbv else 'fresh'
    return which, 'both_worse_than_parent', ('both >= parent val %.6g (warm %.6g, fresh %.6g): the lower, %s' % (
        pv, bv, fbv, which))


def train_loop_stage(base, root, models, variant, after, epochs=120, seed=0, log=sys.stdout, stop_after_warm=None,
                     stop_after_fresh=None, **kw):
    """the in-loop training STAGE (28 Oct night): <base>_warm = the warm stage (warm_parent, recipe lr* / 3, E* / 2); the
    gate (Sanaa's ruling): warm best val >= the parent's epoch-0 val on the same in-loop val set (both by val_loss) ->
    in the same call <base>_fresh = a fresh-init in-loop model (seed 0, the full recipe, its own constants), then
    select_after_fallback (fresh if it beats the parent, else the lower of warm / fresh: 'both_worse_than_parent'); the
    selection is recomputed from the two complete sub-models on every call (deterministic on resume); the selected model is written as <base> (the name downstream val_loop reads) with
    manifest 'selection'.  Resumable: each run resumes its own fit state (tied to its init kind and the loop net sha); a
    complete run is skipped; a complete <base> must agree with what the gate selects.  Returns (net, manifest) or
    (None, None) when a test hook stopped a run."""
    nw, nf = base + '_warm', base + '_fresh'
    d = os.path.join(models, base)                       # a stale stage model without a selection: refuse BEFORE training
    if os.path.exists(os.path.join(d, 'manifest.json')) and not (Mo.load_manifest(d).get('selection') or {}).get(
            'selected_weights_sha256'):
        raise SystemExit('REFUSED: %s exists without a stage selection (an older in-loop model; move it aside)' % d)
    _, wm = train_n2(nw, root, models, loop=True, init='warm', after=after, epochs=epochs, seed=seed, variant=variant,
                     log=log, stop_after=stop_after_warm, **kw)
    if wm is None:
        return None, None
    pv, bv = float(wm['warm_start']['parent_val_epoch0']), float(wm['best_val'])
    if not (np.isfinite(pv) and np.isfinite(bv)):
        raise RuntimeError('train_loop_stage %s: non-finite warm best val %r / parent val %r' % (base, bv, pv))
    sel = dict(warm_model=nw, warm_best_val=bv, parent_val_epoch0=pv, warm_weights_sha256=wm['weights_sha256'],
               gate='warm best val >= parent val at epoch 0 (same in-loop val set) -> fresh-init fallback (Sanaa 28 Oct)')
    if bv >= pv:
        print('N2 %s: EVENT warm_worse_than_parent: warm best val %.4e >= parent %.4e at epoch 0 -> fresh-init in-loop '
              'run %s (full recipe) in this stage' % (base, bv, pv, nf), file=log, flush=True)
        _, fm = train_n2(nf, root, models, loop=True, init='fresh', after=after, epochs=epochs, seed=0,   # ruled: seed 0
                         variant=variant, log=log, stop_after=stop_after_fresh, **kw)
        if fm is None:
            return None, None
        fbv = float(fm['best_val'])
        which, event, reason = select_after_fallback(pv, bv, fbv)
        sel.update(event=event, selected=which, selected_model=(nf if which == 'fresh' else nw), fresh_model=nf,
                   fresh_best_val=fbv, fresh_weights_sha256=fm['weights_sha256'], reason=reason)
        if event == 'both_worse_than_parent':
            print('N2 %s: EVENT both_worse_than_parent: parent %.6e, warm %.6e, fresh %.6e -> selected %s (the lower best '
                  'val; no extra training)' % (base, pv, bv, fbv, which), file=log, flush=True)
        src = nf if which == 'fresh' else nw
    else:
        sel.update(event=None, selected='warm', selected_model=nw, fresh_model=None,
                   reason='warm best val %.6g < parent val %.6g: no fresh run' % (bv, pv))
        src = nw
    sm = Mo.load_manifest(os.path.join(models, src))
    sel['selected_weights_sha256'] = sm['weights_sha256']
    if os.path.exists(os.path.join(d, 'manifest.json')) and Mo.load_manifest(d).get('complete') is True:
        old = Mo.load_manifest(d).get('selection') or {}
        if old.get('selected_weights_sha256') != sel['selected_weights_sha256']:
            raise SystemExit('REFUSED: %s exists with another selection (%s) (move it aside)' % (d, old.get('selected_model')))
        return Mo.load_net(d), Mo.load_manifest(d)
    net = Mo.load_net(os.path.join(models, src))
    meta = {k: v for k, v in sm.items() if k not in ('weights_sha256', 'name')}
    meta['selection'] = sel
    Mo.save_net(d, net, meta)
    print('N2 %s: selected %s (%s); written as %s' % (base, src, sel['reason'], d), file=log, flush=True)
    return net, Mo.load_manifest(d)


def check_model(d, variant, loop, exclude_families=None):
    """a training stage is done only if its model is complete, loadable, of the variant / round asked, with a finite best
    validation loss below the zero net's and a non-empty training and validation set; exclude_families (None = not
    asked, e.g. the out-of-loop nets trained before the filter): the manifest's family filter must be exactly it"""
    mp = os.path.join(d, 'manifest.json')
    if not os.path.exists(mp):
        return False, 'no manifest'
    m = Mo.load_manifest(d)
    try:
        Mo.load_net(d)
    except Exception as e:                               # noqa: BLE001
        return False, 'weights do not load: %s' % e
    probs = []
    want_ = m.get('weights_sha256')
    if not want_ or want_ != _sha(os.path.join(d, 'weights.pkl')):    # every model (L026): no sha, or other bytes = fail
        probs.append('weights.pkl sha256 does not match the manifest weights_sha256 (%s)' % want_)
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
    if exclude_families is not None:
        ex = FF.parse(exclude_families)
        st = m.get('data', {}).get('family_filter')
        if st is None or not FF.same(st, ex):
            probs.append('family filter %s, asked exclude %s' % (None if st is None else st.get('exclude'), list(ex)))
    if loop:                                             # warm: names its parent = the loop-data net; fresh: the loop net
        ws = m.get('warm_start') or {}
        las = m.get('data', {}).get('loop_after_weights_sha256')
        if m.get('init_kind') == 'warm':
            if not ws.get('weights_sha256') or ws.get('weights_sha256') != las:
                probs.append('in-loop warm model without its parent sha (or another parent than the loop data net)')
        elif m.get('init_kind') == 'fresh':
            if not las or m.get('warm_start'):
                probs.append('in-loop fresh model without the loop data net sha (or with a warm parent)')
        else:
            probs.append('in-loop model without init_kind')
    return not probs, '; '.join(probs)


def _cli(a):
    if not a or '--help' in a or '-h' in a:
        print(__doc__)
        return 0
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
    kind, name = a[0], a[1]
    if kind == 'check':                                  # the stage gate of a training stage: exit 0 = a valid model
        ok, why = check_model(name, a[a.index('--variant') + 1], a[a.index('--loop') + 1] == '1',
                              a[a.index('--exclude-families') + 1] if '--exclude-families' in a else None)
        print('check %s: %s' % (name, 'ok' if ok else 'FAILED: ' + why), flush=True)
        return 0 if ok else 2

    def opt(k, dflt, f=str):
        return f(a[a.index(k) + 1]) if k in a else dflt
    if kind not in ('N2', 'N2loop'):
        raise SystemExit('train: kind must be N2 or N2loop (the 3-D port has no N3 here), got %r' % kind)
    if '--with-substeps' in a:                        # 28 Oct: sub-step records live in the separate s_<j>.npz draw
        raise SystemExit('--with-substeps: the training files (r_<j>.npz) hold original-dt records only since 28 Oct; '
                         'the sub-step draw (s_<j>.npz) is not loadable for training')
    root, models = opt('--root', None), opt('--models', None)
    if not root or not models:
        raise SystemExit('--root and --models are required')
    if kind == 'N2loop':                                 # the in-loop stage: warm, gate, fresh fallback, selection
        train_loop_stage(name, root, models, opt('--variant', 'picard'), opt('--after', None), opt('--epochs', 120, int),
                         opt('--seed', 0, int), arch=opt('--arch', 'dil2t'), train_split=opt('--train', 'train'),
                         val_split=opt('--val', 'val'), per_run=opt('--per-run', None, int), kmax=opt('--kmax', 6, int),
                         rate_weight='--rate-weight' in a, exclude_families=opt('--exclude-families', None))
        return 0
    if '--loop' in a:                                    # 28 Oct night: the in-loop round runs as the gated stage only
        raise SystemExit('REFUSED: in-loop training runs as `train N2loop <name> ... --after <oof model>` (warm stage, '
                         'gate, fresh fallback); `N2 --loop` would bypass the gate')
    train_n2(name, root, models, opt('--arch', 'dil2t'), opt('--train', 'train'), opt('--val', 'val'), opt('--per-run', None, int),
             opt('--kmax', 6, int), opt('--epochs', 120, int), '--rate-weight' in a, '--loop' in a, opt('--seed', 0, int),
             opt('--variant', 'picard'), opt('--after', None), warm_start=opt('--warm-start', None),
             exclude_families=opt('--exclude-families', None))
    return 0


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
