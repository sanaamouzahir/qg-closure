"""ml3d/nn12_train.py -- the trainer and the a-priori evaluator of the two 3-D nets of the 26 Oct job (spec
SPEC_TRAINER.md; orders ORDERS_3D_NN1_NN2_JOB_20261026; plans PLAN_3D_NN1_20261026 section 2, PLAN_3D_NN2_20261026 2.2-2.9).
Features, scales, shell energies and constants come from ml3d/nn12.py (one code path); the nets from ml3d/models3d.py.

  NN1 (learned start)  net = build('P1', 'nn1d7', cin 37, cout 5, 'sep', nconst 4).  Record s_*.npz: x (37,N,N,N) float32
       raw channels, craw (4,), s (5,), y (5,N,N,N) = (u* - u_R)/s, w (5,1,1,1).  Per record
           rho^2 = |s (g - y) w|^2 / |s y w|^2      (g = 0  ->  rho = 1, the rational-start baseline)
       loss = mean over the batch of log(rho^2 + 1e-30); lr cosine to 0 over the steps; no early stop.
  NN2 (pass correction) net = build('N2', 'dil4', cin 19, cout 5, 'sep', nconst 5).  Record r_*.npz: x (19,...), craw (5,),
       s (5,), q, y_exact / y_newton (5,N,N,N), ws (8,), den_exact / den_newton, w (5,1,1,1), meta (with q_unc).  Per record
           loss = max(q, 1e-2) sum_s ws_s E_s(eta) / den,   eta = s (net - y),  E_s = nn12.shell_energy(eta, w)
       lr x 0.3 per third of the steps, early stop after `patience` steps without val improvement.
  Both: Adam with decoupled weight decay 1e-6 (= optax.adamw; the lr is applied by hand from the step schedule, so no
       schedule state), batch 4 full fields, float32 net compute, numpy Generator(seed) batch order, val every eval_every
       steps (and at step 0 = the initial net), best-val params restored.  Plateau rule: at the end of the planned steps,
       gain = relative decrease of the best val over the last 20 % of the steps (NN1: of exp(mean log rho^2), the geometric
       mean of rho^2; NN2: of the val loss); gain >= 2 % -> extend ONCE to 2x the steps (the lr schedule is re-evaluated
       over the new total).  NN2 stopped by patience counts as a plateau (no extension).
  Scale invariance used for float32 safety: w is constant per field, so s w enters only as the per-field vector
       sw = s w_f; it is divided by max_f sw (and den by its square) -- ratios unchanged, no 1e-30 scales in float32.
  Last-layer init: the last conv kernel x 0.01 and its bias 0, AND the FiLM output columns feeding the last layer x 0.01
       with bias 0 (else the FiLM bias alone puts an O(1) constant into g: the start would not be ~ the baseline).
  Constants standardised by the TRAIN mean / std of craw (sd floored 1e-12, nn12.standardise); a warm start (--init)
       keeps the init model's consts (its FiLM weights were fitted in those units).
  RAM: all kept records held in host RAM as float32 (x, y) + small per-record vectors; the bytes are estimated from the npz
       headers before loading and the load is refused above max_ram_gb.  Non-finite records (or float32 overflow) are
       dropped and counted; NN2 records without y_newton are skipped (and counted) by the newton arm.  The NN2 den of every
       kept record is re-computed from y with nn12.shell_energy and the mismatch is reported (manifest den_check).
  Resume: <out>/state/train_state.pkl after every eval (params, Adam state, step, best, history, Generator state, the
       remaining batch queue); a hard kill (preemption) re-run continues it (a changed config raises ResumeMismatch);
       a finished model (manifest complete true) prints SKIP.  --time-limit-s (lead change 26 Oct) FINALISES: one last
       val eval, best-val params restored, final manifest complete true + stopped_by_time_limit true + plateau false,
       exit 0 (the state file goes with the final manifest, as for a normal finish).

  python -B ml3d/nn12_train.py nn1 --root R --out MODELDIR [--steps 10000] [--batch 4] [--lr 2e-3] [--seed 0]
                                   [--time-limit-s S] [--eval-every 200] [--max-ram-gb 140]
  python -B ml3d/nn12_train.py nn2 --root R --out MODELDIR --target exact|newton [--train-splits train[,inloop]]
                                   [--steps 5000] [--patience 1500] [--batch 4] [--lr 2e-3] [--init MODELDIR|none] ...
  python -B ml3d/nn12_train.py apriori --root R --model MODELDIR[,MODELDIR2] --kind nn1|nn2 --splits val,test --out JSON
--root may be a glob or a comma-separated list of roots; records are <root>/nn1|nn2/<split>/<case>/dt<tag>/*.npz."""
import glob
import hashlib
import json
import math
import os
import pickle
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(HERE)
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d import nn12  # noqa: E402
from ml3d import models3d  # noqa: E402
from ml3d import fit3d  # noqa: E402

STATE_VERSION = 1
STATE = os.path.join('state', 'train_state.pkl')
EXIT_KILLED = 3                     # only the test hook (a simulated hard kill); the time limit finalises with exit 0
KINDS = {
    'nn1': dict(net='P1', arch='nn1d7', cin=37, cout=5, variant='sep', nconst=4, prefix='s_', version=nn12.VERSION['NN1'],
                channels=list(nn12.NN1_CHANNELS), const_names=list(nn12.NN1_CONSTS), schedule='cosine',
                loss='mean log(rho^2 + 1e-30), rho = |s(g-y)w| / |s y w|'),
    'nn2': dict(net='N2', arch='dil4', cin=19, cout=5, variant='sep', nconst=5, prefix='r_', version=nn12.VERSION['NN2'],
                channels=list(nn12.NN2_CHANNELS), const_names=list(nn12.NN2_CONSTS), schedule='step3',
                loss='mean max(q,1e-2) sum_s ws_s E_s(s(net-y)) / den  (nn12.shell_energy, W-norm)'),
}


class ResumeMismatch(RuntimeError):
    pass


class NonFiniteLoss(RuntimeError):
    pass


class MemoryGuard(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ files
def _roots(root):
    out = []
    for r in str(root).split(','):
        r = r.strip()
        if not r:
            continue
        g = sorted(glob.glob(r))
        out.extend(g if g else [r])
    return [os.path.abspath(r) for r in out]


def list_records(root, kind, splits):
    """[(path, split, case, dttag, root)] sorted, for the given splits"""
    pre = KINDS[kind]['prefix']
    out = []
    for r in _roots(root):
        for sp in splits:
            for p in sorted(glob.glob(os.path.join(r, kind, sp, '*', 'dt*', pre + '*.npz'))):
                dtdir = os.path.dirname(p)
                out.append((p, sp, os.path.basename(os.path.dirname(dtdir)), os.path.basename(dtdir), r))
    return out


def npz_shapes(path):
    """{name: (shape, dtype)} from the npz member headers (no array read)"""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for nm in zf.namelist():
            if not nm.endswith('.npy'):
                continue
            with zf.open(nm) as fh:
                v = np.lib.format.read_magic(fh)
                if v == (1, 0):
                    sh, _, dt = np.lib.format.read_array_header_1_0(fh)
                else:
                    sh, _, dt = np.lib.format.read_array_header_2_0(fh)
            out[nm[:-4]] = (tuple(sh), dt)
    return out


def _meta(z):
    try:
        m = z['meta']
        return json.loads(str(m.item() if hasattr(m, 'item') else m))
    except (KeyError, ValueError, TypeError):
        return {}


def _wfield(w, nf=5):
    """w (5,1,1,1) | (5,) | per-field-constant full field -> (5,) float64"""
    w = np.asarray(w, np.float64)
    if w.size == nf:
        return w.reshape(nf)
    w2 = w.reshape(nf, -1)
    if np.any(np.ptp(w2, axis=1) != 0):
        raise ValueError('record weight w is not constant per field (shape %s): the trainer supports (5,1,1,1)' % (w.shape,))
    return w2[:, 0].copy()


def _atomic(path, text):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        fh.write(text)
    os.replace(tmp, path)


def _jdef(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ------------------------------------------------------------------------------------------------ loading
def _ytarget_name(target):
    return 'y_exact' if target == 'exact' else 'y_newton'


def estimate_bytes(recs, kind, target=None):
    """host bytes of the kept arrays (float32 x and y + small vectors) from the npz headers"""
    tot = 0
    yname = 'y' if kind == 'nn1' else _ytarget_name(target)
    for p, *_ in recs:
        sh = npz_shapes(p)
        if 'x' not in sh:
            continue
        tot += 4 * int(np.prod(sh['x'][0]))
        if yname in sh:
            tot += 4 * int(np.prod(sh[yname][0]))
        tot += 256
    return tot


def load_set(recs, kind, target=None, consts=None, max_ram_gb=140.0, log=print):
    """-> dict(groups=[dict(X, C, Y, SW, DEN, QW, WS, files)], counts, dropped_nonfinite, skipped_no_newton, craw (n, k),
    den_check).  C is standardised with consts (None: raw craw, standardised later by the caller)."""
    need = estimate_bytes(recs, kind, target)
    if need > float(max_ram_gb) * 1e9:
        raise MemoryGuard('REFUSED: the %s records need ~%.1f GB of host RAM (> --max-ram-gb %.1f); %d records'
                          % (kind, need / 1e9, max_ram_gb, len(recs)))
    log('[%s] loading %d records (~%.2f GB host)' % (kind, len(recs), need / 1e9))
    yname = 'y' if kind == 'nn1' else _ytarget_name(target)
    dname = None if kind == 'nn1' else ('den_exact' if target == 'exact' else 'den_newton')
    groups, gidx = [], {}
    counts, dropped, skipped, degenerate = {}, 0, 0, 0
    den_rel = []
    for p, sp, case, dt, _r in recs:
        with np.load(p, allow_pickle=False) as z:
            files = set(z.files)
            if yname not in files:
                skipped += 1
                continue
            x = np.asarray(z['x'], np.float64)
            craw = np.asarray(z['craw'], np.float64).reshape(-1)
            s = np.asarray(z['s'], np.float64).reshape(-1)
            y = np.asarray(z[yname], np.float64)
            wf = _wfield(z['w'])
            if kind == 'nn2':
                q = float(np.asarray(z['q']))
                ws = np.asarray(z['ws'], np.float64).reshape(-1)
                den = float(np.asarray(z[dname]))
        ok = all(np.all(np.isfinite(a)) for a in (x, craw, s, y, wf))
        if kind == 'nn2':
            ok = ok and np.isfinite(q) and np.all(np.isfinite(ws)) and np.isfinite(den)
        x32, y32 = x.astype(np.float32), y.astype(np.float32)
        ok = ok and bool(np.all(np.isfinite(x32))) and bool(np.all(np.isfinite(y32)))
        if not ok:
            dropped += 1
            continue
        sw = s * wf
        m = float(np.max(np.abs(sw)))
        if not (m > 0 and np.isfinite(m)):
            degenerate += 1
            continue
        swn = sw / m
        if kind == 'nn1':
            denn = float(np.sum(swn ** 2 * np.sum(y.reshape(5, -1) ** 2, axis=1)))
            qw, wsv = 1.0, np.zeros(nn12.NSHELL)
        else:
            denn = den / m ** 2
            qw, wsv = max(q, 1e-2), ws
            chk = float(np.sum(ws * np.asarray(nn12.shell_energy(y, swn[:, None, None, None], np))))
            den_rel.append(abs(chk - denn) / max(abs(denn), 1e-300))
        if not (denn > 0 and np.isfinite(denn)):
            degenerate += 1
            continue
        key = (tuple(x.shape), tuple(y.shape))
        if key not in gidx:
            gidx[key] = len(groups)
            groups.append(dict(X=[], C=[], Y=[], SW=[], DEN=[], QW=[], WS=[], files=[]))
        g = groups[gidx[key]]
        g['X'].append(x32)
        g['C'].append(craw)
        g['Y'].append(y32)
        g['SW'].append(swn)
        g['DEN'].append(denn)
        g['QW'].append(qw)
        g['WS'].append(wsv)
        g['files'].append(p)
        ck = '%s/%s/%s' % (sp, case, dt)
        counts[ck] = counts.get(ck, 0) + 1
        del x, y
    craw_all = []
    out = []
    for g in groups:
        C = np.stack(g['C'])
        craw_all.append(C)
        out.append(dict(X=np.stack(g['X']), Craw=C, Y=np.stack(g['Y']),
                        SW=np.asarray(g['SW'], np.float32), DEN=np.asarray(g['DEN'], np.float32),
                        QW=np.asarray(g['QW'], np.float32), WS=np.asarray(g['WS'], np.float32), files=g['files']))
        g.clear()
    for g in out:
        g['C'] = None if consts is None else np.asarray(nn12.standardise(g['Craw'], consts, np), np.float32)
    dc = dict(n=len(den_rel), max_rel=float(max(den_rel)) if den_rel else None,
              n_rel_gt_1em3=int(sum(r > 1e-3 for r in den_rel)))
    if den_rel and dc['n_rel_gt_1em3']:
        log('[%s] WARNING den check: %d of %d records differ from the shell-energy den by > 1e-3 (max %.2e)'
            % (kind, dc['n_rel_gt_1em3'], dc['n'], dc['max_rel']))
    return dict(groups=out, counts=counts, dropped_nonfinite=dropped, dropped_degenerate=degenerate,
                skipped_no_newton=skipped, craw=np.concatenate(craw_all) if craw_all else np.zeros((0, 0)),
                den_check=dc, n=int(sum(len(g['X']) for g in out)))


def fit_consts(craw):
    mu = np.mean(craw, axis=0)
    sd = np.maximum(np.std(craw, axis=0), 1e-12)
    return [mu.tolist(), sd.tolist()]


def _apply_consts(ds, consts):
    for g in ds['groups']:
        g['C'] = np.asarray(nn12.standardise(g['Craw'], consts, np), np.float32)


def data_digest(recs, extra=''):
    h = hashlib.sha256(extra.encode())
    for p, sp, case, dt, r in recs:
        h.update(('%s|%s|%d\n' % (os.path.relpath(p, r).replace('\\', '/'), sp, os.path.getsize(p))).encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ nets and losses
def init_net(kind, seed=0, name=None):
    """the built net with the near-baseline start (last conv kernel x 0.01, its bias 0, last-layer FiLM columns x 0.01 / 0)"""
    import jax
    import jax.numpy as jnp
    K = KINDS[kind]
    net = models3d.build(K['net'], arch=K['arch'], cin=K['cin'], cout=K['cout'], variant=K['variant'], nconst=K['nconst'],
                         seed=seed, name=name)
    P = jax.tree_util.tree_map(lambda a: np.array(a), net.params)
    P = dict(P) if not isinstance(P, dict) else P
    spec = net.meta['layers']
    li = len(spec) - 1
    for k in list(P.keys()):
        if k == 'conv%d' % li or k.startswith('conv%d_ax' % li):
            P[k] = dict(P[k])
            P[k]['kernel'] = P[k]['kernel'] * np.float32(0.01)
            if 'bias' in P[k]:
                P[k]['bias'] = np.zeros_like(P[k]['bias'])
    if 'bias%d' % li in P:
        P['bias%d' % li] = np.zeros_like(P['bias%d' % li])
    if 'film1' in P:
        off = int(sum(l[1] for l in spec[:-1]))
        f = dict(P['film1'])
        f['kernel'] = f['kernel'].copy()
        f['bias'] = f['bias'].copy()
        f['kernel'][:, off:] *= np.float32(0.01)
        f['bias'][off:] = 0.0
        P['film1'] = f
    net.params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), P)
    return net


def _per_record_fn(kind, net):
    """f(params, X, C, Y, SW, DEN, QW, WS) -> per-record loss (B,) (NN1: log rho^2; NN2: weighted shell ratio)"""
    import jax
    import jax.numpy as jnp

    if kind == 'nn1':
        def f(p, X, C, Y, SW, DEN, QW, WS):
            g = net.apply_batch(p, X, C).astype(jnp.float32)
            e2 = jnp.sum((g - Y) ** 2, axis=(2, 3, 4))
            r2 = jnp.sum(SW ** 2 * e2, axis=1) / DEN
            return jnp.log(r2 + 1e-30)
        return f

    def one(o, y, sw, den, qw, ws):
        E = nn12.shell_energy(o - y, sw[:, None, None, None], jnp)
        return qw * jnp.sum(ws * E) / den

    def f(p, X, C, Y, SW, DEN, QW, WS):
        g = net.apply_batch(p, X, C).astype(jnp.float32)
        return jax.vmap(one)(g, Y, SW, DEN, QW, WS)
    return f


def lr_at(kind, lr0, t, total):
    if KINDS[kind]['schedule'] == 'cosine':
        return lr0 * 0.5 * (1.0 + math.cos(math.pi * min(t, total) / max(total, 1)))
    return lr0 * 0.3 ** (t // max(total // 3, 1))


def plateau_gain(kind, hist, total):
    """relative decrease of the best val over the last 20 % of the steps (history rows [step, train, val, lr])"""
    v80 = [h[2] for h in hist if h[0] <= 0.8 * total]
    if not v80:
        return None
    a, b = min(v80), min(h[2] for h in hist)
    if kind == 'nn1':
        return float(1.0 - math.exp(b - a))
    return float(1.0 - b / a) if a > 0 else 0.0


def _tonp(tree):
    import jax
    return jax.tree_util.tree_map(lambda a: np.asarray(a), tree)


# ------------------------------------------------------------------------------------------------ the training loop
def _train(kind, root, out, target=None, train_splits=('train',), steps=10000, patience=None, batch=4, lr=2e-3, wd=1e-6,
           seed=0, eval_every=200, time_limit_s=None, init=None, max_ram_gb=140.0, device='auto', stop_at_step=None,
           log=print):
    t_start = time.time()
    out = os.path.abspath(out)
    mp = os.path.join(out, 'manifest.json')
    if os.path.exists(mp):
        m = models3d.load_manifest(out)
        if m.get('complete') is True:
            log('SKIP %s: complete model' % out)
            return dict(status='skip', manifest=m)
    fit3d.deterministic_env()
    import jax
    import jax.numpy as jnp
    import optax
    K = KINDS[kind]
    train_splits = [s for s in (train_splits.split(',') if isinstance(train_splits, str) else train_splits) if s]
    init = None if init in (None, '', 'none', 'None') else os.path.abspath(init)
    rtr = list_records(root, kind, train_splits)
    rva = list_records(root, kind, ['val'])
    if not rtr:
        raise ValueError('%s: no training records under %s/%s/%s' % (kind, root, kind, train_splits))
    if not rva:
        raise ValueError('%s: no validation records under %s/%s/val' % (kind, root, kind))
    est = estimate_bytes(rtr + rva, kind, target)
    if est > float(max_ram_gb) * 1e9:
        raise MemoryGuard('REFUSED: train + val need ~%.1f GB of host RAM (> --max-ram-gb %.1f)' % (est / 1e9, max_ram_gb))
    tr = load_set(rtr, kind, target, None, max_ram_gb, log)
    va = load_set(rva, kind, target, None, max_ram_gb, log)
    if not tr['n'] or not va['n']:
        raise ValueError('%s: empty train (%d) or val (%d) set after dropping' % (kind, tr['n'], va['n']))
    if init is not None:
        net = models3d.load_net(init)
        im = net.meta
        if im.get('kind') != K['net'] or int(im.get('cin', -1)) != K['cin'] or im.get('arch') != K['arch']:
            raise ValueError('--init %s: kind/arch/cin %s/%s/%s do not fit %s' % (init, im.get('kind'), im.get('arch'),
                                                                                 im.get('cin'), kind))
        consts = im['consts']
        base_meta = {k: im[k] for k in ('kind', 'arch', 'variant', 'cin', 'cout', 'nconst', 'film_hidden', 'layers',
                                         'macs_per_point', 'macs_film', 'receptive_field', 'params') if k in im}
        net.meta = dict(base_meta, framework=models3d.FRAMEWORK)
    else:
        net = init_net(kind, seed)
        consts = fit_consts(tr['craw'])
    _apply_consts(tr, consts)
    _apply_consts(va, consts)
    dev = fit3d.resolve_device(device)
    tx = optax.chain(optax.scale_by_adam(), optax.add_decayed_weights(wd))     # adamw without its lr (applied by hand)
    per = _per_record_fn(kind, net)

    def bl(p, *a):
        return jnp.mean(per(p, *a))

    @jax.jit
    def step(p, s, lr_, *a):
        l, g = jax.value_and_grad(bl)(p, *a)
        u, s = tx.update(g, s, p)
        p = jax.tree_util.tree_map(lambda x, y: x - lr_ * y, p, u)
        return p, s, l

    jper = jax.jit(per)

    def put(a):
        return jax.device_put(jnp.asarray(a), dev)

    def gb(g, idx):
        return tuple(put(g[k][idx]) for k in ('X', 'C', 'Y', 'SW', 'DEN', 'QW', 'WS'))

    def val(p):
        vals = []
        for g in va['groups']:
            n = len(g['X'])
            for i in range(0, n, batch):
                vals.append(np.asarray(jper(p, *gb(g, np.arange(i, min(i + batch, n)))), np.float64))
        v = np.concatenate(vals)
        return float(np.mean(v))

    cfg = dict(version=STATE_VERSION, kind=kind, target=target, train_splits=list(train_splits), steps=int(steps),
               patience=None if patience is None else int(patience), batch=int(batch), lr=float(lr), wd=float(wd),
               seed=int(seed), eval_every=int(eval_every), init=init, net_version=K['version'],
               data=data_digest(rtr + rva, json.dumps(consts)))
    stp = os.path.join(out, STATE)
    os.makedirs(os.path.dirname(stp), exist_ok=True)
    rng = np.random.default_rng(seed)
    p = jax.device_put(net.params, dev)
    s = tx.init(p)
    st = dict(t=0, total=int(steps), extended=False, best=np.inf, best_step=-1, best_params=None, hist=[], acc=[],
              queue=[], wall=0.0, segments=0, stopped_early=False)
    if os.path.exists(stp):
        with open(stp, 'rb') as fh:
            S = pickle.load(fh)
        diff = {k: (S['config'].get(k), cfg[k]) for k in cfg if S['config'].get(k) != cfg[k]}
        if diff:
            raise ResumeMismatch('%s: the saved config differs from this run: %s' % (stp, diff))
        p = jax.device_put(S['params'], dev)
        s = jax.device_put(S['opt_state'], dev)
        rng.bit_generator.state = S['rng_state']
        st = S['st']
        st['best_params'] = None if st['best_params'] is None else jax.device_put(st['best_params'], dev)
        log('[%s] resumed from %s at step %d (best %.4e at %d)' % (kind, stp, st['t'], st['best'], st['best_step']))
    st['segments'] += 1
    seg_t0 = time.time()

    def save_state():
        S = dict(config=cfg, params=_tonp(p), opt_state=_tonp(s), rng_state=rng.bit_generator.state,
                 st=dict(st, best_params=None if st['best_params'] is None else _tonp(st['best_params']),
                         wall=st['wall'] + time.time() - seg_t0))
        tmp = stp + '.tmp'
        with open(tmp, 'wb') as fh:
            pickle.dump(S, fh, protocol=4)
        os.replace(tmp, stp)

    def do_eval():
        v = val(p)
        if not np.isfinite(v):
            raise NonFiniteLoss('%s: non-finite val loss at step %d' % (kind, st['t']))
        tl = float(np.mean(st['acc'])) if st['acc'] else None
        st['hist'].append([int(st['t']), tl, v, float(lr_at(kind, lr, st['t'], st['total']))])
        st['acc'] = []
        if v < st['best'] - 1e-12:
            st['best'], st['best_step'] = v, int(st['t'])
            st['best_params'] = jax.tree_util.tree_map(lambda a: a, p)
        log('[%s] step %6d  train %s  val %.4e  best %.4e@%d  lr %.2e' % (kind, st['t'], 'n/a' if tl is None else '%.4e' % tl,
                                                                         v, st['best'], st['best_step'], st['hist'][-1][3]))

    def new_epoch():
        q = []
        for gi, g in enumerate(tr['groups']):
            perm = rng.permutation(len(g['X']))
            q.extend((gi, perm[i:i + batch].tolist()) for i in range(0, len(perm), batch))
        order = rng.permutation(len(q))
        return [q[i] for i in order]

    if not st['hist']:
        do_eval()
        save_state()
    plateau, gain = None, None
    while True:
        if st['t'] >= st['total'] or st['stopped_early']:
            if st['stopped_early']:
                plateau = True
                break
            gain = plateau_gain(kind, st['hist'], st['total'])
            plateau = gain is not None and gain < 0.02
            if not plateau and not st['extended']:
                st['extended'] = True
                st['total'] = 2 * int(steps)
                log('[%s] not on plateau (gain %.3f over the last 20%%): extending once to %d steps' % (kind, gain, st['total']))
                save_state()
                continue
            break
        if stop_at_step is not None and st['t'] >= int(stop_at_step):
            save_state()                                   # test hook = a hard kill: state kept, no manifest
            log('[%s] forced stop: state saved at step %d (%s)' % (kind, st['t'], stp))
            return dict(status='killed', step=st['t'], exit_code=EXIT_KILLED)
        if time_limit_s is not None and time.time() - t_start > float(time_limit_s):
            if st['acc']:
                do_eval()                                  # the last steps take part in the best-val selection
            st['stopped_by_time_limit'] = True
            save_state()
            plateau, gain = False, None
            log('[%s] time limit %.0f s reached at step %d: finalising with the best-val params' % (kind, float(time_limit_s),
                                                                                                 st['t']))
            break
        if not st['queue']:
            st['queue'] = new_epoch()
        gi, idx = st['queue'].pop(0)
        lr_ = lr_at(kind, lr, st['t'], st['total'])
        p, s, l_ = step(p, s, jnp.float32(lr_), *gb(tr['groups'][gi], np.asarray(idx)))
        l_ = float(l_)
        if not np.isfinite(l_):
            raise NonFiniteLoss('%s: non-finite training loss at step %d (batch %s)' % (kind, st['t'], idx))
        st['acc'].append(l_)
        st['t'] += 1
        if st['t'] % int(eval_every) == 0 or st['t'] >= st['total']:
            do_eval()
            if patience is not None and st['t'] - st['best_step'] >= int(patience):
                st['stopped_early'] = True
                log('[%s] early stop at step %d: no val improvement for %d steps' % (kind, st['t'], st['t'] - st['best_step']))
            save_state()
    net.params = jax.device_put(st['best_params'], jax.devices('cpu')[0])
    wall = st['wall'] + time.time() - seg_t0
    meta = dict(version=K['version'], consts=consts, channels=K['channels'], const_names=K['const_names'],
                target=('(u* - u_R)/s' if kind == 'nn1' else target), loss=K['loss'],
                schedule=K['schedule'], lr=float(lr), wd=float(wd), batch=int(batch), seed=int(seed),
                steps_planned=int(steps), steps_run=int(st['t']), best_step=int(st['best_step']), best_val=float(st['best']),
                history=st['hist'], plateau=bool(plateau), plateau_gain=gain, extended=bool(st['extended']),
                early_stopped=bool(st['stopped_early']),
                stopped_by_time_limit=bool(st.get('stopped_by_time_limit', False)), patience=patience,
                eval_every=int(eval_every),
                train_splits=list(train_splits), init=init,
                data=dict(train=tr['counts'], val=va['counts'], n_train=tr['n'], n_val=va['n'],
                          dropped_nonfinite=tr['dropped_nonfinite'] + va['dropped_nonfinite'],
                          dropped_degenerate=tr['dropped_degenerate'] + va['dropped_degenerate'],
                          skipped_no_newton=tr['skipped_no_newton'] + va['skipped_no_newton'],
                          den_check=dict(train=tr['den_check'], val=va['den_check']), sha256=cfg['data']),
                dropped_nonfinite=tr['dropped_nonfinite'] + va['dropped_nonfinite'],
                wall_seconds=float(wall), segments=int(st['segments']), device=str(dev),
                xla_flags=os.environ.get('XLA_FLAGS', ''), arith_price=None, date=time.strftime('%Y-%m-%d %H:%M'),
                complete=True)
    models3d.save_net(out, net, meta)
    log('[%s] done: %s  best val %.4e at step %d of %d, plateau %s, extended %s' % (kind, out, st['best'], st['best_step'],
                                                                                  st['t'], plateau, st['extended']))
    return dict(status='done', manifest=net.meta, exit_code=0)


def train_nn1(root, out, steps=10000, batch=4, lr=2e-3, seed=0, time_limit_s=None, eval_every=200, max_ram_gb=140.0,
              train_splits='train', device='auto', stop_at_step=None, log=print):
    return _train('nn1', root, out, None, train_splits, steps, None, batch, lr, 1e-6, seed, eval_every, time_limit_s, None,
                  max_ram_gb, device, stop_at_step, log)


def train_nn2(root, out, target='exact', train_splits='train', steps=5000, patience=1500, batch=4, lr=2e-3, init=None,
              time_limit_s=None, seed=0, eval_every=200, max_ram_gb=140.0, device='auto', stop_at_step=None, log=print):
    if target not in ('exact', 'newton'):
        raise ValueError('target %r: exact | newton' % target)
    return _train('nn2', root, out, target, train_splits, steps, patience, batch, lr, 1e-6, seed, eval_every, time_limit_s,
                  init, max_ram_gb, device, stop_at_step, log)


# ------------------------------------------------------------------------------------------------ a priori
def _q(v, pc):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.percentile(v, pc)) if v else None


def apriori(root, model, kind, splits='val,test', out=None, log=print):
    """per-record metrics and per-(model, split, case, dt) cells (median / p90 / n) -> JSON {"cells", "records"}"""
    models = [os.path.abspath(m) for m in (model.split(',') if isinstance(model, str) else model) if m]
    splits = [s for s in (splits.split(',') if isinstance(splits, str) else splits) if s]
    recs = list_records(root, kind, splits)
    rows = []
    for md in models:
        net = models3d.load_net(md)
        consts = net.meta['consts']
        tgt = net.meta.get('target')
        mname = os.path.basename(md)
        for p, sp, case, dt, _r in recs:
            with np.load(p, allow_pickle=False) as z:
                files = set(z.files)
                meta = _meta(z)
                x = np.asarray(z['x'], np.float32)
                craw = np.asarray(z['craw'], np.float64).reshape(-1)
                s = np.asarray(z['s'], np.float64).reshape(-1)
                wf = _wfield(z['w'])
                y = np.asarray(z['y' if kind == 'nn1' else 'y_exact'], np.float64)
                if kind == 'nn2':
                    q = float(np.asarray(z['q']))
                    ws = np.asarray(z['ws'], np.float64).reshape(-1)
                    den = float(np.asarray(z['den_exact']))
                    yn = np.asarray(z['y_newton'], np.float64) if 'y_newton' in files else None
            row = dict(model=mname, target=tgt, split=sp, case=meta.get('case', case), dt_dir=dt, dt=meta.get('dt'),
                       file=os.path.relpath(p, _r).replace('\\', '/'))
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(s))):
                row['nonfinite'] = True
                rows.append(row)
                continue
            c = np.asarray(nn12.standardise(craw, consts, np), np.float32)
            g = np.asarray(net.infer(x, c), np.float64)
            sw = s * wf
            m = float(np.max(np.abs(sw)))
            swb = (sw / m)[:, None, None, None]
            ny = float(np.sqrt(np.sum((swb * y) ** 2)))
            ne = float(np.sqrt(np.sum((swb * (g - y)) ** 2)))
            if kind == 'nn1':
                row.update(rho=ne / max(ny, 1e-300), a=float(np.sqrt(np.sum((swb * g) ** 2))) / max(ny, 1e-300))
            else:
                Ee = np.asarray(nn12.shell_energy(g - y, swb, np))
                Ec = np.asarray(nn12.shell_energy(y, swb, np))
                h = nn12.NSHELL // 2
                eps = ne / max(ny, 1e-300)
                qu = meta.get('q_unc')
                row.update(eps=eps, eps_amp=float(math.sqrt(max(float(np.sum(ws * Ee)) / (den / m ** 2), 0.0))),
                           top_shell=float(math.sqrt(np.sum(Ee[h:]) / max(np.sum(Ec[h:]), 1e-300))),
                           q=q, q_unc=qu, q_D=None if qu is None else float(eps * float(qu)))
                if yn is not None:
                    row['eps_vs_newton'] = float(np.sqrt(np.sum((swb * (g - yn)) ** 2))) / \
                        max(float(np.sqrt(np.sum((swb * yn) ** 2))), 1e-300)
            rows.append(row)
        log('[apriori %s] %s: %d records' % (kind, mname, len(recs)))
    cells, keys = [], []
    for r in rows:
        k = (r['model'], r['split'], r['case'], r['dt_dir'])
        if k not in keys:
            keys.append(k)
    mets = ['rho', 'a'] if kind == 'nn1' else ['eps', 'eps_amp', 'top_shell', 'q_D', 'eps_vs_newton']
    for k in keys:
        rr = [r for r in rows if (r['model'], r['split'], r['case'], r['dt_dir']) == k and not r.get('nonfinite')]
        c = dict(model=k[0], split=k[1], case=k[2], dt_dir=k[3], dt=rr[0]['dt'] if rr else None, n=len(rr),
                 n_nonfinite=sum(1 for r in rows if (r['model'], r['split'], r['case'], r['dt_dir']) == k and r.get('nonfinite')))
        if rr:
            c['target'] = rr[0]['target']
        for mt in mets:
            v = [r.get(mt) for r in rr]
            c[mt + '_median'] = _q(v, 50)
            c[mt + '_p90'] = _q(v, 90)
        cells.append(c)
    res = dict(kind=kind, models=models, splits=splits, cells=cells, records=rows)
    if out:
        _atomic(os.path.abspath(out), json.dumps(res, indent=1, default=_jdef))
        log('[apriori %s] wrote %s (%d cells, %d records)' % (kind, out, len(cells), len(rows)))
    return res


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for k in ('nn1', 'nn2'):
        a = sub.add_parser(k)
        a.add_argument('--root', required=True)
        a.add_argument('--out', required=True)
        a.add_argument('--steps', type=int, default=10000 if k == 'nn1' else 5000)
        a.add_argument('--batch', type=int, default=4)
        a.add_argument('--lr', type=float, default=2e-3)
        a.add_argument('--seed', type=int, default=0)
        a.add_argument('--time-limit-s', type=float, default=None)
        a.add_argument('--eval-every', type=int, default=200)
        a.add_argument('--max-ram-gb', type=float, default=140.0)
        a.add_argument('--train-splits', default='train')
        a.add_argument('--device', default='auto')
        if k == 'nn2':
            a.add_argument('--target', required=True, choices=('exact', 'newton'))
            a.add_argument('--patience', type=int, default=1500)
            a.add_argument('--init', default='none')
    a = sub.add_parser('apriori')
    a.add_argument('--root', required=True)
    a.add_argument('--model', required=True)
    a.add_argument('--kind', required=True, choices=('nn1', 'nn2'))
    a.add_argument('--splits', default='val,test')
    a.add_argument('--out', required=True)
    A = ap.parse_args(argv)
    fit3d.deterministic_env()
    if A.cmd == 'nn1':
        r = train_nn1(A.root, A.out, A.steps, A.batch, A.lr, A.seed, A.time_limit_s, A.eval_every, A.max_ram_gb,
                      A.train_splits, A.device)
    elif A.cmd == 'nn2':
        r = train_nn2(A.root, A.out, A.target, A.train_splits, A.steps, A.patience, A.batch, A.lr, A.init, A.time_limit_s,
                      A.seed, A.eval_every, A.max_ram_gb, A.device)
    else:
        apriori(A.root, A.model, A.kind, A.splits, A.out)
        return 0
    return int(r.get('exit_code', 0))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except MemoryGuard as e:
        print(str(e), file=sys.stderr, flush=True)
        sys.exit(2)
