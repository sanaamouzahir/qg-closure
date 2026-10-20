"""ml/training/train_ndot_jax.py — ML-3 (round 2): the remainder-tangent net ndot3_<tag> (models.NdotNet, models_jax spec
'bil'). Data: the ndot lane, HOI_DATA=$HOI_ROOT/data_ndot (ml/validation/ndot_eval.py reads it); one sample = one pass
(u^(k) of an accepted step); input channels features.ndot_inputs, target y = (J - L) f / s_out per cell; families F3, F4,
F6 (F1/F2 need no net: J - L = 0 at the iterate; F5 excluded). Loss, optimiser, batching, early stopping, checkpointing:
models_jax.fit, the loop of the predictor (per-cell MSE; Adam coupled L2 1e-6; lr 2e-3, x0.3 after epoch index 80; batch
32 inside one resolution group; patience 50 on the unweighted mean over resolution groups of the per-group val MSE).
Balanced subsample of passes per (family, M, Nt) bucket (datasets.balanced_subsample) when --max-records is given.

  python -m HighOrderIntegration.ml.training.train_ndot_jax ndot3_<tag> [--train train] [--val val] [--families F3,F4,F6]
        [--max-records K] [--seed S] [--epochs E] [--init random|exact] [--C 3] [--ka 1] [--kb 7] [--kd 3] [--channels f,c_plus,...]
        [--a c_plus,c_minus,sigma|all] [--b f|all]   (the channels each factor sees; defaults features.NDOT_ARCH: 42 MACs/pt)
        [--refine als [--als-sweeps 3]]   (after the Adam loop: block least squares, ml/training/ndot_als.py; off by default)
        [--no-marker]   (laptop pilots only: skips the D.5 marker check, recorded in the manifest)

GATE (before a byte is read): the data root must be data_ndot; the definition-level leak audit over train / val / every test
group, and the on-disk audit of the data_ndot root, green; the loaders' role gate (no data/test from a training role); the
D.5 marker valid for THIS code (code sha256 + commit). The marker's data fields (data root, legacy counts) are not compared:
the marker certifies the shared training loop (models_jax.fit), and this lane reads its own root by design.
The val table (ndot_eval.evaluate, per (family, M, Nt)) is written at the end to results/validation/csv/<name>/ (R7)."""
import sys, os, time, numpy as np
from ... import paths
from .. import models_jax as mj
from ..features import NDOT_CHANNELS, NDOT_ARCH
from ..validation import ndot_eval
from . import datasets
from .train_estimator_jax import git_info, leak_check, write_json

PATIENCE, BATCH, LR, WD, LR_DROP_EPOCH = 50, 32, 2e-3, 1e-6, 80

def gate(train_split, val_split, no_marker=False):
    datasets.check_ndot_root()
    audit = leak_check(train_split, val_split)
    from ..validation import leak_audit
    bad = leak_audit.audit_on_disk(verbose=True)
    if bad: raise SystemExit(f'REFUSED: on-disk leak audit of {paths.DATA} not green ({len(bad)} problems)')
    if no_marker: return dict(audit=audit, marker='not checked (--no-marker: laptop pilot)')
    from .acceptance_jax import _p, MARKER, fingerprint_diff
    import json
    try: m = json.load(open(_p(MARKER)))
    except (OSError, ValueError): raise SystemExit(f'REFUSED: no readable D.5 marker at {_p(MARKER)}')
    probs = ([] if m.get('accepted') is True else ['marker does not say accepted']) + \
            [p for p in fingerprint_diff(m.get('fingerprint')) if not p.startswith(('data:', 'data_legacy:', 'legacy_counts_sha256:'))]
    if probs: raise SystemExit('REFUSED: D.5 marker not valid for this code:\n  ' + '\n  '.join(probs))
    return dict(audit=audit, marker=_p(MARKER), marker_scope='code only (code_sha256 + commit); data fields not compared (ndot root)')

def load_groups(split, families, channels, max_records=None, seed=0, role='train'):
    """{n: (X, Y)} resolution groups (first-appearance order) of the passes of a split, optionally balanced-subsampled"""
    select = None; info = dict(max_records=max_records)
    if max_records is not None:
        index = []
        for d, meta, arr in ndot_eval.iter_ndot(split, families, role=role):
            index += [dict(kind=meta['family'], M=int(meta['M']), N=int(meta['Nt']), label=meta['label'], split=meta['split'], _folder=d, _idx=i) for i in ndot_eval.usable(arr)]
        sel, bal = datasets.balanced_subsample(index, int(max_records), seed=seed); select = {}
        for r in sel: select.setdefault(r['_folder'], set()).add(r['_idx'])
        info.update(n_available=len(index), n_selected=len(sel), balance=bal)
    G = {}
    for d, meta, arr in ndot_eval.iter_ndot(split, families, role=role, select=select):
        idx = sorted(select[d]) if select is not None else None
        X, Y, _ = ndot_eval.build(meta, arr, channels, idx)
        if not len(X): continue
        A, B = G.setdefault(X.shape[2], ([], [])); A.append(X); B.append(Y[:, None, :])
    if not G: raise SystemExit(f'no ndot passes in {split} (families {families})')
    G = {n: (np.concatenate(A), np.concatenate(B)) for n, (A, B) in G.items()}
    for n, (A, B) in G.items():
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))): raise SystemExit(f'{split}: non-finite channels or targets at n = {n}; aborting')
    info.update(n_fields=int(sum(len(A) for A, _ in G.values())), fields_per_n={int(n): int(len(A)) for n, (A, B) in G.items()},
                target_rms=float(np.sqrt(np.mean(np.concatenate([B.ravel() for _, B in G.values()]) ** 2))))
    return G, info

def main(name, train_split='train', val_split='val', families=ndot_eval.NET_FAMILIES, epochs=400, seed=0, max_records=None, init='random',
         arch=None, channels=NDOT_CHANNELS, no_marker=False, refine=None, als_sweeps=3):
    from ..models import NdotNet
    t0 = time.time(); g = gate(train_split, val_split, no_marker); print(g['audit'], flush=True)
    a = dict(NDOT_ARCH, **(arch or {})); channels = list(channels)
    route = lambda names: None if names in (None, 'all') else [channels.index(k) for k in names]
    spec = mj.bil(len(channels), a['C'], a['ka'], a['kb'], a['kd'], route(a['a']), route(a['b']))
    G, tinfo = load_groups(train_split, families, channels, max_records, seed, role='train')
    Gv, vinfo = load_groups(val_split, families, channels, None, seed, role='val')        # val is never subsampled
    rng = np.random.default_rng(seed); params = mj.init(spec, rng)
    if init == 'exact':
        ex = NdotNet.exact_remainder(channels, a['ka'], a['kb'], a['kd'], routed=a['a'] != 'all')
        if [p.shape for p in ex.params()] != mj.shapes(spec): raise SystemExit(f'--init exact: the exact-remainder net does not fit spec {spec}')
        params = [p.copy() for p in ex.params()]
    elif init != 'random': raise SystemExit(f'--init {init!r}: random | exact')
    print(f"train {tinfo['n_fields']} passes {tinfo['fields_per_n']} val {vinfo['n_fields']}; target rms {tinfo['target_rms']:.3f}; spec {spec}; MACs/pt (net) {mj.macs(spec)}; init {init}", flush=True)
    d = os.path.dirname(paths.model_path(name)); os.makedirs(d, exist_ok=True)
    meta = dict(kind='ndot3', version=1, arch={k: (list(spec[k]) if k in ('a_ch', 'b_ch') else spec[k]) for k in ('cin', 'C', 'ka', 'kb', 'kd', 'a_ch', 'b_ch')}, channels=channels, macs_per_point=mj.macs(spec),
                target='(J - L) f / s_out, s_out = s_f s_c / dx (features.ndot_inputs)', init=init, refine=refine)
    if refine not in (None, 'als'): raise SystemExit(f'--refine {refine!r}: als (or omit)')
    man = dict(name=name, kind='ndot3', lane='ML-3 (ML round 2)', data_root=os.path.abspath(paths.DATA), train=train_split, val=val_split, families=list(families),
               channels=channels, spec=spec, macs_per_point=mj.macs(spec), init=init, n_train=tinfo['n_fields'], n_val=vinfo['n_fields'], subsample=tinfo, val_info=vinfo,
               framework='jax', jax_version=mj.jax.__version__, x64=True, seed=int(seed), optimiser=dict(adam='coupled L2', lr=LR, wd=WD, batch=BATCH, lr_drop=0.3,
               lr_drop_after_epoch=LR_DROP_EPOCH, patience=PATIENCE, max_epochs=epochs), refine=dict(kind=refine, sweeps=als_sweeps) if refine else None,
               gate=g, git=git_info(), complete=False)
    def ckpt(p, info):
        mj.save(paths.model_path(name), p, meta, spec)
        write_json(os.path.join(d, 'manifest.json'), dict(man, best_epoch=info['epoch'], best_val_mse=info['val'], date=time.strftime('%Y-%m-%d %H:%M')))
    params, info = mj.fit(params, spec, list(G.values()), list(Gv.values()), rng, BATCH, epochs=epochs, lr=LR, wd=WD, patience=PATIENCE,
                          lr_drop_epoch=LR_DROP_EPOCH, on_improve=ckpt, log=sys.stdout)
    ainfo = None
    if refine == 'als':
        from . import ndot_als
        print(f"block least squares from the Adam result (val {info['best_val']:.3e})", flush=True)
        params, ainfo = ndot_als.refine(params, spec, list(G.values()), list(Gv.values()), sweeps=als_sweeps, log=sys.stdout)
    mj.save(paths.model_path(name), params, meta, spec)
    write_json(paths.results_file('training', 'history.json', name), dict(train_val_mse=info['history'], als=ainfo))
    net = NdotNet.from_file(paths.model_path(name)); rows = ndot_eval.evaluate(net, val_split, families, role='val', name=name); ndot_eval.print_table(rows)
    write_json(os.path.join(d, 'manifest.json'), dict(man, best_val_mse=info['best_val'], best_epoch=info['best_epoch'], epochs_run=info['epochs_run'], adam_steps=info['steps'],
               als=None if ainfo is None else {k: ainfo[k] for k in ('best_val', 'best_sweep', 'sweeps')}, val_table=rows, wall=time.time() - t0,
               date=time.strftime('%Y-%m-%d %H:%M'), complete=True))
    print('saved', paths.model_path(name)); return dict(best_val=info['best_val'] if ainfo is None else ainfo['best_val'], rows=rows)

def _cli(a):
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    fam = opt('--families', None); K = opt('--max-records', None); ch = opt('--channels', None)
    arch = {k: int(opt('--' + k, NDOT_ARCH[k])) for k in ('C', 'ka', 'kb', 'kd')}
    for k in ('a', 'b'):
        v = opt('--' + k, None); arch[k] = NDOT_ARCH[k] if v is None else ('all' if v == 'all' else tuple(v.split(',')))
    return dict(name=a[0], train_split=opt('--train', 'train'), val_split=opt('--val', 'val'), families=fam.split(',') if fam else ndot_eval.NET_FAMILIES,
                epochs=int(opt('--epochs', 400)), seed=int(opt('--seed', 0)), max_records=int(float(K)) if K else None, init=opt('--init', 'random'), arch=arch,
                channels=ch.split(',') if ch else NDOT_CHANNELS, no_marker='--no-marker' in a, refine=opt('--refine', None), als_sweeps=int(opt('--als-sweeps', 3)))

if __name__ == '__main__':
    main(**_cli(sys.argv[1:]))
