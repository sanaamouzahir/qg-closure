"""experiments/S5_3d/g7port/diag_zeronet/zeronet_val.py -- the zero-net (and warm-parent) baseline of the Picard in-loop
training's validation loss (Job 2P, run n2_v3_3d_picard_loop1_warm), on EXACTLY the trainer's population, computed with
the trainer's OWN code path (lesson L004: no re-implementation of the target, the filters, the weight or the loss).

Reused from ml3d/g7 (code at 3f9ffb32, the deployed Job 2P bytes; the slurm sha-gates them):
  records      data.iter_passes(split, root, [case], per_run, kmax, seed)   (the trainer's loader, placeholder rebuild incl.)
  filter+target train.n2_record(r, consts, kmax, variant)                   (keep_record, q = q_in, channels, y, float32)
  constants    train.warm_parent(after, variant)[1]                         (the in-loop warm stage uses the parent's)
  weight       train.record_weight(q) / mean over the KEPT TRAINING records  (train.py train_n2: Wv = Wv / W.mean())
  loss         train.zero_net_loss(G) (net = 0) and train.net_val_loss(net, G) (the parent), each on a ONE-record group
               G = train._groups([x], [y], [1.0]): the per-record unweighted mse; the val functional is linear in the
               record weight and, for one grid group (all records n = 64), = mean_i w_i mse_i (val_loss: tot / nel)
The aggregation (mean over grid groups of the group's weighted mean, as val_loss) is the only code written here.
Self-checks (L003): kept counts vs the log (train 2525, val 840), train target rms vs the log (0.227), the parent's val
functional vs the log (2.7540e-01, logged before training) -- printed as PASS / FAIL lines with the numbers.

  python -B experiments/S5_3d/g7port/diag_zeronet/zeronet_val.py --root R --after MODELS/n2_v3_3d_picard --out DIR
         [--train train,train_loop] [--val val,val_loop] [--per-run 18] [--kmax 6] [--seed 0] [--variant picard]
         [--workers 4] [--no-parent] [--expect-ntrain 2525 --expect-nval 840 --expect-parent-val 0.2754
         --expect-target-rms 0.227]
Read-only on records and models.  CPU only (JAX_PLATFORMS=cpu is set here before jax is imported)."""
import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if SI not in sys.path:
    sys.path.insert(0, SI)

QBANDS = ((0.0, 0.4), (0.4, 1.0), (1.0, float('inf')))
_W = {}                                                  # per-process worker state


def _init(after, variant, parent):
    from ml3d.g7 import data as D
    from ml3d.g7 import train as T
    D.set_variant(variant)
    P = T.warm_parent(after, variant)                    # (params, consts, info): sha-checked, as the trainer
    _W.update(after=after, variant=variant, parent=parent, params=P[0], consts=P[1], info=P[2], net=None)


def _net(cin, cout):
    from ml3d.g7 import models as Mo
    from ml3d.g7 import train as T
    if _W['net'] is None:                                # train_n2: Mo.build('N2', arch, cin, cout, d=3, seed=seed) + set_params
        net = Mo.build('N2', 'dil2t', cin, cout, d=3, seed=0, name='parent')
        if [tuple(np.shape(a)) for a in T._flat(_W['params'])] != [tuple(np.shape(a)) for a in T._flat(net.params)]:
            raise SystemExit('parent shape differs from dil2t')
        net.set_params(_W['params'])
        _W['net'] = net
    return _W['net']


def _draw_qband(r):
    from ml3d.g7 import data as D
    try:
        return D.q_band(r)[0]
    except Exception:                                    # noqa: BLE001  (label only, never used in the loss)
        return None


def work(task):
    """one (split, case): every drawn record of its runs through the trainer's n2_record; per-record rows"""
    from ml3d.g7 import data as D
    from ml3d.g7 import train as T
    sp, case, root, per_run, kmax, seed = task
    rows = []
    t0 = time.time()
    for r in D.iter_passes(sp, root, [case], per_run, kmax, seed):
        o = T.n2_record(r, _W['consts'], kmax, _W['variant'])
        row = dict(split=sp, case=case, label=r.get('label'), family=r.get('family'), k=int(r['k']), pos=r.get('pos'),
                   status=o[0], accepted=r.get('accepted'), attempt=r.get('attempt'), reason=r.get('reason'))
        if o[0] == 'keep':
            _, x32, y32, q, n = o
            G1 = T._groups([x32], [y32], [1.0])
            row.update(q=float(q), n=int(n), w_raw=float(T.record_weight([q])[0]), q_draw=_draw_qband(r),
                       mse_zero=T.zero_net_loss(G1))
            if _W['parent']:
                row['mse_parent'] = T.net_val_loss(_net(x32.shape[0], y32.shape[0]), G1)
        rows.append(row)
    print('  %s/%s: %d records (%d kept) in %.0f s' % (sp, case, len(rows), sum(x['status'] == 'keep' for x in rows),
                                                     time.time() - t0), flush=True)
    return rows


def band_of(q):
    if q is None or not np.isfinite(q):
        return 'q[1,inf)' if q is not None and q > 0 else 'q unknown'
    for lo, hi in QBANDS:
        if lo <= q < hi:
            return 'q[%g,%s)' % (lo, 'inf' if hi == float('inf') else '%g' % hi)
    return 'q<0'


def summary(K, wbar, parent):
    """the val functional of fit (mean over grid groups of the group's weighted mean mse) on the records K"""
    if not K:
        return dict(n=0)
    out = dict(n=len(K), mean_w=float(np.mean([k['w_raw'] for k in K]) / wbar))
    for nm, key in (('zero', 'mse_zero'),) + ((('parent', 'mse_parent'),) if parent else ()):
        per_n = {}
        for k in K:
            per_n.setdefault(k['n'], []).append(k['w_raw'] / wbar * k[key])
        out['loss_' + nm] = float(np.mean([np.mean(v) for v in per_n.values()]))
        out['unweighted_mse_' + nm] = float(np.mean([k[key] for k in K]))
    if parent and out['loss_zero'] > 0:
        out['explained_1_minus_parent_over_zero'] = 1.0 - out['loss_parent'] / out['loss_zero']
    return out


def main(a):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--after', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train', default='train,train_loop')
    ap.add_argument('--val', default='val,val_loop')
    ap.add_argument('--per-run', type=int, default=18)
    ap.add_argument('--kmax', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', default='picard')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--no-parent', action='store_true')
    ap.add_argument('--expect-ntrain', type=int)
    ap.add_argument('--expect-nval', type=int)
    ap.add_argument('--expect-parent-val', type=float)
    ap.add_argument('--expect-target-rms', type=float)
    o = ap.parse_args(a)
    parent = not o.no_parent
    os.makedirs(o.out, exist_ok=True)
    from ml3d.g7 import data as D
    from ml3d.g7 import train as T
    D.set_variant(o.variant)
    tasks = []
    for sp in o.train.split(',') + o.val.split(','):
        for case in sorted({c for c, _, _, _ in (D.runs(o.root, sp) or [])}):
            tasks.append((sp, case, o.root, o.per_run, o.kmax, o.seed))
    print('== zeronet_val: %d (split, case) tasks, workers %d, parent %s, after %s' % (len(tasks), o.workers, parent,
                                                                                         o.after), flush=True)
    t0 = time.time()
    if o.workers <= 1:
        _init(o.after, o.variant, parent)
        res = [work(t) for t in tasks]
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(o.workers, mp_context=mp.get_context('spawn'), initializer=_init,
                                 initargs=(o.after, o.variant, parent)) as ex:
            res = list(ex.map(work, tasks))
    rows = [x for rr in res for x in rr]
    print('== read %d records in %.0f s' % (len(rows), time.time() - t0), flush=True)
    info = T.warm_parent(o.after, o.variant)[2]
    trs, vas = o.train.split(','), o.val.split(',')
    KT = [x for x in rows if x['split'] in trs and x['status'] == 'keep']
    KV = [x for x in rows if x['split'] in vas and x['status'] == 'keep']
    if not KT:
        raise SystemExit('no kept training records: the weight normaliser W.mean() is undefined')
    wbar = float(np.mean([x['w_raw'] for x in KT]))          # train_n2: W = record_weight(Q); Wv / W.mean(); W / W.mean()
    tab = {}
    for pop, K in (('val_all(%s)' % o.val, KV), ('train_all(%s)' % o.train, KT)):
        T_ = {'all': summary(K, wbar, parent)}
        for sp in sorted({x['split'] for x in K}):
            T_['split=' + sp] = summary([x for x in K if x['split'] == sp], wbar, parent)
        for b in [band_of(lo) for lo, _ in QBANDS] + ['q unknown']:
            KB = [x for x in K if band_of(x['q']) == b]
            if KB:
                T_['q_in ' + b] = summary(KB, wbar, parent)
                for sp in sorted({x['split'] for x in KB}):
                    T_['q_in %s, split=%s' % (b, sp)] = summary([x for x in KB if x['split'] == sp], wbar, parent)
        for b in [band_of(lo) for lo, _ in QBANDS] + ['q unknown']:
            KB = [x for x in K if band_of(x['q_draw']) == b]
            if KB:
                T_['q_draw ' + b] = summary(KB, wbar, parent)
        for f in sorted({str(x['family']) for x in K}):
            KF = [x for x in K if str(x['family']) == f]
            T_['family=' + f] = summary(KF, wbar, parent)
            for sp in sorted({x['split'] for x in KF}):
                T_['family=%s, split=%s' % (f, sp)] = summary([x for x in KF if x['split'] == sp], wbar, parent)
        tab[pop] = T_
    checks = []

    def chk(name, got, want, rtol):
        ok = want is None or (np.isfinite(got) and abs(got - want) <= rtol * abs(want))
        checks.append(dict(check=name, got=got, want=want, rtol=rtol, ok=bool(ok)))
    chk('n kept train', len(KT), o.expect_ntrain, 0.0)
    chk('n kept val', len(KV), o.expect_nval, 0.0)
    chk('train target rms (unweighted, all elements)', float(np.sqrt(np.mean([x['mse_zero'] for x in KT]))),
        o.expect_target_rms, 5e-3 / 0.227)
    if parent:
        chk('parent val functional (log: before training)', tab['val_all(%s)' % o.val]['all']['loss_parent'],
            o.expect_parent_val, 1e-4 / 0.2754)
    res = dict(what='zero-net and warm-parent value of the Job 2P in-loop val functional, trainer code path',
               root=o.root, after=o.after, parent_info=info, train=o.train, val=o.val, per_run=o.per_run, kmax=o.kmax,
               seed=o.seed, variant=o.variant, weight_norm_wbar_train=wbar,
               weight='w = min(1, max(q_in, 1e-2)) / mean over the kept training records (train_n2)',
               loss='mean over grid groups of mean_i w_i mean_{cells,fields} (net - y)^2; net = 0 (zero) or the parent',
               counts={sp: dict(read=sum(x['split'] == sp for x in rows),
                                kept=sum(x['split'] == sp and x['status'] == 'keep' for x in rows))
                       for sp in trs + vas},
               tables=tab, checks=checks, seconds=time.time() - t0, date=time.strftime('%Y-%m-%d %H:%M'))
    with open(os.path.join(o.out, 'zeronet_val.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    keys = sorted({k for x in rows for k in x})
    with open(os.path.join(o.out, 'zeronet_val_records.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    lines = ['zero-net / parent value of the in-loop val functional (W.mean over kept train = %.6g)' % wbar]
    for pop, T_ in tab.items():
        lines.append('== %s' % pop)
        lines.append('%-44s %6s %8s %11s %11s %8s' % ('group', 'n', 'mean_w', 'zero', 'parent', '1-p/z'))
        for g, s in T_.items():
            if not s.get('n'):
                continue
            lines.append('%-44s %6d %8.3f %11.4e %11s %8s' % (g, s['n'], s['mean_w'], s['loss_zero'],
                         '%.4e' % s['loss_parent'] if 'loss_parent' in s else '-',
                         '%.3f' % s['explained_1_minus_parent_over_zero'] if 'explained_1_minus_parent_over_zero' in s
                         else '-'))
    for c in checks:
        lines.append('%s %s: got %s, want %s' % ('PASS' if c['ok'] else 'FAIL', c['check'], c['got'], c['want']))
    txt = '\n'.join(lines)
    with open(os.path.join(o.out, 'zeronet_val.txt'), 'w') as fh:
        fh.write(txt + '\n')
    print(txt, flush=True)
    return 0 if all(c['ok'] for c in checks) else 7


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
