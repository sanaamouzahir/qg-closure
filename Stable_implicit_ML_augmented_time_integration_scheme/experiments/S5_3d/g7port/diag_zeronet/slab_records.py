"""experiments/S5_3d/g7port/diag_zeronet/slab_records.py -- per-record anatomy of the Picard N_2 target (Job 2P population):
is a huge zero-net mse a SCALING artefact (s = max(q_in, 1e-3) max|dup| tiny while the step is fine) or a GENUINELY bad
step (iterate far from u*, dup not pointing at u*)?  Read-only on records and models; CPU only.

Reused from ml3d/g7 at 3f9ffb32 (lesson L004: nothing re-implemented; the slurm sha-gates the bytes):
  records   data.iter_passes(split, root, [case], per_run, kmax, seed)       (the trainer's loader + placeholder rebuild)
  filter    train.n2_record(r, consts, kmax, variant) -> keep / skip / nonfinite, and y32 = the trained target
  scale     features.pass_channels(...)[1] = s per field (the trainer's own call, same arguments as n2_record)
  target    train.target_of(r, s, variant) (float64; y32 is its float32 cast)
  weight    train.record_weight([q]) / mean over the kept TRAINING records (train_n2)
  zero mse  train.zero_net_loss(train._groups([x32], [y32], [1.0]))
Written here (diagnostic only, never a training quantity): per-field norms of e = u* - u^(k), dup, e - dup, y; the
relative residual rr = |e - dup| / |e| (rr < 1: the Picard increment points toward u*; rr >= 1: it does not); the
zero-net mse of y under candidate deployable scale floors (s' = max(s, eps max|u_f|); the same with the momentum
components sharing max over the three; s' = max(q, q0) max|dup|) and the
oracle (non-deployable) s_e = max(s, rms e).
Selection: every SLAB* record of the splits; non-SLAB records of the in-loop splits: --control N random (seed 0) or all.
Self-check (L003): mse_zero of every record vs the zeronet_val_records.csv of job 27392497 (--check-csv), PASS/FAIL.

  python -B experiments/S5_3d/g7port/diag_zeronet/slab_records.py --root R --after MODELS/n2_v3_3d_picard --out DIR
         [--splits train,train_loop,val,val_loop] [--control 40|all] [--check-csv CSV] [--workers 6]"""
import argparse
import csv
import json
import os
import random
import sys
import time
import zlib

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if SI not in sys.path:
    sys.path.insert(0, SI)

FIELDS = ('rho', 'rho_u', 'rho_v', 'rho_w', 'E')
EPS_U = (1e-10, 1e-8, 1e-6, 1e-4)          # candidate floor s' = max(s, eps max|u|) per field
Q0 = (1e-2, 1e-1)                           # candidate q floor s' = max(q, q0) max|dup|
SCAL = ('accepted', 'attempt', 'reason', 'step_fallback', 'divergent', 'stop', 'reject', 'rate', 'q_unc', 'rho', 'q_D',
        'q_phi', 'slow', 'bound', 'e_k', 'q_exact', 'nk_res', 'nk_its', 'nk_vs_accepted', 'ustar_start', 't_step',
        'third', 'h', 'parent_dt', 'kind', 'sub_kind', 'net_on', 'refreshed', 'Lfresh', 'placeholder', 'dt', 'Nt')
_W = {}


def _init(after, variant):
    from ml3d.g7 import data as D
    from ml3d.g7 import train as T
    D.set_variant(variant)
    _W.update(variant=variant, consts=T.warm_parent(after, variant)[1])


def _rms(a, ax):
    return np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2, axis=ax))


def anatomy(r, consts, kmax, variant):
    """one record -> a flat row (None for a record the trainer does not keep: status only)"""
    from ml3d.g7 import features as F
    from ml3d.g7 import train as T
    o = T.n2_record(r, consts, kmax, variant)
    row = dict(case=r.get('case'), label=r.get('label'), family=r.get('family'), split=r.get('split'), pos=r.get('pos'),
               k=int(r['k']), status=o[0])
    for key in SCAL:
        v = r.get(key)
        if v is not None and (isinstance(v, str) or np.ndim(v) == 0):
            row[key] = v if isinstance(v, str) else float(v)
    if o[0] != 'keep':
        return row
    _, x32, y32, q, n = o
    h = float(r['h'])
    _, s = F.pass_channels(r['dup'], r['dup_prev'], r['u'], r['un'], r['kappa'], float(r['gamma']), h, tuple(r['dx']),
                           consts, rate=q, xp=np)                       # the same call as train.n2_record
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(T.target_of(r, s, variant), dtype=np.float64)
    G1 = T._groups([x32], [y32], [1.0])
    ax = tuple(range(1, y.ndim))
    u, us, dup, un = (np.asarray(r[k_], dtype=np.float64) for k_ in ('u', 'ustar', 'dup', 'un'))
    e = us - u
    res = e - dup
    q_ = max(float(q), 1e-3)
    mse_f = np.mean(y ** 2, axis=ax)
    maxu = np.max(np.abs(u), axis=ax)
    row.update(q_in=float(q), n=int(n), w_raw=float(T.record_weight([q])[0]), mse_zero=T.zero_net_loss(G1),
               mse_zero_f64=float(np.mean(y ** 2)))
    e_all, d_all, r_all = _rms(e, None), _rms(dup, None), _rms(res, None)
    row.update(rms_e=float(e_all), rms_dup=float(d_all), rms_res=float(r_all), rr=float(r_all / max(e_all, 1e-300)),
               rms_u=float(_rms(u, None)))
    fmax = int(np.argmax(mse_f))
    row.update(field_max=FIELDS[fmax], field_max_share=float(mse_f[fmax] / max(np.sum(mse_f), 1e-300)))
    for i, f in enumerate(FIELDS):
        e_i, d_i, r_i = float(_rms(e[i], None)), float(_rms(dup[i], None)), float(_rms(res[i], None))
        row.update({'%s_%s' % (k_, f): v for k_, v in (
            ('maxdup', float(np.max(np.abs(dup[i])))), ('s', float(s[i])), ('rms_e', e_i), ('rms_dup', d_i),
            ('rms_res', r_i), ('rr', r_i / max(e_i, 1e-300)), ('rms_y', float(np.sqrt(mse_f[i]))),
            ('mse', float(mse_f[i])), ('maxu', float(maxu[i])), ('rms_u', float(_rms(u[i], None))),
            ('su', float(np.max(np.abs(u[i] - un[i])))), ('e_over_s', e_i / max(float(s[i]), 1e-300)),
            ('e_over_u', e_i / max(float(maxu[i]), 1e-300)))})
    alt = {}
    umom = maxu.copy()
    umom[1:4] = np.max(maxu[1:4])                     # momentum fields share one scale: max over the 3 components
    for eps in EPS_U:
        alt['mse_floor_u%g' % eps] = np.maximum(s, eps * maxu)          # own field's max|u|
        alt['mse_floor_mom%g' % eps] = np.maximum(s, eps * umom)        # momentum components: the largest one's
    sd = np.maximum(np.max(np.abs(dup), axis=ax), 1e-300)
    for q0 in Q0:
        alt['mse_qfloor%g' % q0] = max(q_, q0) * sd
    alt['mse_oracle_e'] = np.maximum(s, _rms(e, ax))
    for nm, s2 in alt.items():
        row[nm] = float(np.mean((res / s2[:, None, None, None]) ** 2))
    return row


def work(task):
    from ml3d.g7 import data as D
    sp, case, root, per_run, kmax, seed, _ = task
    rows = []
    for r in D.iter_passes(sp, root, [case], per_run, kmax, seed):
        rows.append(anatomy(r, _W['consts'], kmax, _W['variant']))
    print('  %s/%s: %d rows' % (sp, case, len(rows)), flush=True)
    return rows


def main(a):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--after', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--splits', default='train,train_loop,val,val_loop')
    ap.add_argument('--loop-splits', default='train_loop,val_loop')
    ap.add_argument('--train-splits', default='train,train_loop')
    ap.add_argument('--control', default='40')
    ap.add_argument('--check-csv')
    ap.add_argument('--per-run', type=int, default=18)
    ap.add_argument('--kmax', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', default='picard')
    ap.add_argument('--workers', type=int, default=1)
    o = ap.parse_args(a)
    os.makedirs(o.out, exist_ok=True)
    from ml3d.g7 import data as D
    from ml3d.g7 import train as T
    D.set_variant(o.variant)
    tasks, ctrl = [], []
    for sp in o.splits.split(','):
        for case in sorted({c for c, _, _, _ in (D.runs(o.root, sp) or [])}):
            if case.startswith('SLAB'):
                tasks.append((sp, case, o.root, o.per_run, o.kmax, o.seed, None))
            elif sp in o.loop_splits.split(','):
                ctrl.append((sp, case))
    if o.control == 'all':
        tasks += [(sp, c, o.root, o.per_run, o.kmax, o.seed, None) for sp, c in ctrl]
    elif int(o.control) > 0:                       # N random (split, case, record) slots: whole cases, records subsampled
        rng = random.Random(0)
        pick = {}
        for _ in range(int(o.control)):
            sp, c = rng.choice(ctrl)
            pick.setdefault((sp, c), 0)
            pick[(sp, c)] += 1
        for (sp, c), m in sorted(pick.items()):
            tasks.append((sp, c, o.root, o.per_run, o.kmax, o.seed, ('sample', m)))
    # control: the case is loaded whole, then m of its kept records are taken in a seeded (crc32) shuffle
    t0 = time.time()
    plain = [t for t in tasks if t[6] is None]
    samp = [t[:6] + (None,) for t in tasks if t[6] is not None]
    nsamp = {t[:2]: t[6][1] for t in tasks if t[6] is not None}
    allt = plain + samp
    print('== slab_records: %d tasks (%d control cases), workers %d' % (len(allt), len(samp), o.workers), flush=True)
    if o.workers <= 1:
        _init(o.after, o.variant)
        res = [work(t) for t in allt]
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(o.workers, mp_context=mp.get_context('spawn'), initializer=_init,
                                 initargs=(o.after, o.variant)) as ex:
            res = list(ex.map(work, allt))
    rows = []
    for t, rr in zip(allt, res):
        if t[:2] in nsamp:
            kept = [x for x in rr if x['status'] == 'keep']
            random.Random(zlib.crc32(('%s/%s' % t[:2]).encode())).shuffle(kept)
            for x in kept[:nsamp[t[:2]]]:
                x['control'] = 1
                rows.append(x)
        else:
            for x in rr:
                x['control'] = 0 if str(x['family']).startswith('SLAB') else 1
                rows.append(x)
    # the weight normaliser of train_n2 (W.mean over kept TRAINING records) cannot be formed from a subset: taken from
    # the zero-net job's csv (all kept training records) when given, else from the rows here (flagged)
    checks = []
    wbar, wsrc = None, 'rows here (subset: NOT the trainer normaliser)'
    if o.check_csv:
        with open(o.check_csv) as fh:
            ref = [x for x in csv.DictReader(fh)]
        trk = [float(x['w_raw']) for x in ref if x['status'] == 'keep' and x['split'] in o.train_splits.split(',')]
        wbar, wsrc = float(np.mean(trk)), 'zeronet csv, %d kept training records' % len(trk)
        refm = {(x['split'], x['case'], x['label'], str(x['pos']), int(x['k'])): x for x in ref}
        nm = nbad = 0
        worst = 0.0
        for x in rows:
            kk = (x['split'], x['case'], x['label'], str(x['pos']), x['k'])
            if kk not in refm:
                nbad += 1
                continue
            rx = refm[kk]
            if rx['status'] != x['status']:
                nbad += 1
                continue
            if x['status'] == 'keep':
                d = abs(float(rx['mse_zero']) - x['mse_zero']) / max(abs(float(rx['mse_zero'])), 1e-300)
                worst = max(worst, d)
                nbad += int(d > 1e-9)
            nm += 1
        checks.append(dict(check='rows match the zero-net csv (status, mse_zero rtol 1e-9)', matched=nm, bad=nbad,
                           worst_rel=worst, ok=bool(nbad == 0 and nm == len(rows))))
    if wbar is None:
        K = [x for x in rows if x['status'] == 'keep' and x['split'] in o.train_splits.split(',')]
        wbar = float(np.mean([x['w_raw'] for x in K])) if K else 1.0
    for x in rows:
        if x['status'] == 'keep':
            x['w'] = x['w_raw'] / wbar
            x['contrib_zero'] = x['w'] * x['mse_zero']
    checks.append(dict(check='f64 target mse == trainer zero_net_loss (rtol 1e-5, float32 cast)',
                       ok=bool(all(abs(x['mse_zero_f64'] - x['mse_zero']) <= 1e-5 * max(x['mse_zero'], 1e-300)
                                   for x in rows if x['status'] == 'keep'))))
    keys = sorted({k_ for x in rows for k_ in x})
    with open(os.path.join(o.out, 'slab_records.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    res_ = dict(what='per-record anatomy of the Picard N_2 target (artefact vs genuine)', root=o.root, after=o.after,
                splits=o.splits, control=o.control, wbar=wbar, wbar_source=wsrc, n_rows=len(rows),
                n_kept=sum(x['status'] == 'keep' for x in rows), checks=checks, seconds=time.time() - t0,
                date=time.strftime('%Y-%m-%d %H:%M'))
    with open(os.path.join(o.out, 'slab_records.json'), 'w') as fh:
        json.dump(res_, fh, indent=1, default=str)
    for c in checks:
        print('%s %s %s' % ('PASS' if c['ok'] else 'FAIL', c['check'], {k_: v for k_, v in c.items()
                                                                          if k_ not in ('check', 'ok')}), flush=True)
    print('== %d rows (%d kept) in %.0f s -> %s' % (len(rows), res_['n_kept'], res_['seconds'], o.out), flush=True)
    return 0 if all(c['ok'] for c in checks) else 7


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
