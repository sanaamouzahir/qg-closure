"""ml/validation/ndot_eval.py — ML-3 (round 2): the data reader of the ndot lane and the evaluation of an ndot net (numpy,
no jax). The lane's data root is HOI_DATA=$HOI_ROOT/data_ndot (datasets.NDOT_ROOT_NAME); every run folder holds the
production records.npz + meta.json and ndot.npz (one row per pass, datasets.write_ndot).

Metrics, per (family, M, Nt), never pooled (an aggregate only as a footnote):
  eps_N = ||Ndot_net - Ndot|| / ||Ndot||        Ndot = (J - L) f + f_t, the quantity G uses (rhem3.py G); f_t is exact in
                                               both, so the difference is the net's error on (J - L) f
  q     = h^2 EWD ||Ndot_net - Ndot|| / (theta e_prev)
          the net's perturbation of one residual against the stop tolerance of the corrections (rate * |du| <= theta e_prev):
          q < 1 = the net error sits below what the iteration already accepts (passes with e_prev = nan, the first step, skipped)
  floor = sum over the accepted steps of h^2 EWD ||dNdot|| (last pass of the step) / ||u||, per run: the net's accumulated
          global error bound, to set against the error targets 1e-3, 1e-6, 1e-8 (benchmark/compare.py TARGETS)
  EWD   = sup_{x <= 0} |EW_d(x) / E(x)| of the HEM3 weights (the bound of h^2 E^{-1} EW_d(X) for a normal L with real
          non-positive spectrum; attained at x = 0: 19/180)
  python -m HighOrderIntegration.ml.validation.ndot_eval <net name | weights path> [--split val] [--families F3,F4,F6]
         [--exact]   (--exact: the exact-remainder weights, the class's floor)"""
import os, sys, json, csv, numpy as np
from ... import paths
from ..features import ndot_inputs, ndot_target, NDOT_CHANNELS
from ...integrators.sanaa.coefficients import HEM3

def ewd_sup():
    x = -np.logspace(-6, 6, 4001); x = np.concatenate([[0.0], x])
    pv = lambda c: sum(ci * x ** i for i, ci in enumerate(c))
    return float(np.max(np.abs(pv(HEM3['EWd']) / pv(HEM3['E']))))
EWD = ewd_sup()
NET_FAMILIES = ('F3', 'F4', 'F6')      # F1/F2: no net (J - L = 0); F5: excluded (global coupling)

def iter_ndot(split, families=NET_FAMILIES, role='train', select=None):
    """(folder, meta, arrays) per finished run folder with an ndot.npz, in sorted order; the test-data gate first"""
    from ..training.datasets import assert_role, check_ndot_root, _split_list
    check_ndot_root(); assert_role(split, role, folders=(select or ()))
    for sp in _split_list(split):
        base = paths.data_dir(sp)
        if not os.path.isdir(base): raise FileNotFoundError(f'no ndot data for split {sp!r} at {base}')
        for fam in sorted(os.listdir(base)):
            if families and fam not in families: continue
            fd = os.path.join(base, fam)
            if not os.path.isdir(fd): continue
            for lab in sorted(os.listdir(fd)):
                d = os.path.join(fd, lab)
                if select is not None and d not in select: continue
                mp, np_ = os.path.join(d, 'meta.json'), os.path.join(d, 'ndot.npz')
                if not (os.path.exists(mp) and os.path.exists(np_)): continue
                with open(mp) as fh: meta = json.load(fh)
                if meta.get('finished') is not True: continue
                with np.load(np_) as z: arr = {k: z[k] for k in z.files}
                yield d, dict(meta, split=sp), arr

def usable(arr):
    """pass indices whose L is L(u^(k)) (Lfresh = 1): only there is (J - L) f the remainder tangent of the state. Lfresh = 0:
    G ran with a stale L (the exception branch of solve_from, rhem3.py), so the target holds (J_cond(u) - L) f, which no
    function of u^(k) can predict; such passes are left out of training and evaluation (and counted)."""
    return [int(i) for i in np.flatnonzero(arr['Lfresh'] == 1)]

def build(meta, arr, channels=NDOT_CHANNELS, idx=None):
    """inputs X (P, cin, n), targets Y = (J - L) f / s_out (P, n), and per pass: s_out, ft, the full Ndot norm, h, theta, e_prev.
    idx None: every usable pass (usable(arr))."""
    from ..training import splits
    eq = splits.make_equation(meta['family'], meta['kwargs']); P = usable(arr) if idx is None else idx; X, Y, aux = [], [], []
    for i in P:
        q = {k: arr[k][i] for k in arr}; x, so, _ = ndot_inputs(eq, q['u'], q['f'], float(q['t']), q['kappa'], channels); tg = ndot_target(q)
        X.append(x); Y.append(tg / so)
        aux.append(dict(s_out=so, ndot_norm=float(np.linalg.norm(tg + q['ft'])), unorm=float(np.linalg.norm(q['u'])), h=float(q['h']), theta=float(q['theta']),
                        e_prev=float(q['e_prev']), istep=int(arr['istep'][i]), k=int(q['k'])))
    return np.array(X), np.array(Y), aux

def evaluate(net, split='val', families=NET_FAMILIES, role='val', name='net'):
    """the per-(family, M, Nt) table of eps_N, q and the floor (module docstring); returns the rows"""
    ch = net.meta.get('channels', list(NDOT_CHANNELS)); buckets = {}
    for d, meta, arr in iter_ndot(split, families, role=role):
        X, Y, aux = build(meta, arr, ch)
        if not len(X): continue
        err = net.forward(X)[:, 0, :] - Y
        dn = np.array([np.linalg.norm(e) * a['s_out'] for e, a in zip(err, aux)])
        eps = dn / np.maximum([a['ndot_norm'] for a in aux], 1e-300)
        q = np.array([a['h'] ** 2 * EWD * x / (a['theta'] * a['e_prev']) if np.isfinite(a['e_prev']) and a['e_prev'] > 0 else np.nan for a, x in zip(aux, dn)])
        last = {}
        for a, x in zip(aux, dn): last[a['istep']] = (a['h'] ** 2 * EWD * x, a['unorm'])
        floor = sum(v[0] for v in last.values()) / max(np.mean([v[1] for v in last.values()]), 1e-300)
        b = buckets.setdefault((meta['family'], int(meta['M']), int(meta['Nt'])), dict(eps=[], q=[], floor=[], runs=0, stale=0))
        b['eps'] += eps.tolist(); b['q'] += q[np.isfinite(q)].tolist(); b['floor'].append(floor); b['runs'] += 1; b['stale'] += int(arr['u'].shape[0] - len(X))
    rows = []
    for (fam, M, Nt), b in sorted(buckets.items()):
        e, q, fl = np.array(b['eps']), np.array(b['q']), np.array(b['floor'])
        rows.append(dict(family=fam, M=M, Nt=Nt, runs=b['runs'], passes=len(e), stale_L_passes=b['stale'], eps_median=float(np.median(e)), eps_p95=float(np.percentile(e, 95)), eps_max=float(e.max()),
                         q_median=float(np.median(q)) if len(q) else np.nan, q_p95=float(np.percentile(q, 95)) if len(q) else np.nan, q_max=float(q.max()) if len(q) else np.nan,
                         frac_q_below_1=float(np.mean(q < 1)) if len(q) else np.nan, floor_median=float(np.median(fl)), floor_max=float(fl.max())))
    if rows:
        out = paths.results_file('validation', f'ndot_table_{split}.csv', name)
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f'table: {out}')
    return rows

def print_table(rows):
    print(f"{'fam':4s} {'M':>5s} {'Nt':>4s} {'runs':>4s} {'passes':>6s} {'eps_med':>9s} {'eps_p95':>9s} {'eps_max':>9s} {'q_med':>9s} {'q_p95':>9s} {'q<1':>5s} {'floor_med':>9s} {'floor_max':>9s}")
    for r in rows:
        print(f"{r['family']:4s} {r['M']:5d} {r['Nt']:4d} {r['runs']:4d} {r['passes']:6d} {r['eps_median']:9.2e} {r['eps_p95']:9.2e} {r['eps_max']:9.2e} {r['q_median']:9.2e} {r['q_p95']:9.2e} "
              f"{r['frac_q_below_1']:5.2f} {r['floor_median']:9.2e} {r['floor_max']:9.2e}")

if __name__ == '__main__':
    from ..models import NdotNet
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    if '--exact' in a: net = NdotNet.exact_remainder(); name = 'ndot3_exact'
    else:
        p = a[0] if os.path.isfile(a[0]) else paths.model_path(a[0]); net = NdotNet.from_file(p); name = a[0] if not os.path.isfile(a[0]) else os.path.basename(os.path.dirname(p))
    fam = opt('--families', None); split = opt('--split', 'val')
    print_table(evaluate(net, split, fam.split(',') if fam else NET_FAMILIES, role='eval' if paths.is_test_split(split) else 'val', name=name))
