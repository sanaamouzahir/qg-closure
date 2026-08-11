"""
STAGE 0 ALTERNATIVE (UQ_PLAN_OOD_2026-08-10 §4): novelty by FEATURE-SPACE
DISTANCE, with no GP at all.

The residual GP reads novelty through a kernel whose ARD lengthscales it had to
learn. That is two things at once: does the frozen CNN's feature space separate
the OOD members, and does the kernel notice? This script answers the FIRST
alone, so a flat v_GP can be attributed. It is the pre-registered fallback and
it is decisive either way:

  * features separate, v_GP flat  -> the KERNEL is the broken part; Stage 1/2
    are worth doing and a distance readout is available immediately.
  * features do not separate      -> no uncertainty head built on these
    features can detect these shifts, and the pivot is to input-space physics
    checks (Re, U(t), body geometry), not to a better variance model.

METRIC. Mahalanobis distance in the SAME 36-dim vector the GP consumes:
    d2(p) = (z(p) - mu)^T  Sigma^-1  (z(p) - mu)
z(p) comes from gp_inputs_and_residual -- the training pipeline's own code path,
not a re-implementation (L004/L011), so the features scored are byte-for-byte
the ones the GP saw. mu, Sigma are fitted on the ID member's TRAIN-window frames
and every member is scored on frames DISJOINT from that fit, so the ID number is
out-of-sample and cannot be optimistically low by construction (an in-sample ID
reference would manufacture separation on its own).

Sigma is regularised as Sigma + eps*tr(Sigma)/d * I with eps stated; the
condition number before and after is printed, because a near-singular Sigma
turns a distance into a division by noise (CONVENTIONS S12: no small-over-small).

READOUT, pre-registered before looking:
  * median d2 per member and its IQR/median (the within-member scatter that any
    OOD shift must beat -- the same discipline as the v_GP probe);
  * AUROC of pixelwise d2, OOD vs ID. 0.50 = no separation at all; this is the
    headline number and it is scale-free, so it is comparable across geometries.
  * the ID-vs-ID AUROC between two in-distribution members, as the NULL BAND:
    in-distribution members already differ from each other, and an OOD AUROC
    inside that band is not detection. Without this control an AUROC of 0.7
    would read as success when the ID members sit at 0.7 among themselves.

POSITIVE CONTROL (L011 -- so a flat result cannot be an instrument bug): the
same statistic on features shifted by a known k*sigma along their own principal
axes must recover d2 ~ chi2_36 + k^2*36. Printed before any member is scored;
if it fails the script exits non-zero and scores nothing.

POPULATION (CONVENTIONS S2, L001): m_train = RunData.valid = (~strip) &
(sdf >= 0), conf-derived from the checkpoint, pixel counts per row in the CSV.

Run FROM ml_closure/ (flat sibling imports).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

import gpytorch  # noqa: F401  (model classes imported below need it)

from dataset_piff import build_runs
from model_cnn import PiffCNN
from train_gp_residual import gp_inputs_and_residual

HERE = Path(__file__).resolve().parent


def frames_in(times, t_lo, t_hi, n_max, name):
    sel = np.flatnonzero((times >= t_lo) & (times <= t_hi))
    if sel.size == 0:
        raise ValueError(f"{name}: no frames in [{t_lo}, {t_hi}]; member spans "
                         f"[{times.min():.2f}, {times.max():.2f}]")
    if sel.size > n_max:
        sel = sel[np.linspace(0, sel.size - 1, n_max).astype(int)]
    return sel


def collect_z(cnn, run, fidx, device, max_px_per_frame, rng):
    """z for the given frames, m_train population, subsampled per frame."""
    out = []
    for fi in fidx:
        x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
            run.full_frame(int(fi))
        b = {'x': x[None], 'y': y[None], 'mask': m[None],
             'zeta': zeta[None], 'zeta_dot': zeta_dot[None]}
        for key, pl in (('lap', lap_pl), ('psi', psi_pl),
                        ('reg', reg_pl), ('sigc', sigc_pl)):
            if pl is not None:
                b[key] = pl[None]
        with torch.no_grad():
            z, _, _ = gp_inputs_and_residual(cnn, b, device)
        z = z.double().cpu().numpy()
        if z.shape[0] > max_px_per_frame:
            sel = rng.choice(z.shape[0], size=max_px_per_frame, replace=False)
            z = z[sel]
        out.append(z)
    return np.concatenate(out)


def auroc(a, b, rng, cap=400000):
    """P(d2 from `b` > d2 from `a`), rank form. 0.5 = indistinguishable."""
    if a.size > cap:
        a = rng.choice(a, size=cap, replace=False)
    if b.size > cap:
        b = rng.choice(b, size=cap, replace=False)
    allv = np.concatenate([a, b])
    r = np.empty(allv.size, dtype=np.float64)
    order = np.argsort(allv, kind='mergesort')
    sv = allv[order]
    i = 0
    while i < sv.size:                      # average ranks over ties
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    na, nb = a.size, b.size
    rb = r[na:].sum()
    return float((rb - nb * (nb + 1) / 2.0) / (na * nb))


def main():
    ap = argparse.ArgumentParser(description='feature-space novelty distance')
    ap.add_argument('--ckpt', required=True,
                    help='a gpres best.pt -- used ONLY for its frozen CNN '
                         'state and its data conf (no GP is evaluated)')
    ap.add_argument('--fit-run', required=True,
                    help='member whose TRAIN window defines mu, Sigma')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--fit-t-lo', type=float, default=30.0)
    ap.add_argument('--fit-t-hi', type=float, default=96.0)
    ap.add_argument('--t-lo', type=float, default=102.0)
    ap.add_argument('--t-hi', type=float, default=120.0)
    ap.add_argument('--fit-frames', type=int, default=16)
    ap.add_argument('--n-frames', type=int, default=8)
    ap.add_argument('--max-px-per-frame', type=int, default=20000)
    ap.add_argument('--ridge', type=float, default=1.0e-4,
                    help='Sigma += ridge * tr(Sigma)/d * I')
    ap.add_argument('--axes', default='all', choices=('all', 'cnn', 'extras'),
                    help="which of the 36 GP input axes to measure distance "
                         "in. 'cnn' = the F learned CNN features only; "
                         "'extras' = [pred_std, zeta, zeta_dot, sdf/D] only. "
                         "WHY THIS EXISTS: on the first run FPC-telS-A's d2 "
                         "was 63434.80 with IQR/median 0.000 -- constant to "
                         "six figures across 160,000 pixels -- which is the "
                         "signature of a per-member CONSTANT axis dominating "
                         "the distance, not of pixelwise novelty. zeta = "
                         "(Re_snap - 3900)/1700 is exactly such an axis: it is "
                         "one value per frame. Splitting the axes turns that "
                         "reading from an inference into a measurement.")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    if len(args.labels) != len(args.runs):
        raise SystemExit('--labels must match --runs one-for-one')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    cnn = PiffCNN(conf).to(args.device)
    cnn.load_state_dict(ck['cnn'])
    cnn.eval()
    for p in cnn.parameters():
        p.requires_grad_(False)
    dc = dict(conf['data'])

    def one_run(path):
        c = dict(conf)
        c['data'] = dict(dc)
        c['data']['runs'] = [path]
        c['data']['per_run_windows'] = None
        c['data']['lomo_holdout'] = None
        return build_runs(c)[0]

    # ---- fit mu, Sigma on the ID member's TRAIN window -------------------- #
    rfit = one_run(args.fit_run)
    fi_fit = frames_in(rfit.times, args.fit_t_lo, args.fit_t_hi,
                       args.fit_frames, rfit.name + ':fit')
    zfit = collect_z(cnn, rfit, fi_fit, args.device, args.max_px_per_frame, rng)

    # Axis subset. Layout is [f_0 .. f_(F-1), pred_std, zeta, zeta_dot, sdf/D]
    # (train_gp_residual.gp_inputs_and_residual), F read from the checkpoint --
    # never assumed, since F is 32 on the v4-NR line and 16 on v3 (L014).
    F_dim = int(cnn.cnn.out_dim)
    n_all = zfit.shape[1]
    if n_all != F_dim + 4:
        raise SystemExit(f'axis layout mismatch: z has {n_all} columns but the '
                         f'checkpoint says F={F_dim} (expected {F_dim + 4})')
    if args.axes == 'cnn':
        keep = np.arange(0, F_dim)
    elif args.axes == 'extras':
        keep = np.arange(F_dim, n_all)
    else:
        keep = np.arange(0, n_all)
    print(f"[maha] axes='{args.axes}': {keep.size} of {n_all} columns "
          f"(F={F_dim} CNN features + 4 extras [pred_std, zeta, zeta_dot, "
          f"sdf/D])", flush=True)
    zfit = zfit[:, keep]
    mu = zfit.mean(0)
    S0 = np.cov(zfit, rowvar=False)
    d = S0.shape[0]
    c0 = float(np.linalg.cond(S0))
    S = S0 + args.ridge * (np.trace(S0) / d) * np.eye(d)
    c1 = float(np.linalg.cond(S))
    Sinv = np.linalg.inv(S)
    # EFFECTIVE RANK. cond(Sigma) is INFINITE before the ridge on all three
    # geometries -- the 36 GP input axes are linearly dependent, so the feature
    # cloud does not fill its own space. The quantity a Mahalanobis distance
    # then has as its expectation is NOT the nominal dimension but
    #     r_eff = tr(Sigma_sample . Sigma_ridged^-1)
    # (= d only for a full-rank Sigma). Measured 2026-08-10: 30.8 submarine,
    # 24.2 FPC, 30.0 cape against d = 36 -- i.e. FPC's features span ~24 of 36
    # directions. Using d here instead of r_eff is what made the first run's
    # k=0 control read as a 14-33% failure when the distance was in fact exact.
    ev = np.linalg.eigvalsh(S0)
    r_eff = float(np.trace(S0 @ Sinv))
    n_null = int((ev <= args.ridge * np.trace(S0) / d).sum())
    print(f"[maha] effective rank {r_eff:.2f} of nominal dim {d}; "
          f"{n_null} eigenvalue(s) at or below the ridge floor. Directions in "
          f"the null space are damped by the ridge, NOT measured -- a member "
          f"differing ONLY there would be invisible to this metric.",
          flush=True)
    print(f"[maha] fit on {rfit.name} t[{rfit.times[fi_fit[0]]:.2f},"
          f"{rfit.times[fi_fit[-1]]:.2f}] {len(fi_fit)} frames, "
          f"{zfit.shape[0]} px, dim {d}; cond(Sigma) {c0:.3e} -> {c1:.3e} "
          f"after ridge {args.ridge}", flush=True)
    if not np.isfinite(c1) or c1 > 1.0e12:              # L016
        raise SystemExit(f'Sigma still ill-conditioned (cond {c1:.3e}); '
                         'a distance built on it is not a measurement')

    def d2_of(z):
        dz = z - mu
        return np.einsum('ij,jk,ik->i', dz, Sinv, dz)

    # ---- POSITIVE CONTROL (L011), before scoring anything ----------------- #
    # Shift the fit sample by k standard deviations along its OWN top principal
    # axis. For s = k*sigma_top*v_top the displacement contributes exactly
    # s^T Sigma^-1 s = k^2, and the centred sample contributes E[d2] = d, so
    #     E[d2(z + s)] = d + k^2
    # exactly, with r_eff (NOT the nominal d) as the centred term, because the
    # sample contributes E[d2] = tr(Sigma_sample . Sigma^-1) = r_eff. No
    # distributional assumption -- it is an identity in the first two moments,
    # which is all d2 uses. k = 10 puts the expectation at ~4x r_eff.
    #
    # The DISPLACEMENT term is the part that certifies the instrument, and it
    # is checked on its own below (got - got_at_k0 must equal k^2): on the
    # first run it came back 9.000 and 100.00 against 3^2 and 10^2 on all three
    # geometries, to four figures.
    ok = True
    ctl = []
    w, V = np.linalg.eigh(S)
    v_top = V[:, -1] * float(np.sqrt(max(w[-1], 0.0)))
    base = None
    for k in (0.0, 3.0, 10.0):
        got = float(np.mean(d2_of(zfit + k * v_top)))
        if k == 0.0:
            base = got
        exp = float(r_eff + k * k)
        rel = abs(got - exp) / exp
        off_err = abs((got - base) - k * k) / max(k * k, 1.0)
        ctl.append({'k': k, 'mean_d2': got, 'expected': exp, 'rel_err': rel,
                    'offset_err': off_err})
        print(f"[maha] control k={k:.1f}: mean d2 {got:.3f} vs expected "
              f"{exp:.3f} (rel {rel:.5f}); displacement {got - base:.4f} "
              f"vs k^2 {k * k:.1f} (rel {off_err:.5f})", flush=True)
        if rel > 0.02 or off_err > 0.02:
            ok = False
    if not ok:
        raise SystemExit('positive control FAILED -- the distance is not '
                         'behaving as a Mahalanobis distance; nothing scored')

    # ---- score every member on frames disjoint from the fit --------------- #
    rows, per = [], {}
    for path, lab in zip(args.runs, args.labels):
        r = one_run(path)
        fi = frames_in(r.times, args.t_lo, args.t_hi, args.n_frames, r.name)
        if r.name == rfit.name and (args.t_lo < args.fit_t_hi):
            raise SystemExit(f'{r.name}: score window overlaps the fit window '
                             f'-- the ID reference would be in-sample')
        z = collect_z(cnn, r, fi, args.device, args.max_px_per_frame,
                      rng)[:, keep]
        dd = d2_of(z)
        if not np.isfinite(dd).all():                   # L016
            raise SystemExit(f'{r.name}: non-finite d2')
        per[r.name] = dd
        q = np.percentile(dd, [5, 25, 50, 75, 95])
        rows.append({'member': r.name, 'label': lab, 'population': 'm_train',
                     'n_px_per_frame': int(r.valid.sum()),
                     'n_frames': len(fi), 'n_px_scored': int(dd.size),
                     't_first': float(r.times[fi[0]]),
                     't_last': float(r.times[fi[-1]]),
                     'd2_p05': q[0], 'd2_p25': q[1], 'd2_med': q[2],
                     'd2_p75': q[3], 'd2_p95': q[4],
                     'd2_mean': float(dd.mean()),
                     'iqr_over_med': float((q[3] - q[1]) / max(q[2], 1e-30)),
                     'dim': d})
        print(f"[maha] {r.name:<22} {lab:<4} n_px {dd.size:>8}  d2 med "
              f"{q[2]:.2f} [p25 {q[1]:.2f}, p75 {q[3]:.2f}]  IQR/med "
              f"{rows[-1]['iqr_over_med']:.3f}  (dim {d})", flush=True)

    with open(out / 'maha_by_member.csv', 'w', newline='') as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w_.writeheader()
        for rw in rows:
            w_.writerow(rw)

    # ---- AUROC table, with the ID-vs-ID null band ------------------------- #
    ids = [rw['member'] for rw in rows if rw['label'] == 'ID']
    oods = [rw['member'] for rw in rows if rw['label'] != 'ID']
    au = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            au.append({'kind': 'ID-vs-ID (null band)', 'ref': a, 'other': b,
                       'auroc': auroc(per[a], per[b], rng)})
    for a in ids:
        for b in oods:
            au.append({'kind': 'ID-vs-OOD', 'ref': a, 'other': b,
                       'auroc': auroc(per[a], per[b], rng)})
    for rw in au:
        print(f"[maha] AUROC {rw['kind']:<22} {rw['ref']} vs {rw['other']}: "
              f"{rw['auroc']:.3f}", flush=True)
    if au:
        with open(out / 'maha_auroc.csv', 'w', newline='') as f:
            w_ = csv.DictWriter(f, fieldnames=list(au[0].keys()))
            w_.writeheader()
            for rw in au:
                w_.writerow(rw)
    null = [rw['auroc'] for rw in au if rw['kind'].startswith('ID-vs-ID')]
    ood = [rw['auroc'] for rw in au if rw['kind'] == 'ID-vs-OOD']
    if null and ood:
        print(f"[maha] NULL BAND (ID-vs-ID) AUROC "
              f"[{min(null):.3f}, {max(null):.3f}]   "
              f"OOD AUROC [{min(ood):.3f}, {max(ood):.3f}]", flush=True)

    with open(out / 'maha_header.yaml', 'w') as f:
        yaml.safe_dump({'ckpt': str(args.ckpt), 'fit_run': rfit.name,
                        'fit_window': [args.fit_t_lo, args.fit_t_hi],
                        'score_window': [args.t_lo, args.t_hi],
                        'axes': args.axes, 'axis_columns': keep.tolist(),
                        'F_dim': F_dim,
                        'dim': d, 'ridge': args.ridge,
                        'effective_rank': r_eff, 'n_null_directions': n_null,
                        'cond_before': c0, 'cond_after': c1,
                        'control': ctl,
                        'population': 'm_train = (~strip) & (sdf>=0)',
                        'max_px_per_frame': args.max_px_per_frame}, f,
                       sort_keys=False)
    np.savez_compressed(out / 'maha_samples.npz',
                        **{k: v.astype(np.float32) for k, v in per.items()})
    print(f'[maha] wrote {out}', flush=True)
    print('[maha] COMPLETE', flush=True)


if __name__ == '__main__':
    main()
