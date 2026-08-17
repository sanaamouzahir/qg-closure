"""
Context-space distance probe (cape postmortem, coordinator order
2026-08-17): decide -- from feature distances alone, with NO training --
whether a frozen context lengthscale exists that satisfies BOTH
ctx_decay_check gates (ID-val coverage AND 4-sigma decay) on a geometry,
and whether the OOD member is separable from ID at window level in the
ctx feature space at all.

QUANTITIES (all in TRAIN-window per-axis sigma units; standardized ctx rows
via the production ContextProvider, same scaler rule the trainer freezes):

  d_val  = distance from each ID-VAL window to its nearest ID-TRAIN window
  d_ood  = distance from each OOD-member window to its nearest ID-TRAIN
           window

  ls_auto     = max(1, median(d_val)/sqrt(2 ln 2))   [trainer 'auto' rule:
                median max k_ctx on ID-val ~ 0.5 at init, 2x over the 0.25
                coverage gate, given the window-stratified inducing init]
  ls_ceiling  = sqrt(8/ln 4) = 2.402                 [decay gate at near=0.5]

VERDICT (probe_verdict):
  WORKABLE          ls_auto <= ls_ceiling AND the predicted OOD kernel
                    similarity at ls_auto is <= half the ID one
                    (exp(-med(d_ood)^2/2 ls^2) <= 0.5 * exp(-med(d_val)^2/
                    2 ls^2)) -- the decay condition evaluated at the REAL
                    OOD distances, not the synthetic 4-sigma probe.
  NO_WORKABLE_LS    coverage demands ls_auto > ls_ceiling: coverage and
                    4-sigma decay are irreconcilable on this data.
  NOT_SEPARABLE     the d distributions overlap (margin condition fails).
                    If the gate's density AUROC on the same member is high
                    (cape: 0.978) this is an L003 STOP: separation exists
                    in the feature space but is anisotropic/density-shaped,
                    and an ISOTROPIC ctx kernel cannot see it -- escalate
                    (whitened/Mahalanobis ctx block), do not retrain.

Also reported: AUROC of the NN-distance statistic itself (production
stage0_feature_mahalanobis.auroc -- L011), per-axis median |offset| of OOD
windows from their nearest train window (names the axes carrying the
novelty), and every population (L001).

POPULATIONS. ID train/val windows: split_frames of the checkpoint conf
(post --holdout-run), gate chunking (window_frames consecutive frames,
median-aggregated; ood_summaries pixel/spectral populations). OOD windows:
the member's own frames in [--t-lo, --t-hi] (default: its full record --
the same population the gate scored, e.g. 123 windows on
FPCape-const_short). Scaler: TRAIN windows only, stored and applied to
every set.

Run FROM ml_closure/. CPU, no GPU (diagnostics-never-GPU ruling).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ctx_features import ContextProvider, ctx_feature_names
from stage0_feature_mahalanobis import auroc
from train_gp_residual import CTX_LS_CEILING, resolve_ctx_lengthscale


def probe_verdict(d_val, d_ood):
    """Pure decision logic (unit-tested). d_val, d_ood: 1-D numpy arrays of
    NN distances in train-sigma units. Returns a dict with the verdict and
    every number it was read from."""
    d_val = np.asarray(d_val, dtype=np.float64)
    d_ood = np.asarray(d_ood, dtype=np.float64)
    if d_val.size == 0 or d_ood.size == 0:
        raise SystemExit('probe_verdict: empty distance set')
    mv, mo = float(np.median(d_val)), float(np.median(d_ood))
    ls = resolve_ctx_lengthscale('auto', mv)
    k_id = float(np.exp(-mv ** 2 / (2.0 * ls * ls)))
    k_ood = float(np.exp(-mo ** 2 / (2.0 * ls * ls)))
    out = {'d_val_med': mv, 'd_ood_med': mo,
           'd_val_q': {f'p{p}': float(np.percentile(d_val, p))
                       for p in (5, 25, 50, 75, 95)},
           'd_ood_q': {f'p{p}': float(np.percentile(d_ood, p))
                       for p in (5, 25, 50, 75, 95)},
           'ls_auto': ls, 'ls_ceiling': CTX_LS_CEILING,
           'pred_kctx_id_med': k_id, 'pred_kctx_ood_med': k_ood,
           'ood_q25_over_val_q75':
               float(np.percentile(d_ood, 25) / max(np.percentile(d_val, 75),
                                                    1e-12))}
    if ls > CTX_LS_CEILING:
        out['verdict'] = 'NO_WORKABLE_LS'
        out['reason'] = (f'coverage demands ls={ls:.3f} > ceiling '
                         f'{CTX_LS_CEILING:.3f}: ID-val windows are too far '
                         f'from ID-train windows for any lengthscale that '
                         f'still decays at 4 sigma')
    elif k_ood <= 0.5 * k_id and mo > float(np.percentile(d_val, 75)):
        out['verdict'] = 'WORKABLE'
        out['reason'] = (f'at ls={ls:.3f}: predicted k_ctx ID {k_id:.3f} vs '
                         f'OOD {k_ood:.3f} (ratio {k_ood / max(k_id, 1e-12):.3f}'
                         f' <= 0.5) and med(d_ood)={mo:.2f} > '
                         f'p75(d_val)={np.percentile(d_val, 75):.2f}')
    else:
        out['verdict'] = 'NOT_SEPARABLE'
        out['reason'] = (f'distance distributions overlap at ls={ls:.3f}: '
                         f'k_ctx OOD/ID = {k_ood / max(k_id, 1e-12):.3f} '
                         f'(> 0.5) or med(d_ood) {mo:.2f} <= p75(d_val) '
                         f'{np.percentile(d_val, 75):.2f}. If the density '
                         f'gate separates this member (cape 0.978), this is '
                         f'an L003 STOP: isotropic ctx distance cannot see '
                         f'an anisotropic separation -- escalate, do not '
                         f'retrain')
    return out


def main():
    ap = argparse.ArgumentParser(
        description='ctx-space NN-distance probe (no training)')
    ap.add_argument('--cnn-ckpt', required=True,
                    help='the SAME CNN checkpoint the hybrid trainer uses '
                         '(conf = members + splits + window conventions)')
    ap.add_argument('--holdout-run', default=None,
                    help='mirror the trainer flag so the ID population '
                         'matches the fit exactly')
    ap.add_argument('--ctx-window-frames', type=int, default=4)
    ap.add_argument('--ood-runs', nargs='+', required=True,
                    help='member dirs to probe as OOD')
    ap.add_argument('--t-lo', type=float, default=None,
                    help='OOD frame range (default: full record, the gate '
                         'scoring population)')
    ap.add_argument('--t-hi', type=float, default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    from dataset_piff import build_runs                    # heavy import last
    ck = torch.load(args.cnn_ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    if args.holdout_run:
        names = [Path(p).name for p in conf['data']['runs']]
        if args.holdout_run not in names:
            raise SystemExit(f'--holdout-run {args.holdout_run!r} not in '
                             f'{names}')
        conf['data']['runs'] = [p for p in conf['data']['runs']
                                if Path(p).name != args.holdout_run]
    runs = build_runs(conf)
    prov = ContextProvider.for_training(runs, conf, args.ctx_window_frames)
    cd = prov.describe()
    tr = prov.rows_for_split('train').double()
    va = prov.rows_for_split('val').double()
    d_val = torch.cdist(va, tr).min(dim=1).values.numpy()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    names_kept = cd['names_kept']
    report = {'cnn_ckpt': str(args.cnn_ckpt),
              'holdout_run': args.holdout_run,
              'id_members': cd['members'],
              'window_frames': args.ctx_window_frames,
              'n_train_windows': int(tr.shape[0]),
              'n_val_windows': int(va.shape[0]),
              'ctx_axes_kept': names_kept,
              'ctx_axes_dropped': cd['names_dropped'],
              'population': cd['population'],
              'members': {}}
    print(f"[ctx-probe] ID: {len(cd['members'])} members, "
          f"{tr.shape[0]} train / {va.shape[0]} val windows, "
          f"{len(names_kept)} ctx axes", flush=True)

    for rd in args.ood_runs:
        conf_k = dict(conf)
        conf_k['data'] = dict(conf['data'])
        conf_k['data']['runs'] = [rd]
        conf_k['data']['per_run_windows'] = None
        conf_k['data']['lomo_holdout'] = None
        r = build_runs(conf_k)[0]
        lo = args.t_lo if args.t_lo is not None else float(r.times[0])
        hi = args.t_hi if args.t_hi is not None else float(r.times[-1]) + 1e-9
        frames = [int(f) for f in np.flatnonzero((r.times >= lo)
                                                 & (r.times < hi))]
        mem = ContextProvider.for_member(r, frames, conf_k,
                                         prov.scaler_meta(), run_key=0)
        V = mem.rows.double()
        D = torch.cdist(V, tr)
        d_ood = D.min(dim=1).values.numpy()
        nn_idx = D.argmin(dim=1)
        # per-axis offset from the NEAREST train window (which axes carry
        # the novelty; population: this member's windows, train scaler)
        off = (V - tr[nn_idx]).abs().numpy()
        med_off = np.median(off, axis=0)
        order = np.argsort(-med_off)
        v = probe_verdict(d_val, d_ood)
        v['n_ood_windows'] = int(V.shape[0])
        v['t_range'] = [float(r.times[frames[0]]),
                        float(r.times[frames[-1]])]
        # AUROC of the NN-distance statistic itself: P(d_ood > d_val),
        # production rank implementation (L011)
        v['auroc_nn_dist'] = float(auroc(d_val, d_ood, rng))
        v['per_axis_med_offset_sigma'] = {
            names_kept[j]: float(med_off[j]) for j in order}
        report['members'][r.name] = v
        print(f"[ctx-probe] {r.name}: {V.shape[0]} windows  "
              f"d_val med {v['d_val_med']:.2f} [p25 "
              f"{v['d_val_q']['p25']:.2f}, p75 {v['d_val_q']['p75']:.2f}]  "
              f"d_ood med {v['d_ood_med']:.2f} [p25 "
              f"{v['d_ood_q']['p25']:.2f}, p75 {v['d_ood_q']['p75']:.2f}]  "
              f"AUROC(d) {v['auroc_nn_dist']:.3f}", flush=True)
        print(f"[ctx-probe] {r.name}: ls_auto {v['ls_auto']:.3f} "
              f"(ceiling {CTX_LS_CEILING:.3f})  pred k_ctx ID "
              f"{v['pred_kctx_id_med']:.3f} OOD {v['pred_kctx_ood_med']:.3f}"
              f"  -> {v['verdict']}", flush=True)
        print(f"[ctx-probe] {r.name}: top offset axes: "
              + '  '.join(f"{names_kept[j]} {med_off[j]:.2f}"
                          for j in order[:5]), flush=True)
        np.savez(out / f'ctx_dist_{r.name}.npz',
                 d_val=d_val, d_ood=d_ood,
                 per_axis_med_offset=med_off,
                 axis_names=np.array(names_kept),
                 population=(f'ctx rows train-sigma units; ID = ckpt conf '
                             f'windows, OOD = {r.name} full [{lo}, {hi})'))
    with open(out / 'ctx_distance_probe.yaml', 'w') as f:
        yaml.safe_dump(report, f, sort_keys=False)
    print(f"[ctx-probe] wrote {out}", flush=True)
    print('[ctx-probe] ' + json.dumps(
        {m: v['verdict'] for m, v in report['members'].items()}))


if __name__ == '__main__':
    main()
