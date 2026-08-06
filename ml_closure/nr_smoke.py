"""
v4-NR launch gate 1: one-batch smoke test of the full production load path.

Asserts, for a given v4-NR conf, that
  variant file -> no dlz correction -> full-frame low-k box cut -> crop 32
  -> 7-channel batch
produces FINITE tensors of the expected shapes, and prints the numbers a human
needs to see before GPU-hours are spent: the per-member [boxcut] removal lines
(emitted by the loader itself), per-member train/val frame counts, the valid
mask coverage, per-channel statistics, and the sigma_loc profile.

Hard-fails (exit 1) on: any non-finite input/target/sigma (L016 -- np.isfinite,
never truthiness), a channel count other than model.in_channels, a dead
(all-constant) channel, an empty loss mask, or a member contributing zero
frames to either split.

Usage:  python nr_smoke.py --config conf_piff_nr_fpc_v4.yaml [--case FPC]
"""

import argparse
import json
import sys

import numpy as np
import torch

from dataset_piff import (load_conf, build_runs, PiffCropDataset, describe,
                          conditioning_stats)
from model_cnn import PiffCNN
from train_cnn import sigma_profile, batches

FAILS = []


def check(cond, msg):
    if cond:
        print(f"   PASS  {msg}", flush=True)
    else:
        print(f"   FAIL  {msg}", flush=True)
        FAILS.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--case', default='')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    conf = load_conf(args.config)
    dc = conf['data']
    print(f"[smoke] case={args.case} config={args.config}")
    print(f"[smoke] variant={dc.get('variant')} scale={dc['scale']} "
          f"crop={dc['crop']} boxcut={dc.get('target_lowk_boxcut')} "
          f"dealias_correct_pi={dc.get('dealias_correct_pi')} "
          f"upstream_mask_x_lo_D={dc.get('upstream_mask_x_lo_D')}", flush=True)

    # the loader prints one [boxcut] line per member as it loads -- that is the
    # per-member removal percentage the report must carry
    runs = build_runs(conf)
    info = describe(runs, conf, args.seed)
    print('[smoke] dataset summary:\n' + json.dumps(info, indent=2), flush=True)

    print('[smoke] --- structural checks ---', flush=True)
    check(bool(dc.get('variant') == 'specg_jac32_dl15'),
          f"variant is specg_jac32_dl15 (got {dc.get('variant')})")
    check(int(dc['scale']) == 8, f"scale 8 (got {dc['scale']})")
    check(int(dc['crop']) == 32, f"crop 32 (got {dc['crop']})")
    check(not bool(dc.get('dealias_correct_pi', False)),
          "dealias_correct_pi is false (no dlz correction)")
    check(float(dc.get('target_lowk_boxcut', 0) or 0) == 5.0,
          f"target_lowk_boxcut 5.0 (got {dc.get('target_lowk_boxcut')})")
    check(dc.get('upstream_reconstruct_inputs') is False,
          "upstream_reconstruct_inputs is false (NO input reconstruction)")
    check(all(r.upstream_blend is None for r in runs),
          "no run built an upstream freestream blend (inputs untouched)")
    check(dc.get('upstream_mask_x_lo_D') is not None,
          f"upstream LOSS exclusion retained at "
          f"{dc.get('upstream_mask_x_lo_D')} D (valid-mask policy unchanged)")
    check(not bool(conf['model'].get('use_lap_input', False))
          and not bool(conf['model'].get('use_lap_feature', False)),
          "lap input AND lap feature both off")
    check(int(conf['model']['in_channels']) == 7,
          f"in_channels 7 (got {conf['model']['in_channels']})")
    for r in runs:
        check(not getattr(r, 'dealias_corrected', False),
              f"{r.name}: targets NOT dlz-corrected")
    for nm, v in info['per_run_frames'].items():
        check(v['train'] > 0 and v['val'] > 0,
              f"{nm}: contributes BOTH splits (train {v['train']}, "
              f"val {v['val']}) over t span "
              f"[{v['t_span'][0]:.2f}, {v['t_span'][1]:.2f}]")
    for r in runs:
        frac = 100.0 * r.n_valid / (r.Ny * r.Nx)
        check(r.n_valid > 0, f"{r.name}: valid mask non-empty "
                             f"({r.n_valid} px = {frac:.2f}% of the domain)")

    # ---- frozen constants on THIS pool (recorded in the ckpt at train) ----- #
    model = PiffCNN(conf)
    if model.use_zeta_dot:
        cs = conditioning_stats(runs, 'train', conf)
        print(f"[smoke] zdot_sd = {cs['zdot_sd']:.6e}", flush=True)
        check(np.isfinite(cs['zdot_sd']) and cs['zdot_sd'] > 0,
              "zdot_sd finite and > 0")
        model.set_zdot_sd(cs['zdot_sd'])
    else:
        print("[smoke] use_zeta_dot = False (constant-Re trajectory)", flush=True)
    rms, cnt, edges = sigma_profile(runs, 'train', conf,
                                    int(model.sig_rms.shape[-1]))
    model.set_sigma_profile(rms)
    rr = np.atleast_2d(rms)
    for nm, row in zip(('body', 'formation', 'rest'), rr):
        print(f"[smoke] sigma_loc rms [{nm}]: bin0 {row[0]:.4e} -> "
              f"bin-1 {row[-1]:.4e} (ratio {row[0] / row[-1]:.2f}x)", flush=True)
    check(bool(np.isfinite(rr).all()) and bool((rr > 0).all()),
          "sigma_loc profile finite and strictly positive everywhere")
    nparams = sum(p.numel() for p in model.parameters())
    print(f"[smoke] params = {nparams:,}", flush=True)

    # ---- one batch through the production collation ------------------------ #
    ds = PiffCropDataset(runs, 'train', conf, args.seed)
    b = next(iter(batches(ds, int(dc['batch_crops']))))
    B = int(dc['batch_crops'])
    S = int(dc['crop'])
    print('[smoke] --- one-batch checks ---', flush=True)
    check(tuple(b['x'].shape) == (B, 4, S, S),
          f"x shape {tuple(b['x'].shape)} == ({B}, 4, {S}, {S})")
    check(tuple(b['y'].shape) == (B, S, S),
          f"y shape {tuple(b['y'].shape)} == ({B}, {S}, {S})")
    check(tuple(b['mask'].shape) == (B, S, S), "mask shape")
    check('psi' in b, "psi plane present in the batch")
    check('lap' not in b, "lap plane ABSENT from the batch (no lap input)")
    check('reg' in b and 'sigc' in b, "region + sigma coordinate present")

    feats = model.features_in(b['x'], b.get('lap'), b.get('psi'), b.get('reg'))
    check(tuple(feats.shape) == (B, 7, S, S),
          f"assembled network input {tuple(feats.shape)} == ({B}, 7, {S}, {S})")
    check(bool(torch.isfinite(feats).all()), "all input channels FINITE")
    check(bool(torch.isfinite(b['y']).all()), "target FINITE")
    sig = model.sigma_loc(b['x'], b.get('reg'), b.get('sigc'))
    check(bool(torch.isfinite(sig).all()) and bool((sig > 0).all()),
          "sigma_loc finite and > 0 on the batch")
    nmask = int(b['mask'].sum())
    check(nmask > 0, f"loss mask non-empty on the batch ({nmask} px, "
                     f"{100.0 * nmask / b['mask'].numel():.1f}%)")

    print(f"{'channel':10s} {'min':>12s} {'max':>12s} {'mean':>12s} {'std':>12s}",
          flush=True)
    names = ['omega*', 'u*', 'v*', 'sdf*', 'psi*', 'reg==1', 'reg==2']
    for c in range(feats.shape[1]):
        a = feats[:, c].double()
        print(f"{names[c]:10s} {a.min():12.4e} {a.max():12.4e} "
              f"{a.mean():12.4e} {a.std():12.4e}", flush=True)
        check(float(a.std()) > 0.0 or names[c].startswith('reg'),
              f"channel {names[c]} is not dead (std > 0)")
    y = b['y'].double()
    print(f"{'target':10s} {y.min():12.4e} {y.max():12.4e} "
          f"{y.mean():12.4e} {y.std():12.4e}", flush=True)
    ystd = (y / sig.double())[b['mask']]
    print(f"{'y/sigma':10s} {ystd.min():12.4e} {ystd.max():12.4e} "
          f"{ystd.mean():12.4e} {ystd.std():12.4e}", flush=True)
    check(bool(torch.isfinite(ystd).all()), "standardized target FINITE")

    # a forward pass must produce a finite loss-space prediction
    with torch.no_grad():
        out = model(b['x'], b['zeta'],
                    b['zeta_dot'] if model.use_zeta_dot else None,
                    b.get('lap'), b.get('psi'), b.get('reg'))
    check(tuple(out.shape) == (B, S, S), f"model output {tuple(out.shape)}")
    check(bool(torch.isfinite(out).all()), "model output FINITE at init")
    l0 = float(((out - y / sig)[b['mask']] ** 2).mean())
    print(f"[smoke] init standardized MSE on this batch = {l0:.4e}", flush=True)
    check(np.isfinite(l0), "init batch loss finite")

    if FAILS:
        print(f"\n[smoke] {len(FAILS)} CHECK(S) FAILED:", flush=True)
        for m in FAILS:
            print(f"   - {m}", flush=True)
        sys.exit(1)
    print("\n[smoke] ALL CHECKS PASSED", flush=True)


if __name__ == '__main__':
    main()
