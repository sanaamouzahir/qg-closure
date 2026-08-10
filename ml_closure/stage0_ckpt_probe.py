"""
Read-only metadata probe over residual-GP checkpoints (UQ Stage 0 support).

Prints, per checkpoint: the SELECTED epoch (best.pt is chosen on lowest val
NLL, so this is the epoch the kernel actually reached), the training run list,
the variant/scale, the homoscedastic noise, the kernel outputscale, and the 36
ARD lengthscales -- the last two are what decide whether a kernel is trained at
all (all lengthscales still at the 0.6931 softplus init = untrained) and which
axes are effectively ignored.

Loads nothing but the checkpoint files. No data, no forward passes.

Usage:  python stage0_ckpt_probe.py runs_piff/piff_*_gpres_*/best.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

INIT_LS = 0.6931471805599453      # softplus^-1(1) init of RBFKernel raw_ls


def main():
    ap = argparse.ArgumentParser(description="residual-GP ckpt metadata probe")
    ap.add_argument('ckpts', nargs='+')
    ap.add_argument('--json-out', default=None)
    args = ap.parse_args()

    out = []
    for p in args.ckpts:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        gsd = ck['gp']
        raw = gsd['covar_module.base_kernel.raw_lengthscale'].reshape(-1)
        ls = torch.nn.functional.softplus(raw).numpy().astype(np.float64)
        raw_os = gsd['covar_module.raw_outputscale'].reshape(-1)
        os_ = float(torch.nn.functional.softplus(raw_os)[0])
        raw_n = ck['lik']['noise_covar.raw_noise'].reshape(-1)
        noise = float(torch.nn.functional.softplus(raw_n)[0])
        dc = ck['conf']['data']
        n_at_init = int(np.sum(np.abs(ls - INIT_LS) < 1.0e-4))
        rec = {'ckpt': str(p), 'run': Path(p).resolve().parent.name,
               'epoch': int(ck.get('epoch', -1)),
               'variant': str(dc.get('variant') or ''),
               'scale': int(dc['scale']),
               'trained_on': [Path(r).name for r in dc['runs']],
               'noise': noise, 'outputscale': os_,
               'n_lengthscales_still_at_init': n_at_init,
               'n_dims': int(ls.size),
               'ls_min': float(ls.min()), 'ls_max': float(ls.max()),
               'ls_median': float(np.median(ls)),
               'ard': [float(v) for v in ls],
               'val': {k: float(v) for k, v in (ck.get('val') or {}).items()
                       if isinstance(v, (int, float))}}
        out.append(rec)
        print(f"[probe] {rec['run']:<26} ep {rec['epoch']:>4}  "
              f"variant {rec['variant']:<22} s{rec['scale']}  "
              f"noise {noise:.4e}  outscale {os_:.4e}  "
              f"ls[min/med/max] {ls.min():.3f}/{np.median(ls):.3f}/{ls.max():.3f}  "
              f"at-init {n_at_init}/{ls.size}", flush=True)
        print(f"           trained_on = {rec['trained_on']}", flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2))
        print(f'[probe] wrote {args.json_out}')


if __name__ == '__main__':
    main()
