"""diag_pres_share.py -- what fraction of the total closure is the
Brinkman+sponge (commutation) part? (Sanaa 2026-08-03, vs the 1e-2 bet.)

Uses ONLY already-stored builds (L004: stored pipeline outputs, no
rebuild): the full-RHS commutator variant DNS_LES_s4_gaussian.npz
(Pi_full = G[J+Br+Sp]_f - [J+Br+Sp]_c) minus the production J-only
variant DNS_LES_s4_gaussian_jonly.npz (Pi_J). Their difference IS the
penalty+sponge part P_other; ratio = ||P_other|| / ||Pi_full||.

Population: training valid mask (RunData, ckpt conf -- L001). Also
reports the near-ring concentration of P_other (share of its energy
within sdf <= 1D) to test "boundary-localized ring".

Caveat stated: both variants share the identical filter build; the
jonly dealias-correction (PI_DLZCORR) is NOT applied to either side
here -- this is the raw stored-build ratio.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset_piff import RunData  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--members', nargs='+', required=True,
                    help='member run dirs')
    ap.add_argument('--ckpt-fpc', required=True)
    ap.add_argument('--ckpt-cape', required=True)
    ap.add_argument('--frame-stride', type=int, default=4)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for md in args.members:
        md = Path(md)
        name = md.name
        f_full = md / 'DNS_LES_s4_gaussian.npz'
        f_jonly = md / 'DNS_LES_s4_gaussian_jonly.npz'
        if not f_full.exists() or not f_jonly.exists():
            print(f'[pres-share] {name}: variant missing '
                  f'(full={f_full.exists()} jonly={f_jonly.exists()}) -- '
                  f'SKIP', flush=True)
            continue
        ckpt = args.ckpt_cape if 'ape' in name else args.ckpt_fpc
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        ck['conf'].setdefault('model', {})['use_region_input'] = True
        # valid mask via the training loader (jonly conf variant is fine --
        # mask construction is variant-independent geometry)
        rd = RunData(str(md), ck['conf'])
        vm = rd.valid
        ring = vm & (rd.sdf <= 1.0 * rd.D)
        zf = np.load(f_full)
        zj = np.load(f_jonly)
        pf = zf['pi_ff']
        pj = zj['pi_ff']
        if pf.ndim == 4:
            pf = pf[0]
        if pj.ndim == 4:
            pj = pj[0]
        T = min(pf.shape[0], pj.shape[0])
        fr = range(0, T, args.frame_stride)
        rat, ringshare = [], []
        for i in fr:
            po = pf[i].astype(np.float64) - pj[i].astype(np.float64)
            pfl = pf[i].astype(np.float64)
            n_o = np.sqrt(np.sum(po[vm] ** 2))
            n_f = np.sqrt(np.sum(pfl[vm] ** 2))
            rat.append(n_o / max(n_f, 1e-300))
            e_o = np.sum(po[vm] ** 2)
            ringshare.append(np.sum(po[ring] ** 2) / max(e_o, 1e-300))
        rat = np.array(rat)
        ringshare = np.array(ringshare)
        rows.append({'member': name, 'n_frames': len(rat),
                     'ratio_median': float(np.median(rat)),
                     'ratio_min': float(rat.min()),
                     'ratio_max': float(rat.max()),
                     'ring_share_median': float(np.median(ringshare)),
                     'gt_1e-2': bool(np.median(rat) > 1e-2)})
        print(f'[pres-share] {name}: median {np.median(rat):.3e} '
              f'(range {rat.min():.3e}-{rat.max():.3e}) '
              f'ring-share {np.median(ringshare):.2f}', flush=True)
        del zf, zj, pf, pj

    with open(out / 'pres_share.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = ['P_other = Pi_full - Pi_jonly (stored builds); ratio = '
             '||P_other||/||Pi_full|| on VALID px; vs 1e-2',
             f"{'member':<14}{'median':>11}{'min':>11}{'max':>11}"
             f"{'ring1D':>8}{'>1e-2':>7}"]
    for r in rows:
        lines.append(f"{r['member']:<14}{r['ratio_median']:>11.3e}"
                     f"{r['ratio_min']:>11.3e}{r['ratio_max']:>11.3e}"
                     f"{r['ring_share_median']:>8.2f}"
                     f"{str(r['gt_1e-2']):>7}")
    body = '\n'.join(lines)
    (out / 'summary.md').write_text(body + '\n')
    print(body)


if __name__ == '__main__':
    main()
