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

Dealias handling (L007, Sanaa 2026-08-03): in the old full-RHS build the
Brinkman/sponge legs came through operator.source (already dealiased);
only the SAVED coarse-J leg lacks the coarse dealias. Both variants share
that identical raw J machinery, so it cancels exactly in P_other; the
DENOMINATOR Pi_full is corrected here with the member PI_DLZCORR field
(Pi' = Pi + kill_band(J_c)) so the ratios are against the dealias-
consistent closure.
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
        far = vm & (rd.sdf > 2.0 * rd.D)
        ring_area = float(ring.sum()) / float(vm.sum())
        zf = np.load(f_full)
        zj = np.load(f_jonly)
        pf = zf['pi_ff']
        pj = zj['pi_ff']
        # coarse-J dealias correction for the denominator (prefer a
        # non-tapered corr file when present)
        corrs = sorted(md.glob('PI_DLZCORR*.npy'),
                       key=lambda q: ('ylp75' in q.name))
        corr = None
        if corrs:
            corr = np.load(corrs[0], mmap_mode='r')
            if corr.ndim == 4:
                corr = corr[0]
            print(f'[pres-share] {name}: denominator corrected with '
                  f'{corrs[0].name}', flush=True)
        else:
            print(f'[pres-share] {name}: NO PI_DLZCORR -- raw denominator',
                  flush=True)
        if pf.ndim == 4:
            pf = pf[0]
        if pj.ndim == 4:
            pj = pj[0]
        T = min(pf.shape[0], pj.shape[0], len(rd.times))
        fr = range(0, T, args.frame_stride)

        def rms(a, sel):
            return float(np.sqrt(np.mean(a[sel] ** 2))) if sel.any() else 0.0

        rat, rat_ring, rat_tend, far_rel, ringshare = [], [], [], [], []
        for i in fr:
            po = pf[i].astype(np.float64) - pj[i].astype(np.float64)
            pfl = pf[i].astype(np.float64)
            if corr is not None and i < corr.shape[0]:
                pfl = pfl + corr[i].astype(np.float64)
            pjl = pj[i].astype(np.float64)
            # tendency via the training loader (L004): zeta_dot channel;
            # cnn_v3 conf leaves it a 0-dim placeholder -> centered FD of
            # the loader's zeta frames (same code path, same units)
            zd_t = rd.full_frame(int(i))[4]
            if zd_t.ndim >= 2:
                zd = zd_t.numpy().astype(np.float64)
            else:
                i0h = max(int(i) - 1, 0)
                i1h = min(int(i) + 1, T - 1)
                z0 = rd.full_frame(i0h)[3].numpy().astype(np.float64)
                z1 = rd.full_frame(i1h)[3].numpy().astype(np.float64)
                dt_st = float(rd.times[i1h] - rd.times[i0h])
                zd = (z1 - z0) / max(dt_st, 1e-30)
            rat.append(rms(po, vm) / max(rms(pfl, vm), 1e-300))
            rat_ring.append(rms(po, ring) / max(rms(pfl, ring), 1e-300))
            rat_tend.append(rms(po, vm) / max(rms(zd, vm), 1e-300))
            # L004 cancellation check: away from body (and sponge -- vm
            # excludes it) the common J machinery must cancel; a broad
            # nonzero here fingers the sponge part / build mismatch
            far_rel.append(rms(po, far) / max(rms(pjl, far), 1e-300))
            ringshare.append(np.sum(po[ring] ** 2)
                             / max(np.sum(po[vm] ** 2), 1e-300))
        rat, rat_ring = np.array(rat), np.array(rat_ring)
        rat_tend, far_rel = np.array(rat_tend), np.array(far_rel)
        ringshare = np.array(ringshare)
        rows.append({'member': name, 'n_frames': len(rat),
                     'ratio_median': float(np.median(rat)),
                     'ratio_ring_median': float(np.median(rat_ring)),
                     'ratio_tendency_median': float(np.median(rat_tend)),
                     'far_cancel_median': float(np.median(far_rel)),
                     'ring_area_frac': ring_area,
                     'ring_energy_share': float(np.median(ringshare)),
                     'tend_gt_1e-2': bool(np.median(rat_tend) > 1e-2)})
        print(f'[pres-share] {name}: glob {np.median(rat):.3e} '
              f'ring {np.median(rat_ring):.3e} '
              f'tend {np.median(rat_tend):.3e} '
              f'far-cancel {np.median(far_rel):.3e}', flush=True)
        del zf, zj, pf, pj

    with open(out / 'pres_share.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = ['P_other = Pi_full - Pi_jonly (stored builds), valid px.',
             'glob = rms(P_o)/rms(Pi_full); ring = same INSIDE sdf<=1D; '
             'tend = rms(P_o)/rms(d omega_bar/dt) <- the unit that compares '
             'to the eps~1e-2 ladder (P_o X% of Pi times Pi Y% of tendency '
             '=> XY% per step); farcanc = rms(P_o)/rms(Pi_J) at sdf>2D '
             '(build-machinery cancellation check, should be ~0)',
             f"{'member':<14}{'glob':>10}{'ring':>10}{'tend':>10}"
             f"{'farcanc':>10}{'ringA%':>7}{'ringE%':>7}{'t>1e-2':>7}"]
    for r in rows:
        lines.append(f"{r['member']:<14}{r['ratio_median']:>10.3e}"
                     f"{r['ratio_ring_median']:>10.3e}"
                     f"{r['ratio_tendency_median']:>10.3e}"
                     f"{r['far_cancel_median']:>10.3e}"
                     f"{100*r['ring_area_frac']:>7.2f}"
                     f"{100*r['ring_energy_share']:>7.1f}"
                     f"{str(r['tend_gt_1e-2']):>7}")
    body = '\n'.join(lines)
    (out / 'summary.md').write_text(body + '\n')
    print(body)


if __name__ == '__main__':
    main()
