"""
SWAG sampler + a-priori evaluator (UQ replacement METHOD 2, eval side).

Loads <outdir>/swag.pt written by train_cnn --swag (SwagCollector state +
the model state_dict carrying the frozen recorded-constant buffers), draws
T weight samples with the Maddox et al. 2019 sampler (see swag.py), and
reports the predictive MEAN and SPREAD over samples per frame:
    mean(p)  = (1/T) sum_t Pi_hat_t(p)     [physical units via sigma_loc]
    std(p)   = unbiased std over the T draws = the SWAG epistemic spread
Population = RunData.valid (training mask; L001), full frames.

Buffers (sig_rms/zdot_sd/lap_scale) come from the stored model state and
are NEVER sampled -- only parameters are. No BatchNorm exists in this CNN,
so no batch-statistics re-estimation pass is required after each draw.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dataset_piff import RunData, _f
from model_cnn import PiffCNN
from swag import SwagCollector
from ensemble_eval import _spearman

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="SWAG predictive-spread eval")
    ap.add_argument('--swag-ckpt', required=True, help='swag.pt from '
                    'train_cnn --swag')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-samples', type=int, default=20)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--t-lo', type=float, default=None)
    ap.add_argument('--t-hi', type=float, default=None)
    ap.add_argument('--n-frames', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    ck = torch.load(args.swag_ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    model = PiffCNN(conf).to(args.device)
    model.load_state_dict(ck['model'])     # buffers + last params
    model.eval()
    col = SwagCollector(model, rank=int(ck['rank']))
    col.load_state_dict(ck['swag'])
    print(f"[swag-eval] {args.swag_ckpt}: {col.n_collected} collected "
          f"epochs (from ep {ck['swag_start']}), rank {col.rank}, "
          f"T={args.n_samples} draws scale={args.scale:g}", flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    draws = [col.sample(generator=gen, scale=args.scale)
             for _ in range(args.n_samples)]

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for rd in args.runs:
        r = RunData(rd, conf)
        dc = conf['data']
        lo = _f(args.t_lo) if args.t_lo is not None else _f(dc['t_val_lo'])
        hi = (_f(args.t_hi) if args.t_hi is not None
              else _f(dc['t_val_hi']) + 1e-9)
        fis = r.frames_in(lo, hi)
        if fis.size == 0:
            fis = np.arange(int(0.8 * r.T), r.T)
            print(f"[swag-eval] {r.name}: empty window -> last-20% "
                  f"fallback", flush=True)
        sel = fis[np.linspace(0, fis.size - 1,
                              min(args.n_frames, fis.size)).astype(int)]
        # accumulate first/second moments over draws, per frame
        frames = {}
        for fi in sel:
            x, y, m, zeta, zdot, g, lap, psi, reg, sigc = r.full_frame(int(fi))
            frames[int(fi)] = dict(
                x=x[None].to(args.device), y=y, m=m,
                zt=zeta[None].to(args.device),
                zd=(zdot[None].to(args.device)
                    if model.use_zeta_dot else None),
                lp=(lap[None].to(args.device)
                    if (lap is not None and model.use_lap_input) else None),
                ps=(psi[None].to(args.device)
                    if (psi is not None and model.use_psi_input) else None),
                rg=(reg[None].to(args.device) if reg is not None else None),
                sc=(sigc[None].to(args.device) if sigc is not None else None),
                s1=None, s2=None)
        for w in draws:
            col.load_into(model, w)
            for fr in frames.values():
                sig = model.sigma_loc(fr['x'], fr['rg'], fr['sc'])
                p = (model(fr['x'], fr['zt'], fr['zd'], fr['lp'],
                           fr['ps'], fr['rg']) * sig)[0].double()
                fr['s1'] = p if fr['s1'] is None else fr['s1'] + p
                fr['s2'] = p * p if fr['s2'] is None else fr['s2'] + p * p
        T = len(draws)
        maps_mean = np.zeros((r.Ny, r.Nx)); maps_std = np.zeros((r.Ny, r.Nx))
        for fi, fr in frames.items():
            mean = (fr['s1'] / T).cpu().numpy()
            var = np.maximum((fr['s2'] / T).cpu().numpy() - mean ** 2, 0.0) \
                * (T / max(T - 1, 1))                     # unbiased
            std = np.sqrt(var)
            mm = fr['m'].cpu().numpy().astype(bool)
            if mm.ndim == 3:
                mm = mm[0]
            e = (mean - fr['y'].cpu().numpy())[mm]
            s = std[mm]
            z = e / np.maximum(s, 1e-30)
            all_rows.append({
                'member': r.name, 'frame': int(fi),
                't': float(r.times[fi]), 'n_px': int(mm.sum()),
                'rmse_mean': float(np.sqrt((e ** 2).mean())),
                'std_med': float(np.median(s)),
                'std_p90': float(np.percentile(s, 90)),
                'spearman_std_abserr': _spearman(s, np.abs(e)),
                'z2_mean': float((z ** 2).mean()),
                'cov68': float((np.abs(z) <= 1.0).mean()),
                'cov95': float((np.abs(z) <= 2.0).mean())})
            maps_mean += np.where(mm, mean, 0.0)
            maps_std += np.where(mm, std, 0.0)
        np.savez(outdir / f"swag_apriori_{r.name}.npz",
                 mean_pred_avg=maps_mean / len(frames),
                 std_avg=maps_std / len(frames), valid=r.valid,
                 frames=sel, n_samples=T, scale=args.scale,
                 rows=json.dumps([q for q in all_rows
                                  if q['member'] == r.name]),
                 population='RunData.valid (training mask; L001)')
        col.load_mean_into(model)          # leave the model at theta_SWA
    with open(outdir / 'swag_apriori.csv', 'w') as f:
        keys = list(all_rows[0])
        f.write(','.join(keys) + '\n')
        for row in all_rows:
            f.write(','.join(str(row[k]) for k in keys) + '\n')
    for name in sorted({q['member'] for q in all_rows}):
        rs = [q for q in all_rows if q['member'] == name]
        print(f"[swag-eval] {name}: rmse(mean) "
              f"{np.mean([q['rmse_mean'] for q in rs]):.4e} std_med "
              f"{np.mean([q['std_med'] for q in rs]):.4e} "
              f"spearman(std,|err|) "
              f"{np.mean([q['spearman_std_abserr'] for q in rs]):+.3f} "
              f"cov68 {np.mean([q['cov68'] for q in rs]):.3f}")
    print(f"[swag-eval] artifacts in {outdir}")


if __name__ == '__main__':
    main()
