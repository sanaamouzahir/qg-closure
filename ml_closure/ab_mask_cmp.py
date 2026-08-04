"""ab_mask_cmp.py -- canonical A/B comparison (C4, audit 2026-08-04).

Replaces the sbatch-heredoc python payload that crashed job 19598584 on a
malformed f-string (L017: heredoc-embedded code bypasses lint/import
checks -- payloads live in .py files invoked by the job).

Compares two tandem report dirs (e.g. --coarse-mask raster vs gmask):
per-column finals + means, mean corr delta, and an overlay figure.
Population: whatever the runs recorded (valid mask; stated in their
summaries). Usage:
    python ab_mask_cmp.py reports/tandem_ab_mask_raster \\
        reports/tandem_ab_mask_gmask --out reports/tandem_ab_mask_cmp
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(d):
    d = Path(d)
    rows = list(csv.DictReader(open(d / 'progress.csv')))
    out = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    out['summary'] = json.loads((d / 'summary.json').read_text())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir_a')
    ap.add_argument('dir_b')
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-fig', action='store_true')
    args = ap.parse_args()
    A, B = load(args.dir_a), load(args.dir_b)
    la = A['summary'].get('coarse_mask', Path(args.dir_a).name)
    lb = B['summary'].get('coarse_mask', Path(args.dir_b).name)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mva = A['summary'].get('metric_version', '<=2')
    mvb = B['summary'].get('metric_version', '<=2')
    if mva != mvb:
        print(f'[cmp] WARNING: metric-version mix A=v{mva} B=v{mvb} -- '
              f'k100/band columns not comparable (L009)')

    common = sorted((set(A) & set(B)) - {'summary', 'step', 't',
                                         'metric_version'})
    n = min(len(A['t']), len(B['t']))
    rep = {'A': la, 'B': lb, 'metric_version': [mva, mvb], 'columns': {}}
    for k in common:
        a, b = A[k][:n], B[k][:n]
        rep['columns'][k] = dict(
            final_A=float(a[-1]), final_B=float(b[-1]),
            mean_A=float(np.nanmean(a)), mean_B=float(np.nanmean(b)),
            mean_delta_B_minus_A=float(np.nanmean(b - a)))
    (out / 'cmp_summary.json').write_text(json.dumps(rep, indent=1))
    for k in ('corr', 'rel', 'corr_k100', 'corr_anom'):
        if k in rep['columns']:
            c = rep['columns'][k]
            print(f"[cmp] {k:<12} final A({la})={c['final_A']:.4f} "
                  f"B({lb})={c['final_B']:.4f}  "
                  f"mean d(B-A)={c['mean_delta_B_minus_A']:+.4f}")

    if not args.no_fig:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        keys = [k for k in ('corr', 'rel', 'corr_k100', 'zb_ratio')
                if k in common]
        fig, axs = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4))
        for ax, k in zip(np.atleast_1d(axs), keys):
            ax.plot(A['t'][:n], A[k][:n], color='0.35', label=f'A {la}')
            ax.plot(B['t'][:n], B[k][:n], color='tab:red', label=f'B {lb}')
            if k == 'zb_ratio':
                ax.set_yscale('log')
            ax.set_title(k, fontsize=10)
            ax.set_xlabel('t')
            ax.legend(fontsize=8)
        fig.suptitle(f'mask A/B  [population: per-run valid mask]  '
                     f'metric v{mva}/v{mvb}', fontsize=10)
        fig.tight_layout()
        fig.savefig(out / 'cmp_overlay.png', dpi=140)
    print(f'[cmp] -> {out}')


if __name__ == '__main__':
    main()
