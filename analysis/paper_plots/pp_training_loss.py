"""pp_training_loss.py -- CNN training-loss curve for deck slide 14.

    out/training_loss_cnn.png   standardized-MSE loss L vs epoch, train +
                                validation, best (selected) epoch marked.

SOURCE (L010: never a sketched curve -- every point is a stored number).
The per-epoch history is read UNCHANGED from the trainer's own metrics.npz
(`train_loss`, `val_loss`) of the newest CNN fit whose history exists on
this machine:

    tmp/cluster_evac_20260727/runs_piff/piff_fpc_cnn_v3/metrics.npz
    (island / flow-past-cylinder geometry -- the deck's running example;
     2400 epochs, warm-started from piff_fpc_cnn_v2_ext2100 ep 259;
     variant gaussian_jonly_ylp75, evacuated off the cluster 2026-07-27)

PROVENANCE CAVEAT (recorded, not hidden): this is the v3-generation fit,
trained on the PRE-noreflection data build.  The deployed CNN of the
paper (`nr_fpc_v4`) was retrained 2026-08 on the noreflection-refiltered
data; its metrics.npz lives only on ORCD (`runs_piff/nr_fpc_v4/`), and
the ORCD relay socket is down (Duo re-auth needed).  Same architecture,
same standardized-MSE loss, same trainer -- the curve is a REAL history
of this pipeline, one data generation older than the deployed weights.
Swap the --npz argument to the ORCD file once the socket is back.

POPULATION (L001): the losses are the trainer's own per-epoch numbers --
standardized MSE of y_CNN vs y = Pi*/sigma_loc over the retained (valid
mask) pixels of the training / held-out validation crops, exactly as
train_cnn recorded them.  Nothing is recomputed here.

STYLE: pp_style bold-serif rc (the deck's figure aesthetic); no title
(the slide provides labels); validation in the same blue and the selected
epoch in the same orange dot as regiongp_nll_trajectory.png, so the two
slide-14 loss panels read as one system.

Run from analysis/paper_plots/:  python pp_training_loss.py [--npz PATH]
"""
import argparse
import os
import sys

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import pp_style as S                                           # noqa: E402

DEFAULT_NPZ = os.path.abspath(os.path.join(
    REPO, '..', 'cluster_evac_20260727', 'runs_piff',
    'piff_fpc_cnn_v3', 'metrics.npz'))

C_TRAIN = '0.45'       # neutral gray -- the optimizer's own objective
C_VAL = '#2b6cb0'      # validation, same blue as regiongp_nll_trajectory
C_BEST = '#d95f02'     # selected epoch, same orange dot
DPI = 220


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default=DEFAULT_NPZ)
    ap.add_argument('--out', default=os.path.join(
        HERE, 'out', 'training_loss_cnn.png'))
    a = ap.parse_args()

    z = np.load(a.npz)
    tr = np.asarray(z['train_loss'], float)
    vl = np.asarray(z['val_loss'], float)
    ep = np.arange(len(tr))
    be = int(np.argmin(vl))                     # checkpoint selection

    # Running MEDIAN over W epochs, drawn over the pale raw curves: each
    # epoch's loss is computed on that epoch's random crop sample, so the
    # raw series carries large sampling noise (rendered: a hairball).  The
    # median is a statistic OF the stored numbers, labeled as such on the
    # legend -- no point is invented (L010).
    W = 51

    def med(x):
        p = np.r_[np.full(W // 2, x[0]), x, np.full(W // 2, x[-1])]
        from numpy.lib.stride_tricks import sliding_window_view
        return np.median(sliding_window_view(p, W), axis=1)

    S.apply_style()
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.plot(ep, tr, '-', color=C_TRAIN, lw=0.7, alpha=0.28)
    ax.plot(ep, vl, '-', color=C_VAL, lw=0.7, alpha=0.28)
    ax.plot(ep, med(tr), '-', color=C_TRAIN, lw=2.0,
            label='train (median over %d ep)' % W)
    ax.plot(ep, med(vl), '-', color=C_VAL, lw=2.0,
            label='validation (median over %d ep)' % W)
    ax.plot([be], [vl[be]], 'o', color=C_BEST, ms=6.5, zorder=5,
            label='selected (best) epoch')
    ax.set_yscale('log')
    ax.set_xlabel('epoch')
    ax.set_ylabel(r'$\mathcal{L}=\frac{1}{|\mathcal{P}|}'
                  r'\sum_{\mathbf{x}\in\mathcal{P}}[\,y_{\rm CNN}-y\,]^2$')
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc='upper right')
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=DPI, facecolor='white')
    plt.close(fig)

    meta = dict(
        source=os.path.relpath(a.npz, REPO).replace('\\', '/'),
        run='piff_fpc_cnn_v3 (island geometry; variant '
            'gaussian_jonly_ylp75; 2400 epochs, warm start '
            'piff_fpc_cnn_v2_ext2100 ep 259)',
        generation='v3, pre-noreflection data build; deployed CNN is '
                   'nr_fpc_v4 (2026-08, ORCD only -- socket down at '
                   'render time)',
        population='trainer-recorded standardized MSE of y_CNN vs '
                   'y = Pi*/sigma_loc over retained (valid-mask) pixels '
                   'of the training / held-out validation crops',
        best_epoch=be,
        best_val_loss=float(vl[be]),
        last=dict(train_loss=float(tr[-1]), val_loss=float(vl[-1])))
    with open(os.path.splitext(a.out)[0] + '.yaml', 'w') as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    print('wrote %s  (best epoch %d, best val %.4f)' % (a.out, be, vl[be]))


if __name__ == '__main__':
    main()
