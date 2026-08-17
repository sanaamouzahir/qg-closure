"""
Window-level v_GP detection test with a leave-one-member-out null
(Sanaa re-specification 2026-08-17).

WHY THE OLD TEST COULD NOT DISCRIMINATE. The previous readout was a
frame-level AUROC of the OOD member against EACH ID member separately. Its
ID-vs-ID null band was [0.007, 0.993] -- fully saturated -- because v_GP
differs systematically BETWEEN members (different forcing laws), so any two
members separate and the statistic carries no information. The gate does not
have this problem: it scores held-out windows of the SAME fitted population
against OOD windows under ONE model. This script mirrors that:

  score   pooled held-out (validation-window) windows of ALL training
          members vs the OOD member's windows -> ONE AUROC per OOD member.
  null    leave-one-member-out: hold out each training member in turn,
          treat its held-out windows as pseudo-OOD against the remaining
          training members' held-out windows, under the SAME fitted GP.
          The distribution over members is the null band.

An OOD reading must beat the leave-one-out null band's MAXIMUM, not 0.5.

STATISTIC (L011: one production implementation, never a second copy):
`_auroc` is IMPORTED from analysis/paper_plots/pp_uq_gate.py -- the
Mann-Whitney P(s_ood > s_id) with ties at one half that the gate figure
itself recomputes from stored scores.

SCORE PER WINDOW. v_GP = gp(z).variance -- the SVGP latent posterior
variance with the likelihood noise EXCLUDED (identical quantity to
stage0_vgp_ood) -- pooled over the window's scored frames' valid pixels
(m_train mask) and summarized by the MEDIAN. Window-level because the
within-member pixel spread makes a pixel AUROC a step function whose
effective n is the frame count (stage0 header note), and because the gate's
unit is the window: like units on both sides of the comparison.

POPULATIONS (L001). ID side: each training member's VALIDATION-split frames,
chunked into the checkpoint's own context windows
(ContextProvider.for_member with the STORED scaler -- the consumer path
every other reader of this checkpoint uses). Held out from the GP fit by
TIME (the trainer fits on the train split only). OOD side: the member's
frames in [--t-lo, --t-hi] (default: the ckpt conf's val window), same
chunking, same scaler. The n of every AUROC is the WINDOW count and is
reported next to it.

EFFECTIVE-n CAVEAT, stated up front: with ~10-20 val windows per member the
null band is a coarse order statistic over n_members values; report the full
list, never just min/max.

Works on hybrid, replaced AND region-resolved checkpoints (anything with a
ctx block; a production checkpoint has no window notion and is refused).
Region checkpoints (input_space 'region'): ContextProvider.for_member
dispatches to the RegionContextProvider and replaced_projector returns the
RegionProjector, so every pixel of a scored window carries ITS OWN
region's summary row + xi; the window score stays the MEDIAN over ALL the
window's valid pixels (all three regions pooled -- the window is still
the unit of comparison, matching the gate). v_GP remains the LATENT
posterior variance: the frozen heteroscedastic noise table is EXCLUDED by
construction, so the detection statistic is untouched by CHANGE 2.

Run FROM ml_closure/ (flat sibling imports), CPU is fine:
  python vgp_window_auroc.py --ckpt runs_piff/<run>/best.pt \
      --ood-runs $D/FPCape-const_short --out vgp_auroc/<tag>
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

import gpytorch  # noqa: F401

from ctx_features import ContextProvider
from dataset_piff import build_runs, split_frames, _f
from model_cnn import PiffCNN
from stage0_vgp_ood import frame_indices
from train_gp_residual import (gp_inputs_and_residual, load_gp_from_ckpt,
                               replaced_projector)

HERE = Path(__file__).resolve().parent
# L011: the AUROC is the production implementation from the gate figure --
# imported, not re-implemented. pp_uq_gate inserts its own dir into
# sys.path for pp_style at import time.
sys.path.insert(0, str(HERE.parent / 'analysis' / 'paper_plots'))
from pp_uq_gate import _auroc  # noqa: E402


def lomo_null(scores_by_member):
    """Leave-one-member-out null: for each member m, AUROC of m's window
    scores (pseudo-OOD) against the POOLED window scores of every other
    member, under the one fitted model that produced all of them.
    Returns [(member, auroc, n_pseudo_ood, n_id_pool), ...]."""
    names = sorted(scores_by_member)
    if len(names) < 2:
        return []
    out = []
    for m in names:
        pool = np.concatenate([np.asarray(scores_by_member[k], np.float64)
                               for k in names if k != m])
        mine = np.asarray(scores_by_member[m], np.float64)
        out.append((m, float(_auroc(pool, mine)),
                    int(mine.size), int(pool.size)))
    return out


def pooled_ood_auroc(scores_by_member, ood_scores):
    """ONE AUROC: pooled held-out windows of ALL training members vs the
    OOD member's windows. Returns (auroc, n_id, n_ood)."""
    pool = np.concatenate([np.asarray(v, np.float64)
                           for _, v in sorted(scores_by_member.items())])
    ood = np.asarray(ood_scores, np.float64)
    return float(_auroc(pool, ood)), int(pool.size), int(ood.size)


def _windows_of(prov, run_key):
    """row index -> sorted frame list, from the provider's own exact join
    map (inverse of key2row for this run_key)."""
    inv = {}
    for (rk, fi), row in prov.key2row.items():
        if rk == run_key:
            inv.setdefault(row, []).append(fi)
    return {row: sorted(fis) for row, fis in inv.items()}


@torch.no_grad()
def score_member_windows(gp, cnn, r, prov, rep, run_key, frames_cap,
                         device, chunk):
    """Per-window v_GP scores for one member: for each context window, run
    the frozen CNN on up to `frames_cap` of its frames (0 = all), pool the
    valid pixels' LATENT posterior variance (noise excluded) and take the
    median. Returns (scores (n_win,), n_frames_scored (n_win,))."""
    wins = _windows_of(prov, run_key)
    scores, nfr = [], []
    for row in sorted(wins):
        fis = wins[row]
        if frames_cap and len(fis) > frames_cap:
            sel = np.rint(np.linspace(0, len(fis) - 1,
                                      frames_cap)).astype(int)
            fis = [fis[i] for i in sel]
        vals = []
        for fi in fis:
            x, y, m, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                r.full_frame(int(fi))
            b = {'x': x[None], 'y': y[None], 'mask': m[None],
                 'zeta': zeta[None], 'zeta_dot': zeta_dot[None],
                 'run': torch.tensor([int(run_key)]),
                 'frame': torch.tensor([int(fi)])}
            for key, pl in (('lap', lap_pl), ('psi', psi_pl),
                            ('reg', reg_pl), ('sigc', sigc_pl)):
                if pl is not None:
                    b[key] = pl[None]
            z, _, _ = gp_inputs_and_residual(cnn, b, device, prov, rep)
            v = torch.empty(z.shape[0], device=device)
            for i0 in range(0, z.shape[0], chunk):
                # LATENT posterior only -- lik() deliberately NOT applied
                v[i0:i0 + chunk] = gp(z[i0:i0 + chunk]).variance
            vals.append(v.detach().cpu().numpy().astype(np.float64))
        vv = np.concatenate(vals)
        if not np.isfinite(vv).all():                       # L016
            raise SystemExit(f'{r.name} window {row}: non-finite v_GP')
        scores.append(float(np.median(vv)))
        nfr.append(len(fis))
    return np.asarray(scores), np.asarray(nfr)


def main():
    ap = argparse.ArgumentParser(
        description='window-level v_GP AUROC with a leave-one-member-out '
                    'null (noise excluded; window = the ckpt ctx chunking)')
    ap.add_argument('--ckpt', required=True,
                    help='train_gp_residual best.pt or last.pt (run BOTH: '
                         'the NLL-selection pathology made them differ)')
    ap.add_argument('--ood-runs', nargs='+', required=True,
                    help='OOD member run dirs (each scored against the '
                         'pooled ID held-out windows)')
    ap.add_argument('--t-lo', type=float, default=None,
                    help='OOD scoring window; default = ckpt conf t_val_lo')
    ap.add_argument('--t-hi', type=float, default=None)
    ap.add_argument('--frames-per-window', type=int, default=0,
                    help='cap on scored frames per window (0 = all frames '
                         'of the window, i.e. window_frames)')
    ap.add_argument('--fallback-tail-frac', type=float, default=0.2)
    ap.add_argument('--gp-chunk', type=int, default=65536)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available()
                    else 'cpu')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    conf = ck['conf']
    ctx_meta = ck.get('ctx')
    if ctx_meta is None:
        raise SystemExit('production checkpoint has no window/context '
                         'notion -- this test is defined for hybrid or '
                         'replaced checkpoints')
    cnn = PiffCNN(conf).to(args.device)
    cnn.load_state_dict(ck['cnn'])
    cnn.eval()
    gp, lik, ctx_meta = load_gp_from_ckpt(ck, args.device)
    rep = replaced_projector(ctx_meta, int(cnn.cnn.out_dim))

    dc = conf['data']
    t_lo = args.t_lo if args.t_lo is not None else _f(dc['t_val_lo'])
    t_hi = args.t_hi if args.t_hi is not None else _f(dc['t_val_hi'])

    # ---- ID side: each training member's VALIDATION windows -------------- #
    runs = build_runs(conf)
    trained_on = [r.name for r in runs]
    for od in args.ood_runs:
        if Path(od).name in trained_on:
            raise SystemExit(f'--ood-runs {od}: {Path(od).name} is a '
                             f'TRAINING member of this checkpoint -- it '
                             f'cannot be scored as OOD')
    frames_by_run = {}
    for ri, fi in split_frames(runs, 'val', conf):
        frames_by_run.setdefault(ri, []).append(int(fi))
    id_scores = {}
    id_rows = []
    for ri in sorted(frames_by_run):
        r = runs[ri]
        fis = sorted(frames_by_run[ri])
        prov = ContextProvider.for_member(r, fis, conf, ctx_meta,
                                          run_key=ri)
        s, nfr = score_member_windows(gp, cnn, r, prov, rep, ri,
                                      args.frames_per_window,
                                      args.device, args.gp_chunk)
        id_scores[r.name] = s
        id_rows.append({'member': r.name, 'role': 'ID (val windows)',
                        'n_windows': int(s.size),
                        'frames_per_window_med': float(np.median(nfr)),
                        'vgp_win_med': float(np.median(s)),
                        'vgp_win_min': float(s.min()),
                        'vgp_win_max': float(s.max())})
        print(f"[auroc] ID  {r.name:<22} {s.size:>3} val windows  "
              f"v_GP win-med {np.median(s):.4e} "
              f"[{s.min():.3e}, {s.max():.3e}]", flush=True)

    # ---- null: leave-one-member-out over the ID members ------------------ #
    null = lomo_null(id_scores)
    if null:
        null_vals = [a for _, a, _, _ in null]
        null_lo, null_hi = float(min(null_vals)), float(max(null_vals))
        for m, a, n1, n0 in null:
            print(f"[auroc] NULL leave-out {m:<22} AUROC {a:.3f} "
                  f"(n_pseudo_ood {n1}, n_pool {n0})", flush=True)
        print(f"[auroc] NULL band over {len(null)} members: "
              f"[{null_lo:.3f}, {null_hi:.3f}]", flush=True)
    else:
        null_lo = null_hi = float('nan')
        print("[auroc] NULL band UNAVAILABLE: this checkpoint has a single "
              "training member, so leave-one-member-out is undefined -- "
              "the OOD reading below has NO null to beat and is not "
              "interpretable on its own", flush=True)

    # ---- OOD readings ---------------------------------------------------- #
    ood_rows = []
    per_scores = {f'ID__{k}': v for k, v in id_scores.items()}
    for od in args.ood_runs:
        conf_k = dict(conf)
        conf_k['data'] = dict(dc)
        conf_k['data']['runs'] = [od]
        conf_k['data']['per_run_windows'] = None
        conf_k['data']['lomo_holdout'] = None
        r = build_runs(conf_k)[0]
        _, f_all = frame_indices(r.times, t_lo, t_hi, 10 ** 9,
                                 args.fallback_tail_frac, r.name)
        prov = ContextProvider.for_member(r, f_all, conf_k, ctx_meta,
                                          run_key=0)
        s, nfr = score_member_windows(gp, cnn, r, prov, rep, 0,
                                      args.frames_per_window,
                                      args.device, args.gp_chunk)
        a, n_id, n_ood = pooled_ood_auroc(id_scores, s)
        beats = bool(np.isfinite(null_hi) and a > null_hi)
        per_scores[f'OOD__{r.name}'] = s
        ood_rows.append({'member': r.name, 'role': 'OOD',
                         'auroc_vs_pooled_id': a,
                         'n_id_windows': n_id, 'n_ood_windows': n_ood,
                         'null_lo': null_lo, 'null_hi': null_hi,
                         'beats_null_max': beats,
                         'vgp_win_med': float(np.median(s)),
                         't_first': float(r.times[f_all[0]]),
                         't_last': float(r.times[f_all[-1]])})
        print(f"[auroc] OOD {r.name:<22} AUROC {a:.3f} vs pooled ID "
              f"({n_id} ID windows, {n_ood} OOD windows)  null "
              f"[{null_lo:.3f}, {null_hi:.3f}]  -> "
              f"{'BEATS null max' if beats else 'inside/below null'}",
              flush=True)

    hdr = {'ckpt': str(args.ckpt),
           'ckpt_epoch': int(ck.get('epoch', -1)),
           'gp_kind': str(ck.get('gp_kind', 'production')),
           'score': 'per-window MEDIAN of pixel v_GP (latent, noise '
                    'excluded) over the window\'s scored frames, '
                    'm_train mask',
           'statistic': 'pp_uq_gate._auroc (production Mann-Whitney, '
                        'imported -- L011)',
           'id_population': 'validation-split windows of every training '
                            'member (held out from the GP fit by time), '
                            'ckpt ctx chunking + stored scaler',
           'ood_window': [float(t_lo), float(t_hi)],
           'frames_per_window_cap': int(args.frames_per_window),
           'null': [{'member': m, 'auroc': a, 'n_pseudo_ood': n1,
                     'n_id_pool': n0} for m, a, n1, n0 in null],
           'null_band': [null_lo, null_hi],
           'n_null_members': len(null),
           'effective_n_note': 'every AUROC n is the WINDOW count shown '
                               'beside it; the null band is an order '
                               'statistic over n_members values'}
    print('[auroc]', json.dumps({k: v for k, v in hdr.items()
                                 if k != 'null'}, indent=2), flush=True)
    with open(out / 'auroc_summary.yaml', 'w') as f:
        yaml.safe_dump({'header': hdr, 'id_members': id_rows,
                        'ood_readings': ood_rows}, f, sort_keys=False)
    rows = id_rows + ood_rows
    cols = sorted({k for rw in rows for k in rw})
    with open(out / 'auroc_by_member.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rw in rows:
            w.writerow(rw)
    np.savez_compressed(out / 'window_scores.npz',
                        **{k: np.asarray(v, np.float64)
                           for k, v in per_scores.items()})
    print(f'[auroc] wrote {out}', flush=True)


if __name__ == '__main__':
    main()
