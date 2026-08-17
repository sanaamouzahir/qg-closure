"""
CNN-only Pi_FF training (Sanaa order 2026-07-22): FiLM-CNN + 1x1 head, no GP.

Loss (per batch, masked pixels only):
    L = mean_p [ (yhat_std(p) - Pi*(p)/sigma_loc(p))^2 ]
sigma_loc = FROZEN train-split rms of Pi* per (region, bin) (accumulated
exactly in f64 here, STORED as f32 model buffers — the sanctioned spatial-
track precision). Equal to physical-space MSE weighted by
1/sigma_loc^2. NOTHING in the weighting is learnable (arm C/D/E lessons: robust
losses reject the wake signal; learnable noise buys it out).

Model selection: lowest val loss (same standardized MSE on the FIXED val crop
table). Reporting per region (near/far at data.eval_split_D) in PHYSICAL units;
the eval script (eval_cnn.py) adds the per-member x per-pixel err/|truth| plots.

Epoch stdout follows the monitor_piff.py grammar:
    [ep NNN] ... val NLL <val_loss> RMSE <rmse> R2 <r2> ... zeta_ls <film|dg|>
(NLL slot = standardized val MSE, the selection scalar; zeta_ls slot = FiLM
|dgamma| — the CNN's conditioning-activity signal. The CNN baseline card
diagnostics/baseline_cards/SGS_piff_cnn.json documents both substitutions.)

NaN policy (Sanaa 2026-07-19, mandatory): two consecutive non-finite epochs
=> NAN_ABORT.txt + last_nan_abort.pt + exit 9.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dataset_piff import (load_conf, build_runs, PiffCropDataset, describe,
                          split_frames, count_masked_pixels,
                          conditioning_stats, _f)
from model_cnn import PiffCNN

HERE = Path(__file__).resolve().parent


def batches(ds, batch_crops):
    idx = np.arange(len(ds))
    for i0 in range(0, len(idx), batch_crops):
        sel = idx[i0:i0 + batch_crops]
        items = [ds[int(i)] for i in sel]
        keys = [k for k in ('x', 'y', 'mask', 'zeta', 'zeta_dot', 'lap', 'psi',
                            'reg', 'sigc') if k in items[0]]
        yield {k: torch.stack([it[k] for it in items]) for k in keys}


def sigma_profile(runs, split, conf, n_bins):
    """Train-split rms of the normalized target Pi* = pi * D^2/U^2 per sdf/D
    bin over [0, sdf_clip_D] (valid pixels; exact f64 accumulation, no
    sampling — mirrors dataset_piff.target_stats). Empty bins are filled from
    the NEAREST non-empty bin; a floor at 1e-3 * max rms guards the division.
    Returns (rms[n_bins], counts[n_bins], edges[n_bins+1]).

    v3r (Sanaa orders 2026-07-27 + 2026-07-29, Kim/Park/Choi JFM 984 A6):
    with model.use_region_sigma the profile is REGION-RESOLVED, shape
    (3, n_bins), and each region row is binned on its OWN REGION-RELATIVE
    coordinate sigc in [0,1] (dataset_piff: body = wall-normal sdf/clipD,
    KEPT per ruling; formation/rest = streamwise fraction of the region) —
    bin width scales with the region (region_length/n_bins), so pixels are
    always aggregated with a region_length/n_bins neighborhood of their own
    regime, consistent under the non-stationary ensemble. Cross-region
    aggregation NEVER happens (flat index = region*n_bins + bin). Statistics
    always come from THIS conf's runs' train split (each member's own data,
    never a fixed reference member — the paper's untrained-Re caveat).
    Empty bins fill from the nearest non-empty bin WITHIN the same region;
    an entirely empty region row is a hard error."""
    use_reg = bool(conf.get('model', {}).get('use_region_sigma', False))
    clip_D = _f(conf['data']['sdf_clip_D'])
    # region path: normalized [0,1] edges (region-relative coordinate);
    # legacy path: physical sdf/D edges over [0, clipD] — byte-identical
    edges = (np.linspace(0.0, 1.0, n_bins + 1) if use_reg
             else np.linspace(0.0, clip_D, n_bins + 1))
    n_rows = 3 if use_reg else 1
    s2 = np.zeros(n_rows * n_bins, dtype=np.float64)
    cnt = np.zeros(n_rows * n_bins, dtype=np.int64)
    per_run_bin = {}          # run -> per-frame-invariant bin index of valid px
    for ri, fi in split_frames(runs, split, conf):
        r = runs[ri]
        if ri not in per_run_bin:
            if use_reg:
                s = r.sigc[r.valid].astype(np.float64)
                b = np.minimum((s * n_bins).astype(np.int64), n_bins - 1)
                b = r.region[r.valid].astype(np.int64) * n_bins + b
            else:
                s = np.clip(r.sdf[r.valid] / r.D, 0.0, clip_D)
                b = np.minimum((s / clip_D * n_bins).astype(np.int64),
                               n_bins - 1)
            per_run_bin[ri] = b
        b = per_run_bin[ri]
        U = _f(r.U_snap[fi])
        y = r.pi[fi][r.valid].astype(np.float64) * (r.D * r.D / (U * U))
        s2 += np.bincount(b, weights=y * y, minlength=n_rows * n_bins)
        cnt += np.bincount(b, minlength=n_rows * n_bins)
    s2 = s2.reshape(n_rows, n_bins)
    cnt = cnt.reshape(n_rows, n_bins)
    rms = np.sqrt(np.divide(s2, cnt, out=np.zeros_like(s2), where=cnt > 0))
    for row in range(n_rows):
        nz = np.flatnonzero(cnt[row] > 0)
        if nz.size == 0:
            raise ValueError(f"sigma_profile: region {row} has no valid pixel "
                             f"in the split — check region_x_bounds_D vs the "
                             f"domain/upstream mask")
        for i in np.flatnonzero(cnt[row] == 0):
            rms[row, i] = rms[row, nz[np.argmin(np.abs(nz - i))]]
    # PER-ROW floor (closure-reviewer finding 1, 2026-07-27): a global-max
    # floor would clamp an entire low-amplitude region (e.g. "rest") up to
    # 1e-3x the BODY max, deflating its standardized targets and silently
    # dropping it from the loss — the exact opposite of the region feature.
    # For the legacy 1-row path this is byte-identical to the old global max.
    rms = np.maximum(rms, 1.0e-3 * rms.max(axis=1, keepdims=True))
    if not use_reg:
        rms, cnt = rms[0], cnt[0]
    return rms, cnt, edges


@torch.no_grad()
def evaluate(model, ds, device, batch_crops, eval_split_D):
    """Fixed val-crop metrics: standardized val loss (selection scalar) +
    physical-unit RMSE / R2, globally and per region (near: sdf <= split_D,
    far: sdf > split_D)."""
    model.eval()
    sse_std, n_std = 0.0, 0
    acc = {k: dict(sse=0.0, sy=0.0, sy2=0.0, n=0)
           for k in ('all', 'near', 'far')}
    for b in batches(ds, batch_crops):
        x, y = b['x'].to(device), b['y'].to(device)
        mask, zeta = b['mask'].to(device), b['zeta'].to(device)
        zd = b['zeta_dot'].to(device) if model.use_zeta_dot else None
        lp = b['lap'].to(device) if model.use_lap_input else None
        ps = b['psi'].to(device) if model.use_psi_input else None
        rg = (b['reg'].to(device)
              if (model.use_region_input or model.use_region_sigma) else None)
        sc = b['sigc'].to(device) if model.use_region_sigma else None
        yhat_std = model(x, zeta, zd, lp, ps, rg)
        sig = model.sigma_loc(x, rg, sc)
        r_std = (yhat_std - y / sig)[mask]
        sse_std += float((r_std.double() ** 2).sum())
        n_std += int(r_std.numel())
        err = (yhat_std * sig - y)
        s = x[:, 3] * model.sdf_clip_D
        for key, sel in (('all', mask),
                         ('near', mask & (s <= eval_split_D)),
                         ('far', mask & (s > eval_split_D))):
            e, yy = err[sel].double(), y[sel].double()
            acc[key]['sse'] += float((e * e).sum())
            acc[key]['sy'] += float(yy.sum())
            acc[key]['sy2'] += float((yy * yy).sum())
            acc[key]['n'] += int(yy.numel())
    out = {'val_loss': sse_std / max(n_std, 1)}
    for key, a in acc.items():
        if a['n'] == 0:
            out[f'rmse_{key}'], out[f'r2_{key}'] = float('nan'), float('nan')
            continue
        var = a['sy2'] / a['n'] - (a['sy'] / a['n']) ** 2
        out[f'rmse_{key}'] = float(np.sqrt(a['sse'] / a['n']))
        out[f'r2_{key}'] = float(1.0 - (a['sse'] / a['n']) / max(var, 1e-30))
    return out


def main():
    ap = argparse.ArgumentParser(description="Pi_FF CNN-only training (no GP head)")
    ap.add_argument('--config', default=str(HERE / 'conf_piff_fpc_cnn.yaml'))
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--weight-decay', type=float, default=None)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--amp-weight-alpha', type=float, default=0.0,
                    help='amplitude-importance loss weighting (Sanaa 2026-07-22): '
                         'w = eps + |truth_std|^alpha, loss = sum(w*r^2)/sum(w). '
                         'Weights from the TRUTH only (frozen data - no '
                         'prediction-shrinking channel); 0 = exact legacy loss. '
                         'Val metric and best.pt selection stay UNWEIGHTED so '
                         'arms remain comparable.')
    ap.add_argument('--amp-weight-eps', type=float, default=0.2,
                    help='weight floor: quiet-truth pixels keep this weight or '
                         'the prediction there is unconstrained (hallucination '
                         'guard). Only used when alpha > 0.')
    ap.add_argument('--enscon-beta', type=float, default=0.0,
                    help='EnsCon (Guan et al. 2022): loss = (1-beta)*MSE + '
                         'beta*mean_crops[(<om* Pi_hat*> - <om* Pi*>)^2] - '
                         'global SGS enstrophy-transfer conservation, frozen '
                         'physics target (no learnable weighting). 0 = off.')
    ap.add_argument('--transfer-beta', type=float, default=0.0,
                    help='regional ONE-SIDED transfer matching (decision '
                         '2026-07-31 from diag_transfer_budgets, Sanaa full-'
                         'permission session): per region {body,formation,'
                         'rest} and per quantity {Z=<om*,Pi*>, E=-<psi*,Pi*>},'
                         ' match batch-pooled pos AND neg one-sided intensity '
                         'of the prediction to the truth on the same pixels, '
                         'each term normalized by the truth one-sided scale. '
                         'Rationale: nets are 3-10%% of one-sided parts '
                         '(cancellation-blind), body is a NET backscatter '
                         'source (E_net>0 both geometries), cape rest E_pos '
                         '= 44%% of body (regional restriction refuted). '
                         'loss = (1-beta)*MSE + beta*mean(terms); selection '
                         'val_loss stays unweighted MSE (EnsCon precedent). '
                         'Requires psi + region inputs. 0 = off (bit-exact '
                         'legacy path).')
    ap.add_argument('--input-noise-std', type=float, default=0.0,
                    help='S4a robustness fine-tune (RETRAIN_DECISION '
                         '2026-08-05): train-only Gaussian noise on the '
                         'STATE-DERIVED planes (x channels except sdf, lap, '
                         'psi) in standardized space; per-crop amplitude '
                         '~U(0, this). Targets/val stay clean; geometry '
                         '(sdf/region) and scalar latents stay clean. '
                         'Rationale: model is on-manifold perfect but '
                         'over-fires on drifted rollout states (item 25: '
                         '744x PDF tail excess); conditional-mean under '
                         'input noise learns Wiener-style attenuation. '
                         '0 = off (bit-exact legacy path).')
    ap.add_argument('--anchor', action='store_true',
                    help='UQ METHOD 1 (Sanaa program 2026-08-11): anchored '
                         '(randomized-prior) ensemble member. Adds the '
                         'Pearce et al. 2020 anchored regularizer '
                         'strength/(2N)*sum_l ||theta_l-theta0_l||^2/'
                         'sigma_pl^2 to the data loss (see anchored.py for '
                         'the exact contract). theta0 = THIS member\'s own '
                         'fresh init (torch seed derived from '
                         '--anchor-seed) and is SAVED in every checkpoint. '
                         'Requires fresh init (no --init-ckpt*) and zero '
                         'weight decay (L2-to-zero is the regularizer this '
                         'replaces). Val split/table stays at the base '
                         'seed so member selection metrics are computed on '
                         'the SAME fixed val crops across the ensemble; '
                         'only the init and the train-crop shuffle differ.')
    ap.add_argument('--anchor-seed', type=int, default=None,
                    help='ensemble member index k (0..K-1): sets the init '
                         'seed AND the train-data shuffle seed to '
                         'seed + 1009*(k+1). Required with --anchor.')
    ap.add_argument('--anchor-strength', type=float, default=1.0,
                    help='multiplier on the anchored term (1.0 = the '
                         'Bayesian per-datum scaling; on the record, '
                         'never buried).')
    ap.add_argument('--swag', action='store_true',
                    help='UQ METHOD 2 (budget fallback): collect SWAG '
                         'statistics (Maddox et al. 2019) over the last '
                         'epochs of this run -- running weight mean, '
                         'diagonal second moment and a rank---swag-rank '
                         'deviation buffer, written to <outdir>/swag.pt '
                         'every epoch once collection starts. Sampling/'
                         'eval side: swag_eval.py.')
    ap.add_argument('--swag-start', type=int, default=None,
                    help='first collection epoch (default int(0.75*epochs) '
                         '-- the last ~25%% of the schedule).')
    ap.add_argument('--swag-rank', type=int, default=20,
                    help='columns kept in the SWAG deviation buffer D.')
    ap.add_argument('--save-every', type=int, default=0, metavar='N',
                    help='ALSO keep an epoch-tagged checkpoint every N '
                         'epochs, written to <outdir>/snapshots/ep{NNNN}.pt '
                         '(0 = off, the default -- behaviour is then byte-'
                         'identical to before this flag existed). The payload '
                         'is the SAME state object last.pt is written from, so '
                         'a snapshot is loadable by every existing consumer '
                         '(train_gp_residual.py --cnn-ckpt / --pool-cnn-ckpts, '
                         'stage0_vgp_ood.py, calibrate_sigma.py) with no '
                         'special case, and is itself resume-capable whenever '
                         'last.pt is. Purpose: the pooled-trajectory residual-'
                         'GP test (UQ_PLAN_OOD R10) needs SEVERAL CNN states '
                         'from ONE trajectory; last.pt/best.pt are both '
                         'overwritten in place, so without this the experiment '
                         'cannot be run at all. The cadence is evaluated on '
                         'the GLOBAL epoch counter, which --resume restores '
                         'from ep_next -- tags therefore never collide or '
                         'repeat across chained 6h segments, and the epoch in '
                         'the filename equals the epoch in the payload (the '
                         'key train_gp_residual reads for its duplicate-state '
                         'guard).')
    ap.add_argument('--resume', action='store_true',
                    help='resume from <outdir>/last.pt if present '
                         '(model + optimizer + scheduler + epoch + best '
                         '+ anchor/SWAG state). Built for the ORCD 6h '
                         'partition cap: submit chained jobs with the '
                         'same --run-name and --resume. A fresh run with '
                         '--resume and no last.pt starts from scratch. '
                         'Resume is at an epoch boundary; crop tables are '
                         'pure functions of (seed, epoch) and batches() '
                         'is sequential, so the data stream is identical '
                         'to an unbroken run.')
    ap.add_argument('--init-ckpt-grow', default=None,
                    help='warm start from a ckpt with FEWER input channels: '
                         'the first conv is zero-padded for the new channels '
                         '(exact function preservation at init); rest strict.')
    ap.add_argument('--init-ckpt', default=None,
                    help='warm start: load a PiffCNN checkpoint (strict). The '
                         'recorded sigma_loc/zdot_sd buffers are recomputed '
                         'from the same pool then overwritten by the ckpt '
                         'values — identical by construction; a conf mismatch '
                         'fails loudly on state_dict shapes')
    ap.add_argument('--freeze-film', action='store_true',
                    help='Re-blind ablation (spec S2.1)')
    ap.add_argument('--device', default=None)
    ap.add_argument('--outdir', default=None)
    args = ap.parse_args()

    conf = load_conf(args.config)
    # ---- staged multi-geometry guard (Sanaa design 2026-08-11) ---------- #
    # A joint conf (conf_piff_nr_joint_v5*) is STAGED, not launch-ready:
    # the survey's §4 convention prerequisites (uniform D handling, honest
    # zeta, geometry-relative windows, y-seam correction —
    # docs/OBSTACLE_ENCODING_2026-08-11.md) are NOT yet unified. Training
    # on it before joint.conventions_unified: true would silently pool
    # inconsistent conventions. L026: the guard FAILS on a missing flag —
    # it never defaults to pass.
    jn = conf.get('joint') or {}
    if bool(jn.get('staged_multi_geometry', False)) and \
            not bool(jn.get('conventions_unified', False)):
        raise SystemExit(
            "REFUSED: this conf is a STAGED multi-geometry experiment "
            "(joint.staged_multi_geometry: true) and "
            "joint.conventions_unified is not true. Unify the par.4 "
            "prerequisites (docs/OBSTACLE_ENCODING_2026-08-11.md: uniform "
            "D handling, honest zeta, geometry-relative region/wake "
            "windows, y-seam sponge treatment) and set the flag "
            "deliberately — never train silently on mixed conventions.")
    tc = conf['train']
    lr = _f(args.lr if args.lr is not None else tc['lr'])
    wd = _f(args.weight_decay if args.weight_decay is not None else tc['weight_decay'])
    epochs = int(args.epochs if args.epochs is not None else tc['epochs'])
    seed = int(args.seed if args.seed is not None else tc['seed'])
    device = args.device or tc['device']
    if args.freeze_film:
        conf['model']['film'] = False
    eval_split_D = _f(conf['data'].get('eval_split_D', 1.25))
    outdir = Path(args.outdir or (HERE / tc['outdir'])) / args.run_name
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- anchored-ensemble member seeding (METHOD 1) -------------------- #
    # init_seed drives BOTH the fresh init (-> theta0_k) and the TRAIN crop
    # shuffle; the VAL dataset keeps the base seed so every member's val
    # loss / best.pt selection is computed on the same fixed crop table.
    init_seed = seed
    if args.anchor:
        if args.anchor_seed is None:
            raise SystemExit('--anchor requires --anchor-seed (member index)')
        if args.init_ckpt or args.init_ckpt_grow:
            raise SystemExit('--anchor is fresh-init by definition: drop '
                             '--init-ckpt/--init-ckpt-grow')
        if args.weight_decay is not None and _f(args.weight_decay) != 0.0:
            raise SystemExit('--anchor replaces L2-to-zero with L2-to-'
                             'anchor: weight decay must be 0 (drop '
                             '--weight-decay or pass 0)')
        if wd != 0.0:
            print(f"[anchor] conf weight_decay {wd:g} overridden to 0 "
                  f"(anchored regularizer replaces L2; Pearce et al. 2020)")
            wd = 0.0
        init_seed = seed + 1009 * (int(args.anchor_seed) + 1)
        print(f"[anchor] member k={args.anchor_seed}: init/train-shuffle "
              f"seed {init_seed} (base {seed}); val split stays at base "
              f"seed", flush=True)
    torch.manual_seed(init_seed)
    np.random.seed(init_seed)

    runs = build_runs(conf)
    # data-driven twin of the staged guard above: a run list mixing D
    # conventions (cape D=1.0 vs cylinder/sub D=1.2566 — survey §4 item 1;
    # D sets sdf*, sigma_loc bins, region bounds, omega*) is a
    # multi-geometry pool WHATEVER the conf calls itself. Keyed on the
    # DATA, not the label (L026/L020 spirit): deleting the marker cannot
    # sneak a mixed pool past this.
    d_vals = sorted({round(float(r.D), 6) for r in runs})
    if len(d_vals) > 1 and not bool(jn.get('conventions_unified', False)):
        raise SystemExit(
            f"REFUSED: run list mixes obstacle length scales D={d_vals} "
            f"(different geometries) without joint.conventions_unified: "
            f"true — sdf*, sigma_loc, regions and omega* would silently "
            f"mean different physics per member "
            f"(docs/OBSTACLE_ENCODING_2026-08-11.md §4).")
    train_ds = PiffCropDataset(runs, 'train', conf, init_seed)
    val_ds = PiffCropDataset(runs, 'val', conf, seed)   # FIXED for all epochs
    info = describe(runs, conf, seed)
    info.update({'lr': lr, 'weight_decay': wd, 'epochs': epochs,
                 'film': bool(conf['model']['film']), 'device': device,
                 'head': 'cnn_1x1', 'eval_split_D': eval_split_D,
                 'amp_weight_alpha': float(args.amp_weight_alpha),
                 'amp_weight_eps': float(args.amp_weight_eps),
                 'N_train_pixels': count_masked_pixels(runs, 'train', conf)})

    model = PiffCNN(conf).to(device)
    # ---- METHOD 1: capture the anchor at the FRESH init ----------------- #
    # (parameters only; the recorded-constant buffers installed below are
    # frozen statistics, not anchored). On --resume the ckpt's own anchor
    # overrides this capture (the anchor is part of the artifact).
    anchor = None
    if args.anchor:
        from anchored import AnchorPenalty, validate_prior
        validate_prior(model)     # empirical-vs-analytic init check (L008)
        anchor = AnchorPenalty(model, n_data=info['N_train_pixels'],
                               strength=args.anchor_strength)
        info['anchor'] = {'seed_k': int(args.anchor_seed),
                          'init_seed': int(init_seed),
                          'strength': float(args.anchor_strength),
                          'n_data': int(info['N_train_pixels']),
                          'n_anchored_tensors': len(anchor.theta0)}
        print(f"[anchor] captured theta0 over {len(anchor.theta0)} tensors; "
              f"N={info['N_train_pixels']} strength="
              f"{args.anchor_strength:g}", flush=True)
    consts = {}
    if model.use_zeta_dot or model.use_lap_input:
        cstats = conditioning_stats(runs, 'train', conf)
        if model.use_zeta_dot:
            consts.update(model.set_zdot_sd(cstats['zdot_sd']))
        if model.use_lap_input:
            consts.update(model.set_lap_scale(cstats['lap_scale']))
    # coupled-flag guard (proof-check L3): the model-side use_lap_input and
    # dataset-side use_lap_feature are separate flags; input without feature
    # dies later with an opaque KeyError — refuse up front with the cause
    if model.use_lap_input and not bool(
            conf.get('model', {}).get('use_lap_feature', False)):
        raise SystemExit("model.use_lap_input=true requires "
                         "model.use_lap_feature=true (the dataset builds "
                         "the |lap| planes) — set both")
    rms, cnt, edges = sigma_profile(runs, 'train', conf,
                                    int(model.sig_rms.shape[-1]))
    consts.update(model.set_sigma_profile(rms))
    consts['sigma_loc_bin_counts'] = np.asarray(cnt).astype(int).tolist()
    if model.use_region_sigma:
        consts['region_x_bounds_D'] = [float(v) for v in
                                       runs[0].region_bounds]
        # seam-guard manifest discipline (Sanaa order 2026-07-28): record the
        # binning coordinate + blend state alongside the rms/edges. blend 0 =
        # hard region borders; partition-of-unity blending is added ONLY if
        # the mandatory first-eval seam check shows a border artifact, and
        # then the SAME blended field must serve loss + eval + online.
        consts['sigma_coord'] = {
            'scheme': 'region_relative_v1',
            'body': 'clip(sdf,0,clipD)/clipD (wall-normal kept per ruling)',
            'formation': '(x_rel - b1)/(b2 - b1) streamwise',
            'rest': 'mod(x_rel - b2, Lx/D)/(Lx/D - (b2 - b0)) periodic arc'}
        consts['sigma_blend_px'] = 0
    if args.init_ckpt:
        wck = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(wck['model'])   # strict: any conf drift fails loudly
        info['init_ckpt'] = str(args.init_ckpt)
        info['init_ckpt_epoch'] = int(wck.get('epoch', -1))
        print(f"[train] warm start from {args.init_ckpt} "
              f"(epoch={wck.get('epoch')}, val={wck.get('val', {})})")
    if args.init_ckpt_grow:
        wck = torch.load(args.init_ckpt_grow, map_location='cpu',
                         weights_only=False)
        sd = wck['model']
        # grow is only sound when the child's channel ORDER is the parent's
        # plus appended channels (features_in emits a fixed order with each
        # optional block gated) — a same-count reconfig (drop one, add
        # another) would silently reuse the wrong weights (review F1);
        # enabling use_zeta_dot changes film_mlp's cond_dim (not growable).
        def _chan_sig(mc_):
            sig = ['omega', 'u', 'v', 'sdf']
            if mc_.get('geom_channels'):
                # geom planes sit INSIDE x at channels 4..8 (dataset-built),
                # so they are NOT appended-at-end: growing a non-geom
                # parent into a geom child would map its lap/psi/region
                # weights onto the wrong channels — the prefix test below
                # must (and does) refuse that transition.
                sig += ['nhat_x', 'nhat_y', 'kappa', 'chi', 'sponge_dist']
            if mc_.get('use_lap_input'):
                sig.append('lap')
            if mc_.get('use_psi_input'):
                sig.append('psi')
            if mc_.get('use_region_input'):
                sig += ['reg1', 'reg2']
            return sig
        if 'conf' in wck:
            pmc = wck['conf'].get('model', {})
            psig, csig = _chan_sig(pmc), _chan_sig(conf['model'])
            if psig != csig[:len(psig)]:
                raise SystemExit(
                    f"--init-ckpt-grow: parent channels {psig} are not a "
                    f"prefix of child channels {csig} — non-additive "
                    f"reconfig, weights would map to the wrong inputs")
            if bool(pmc.get('use_zeta_dot', False)) != \
                    bool(conf['model'].get('use_zeta_dot', False)):
                raise SystemExit(
                    "--init-ckpt-grow: use_zeta_dot differs — film_mlp "
                    "cond_dim changes shape; not a growable transition")
        w = sd['cnn.convs.0.weight']
        want = model.cnn.convs[0].weight.shape[1]
        have = w.shape[1]
        if have < want:
            pad = torch.zeros(w.shape[0], want - have, w.shape[2], w.shape[3],
                              dtype=w.dtype)
            sd['cnn.convs.0.weight'] = torch.cat([w, pad], dim=1)
            print(f"[train] channel-grow warm start: conv0 {have}->{want} "
                  f"in-ch (new channels ZERO = function preserved at init)")
        # v3r sigma-profile grow: a pre-region ckpt carries sig_rms (nb,);
        # this model's buffer is (3, nb). Keep the FRESHLY COMPUTED region
        # profile (set_sigma_profile above) instead of the ckpt's. NOTE: the
        # PHYSICAL prediction at init is then Pi_old * sig_new/sig_old per
        # pixel — an O(1) per-region rescale, NOT exactly function-preserving
        # (unavoidable: the standardization itself is what changes).
        if model.use_region_sigma and 'sig_coord_ver' not in sd:
            # ckpt predates the region-relative coordinate (2026-07-29)
            if tuple(sd.get('sig_rms', torch.empty(0)).shape) == \
                    tuple(model.sig_rms.shape):
                # (3, nb) already region-shaped => a pre-2026-07-29 REGION
                # ckpt whose rows were binned on sdf/D. Its rms values are
                # meaningless on the new coordinate — refuse; warm from the
                # v3 (nb,) parent instead (closure-reviewer F1, 2026-07-29).
                raise SystemExit(
                    f"--init-ckpt-grow {args.init_ckpt_grow}: region-shaped "
                    f"sig_rms without sig_coord_ver = pre-region-relative "
                    f"(sdf-binned) v3r ckpt; its profile cannot be "
                    f"reinterpreted on the region-relative coordinate. "
                    f"Warm-grow from the v3 (nb,) parent instead.")
            print(f"[train] channel-grow: ckpt sig_rms "
                  f"{tuple(sd['sig_rms'].shape)} -> freshly computed "
                  f"{tuple(model.sig_rms.shape)} (region-relative sigma_loc; "
                  f"physical init = old prediction rescaled by "
                  f"sig_new/sig_old per pixel)")
            # legacy ckpt buffers would clobber the region model's [0,1]
            # edges/centers at strict load — carry the model's own values
            # (closure-reviewer F1, 2026-07-29)
            sd['sig_rms'] = model.sig_rms.detach().cpu().clone()
            sd['sig_edges'] = model.sig_edges.detach().cpu().clone()
            sd['sig_centers'] = model.sig_centers.detach().cpu().clone()
            sd['sig_coord_ver'] = model.sig_coord_ver.detach().cpu().clone()
        elif 'sig_rms' in sd and tuple(sd['sig_rms'].shape) != \
                tuple(model.sig_rms.shape):
            print(f"[train] channel-grow: ckpt sig_rms "
                  f"{tuple(sd['sig_rms'].shape)} -> freshly computed "
                  f"{tuple(model.sig_rms.shape)} (region-resolved sigma_loc; "
                  f"physical init = old prediction rescaled by "
                  f"sig_new/sig_old per pixel)")
            sd['sig_rms'] = model.sig_rms.detach().cpu().clone()
            # a bin-count change also changes edges/centers shapes — carry
            # the model's freshly built ones or strict load crashes right
            # after this success message (review F3)
            sd['sig_edges'] = model.sig_edges.detach().cpu().clone()
            sd['sig_centers'] = model.sig_centers.detach().cpu().clone()
        # newly-enabled ADDITIVE features register persistent buffers the
        # parent ckpt lacks (lap_scale on first use_lap_input) — inject the
        # live model's value so strict load succeeds (review F2; the
        # signature guard above already refused non-additive transitions)
        msd = model.state_dict()
        for k in ('lap_scale', 'zdot_sd'):
            if k in msd and k not in sd:
                sd[k] = msd[k].clone()
                print(f"[train] channel-grow: injected new buffer {k} "
                      f"(set from this run's recorded constants)")
        model.load_state_dict(sd)
        info['init_ckpt_grow'] = str(args.init_ckpt_grow)
        info['init_ckpt_epoch'] = int(wck.get('epoch', -1))
        print(f"[train] grown warm start from {args.init_ckpt_grow} "
              f"(epoch={wck.get('epoch')}, val={wck.get('val', {})})")
    info['recorded_constants'] = consts
    nparams = sum(p.numel() for p in model.parameters())
    info['n_params'] = int(nparams)
    # ---- epoch-tagged snapshots (--save-every) --------------------------- #
    # Recorded here, BEFORE run_info.yaml is written, so the cadence is part
    # of the run's provenance rather than an undocumented directory.
    save_every = int(args.save_every)
    if save_every < 0:
        raise SystemExit('--save-every must be >= 0 (0 = off)')
    snapdir = outdir / 'snapshots'
    info['save_every'] = save_every
    print('[train]', json.dumps(info, indent=2))
    with open(outdir / 'run_info.yaml', 'w') as f:
        yaml.safe_dump(info, f, sort_keys=False)
    if np.ndim(rms) == 1:
        print(f"[train] sigma_loc rms: near(bin0) {rms[0]:.4e} -> far(bin-1) "
              f"{rms[-1]:.4e} (ratio {rms[0] / rms[-1]:.1f}x); "
              f"params {nparams:,}")
    else:
        for nm, row in zip(('body', 'formation', 'rest'), rms):
            print(f"[train] sigma_loc rms [{nm}]: near(bin0) {row[0]:.4e} -> "
                  f"far(bin-1) {row[-1]:.4e} (ratio {row[0] / row[-1]:.1f}x)")
        print(f"[train] params {nparams:,}")

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=int(tc['t0_restart']))

    bc = int(conf['data']['batch_crops'])
    hist = {k: [] for k in ('train_loss', 'val_loss', 'val_rmse', 'val_r2',
                            'r2_near', 'r2_far', 'rmse_near', 'rmse_far',
                            'film_dgamma', 'film_beta', 'lr')}
    best_val = np.inf
    nan_streak = 0

    # ---- METHOD 2: SWAG collector --------------------------------------- #
    swag = None
    swag_start = None
    if args.swag:
        from swag import SwagCollector
        swag_start = (int(args.swag_start) if args.swag_start is not None
                      else int(0.75 * epochs))
        swag = SwagCollector(model, rank=int(args.swag_rank))
        info['swag'] = {'start_epoch': swag_start, 'rank': int(args.swag_rank)}
        print(f"[swag] collecting from epoch {swag_start} "
              f"(rank {args.swag_rank}); sampler side: swag_eval.py",
              flush=True)

    # ---- resume (6h-partition chaining) --------------------------------- #
    # Optimizer/scheduler/history state is saved only on resume-capable runs
    # (--anchor/--swag/--resume) so plain-run checkpoints stay byte-compatible
    # with every existing consumer.
    resume_capable = bool(args.anchor or args.swag or args.resume)
    if save_every:
        snapdir.mkdir(parents=True, exist_ok=True)
        print(f"[snapshots] keeping {snapdir}/ep{{NNNN}}.pt every "
              f"{save_every} epoch(s) (global epoch counter)", flush=True)

    ep_start = 0
    if args.resume and (outdir / 'last.pt').exists():
        rck = torch.load(outdir / 'last.pt', map_location='cpu',
                         weights_only=False)
        if 'opt' not in rck:
            raise SystemExit(f"{outdir/'last.pt'}: no optimizer state -- "
                             f"not a resume-capable checkpoint")
        model.load_state_dict(rck['model'])
        opt.load_state_dict(rck['opt'])
        sched.load_state_dict(rck['sched'])
        hist = rck['hist']
        best_val = float(rck['best_val'])
        ep_start = int(rck['ep_next'])
        if anchor is not None:
            if 'anchor' not in rck:
                raise SystemExit('--anchor --resume: checkpoint carries no '
                                 'anchor state -- refusing to re-derive '
                                 'theta0 (the anchor is part of the '
                                 'artifact)')
            from anchored import AnchorPenalty
            anchor = AnchorPenalty(model, n_data=rck['anchor']['n_data'],
                                   state=rck['anchor'])
        if swag is not None and 'swag' in rck and rck['swag'] is not None:
            swag.load_state_dict(rck['swag'])
        print(f"[resume] {outdir/'last.pt'}: continuing at epoch {ep_start} "
              f"(best val {best_val:.4e}; swag epochs collected "
              f"{swag.n_collected if swag is not None else 'n/a'})",
              flush=True)

    for ep in range(ep_start, epochs):
        t0 = time.time()
        train_ds.set_epoch(ep)
        model.train()
        losses = []
        ens_log = []
        trf_log = []
        anc_log = []
        for b in batches(train_ds, bc):
            x, y = b['x'].to(device), b['y'].to(device)
            mask, zeta = b['mask'].to(device), b['zeta'].to(device)
            zd = b['zeta_dot'].to(device) if model.use_zeta_dot else None
            lp = b['lap'].to(device) if model.use_lap_input else None
            ps = b['psi'].to(device) if model.use_psi_input else None
            rg = (b['reg'].to(device)
                  if (model.use_region_input or model.use_region_sigma)
                  else None)
            sc = b['sigc'].to(device) if model.use_region_sigma else None
            if args.transfer_beta > 0.0:
                # raw planes for the transfer terms, independent of which
                # inputs the model itself consumes
                if 'psi' not in b or 'reg' not in b:
                    raise SystemExit(
                        '--transfer-beta needs psi + region planes: enable '
                        'model.use_psi_input and model.use_region_input')
                ps_full = b['psi'].to(device)
                rg_full = b['reg'].to(device)
            if args.input_noise_std > 0.0:
                # S4a: perturb only what drifts in rollout -- the state-
                # derived planes. x = [om*, u*, v*, sdf*]: sdf (geometry)
                # stays clean. Per-crop amplitude ~U(0, std) so one model
                # covers the whole drift trajectory. Targets stay clean.
                # sigma_loc is unaffected by design (it reads sdf/region
                # only -- neither is noised).
                amp = args.input_noise_std * torch.rand(
                    (x.shape[0],), device=device)

                def _nz(t):
                    a = amp.view([-1] + [1] * (t.dim() - 1))
                    return t + a * torch.randn_like(t)
                x = x.clone()
                x[:, :3] = _nz(x[:, :3])
                if lp is not None:
                    # lap is RAW non-negative |lap(om)|*D^3/U here; the
                    # model compresses it via log1p(lap/lap_scale) inside
                    # features_in. Additive noise in raw units would be
                    # wrong-scaled AND could push log1p below -1 (NaN).
                    # Perturb in the COMPRESSED domain the model actually
                    # sees and map back: expm1 > -1 keeps the domain safe
                    # and the noise is unit-scale in channel space.
                    ls_ = model.lap_scale
                    lp = ls_ * torch.expm1(_nz(torch.log1p(lp / ls_)))
                ps = _nz(ps) if ps is not None else None
            yhat_std = model(x, zeta, zd, lp, ps, rg)
            sig = model.sigma_loc(x, rg, sc)
            yst = y / sig
            r = (yhat_std - yst)[mask]
            if r.numel() == 0:
                continue
            if args.amp_weight_alpha > 0.0:
                w = args.amp_weight_eps + yst[mask].abs() ** args.amp_weight_alpha
                loss = (w * r * r).sum() / w.sum()
            else:
                loss = (r * r).mean()
            if args.enscon_beta > 0.0:
                # per-crop global SGS enstrophy transfer <om* Pi*> over valid
                # pixels; frozen physics target (Guan et al. 2022 EnsCon)
                mk = mask.float()
                npx = mk.sum(dim=(1, 2)).clamp_min(1.0)
                that = (x[:, 0] * yhat_std * sig * mk).sum(dim=(1, 2)) / npx
                ttru = (x[:, 0] * y * mk).sum(dim=(1, 2)) / npx
                ens = ((that - ttru) ** 2).mean()
                loss = (1.0 - args.enscon_beta) * loss + args.enscon_beta * ens
                ens_log.append(float(ens))
            if args.transfer_beta > 0.0:
                # Regional one-sided transfer matching (see --transfer-beta
                # help). Batch-pooled per (region, quantity, sign): pooling
                # across the batch stabilizes small-region (body) statistics;
                # regions absent from this batch's crops are skipped.
                yhat = yhat_std * sig
                mk = mask.float()
                omf = x[:, 0]
                terms = []
                for rid in (0, 1, 2):
                    m = mk * (rg_full == rid).float()
                    npx = m.sum()
                    if float(npx) < 1.0:
                        continue
                    for qp, qt in ((omf * yhat, omf * y),
                                   (-ps_full * yhat, -ps_full * y)):
                        pp = (torch.relu(qp) * m).sum() / npx
                        pn = (torch.relu(-qp) * m).sum() / npx
                        tp = (torch.relu(qt) * m).sum() / npx
                        tn = (torch.relu(-qt) * m).sum() / npx
                        terms.append(((pp - tp).abs() + (pn - tn).abs())
                                     / (tp + tn + 1e-12))
                if terms:
                    trf = torch.stack(terms).mean()
                    loss = (1.0 - args.transfer_beta) * loss \
                        + args.transfer_beta * trf
                    trf_log.append(float(trf))
            if anchor is not None:
                # METHOD 1: anchored term ON TOP of whatever data loss the
                # flags above assembled; the val metric / best.pt selection
                # stay unweighted (amp-weight precedent) so members remain
                # comparable.
                a_t = anchor.term(model)
                loss = loss + a_t
                anc_log.append(float(a_t.detach()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss))
        lr_used = opt.param_groups[0]['lr']   # lr THIS epoch trained with
        sched.step()

        vm = evaluate(model, val_ds, device, bc, eval_split_D)
        tr = float(np.mean(losses)) if losses else float('nan')
        dg, bnorm = model.film_norms()
        for k, v in (('train_loss', tr), ('val_loss', vm['val_loss']),
                     ('val_rmse', vm['rmse_all']), ('val_r2', vm['r2_all']),
                     ('r2_near', vm['r2_near']), ('r2_far', vm['r2_far']),
                     ('rmse_near', vm['rmse_near']), ('rmse_far', vm['rmse_far']),
                     ('film_dgamma', dg), ('film_beta', bnorm),
                     ('lr', lr_used)):
            hist[k].append(v)

        # monitor_piff grammar (see module docstring for the slot mapping)
        print(f"[ep {ep:03d}] loss {tr:.4e}  val NLL {vm['val_loss']:.4e} "
              f"RMSE {vm['rmse_all']:.4e} R2 {vm['r2_all']:.4f} "
              f"sigma 0.000e+00  zeta_ls {dg:.3f}  "
              f"r2near {vm['r2_near']:.4f} r2far {vm['r2_far']:.4f} "
              f"rmse_near {vm['rmse_near']:.3e} rmse_far {vm['rmse_far']:.3e} "
              f"film |dg|={dg:.3e} |b|={bnorm:.3e}"
              + (f"  ens {np.mean(ens_log):.3e}" if ens_log else "")
              + (f"  trf {np.mean(trf_log):.3e}" if trf_log else "")
              + (f"  anc {np.mean(anc_log):.3e}" if anc_log else "")
              + f"  ({time.time() - t0:.0f}s)",
              flush=True)

        # HARD NaN GUARD (Sanaa mandate 2026-07-19): in-process, unforgettable
        ep_bad = not (np.isfinite(tr) and np.isfinite(vm['val_loss']))
        if ep_bad and nan_streak >= 1:
            (outdir / 'NAN_ABORT.txt').write_text(
                f"epoch {ep}: train_loss={tr} val_loss={vm['val_loss']}\n"
                f"STOP>CHECK>FIX>RESUBMIT: diagnose the first non-finite "
                f"statistic before resubmission.\n")
            torch.save({'model': model.state_dict(), 'conf': conf,
                        'epoch': ep, 'nan_abort': True},
                       outdir / 'last_nan_abort.pt')
            print(f"[NAN-ABORT] two consecutive non-finite epochs (ep {ep}); "
                  f"exiting 9", flush=True)
            sys.exit(9)
        nan_streak = 1 if ep_bad else 0

        # METHOD 2: collect AFTER the epoch's optimizer steps (one snapshot
        # per epoch over the tail of the schedule, Maddox et al. cadence)
        if swag is not None and ep >= swag_start:
            swag.collect(model)
            torch.save({'swag': swag.state_dict(),
                        'model': model.state_dict(), 'conf': conf,
                        'seed': seed, 'epoch': ep,
                        'swag_start': swag_start,
                        'rank': int(args.swag_rank),
                        'recorded_constants': consts},
                       outdir / 'swag.pt')

        state = {'model': model.state_dict(), 'conf': conf, 'seed': seed,
                 'epoch': ep, 'val': vm, 'lr': lr, 'weight_decay': wd,
                 'recorded_constants': consts}
        if anchor is not None:
            state['anchor'] = anchor.state()
        if resume_capable:
            state.update({'opt': opt.state_dict(),
                          'sched': sched.state_dict(), 'hist': hist,
                          'best_val': float(min(best_val, vm['val_loss'])),
                          'ep_next': ep + 1,
                          'swag': (swag.state_dict()
                                   if swag is not None else None)})
        torch.save(state, outdir / 'last.pt')
        # Epoch-tagged snapshot: the SAME `state` object, so a snapshot and
        # last.pt are byte-identical payloads differing only in filename.
        # `ep` is the GLOBAL epoch (range(ep_start, epochs) with ep_start =
        # rck['ep_next']), hence tags are unique across --resume segments and
        # state['epoch'] == the NNNN in the name -- the key train_gp_residual
        # uses for its duplicate-state guard.
        if save_every and (ep + 1) % save_every == 0:
            torch.save(state, snapdir / f'ep{ep:04d}.pt')
        if vm['val_loss'] < best_val:
            best_val = vm['val_loss']
            torch.save(state, outdir / 'best.pt')
        np.savez(outdir / 'metrics.npz', seed=seed,
                 **{k: np.array(v) for k, v in hist.items()})

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    panels = [('train_loss', 'train loss (standardized MSE)'),
              ('val_loss', 'val loss (standardized MSE)'),
              ('val_r2', 'val R2 (physical, all)'),
              ('r2_near', 'val R2 near (sdf<=%.2fD)' % eval_split_D),
              ('r2_far', 'val R2 far'),
              ('film_dgamma', 'FiLM |dgamma| (conditioning activity)')]
    for ax, (k, ttl) in zip(axs.ravel(), panels):
        ax.plot(hist[k]); ax.set_title(ttl); ax.set_xlabel('epoch'); ax.grid(alpha=0.3)
    fig.suptitle(f"{args.run_name}  lr={lr:g} wd={wd:g} seed={seed}  "
                 f"best val loss={best_val:.4e}")
    fig.tight_layout()
    fig.savefig(outdir / 'curves.png', dpi=130)
    plt.close(fig)

    final = {'best_val_loss': float(best_val), 'epochs': epochs, 'seed': seed,
             'last': {k: hist[k][-1] for k in hist if hist[k]}}
    with open(outdir / 'final.yaml', 'w') as f:
        yaml.safe_dump(final, f, sort_keys=False)
    print(f"[train] done; best val loss {best_val:.4e}; artifacts in {outdir}")


if __name__ == '__main__':
    main()
