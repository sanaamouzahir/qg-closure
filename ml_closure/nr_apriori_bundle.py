"""nr_apriori_bundle.py -- emit the protocol-3.1 A-PRIORI bundle.

WHY THIS EXISTS.  Figures A1-A6 of the paper suite are A PRIORI: they compare
a closure's prediction against the true sub-grid forcing WITH BOTH EVALUATED
ON THE SAME STATE.  They therefore do not need, and must not use, a rollout
arm's recorded closure field: a rollout arm's state has drifted, so the same
arithmetic on it answers a different question, and (on the shipped rig) the
model-side slot holds the scheme residual anyway.

WHAT IT PRODUCES.  One `.npz` per case holding time-mean maps, shell
transfers and scatter pairs for two tags:

    truth : the sub-grid forcing target the training loss itself saw,
            taken from the TRAINING PIPELINE's own code path
            (`dataset_piff.RunData.full_frame` -> the same `y`).  Nothing is
            rebuilt from the product npz (L004).
    nn    : `model.predict_physical(...)` on the SAME frame's inputs, i.e.
            the deployed checkpoint applied to TRUTH states.

CONVENTIONS, each one deliberate and stated in the emitted metadata:

  * POPULATION (CONVENTIONS section 2 / L001) = the member's TRAINING VALID
    MASK, `RunData.valid`.  It is the population for truth, prediction,
    numerators and denominators alike.  Spectral quantities are valid-zeroed
    BEFORE the transform (L013); no full-frame transform is taken anywhere.
  * NO k<5 CUT.  `data.target_lowk_boxcut` is forced to 0 here.  The box cut
    belongs to the training target pipeline and to the deployed injection
    chain; a MEASUREMENT that applies it would be scoring the model against a
    filtered copy of the truth rather than against the truth.  Forcing the
    key to 0 takes the loader's bit-exact legacy path -- it is the same code,
    with the cut switched off, not a re-implementation.
  * UNITS.  The pipeline hands back NON-DIMENSIONAL Pi* = Pi D_p^2/U(t)^2 with
    D_p = RunData.D (the manifest's rule diameter) and U(t) = U_snap[frame].
    Everything here is stored DIMENSIONAL, obtained by multiplying by exactly
    those two constants read from the producer (L002: the fitted constant
    defines the units of whatever inverts it -- so the inverse uses the same
    constant, never a re-derived one).  The figure layer then applies the ONE
    ruled non-dimensionalisation with D from the coarse chi_obs.  This keeps
    A1-A6 in the same units as the rest of the figure set instead of mixing
    two diameters inside one folder.
  * GEOMETRY is the rollout rig's own: `nr_common.valid_mask_from_chi` on the
    member's coarse chi_obs / chi_sponge gives (valid_rig, x_c, D).  D there
    is the equivalent diameter of the coarse obstacle mask -- the diameter
    every other figure in the set already uses -- and it is emitted beside
    the pipeline's D_p so no consumer has to guess which is which.
  * STATIONS default to the [KPC24] set x/D = 1.06, 1.54, 2.02 (descended
    from Parnaudeau et al. 2008), kept for citability.
  * TIME.  Profiles are frame means over the HELD-OUT val frames; the window
    and the frame count are recorded and the figure states them.

Usage (ORCD, CPU partition is enough):

    python nr_apriori_bundle.py \
        --ckpt runs_piff/nr_fpc_v4/best.pt \
        --member FPC-const --case FPC-const \
        --out apriori_bundles/apriori_FPC-const.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dataset_piff import build_runs, split_frames
from model_cnn import PiffCNN
import metrics as M
import nr_common as NC

KPC24_STATIONS = (1.06, 1.54, 2.02)

# The tags this bundle carries. 'nn' is the paper's LES-GPNN slot -- the
# label is NEVER left to a default (pp_style.LABELS['raw'] resolves to the
# single-model display label, which is a different arm entirely).
TAGS = ('truth', 'nn')

MAP_KEYS = ('s_om', 's_u', 's_v', 's_Pi', 's_Pi2', 's_Pi_pos', 's_Pi_neg',
            's_PiZ', 's_PiE', 's_epsZ_pos', 's_epsZ_neg')
SHELL_KEYS = ('s_Zk', 's_TZ', 's_TE')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''):
            h.update(c)
    return h.hexdigest()


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    conf = ck['conf']
    model = PiffCNN(conf).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, conf, ck


@torch.no_grad()
def predict_frame(model, r, fi, device):
    """Prediction and truth for ONE full frame, both in the pipeline's
    non-dimensional Pi* units, plus the frame's omega* and psi*."""
    x, y, m, zeta, zdot, g, lap, psi, reg, sigc = r.full_frame(fi)
    xb = x[None].to(device)
    yhat = model.predict_physical(
        xb, zeta[None].to(device),
        zdot[None].to(device) if model.use_zeta_dot else None,
        lap[None].to(device) if (lap is not None and model.use_lap_input)
        else None,
        psi[None].to(device) if psi is not None else None,
        reg[None].to(device) if reg is not None else None,
        sigc[None].to(device) if sigc is not None else None)[0]
    return (yhat.double(), y.double().to(device), m.to(device),
            x[0].double().to(device),
            None if psi is None else psi.double().to(device))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--member', required=True,
                    help='member whose held-out frames the bundle is built '
                         'from; must be one of the checkpoint conf runs')
    ap.add_argument('--case', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--max-frames', type=int, default=0,
                    help='0 = every held-out val frame of the member')
    ap.add_argument('--stations', default='',
                    help='comma separated x/D; default = the [KPC24] set')
    ap.add_argument('--run-dir', default='',
                    help='OOD-member case (2026-08-11, M-round): evaluate '
                         'the FAMILY checkpoint on this run directory even '
                         'though it is not in the checkpoint conf\'s runs '
                         'list. Same construction as pull_fdns_masks / the '
                         'deployed ClosureForcing arm: the bundle becomes '
                         'that model\'s own a-priori measurement on the '
                         'member (CONVENTIONS 2 row 1). --member must equal '
                         'the directory basename. Frames still come from '
                         'split_frames(.., "val", conf), i.e. the conf\'s '
                         'held-out time window on THIS member\'s record.')
    ap.add_argument('--n-scatter', type=int, default=6000,
                    help='pixels per frame in the 1:1 scatter subsample')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    dev = args.device
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stations = ([float(s) for s in args.stations.replace(' ', '').split(',')
                 if s] or list(KPC24_STATIONS))

    model, conf, ck = load_model(args.ckpt, dev)

    # ---- the two deliberate conf overrides, both stated in the metadata ----
    conf = json.loads(json.dumps(conf))          # deep copy, never mutate ck
    boxcut_trained_with = float(conf['data'].get('target_lowk_boxcut', 0) or 0)
    conf['data']['target_lowk_boxcut'] = 0.0     # NO k<5 cut in a measurement
    allruns = list(conf['data']['runs'])
    if args.run_dir:
        # OOD member under its FAMILY checkpoint (see --run-dir help).
        if Path(args.run_dir).name != args.member:
            raise SystemExit(f'--run-dir basename {Path(args.run_dir).name!r}'
                             f' != --member {args.member!r}')
        if any(Path(str(p)).name == args.member for p in allruns):
            raise SystemExit(f'{args.member!r} IS in the checkpoint conf '
                             f'runs -- drop --run-dir and use the conf path')
        keep = [args.run_dir]
    else:
        keep = [p for p in allruns if Path(str(p)).name == args.member]
        if not keep:
            raise SystemExit(f'--member {args.member!r} is not one of the '
                             f'checkpoint conf runs: '
                             f'{[Path(str(p)).name for p in allruns]}')
    conf['data']['runs'] = keep

    runs = build_runs(conf)
    r = runs[0]
    frames = [f for a, f in split_frames(runs, 'val', conf) if a == 0]
    if args.max_frames > 0:
        frames = frames[:args.max_frames]
    if not frames:
        raise SystemExit(f'{args.member}: no held-out val frame')

    N = int(r.Ny)
    L_dom = float(r.Lx)
    D_pipeline = float(r.D)

    # ---- geometry: the ROLLOUT RIG's own function on the coarse masks -----
    valid_rig, x_c, D_chi = NC.valid_mask_from_chi(
        np.asarray(r.chi_obs, dtype=np.float64),
        np.asarray(r.chi_sponge, dtype=np.float64), L_dom)
    yy = np.mgrid[0:N, 0:N][0]
    y_c = float(yy[np.asarray(r.chi_obs) > 0.5].mean()) * (L_dom / N)

    # ---- rings: the rig's rfft2 half-spectrum convention, replicated -----
    iy = np.fft.fftfreq(N) * N
    ix = np.fft.rfftfreq(N) * N
    km = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    kint = torch.from_numpy(np.rint(km).astype(np.int64)).to(dev)
    nk = int(kint.max()) + 1
    w2 = np.ones((N, N // 2 + 1))
    w2[:, 1:] = 2.0
    w2[:, -1] = 1.0
    w2_t = torch.from_numpy(w2).to(dev)
    kflat = kint.reshape(-1)

    def shellsum(x2d):
        return torch.bincount(kflat, (x2d * w2_t).reshape(-1),
                              minlength=nk)[:nk].cpu().numpy()

    valid = np.asarray(r.valid, dtype=bool)             # TRAINING valid mask
    vmask_t = torch.from_numpy(valid.astype(np.float64)).to(dev)
    valid_t = torch.from_numpy(valid).to(dev)
    region = np.asarray(r.region, dtype=np.int8) if getattr(r, 'region', None) \
        is not None else np.zeros((N, N), dtype=np.int8)

    A = {f'{t}_{k}': np.zeros((N, N)) for t in TAGS for k in MAP_KEYS}
    A.update({f'{t}_{k}': np.zeros(nk) for t in TAGS for k in SHELL_KEYS})

    # fixed-index scatter subsample: chosen ONCE from the valid population
    rng = np.random.default_rng(args.seed)
    vflat = np.flatnonzero(valid.ravel())
    n_sub = int(min(args.n_scatter, vflat.size))
    sub_idx = np.sort(rng.choice(vflat, size=n_sub, replace=False))
    sub_region = region.ravel()[sub_idx]
    sub_true, sub_pred = [], []

    per_frame = []
    times = []
    for fi in frames:
        yhat, y, m, om_s, psi_s = predict_frame(model, r, fi, dev)
        U = float(r.U_snap[fi])
        # --- exact inverse of the pipeline's own non-dimensionalisation ---
        f_pi = U * U / (D_pipeline * D_pipeline)
        Pi_t = y * f_pi
        Pi_p = yhat * f_pi
        om = om_s * (U / D_pipeline)
        psi = None if psi_s is None else psi_s * (U * D_pipeline)

        c, rel = M.corr_rel(yhat, y, valid_t)
        rec = {'frame': int(fi), 't': float(r.times[fi]), 'U': U,
               'corr': float(c), 'rel': float(rel),
               'rms_true': float(y[valid_t].pow(2).mean().sqrt()),
               'rms_pred': float(yhat[valid_t].pow(2).mean().sqrt())}
        for rid in (0, 1, 2):
            vm = valid_t & (torch.from_numpy(region).to(dev) == rid)
            if int(vm.sum()) >= 16:
                ck_, rl_ = M.corr_rel(yhat, y, vm)
                rec[f'corr_r{rid}'] = float(ck_)
            else:
                rec[f'corr_r{rid}'] = float('nan')
        per_frame.append(rec)
        times.append(float(r.times[fi]))

        for tag, Pi in (('truth', Pi_t), ('nn', Pi_p)):
            A[f'{tag}_s_om'] += om.cpu().numpy()
            A[f'{tag}_s_Pi'] += Pi.cpu().numpy()
            A[f'{tag}_s_Pi2'] += (Pi ** 2).cpu().numpy()
            A[f'{tag}_s_Pi_pos'] += Pi.clamp(min=0).cpu().numpy()
            A[f'{tag}_s_Pi_neg'] += Pi.clamp(max=0).cpu().numpy()
            A[f'{tag}_s_PiZ'] += (om * Pi).cpu().numpy()
            if psi is not None:
                A[f'{tag}_s_PiE'] += (-psi * Pi).cpu().numpy()
            eps = -om * Pi
            A[f'{tag}_s_epsZ_pos'] += eps.clamp(min=0).cpu().numpy()
            A[f'{tag}_s_epsZ_neg'] += eps.clamp(max=0).cpu().numpy()
            # spectral: valid-zeroed BEFORE the transform (L013), never
            # full-frame (CONVENTIONS section 2)
            omh = torch.fft.rfft2(om * vmask_t, norm='forward')
            pih = torch.fft.rfft2(Pi * vmask_t, norm='forward')
            A[f'{tag}_s_Zk'] += shellsum(omh.abs() ** 2)
            A[f'{tag}_s_TZ'] += shellsum(torch.real(torch.conj(omh) * pih))
            if psi is not None:
                psh = torch.fft.rfft2(psi * vmask_t, norm='forward')
                A[f'{tag}_s_TE'] += shellsum(
                    -torch.real(torch.conj(psh) * pih))
        sub_true.append(Pi_t.cpu().numpy().ravel()[sub_idx])
        sub_pred.append(Pi_p.cpu().numpy().ravel()[sub_idx])
        print(f'[bundle] {args.member} frame {fi} t={r.times[fi]:.3f} '
              f'corr={rec["corr"]:.4f} rel={rec["rel"]:.4f}', flush=True)

    nf = len(frames)
    for k in list(A):
        A[k] = A[k] / nf

    # velocity mean (dimensional, TOTAL -- the product stores ubar/vbar, not
    # the rotational part; recorded so the figure layer never has to guess)
    su = np.zeros((N, N))
    sv = np.zeros((N, N))
    for fi in frames:
        su += np.asarray(r.u[fi], dtype=np.float64)
        sv += np.asarray(r.v[fi], dtype=np.float64)
    for t in TAGS:
        A[f'{t}_s_u'] = su / nf
        A[f'{t}_s_v'] = sv / nf

    st = np.asarray(sub_true, dtype=np.float64)
    sp = np.asarray(sub_pred, dtype=np.float64)

    def corr(a, b):
        a, b = np.ravel(a), np.ravel(b)
        g = np.isfinite(a) & np.isfinite(b)
        a, b = a[g], b[g]
        if a.size < 3 or a.std() < 1e-300 or b.std() < 1e-300:
            return float('nan')
        return float(np.corrcoef(a, b)[0, 1])

    rho = {'all': corr(st, sp)}
    for rid in (0, 1, 2):
        sel = sub_region == rid
        rho[str(rid)] = (corr(st[:, sel], sp[:, sel]) if sel.sum() > 2
                         else float('nan'))

    U_series = np.asarray([r.U_snap[fi] for fi in frames], dtype=np.float64)
    meta = dict(
        case=args.case or args.member,
        member_name=args.member,
        member_path=str(r.run_dir),
        product=str(getattr(r, 'variant', '')),
        ckpt=str(args.ckpt), ckpt_sha256=sha256(args.ckpt),
        epoch=ck.get('epoch'),
        metric_version=M.METRIC_VERSION,
        n_frames=nf, t_window=[float(min(times)), float(max(times))],
        times=times,
        stations=stations, seed=args.seed, n_scatter=int(n_sub),
        L_dom=L_dom, Nc=N,
        dx=L_dom / N, dy=L_dom / N,
        x_c=float(x_c), y_c=float(y_c),
        D=float(D_chi), D_pipeline=D_pipeline,
        U_mean=float(U_series.mean()),
        U_min=float(U_series.min()), U_max=float(U_series.max()),
        region_bounds=[float(v) for v in r.region_bounds],
        u_rotational=False,
        boxcut_trained_with=boxcut_trained_with,
        boxcut_applied_here=0.0,
        # empty string = the member is in the checkpoint's own conf runs;
        # a path = the OOD-member case (family checkpoint evaluated on a
        # member outside its training set -- --run-dir help text).
        ood_run_dir_override=str(args.run_dir or ''),
        rho=rho,
        per_frame=per_frame,
        units=('every field in this bundle is DIMENSIONAL. The pipeline '
               'target is Pi* = Pi D_p^2/U(t)^2 with D_p = RunData.D and '
               'U(t) = U_snap[frame]; both constants are read back from the '
               'producer, so multiplying by U(t)^2/D_p^2 undoes them '
               'precisely (L002). The figure layer applies the one '
               'ruled non-dimensionalisation, with D taken from the coarse '
               'chi_obs.'),
        population=('TRAINING VALID MASK of the member (obstacle interior, '
                    'sponge and the upstream cut excluded): '
                    f'{int(valid.sum())} of {valid.size} px '
                    f'({100 * valid.mean():.1f}%); {nf} held-out val frames. '
                    'Applied identically to truth, prediction, numerators '
                    'and denominators; spectral quantities valid-zeroed '
                    'before the transform (L013), never full-frame.'),
        pairing=('truth = the target the loss itself trained on, read '
                 'through the training pipeline\'s own code path '
                 '(dataset_piff.RunData.full_frame -> y), NOT rebuilt from '
                 'the product (L004); prediction = '
                 'model.predict_physical(...) on the SAME frame\'s inputs. '
                 'Both are evaluated on the SAME (truth) state -- that is '
                 'what makes this an a-priori measurement, and why no '
                 'rollout trajectory takes part in it.'),
        kcut_note=('NO low-k cut is applied to either side here. The '
                   f'|kx|,|ky| < {boxcut_trained_with:g} box cut belongs to '
                   'the training target pipeline and to the deployed '
                   'injection chain; applying it inside a measurement '
                   'would score the model against a filtered copy of the '
                   'truth. data.target_lowk_boxcut is forced to 0, which '
                   'is the loader\'s unmodified legacy path.'),
        geometry_note=('x_c and D come from nr_common.valid_mask_from_chi '
                       'on this member\'s COARSE chi_obs -- the same '
                       'function, and therefore the same numbers, the '
                       'rollout rig records in meta["geometry"]. '
                       'D_pipeline is the manifest rule diameter the '
                       'training nondimensionalisation used and is kept '
                       'only so the unit inversion above is reproducible.'),
        rig_valid_equals_training_valid=bool(np.array_equal(valid_rig, valid)),
        n_valid_training=int(valid.sum()),
        n_valid_rig=int(valid_rig.sum()),
    )

    np.savez_compressed(
        out,
        meta=json.dumps(meta),
        valid=valid, valid_rig=valid_rig, region_map=region,
        k_idx=np.arange(nk),
        k_phys=2.0 * np.pi * np.arange(nk) / L_dom,
        sub_true=st, sub_pred=sp, sub_region=sub_region, sub_idx=sub_idx,
        **{k: v for k, v in A.items()})
    print(f'[bundle] wrote {out}  ({nf} frames, rho_all={rho["all"]:.4f})',
          flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
