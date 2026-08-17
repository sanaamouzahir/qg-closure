"""
Input-space OOD density gate (UQ replacement METHOD 3) -- fit + score CLI.

fit:
    python ood_gate.py fit --config conf_piff_nr_fpc_v4_ens.yaml \
        --out gates/fpc_gate.npz [--window-frames 4] [--kmax 8] \
        [--alpha 0.05] [--with-pi] [--seed 0]
  * FIT population: every training member's TRAIN time-window frames
    (split_frames 'train' -- the same frames the CNN trained on).
  * CALIBRATION population: the VAL time-window frames -- held-out
    IN-DISTRIBUTION windows the density never saw (disjoint by time,
    rule 7). Conformal threshold on their OOD scores s_i = -log p(s):
        thr = the ceil((n+1)(1-alpha))/n empirical quantile
    so P(score_new > thr) <= alpha for exchangeable ID windows
    (split-conformal guarantee; finite-sample, distribution-free).
  * features standardized by the FIT population mean/std (stored); a
    zero-variance axis (e.g. zeta on a constant-inflow-only pool) gets
    scale 1 and is EXCLUDED from the density (recorded in kept_axes) --
    dividing a novel member's offset by a degenerate scale is the
    ridge-floor artifact of UQ_PLAN_OOD R4, not a measurement.

score:
    python ood_gate.py score --gate gates/fpc_gate.npz \
        --run-dir <member_dir> [...] [--t-lo T --t-hi T] --out scores_fpc
    python ood_gate.py score --gate gates/fpc_gate.npz \
        --npz <fields.npz> --omega-key omega --u-key u --v-key v \
        --times-key times --u-of-t <U_of_t.npz> \
        --geometry-from <member_dir> --out scores_roll
  * run-dir mode: full production loader (RunData) -- training products
    and any manifested member dir.
  * npz mode: generic field archive (e.g. rollout snapshots) + static
    geometry/valid-mask/schedules borrowed from a manifested member dir
    of the SAME member (stated in the output).
  Emits per-window CSV: t_lo, t_hi, score, flag (score > thr), every
  feature value; plus an npz with the raw arrays.

The gate artifact (npz) carries: GMM arrays, scaler, kept axes, feature
names, threshold + alpha + calibration scores, the conf (yaml string),
with_pi, and the population statements -- self-describing (L001).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from ctx_features import fit_axis_scaler, apply_axis_scaler
from dataset_piff import (load_conf, build_runs, split_frames, RunData, _f)
from ood_gmm import GMM, fit_bic
from ood_summaries import feature_names, window_summaries, frame_summary

POP_FIT = ("fit: all training members' TRAIN time-window frames "
           "(split_frames 'train'); pixels per feature: see "
           "ood_summaries.py docstring")
POP_CAL = ("conformal calibration: VAL time-window frames -- held-out "
           "in-distribution windows, disjoint by TIME (rule 7)")


def _windows_for_split(runs, split, conf, wf, with_pi):
    X, meta = [], []
    per_run = {}
    for ri, fi in split_frames(runs, split, conf):
        per_run.setdefault(ri, []).append(fi)
    for ri, fis in per_run.items():
        Xi, mi = window_summaries(runs[ri], sorted(fis), conf,
                                  window_frames=wf, with_pi=with_pi)
        X.append(Xi)
        meta += mi
    return np.concatenate(X, axis=0), meta


def cmd_fit(args):
    conf = load_conf(args.config)
    runs = build_runs(conf)
    names = feature_names(args.with_pi)
    Xtr, mtr = _windows_for_split(runs, 'train', conf, args.window_frames,
                                  args.with_pi)
    Xca, mca = _windows_for_split(runs, 'val', conf, args.window_frames,
                                  args.with_pi)
    print(f"[ood-fit] fit windows {Xtr.shape[0]} x {Xtr.shape[1]} features; "
          f"calibration windows {Xca.shape[0]}", flush=True)

    # standardization + R4 zero-variance rule: the SHARED production
    # implementation (ctx_features.fit_axis_scaler) -- the hybrid residual
    # GP's context block uses the same functions, one rule for both.
    scaler = fit_axis_scaler(Xtr)
    mu, sd_safe, kept = scaler['mu'], scaler['sd'], scaler['kept']
    dropped = [names[i] for i in np.flatnonzero(~kept)]
    if dropped:
        print(f"[ood-fit] ZERO-VARIANCE axes excluded from the density "
              f"(R4 ridge-floor rule): {dropped}", flush=True)
    Ztr = apply_axis_scaler(Xtr, scaler)
    Zca = apply_axis_scaler(Xca, scaler)

    gmm, table = fit_bic(Ztr, kmax=args.kmax, seed=args.seed)
    print("[ood-fit] BIC table: " + '; '.join(
        f"k={r['k']} bic={r['bic']:.1f}" for r in table), flush=True)
    print(f"[ood-fit] selected k={gmm.k}", flush=True)

    s_cal = -gmm.score(Zca)                       # OOD score, higher = odder
    n = s_cal.size
    q = min(1.0, np.ceil((n + 1) * (1.0 - args.alpha)) / n)
    thr = float(np.quantile(s_cal, q, method='higher'))
    s_fit = -gmm.score(Ztr)
    print(f"[ood-fit] conformal threshold {thr:.3f} at alpha={args.alpha} "
          f"(n_cal={n}, q={q:.4f}); fit-score median "
          f"{np.median(s_fit):.3f}, cal-score median "
          f"{np.median(s_cal):.3f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out,
             **gmm.to_arrays(),
             scaler_mu=mu, scaler_sd=sd_safe,
             kept_axes=kept, feature_names=np.array(names),
             threshold=np.float64(thr), alpha=np.float64(args.alpha),
             cal_scores=s_cal, fit_scores=s_fit,
             window_frames=np.int64(args.window_frames),
             with_pi=np.bool_(args.with_pi),
             conf_yaml=yaml.safe_dump(conf, sort_keys=False),
             bic_table=json.dumps(table),
             population_fit=POP_FIT, population_cal=POP_CAL,
             members=np.array([r.name for r in runs]))
    print(f"[ood-fit] gate written: {out}")


class _NpzRun:
    """Minimal RunData-alike for score --npz mode: fields from a generic
    archive, static geometry (valid/sdf/D) + schedules borrowed from a
    manifested member dir of the same member (--geometry-from). Only the
    attributes frame_summary reads are provided."""

    def __init__(self, npz_path, geo_run, conf, keys, u_of_t):
        z = np.load(npz_path)
        self.name = f"{Path(npz_path).stem}[geom:{geo_run.name}]"
        self.omega = np.asarray(z[keys['omega']], dtype=np.float32)
        if self.omega.ndim == 2:
            self.omega = self.omega[None]
        self.u = np.asarray(z[keys['u']], dtype=np.float32) \
            if keys.get('u') else None
        self.v = np.asarray(z[keys['v']], dtype=np.float32) \
            if keys.get('v') else None
        self.times = np.asarray(z[keys['times']], dtype=np.float64) \
            if keys.get('times') else np.arange(self.omega.shape[0],
                                                dtype=np.float64)
        self.T, self.Ny, self.Nx = self.omega.shape
        for a in ('valid', 'sdf', 'D', 'dx', 'dy', 'zeta_snap'):
            setattr(self, a, getattr(geo_run, a))
        if (self.Ny, self.Nx) != geo_run.valid.shape:
            raise ValueError(f"{self.name}: grid {(self.Ny, self.Nx)} != "
                             f"geometry source {geo_run.valid.shape}")
        # schedules re-sampled AT THE ARCHIVE'S OWN TIMES from the member's
        # inlet table (linear interp -- the closure_forcing convention)
        tab = np.load(u_of_t) if u_of_t else None
        if tab is not None:
            t_tab = np.asarray(tab['t'], dtype=np.float64)
            self.U_snap = np.interp(self.times, t_tab,
                                    np.asarray(tab['U'], dtype=np.float64))
            Re = np.interp(self.times, t_tab,
                           np.asarray(tab['Re'], dtype=np.float64))
            zc = conf['zeta']
            self.zeta_snap = (Re - _f(zc['re0'])) / _f(zc['re_scale'])
            # zeta_dot: centered gradient of the interpolated Re(t)
            self.zeta_dot_snap = np.gradient(self.zeta_snap, self.times) \
                if self.times.size > 1 else np.zeros_like(self.zeta_snap)
        else:
            # borrow the geometry member's schedule sampled at nearest t
            gi = np.clip(np.searchsorted(geo_run.times, self.times), 0,
                         geo_run.times.size - 1)
            self.U_snap = geo_run.U_snap[gi]
            self.zeta_snap = geo_run.zeta_snap[gi]
            self.zeta_dot_snap = geo_run.zeta_dot_snap[gi]
        if self.u is None or self.v is None:
            raise ValueError(f"{self.name}: u/v keys required (the gate's "
                             f"velocity features are part of the fit; "
                             f"scoring without them would silently change "
                             f"the feature population)")
        self.pi = None                       # with_pi gates refuse npz mode


def _score_windows(gmm, gz, r, frames, conf, args):
    names = [str(s) for s in gz['feature_names']]
    with_pi = bool(gz['with_pi'])
    if with_pi and getattr(r, 'pi', None) is None:
        raise SystemExit('gate was fit with_pi=True but this source has '
                         'no Pi -- fit an input-only gate for rollouts')
    X, meta = window_summaries(r, frames, conf,
                               window_frames=int(gz['window_frames']),
                               with_pi=with_pi)
    kept = np.asarray(gz['kept_axes'], dtype=bool)
    Z = ((X - gz['scaler_mu']) / gz['scaler_sd'])[:, kept]
    s = -gmm.score(Z)
    thr = float(gz['threshold'])
    rows = []
    for i, m in enumerate(meta):
        rows.append({'member': m['member'], 't_lo': m['t_lo'],
                     't_hi': m['t_hi'], 'score': float(s[i]),
                     'flag_ood': bool(s[i] > thr),
                     **{names[j]: float(X[i, j]) for j in range(len(names))}})
    return rows, X, s


def cmd_score(args):
    gz = np.load(args.gate, allow_pickle=False)
    gmm = GMM.from_arrays(gz)
    conf = yaml.safe_load(str(gz['conf_yaml']))
    thr = float(gz['threshold'])
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    if args.run_dir:
        for rd in args.run_dir:
            r = RunData(rd, conf)
            lo = _f(args.t_lo) if args.t_lo is not None else r.times[0]
            hi = (_f(args.t_hi) if args.t_hi is not None
                  else r.times[-1] + 1e-9)
            frames = r.frames_in(lo, hi)
            rows, X, s = _score_windows(gmm, gz, r, frames, conf, args)
            all_rows += rows
            np.savez(outdir / f'ood_scores_{r.name}.npz', scores=s,
                     features=X, threshold=np.float64(thr),
                     rows=json.dumps(rows),
                     population='run-dir mode: RunData planes (see gate)')
    else:
        if not (args.npz and args.geometry_from):
            raise SystemExit('score needs --run-dir ... OR --npz + '
                             '--geometry-from')
        geo = RunData(args.geometry_from, conf)
        keys = {'omega': args.omega_key, 'u': args.u_key, 'v': args.v_key,
                'times': args.times_key}
        r = _NpzRun(args.npz, geo, conf, keys, args.u_of_t)
        lo = _f(args.t_lo) if args.t_lo is not None else r.times[0]
        hi = _f(args.t_hi) if args.t_hi is not None else r.times[-1] + 1e-9
        frames = np.where((r.times >= lo) & (r.times < hi))[0]
        rows, X, s = _score_windows(gmm, gz, r, frames, conf, args)
        all_rows += rows
        np.savez(outdir / f'ood_scores_{Path(args.npz).stem}.npz',
                 scores=s, features=X, threshold=np.float64(thr),
                 rows=json.dumps(rows),
                 population=(f'npz mode: fields from {args.npz}, geometry/'
                             f'valid mask/schedules from {geo.name}'))
    with open(outdir / 'ood_scores.csv', 'w') as f:
        keys_ = list(all_rows[0])
        f.write(','.join(keys_) + '\n')
        for row in all_rows:
            f.write(','.join(str(row[k]) for k in keys_) + '\n')
    n_fl = sum(r_['flag_ood'] for r_ in all_rows)
    print(f"[ood-score] {len(all_rows)} windows, {n_fl} flagged "
          f"(threshold {thr:.3f}, alpha={float(gz['alpha']):g}); "
          f"score median {np.median([r_['score'] for r_ in all_rows]):.3f}; "
          f"artifacts in {outdir}")


def main():
    ap = argparse.ArgumentParser(description="input-space OOD density gate")
    sub = ap.add_subparsers(dest='cmd', required=True)
    fp = sub.add_parser('fit')
    fp.add_argument('--config', required=True)
    fp.add_argument('--out', required=True)
    fp.add_argument('--window-frames', type=int, default=4)
    fp.add_argument('--kmax', type=int, default=8)
    fp.add_argument('--alpha', type=float, default=0.05)
    fp.add_argument('--with-pi', action='store_true')
    fp.add_argument('--seed', type=int, default=0)
    sp = sub.add_parser('score')
    sp.add_argument('--gate', required=True)
    sp.add_argument('--out', required=True)
    sp.add_argument('--run-dir', nargs='+', default=None)
    sp.add_argument('--npz', default=None)
    sp.add_argument('--geometry-from', default=None)
    sp.add_argument('--omega-key', default='omega')
    sp.add_argument('--u-key', default='u')
    sp.add_argument('--v-key', default='v')
    sp.add_argument('--times-key', default='times')
    sp.add_argument('--u-of-t', default=None)
    sp.add_argument('--t-lo', type=float, default=None)
    sp.add_argument('--t-hi', type=float, default=None)
    args = ap.parse_args()
    if args.cmd == 'fit':
        cmd_fit(args)
    else:
        cmd_score(args)


if __name__ == '__main__':
    main()
