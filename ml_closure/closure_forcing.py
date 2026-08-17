"""
ORDER R (Sanaa 2026-07-28) — closure forcing for the a-posteriori rollout.
SPATIAL closure only. The forcing is added to the solver RHS AFTER the
operator's dealias (R0 dealias rule: our ylp75+iso+lowk chain is the band
limiter; the advection term keeps its standard 2/3 dealiasing untouched) and
INSIDE the wrapped source() the AB2 cache consumes, so it rides the explicit
AB2-extrapolated group (1.5*Pi_n - 0.5*Pi_{n-1}) exactly like the nonlinear
term. Evaluated EVERY solver step (R0; no freezing/subsampling in v1).

Per-step order of operations (R0, exact):
  1. inputs from solver state: om, u, v (state.qh/uh/vh), psi (state.ph),
     |lap om| (5-point FD stencil, training parity), static sdf*/region/
     sigc planes,
     (zeta, zeta_dot) interpolated LINEARLY in t from the member manifest
     tables (printed at init);
  2. CNN forward -> standardized Pi_std;
  3. * sigma_loc(x) (frozen ckpt table, SAME interpolant as eval — one path);
  4. * U(t)^2/D^2 with the CURRENT inflow speed (linear interp, printed);
  5. FFT once -> precomputed spectral gain chain ylp75 * iso(A2) * lowk(H3)
     (three masks, one product, one transform);
  6. hand the spectral Pi_hat to the wrapped source.

Modes: nn_closure | true_closure (stored Pi(x,t) series, linear in t between
stored frames — printed) | none (runner never constructs this class).

FLAGGED DEVIATIONS (ORDER R preamble: flag, never improvise silently):
  D1. The forcing is registered by WRAPPING operator.source in the runner,
      not by adding a type to the solver tree's fc_library — the fc_library
      pathway is dealiased with the patch sum (Operator.source dealiases the
      SUM), so a library forcing cannot bypass the 2/3 mask without editing
      the shared cluster solver tree. The wrapper achieves bypass + AB2
      riding with zero solver-tree edits. manifest: dealias_bypass=true.
  D2. Pi_hat is ZEROED outside the valid mask (body interior + sponge +
      upstream reflection strip) before the FFT, in BOTH nn and true modes
      (arm comparability): the CNN is unconstrained there (loss-masked) and
      the sponge's own damping must not fight an untrained injection.
      manifest: valid_masked=true.
  D3. true_closure applies NO extra gain chain: the stored targets already
      carry the build variant's filter (gaussian_jonly_ylp75).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import geom_channels
from dataset_piff import RunData, _f
from model_cnn import PiffCNN


def build_gain_rfft(Ny, Nx, chain, lowk_k1=6.0, lowk_k2=12.0, kill_k0=True):
    """Combined spectral gain on the solver's rfft grid (Ny, Nx//2+1), mode
    units — numerically identical to eval_cnn's ylp75_taper / iso_taper /
    lowk_taper composed, precomputed once. Returns float64 ndarray."""
    ky = np.fft.fftfreq(Ny) * Ny                  # full axis
    kx = np.fft.rfftfreq(Nx) * Nx                 # half axis (rfft)
    km = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    g = np.ones((Ny, kx.size), dtype=np.float64)
    stages = [] if chain in (None, '', 'none') else chain.split('+')
    for fn in stages:
        if fn == 'ylp75':                          # ky-only, 0.70-0.80 kNyq
            lo, hi = 0.70 * (Ny // 2), 0.80 * (Ny // 2)
            a = np.abs(ky)
            gy = np.where(a <= lo, 1.0,
                          np.where(a >= hi, 0.0,
                                   0.5 * (1.0 + np.cos(np.pi * (a - lo)
                                                       / (hi - lo)))))
            g *= gy[:, None]
        elif fn == 'iso':                          # A2, radial 0.85-0.95 kNyq
            kn = min(Ny, Nx) // 2
            lo, hi = 0.85 * kn, 0.95 * kn
            g *= np.where(km <= lo, 1.0,
                          np.where(km >= hi, 0.0,
                                   0.5 * (1.0 + np.cos(np.pi * (km - lo)
                                                       / (hi - lo)))))
        elif fn == 'soldlz':                       # solver's exact alias mask
            kcut = np.sqrt(2.0) * (2.0 / 3.0) * min(Ny // 2, Nx // 2)
            g *= (km <= kcut).astype(np.float64)
        elif fn == 'lowk':                         # H3, kill k<=k1, ramp to k2
            gl = np.where(km <= lowk_k1, 0.0,
                          np.where(km >= lowk_k2, 1.0,
                                   0.5 * (1.0 - np.cos(np.pi * (km - lowk_k1)
                                                       / (lowk_k2 - lowk_k1)))))
            if not kill_k0:
                gl[0, 0] = 1.0
            g *= gl
        else:
            raise ValueError(f"unknown gain stage {fn!r}")
    return g


class ClosureForcing:
    """Callable: forcing(state) -> spectral Pi_hat (B, Ny, Nx//2+1) complex,
    in solver units, ready to add to the wrapped source. Keeps per-step
    budget scalars (A3 online) and cumulative timers (R5)."""

    def __init__(self, mode, run_dir, ckpt_path=None, device='cuda',
                 chain='ylp75+iso+lowk', lowk_k1=6.0, lowk_k2=12.0,
                 to_physical=None, to_spectral=None, gp=False,
                 y_clamp=None):
        # y_clamp (rollout agent 2026-08-06, diagnostic; default None = OFF =
        # bit-identical to every previous run): clamp the STANDARDIZED output
        # |y_std| <= y_clamp before sigma_loc is applied. This uses only the
        # frozen training statistics already in the ckpt -- it never looks at
        # truth -- so it is a legitimate deployable guard, not an oracle. It
        # exists to answer one question: is the a-posteriori failure ENTIRELY
        # the off-manifold amplitude inflation, or is the structure wrong too?
        assert mode in ('nn_closure', 'true_closure')
        self.mode = mode
        self.y_clamp = None if y_clamp is None else float(y_clamp)
        self.device = device
        self.to_physical = to_physical
        self.to_spectral = to_spectral
        self.timers = {'cnn_s': 0.0, 'filter_s': 0.0, 'calls': 0}
        self.budget = {}                      # last-step scalars, runner logs
        self.gp = None
        self.last_gp = None

        # ---- anchored-ensemble manifest support (UQ METHOD 1 eval side,
        # 2026-08-11): a .json ckpt_path is an ensemble manifest
        # (ensemble_eval.load_ensemble). self.model then presents the
        # member-MEAN prediction through the unchanged PiffCNN-shaped
        # surface; gp=True routes sigma to the K-member spread instead of
        # a GP posterior (self.ens_sigma). EVALUATE-ONLY passenger use is
        # unchanged: nothing computed here is ever injected by the probe.
        self.is_ensemble = bool(mode == 'nn_closure' and ckpt_path is not None
                                and str(ckpt_path).endswith('.json'))
        self.ens_sigma = False

        if mode == 'nn_closure' and self.is_ensemble:
            from ensemble_eval import load_ensemble
            self.model, self.conf, self.ens_info = load_ensemble(
                ckpt_path, device=device)
            if gp:
                self.ens_sigma = True
                # optional post-hoc spread calibration next to the manifest
                # (same lambda contract as the GP path; sigma-only). Absent
                # => lambda 1.0, stated loudly -- the ensemble spread is
                # reported RAW until a calibration exists (L006 applies to
                # the sigma this replaces too; calibrate before coverage
                # claims).
                cal_path = Path(ckpt_path).resolve().parent \
                    / 'calibration.npz'
                if cal_path.exists():
                    cz = np.load(cal_path, allow_pickle=True)
                    lam = float(cz['lambda_global'])
                    self.cal_path = str(cal_path)
                    src = 'calibration.npz beside the manifest'
                else:
                    lam = 1.0
                    self.cal_path = 'none'
                    src = 'UNCALIBRATED (lambda=1.0; raw member spread)'
                self.cal = {'global': lam, 'region': {},
                            'mode': f'ensemble sigma, {src}'}
                print(f"[ensemble] K={self.model.K} spread sigma; "
                      f"lambda_global={lam:.4f} ({src})", flush=True)
        elif mode == 'nn_closure':
            if ckpt_path is None:
                raise ValueError("nn_closure needs --ckpt")
            ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            self.conf = ck['conf']
            self.model = PiffCNN(self.conf).to(device)
            # gpres bundles store the frozen CNN under 'cnn'; plain CNN
            # ckpts under 'model' -- accept both (the bundle IS the
            # production artifact for the c3pNNGPres run: the GP's own
            # frozen CNN, not a separately-loaded lookalike)
            self.model.load_state_dict(ck['model'] if 'model' in ck
                                       else ck['cnn'])
            self.model.eval()
            if gp:
                # GPres mean leg (Sanaa c3pNNGPres spec 2026-08-04): reuse
                # the PRODUCTION loaders/feature path (train_gp_residual /
                # eval_residual_gp recipe, L004). Calibration touches sigma
                # ONLY -- mean injection is CNN + mu*sigma_loc.
                import gpytorch
                from train_gp_residual import (ResidualSVGP,
                                               gp_inputs_and_residual)
                self._gp_feats = gp_inputs_and_residual
                assert 'gp' in ck and 'lik' in ck, (
                    'gp=True needs a gpres bundle ckpt (gp/lik keys)')
                if ck.get('ctx') is not None:
                    raise SystemExit(
                        'hybrid-ctx gpres bundle: rollout deployment needs '
                        'an ONLINE window-summary computer for the context '
                        'block (ctx_features/ood_summaries on rollout '
                        'state -- not built yet); refusing to load the GP '
                        'without its context axes rather than mis-shape z')
                M = int(ck['n_inducing'])
                gp_dim = int(ck['gp'][
                    'variational_strategy.inducing_points'].shape[-1])
                self.gp = ResidualSVGP(torch.zeros(M, gp_dim)).to(device)
                self.gp.load_state_dict(ck['gp'])
                self.lik = gpytorch.likelihoods.GaussianLikelihood(
                    ).to(device)
                self.lik.load_state_dict(ck['lik'])
                self.gp.eval(); self.lik.eval()
                self.gp_chunk = 200000
                cal_path = Path(ckpt_path).resolve().parent \
                    / 'calibration.npz'
                assert cal_path.exists(), (
                    f'frozen calibration REQUIRED: {cal_path} missing '
                    f'(calibrate_sigma.py) -- refusing uncalibrated sigma')
                cz = np.load(cal_path, allow_pickle=True)
                self.cal = {'global': float(cz['lambda_global']),
                            'region': dict(zip(
                                [str(s) for s in cz['region_keys']],
                                [float(v) for v in cz['lambda_region']]))}
                self.cal_path = str(cal_path)
        else:
            # true mode still needs a conf for RunData plane construction;
            # ckpt optional — fall back to a run-dir-local conf is NOT
            # supported: pass the ckpt anyway (its conf defines the variant)
            ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            self.conf = ck['conf']
            self.model = None

        # Sanaa ruling 2026-07-30: ROLLOUT ALWAYS uses the dealias-corrected
        # targets Pi' = filter(J_fine) - dealias(J(omega_bar)), regardless of
        # the ckpt's conf generation (R2 fires with the v3 ckpt, whose conf
        # predates the flag — without this override the true arm would
        # silently inject the OLD Pi).
        # SCOPE FIX (rollout agent 2026-08-06): the override fires ONLY when
        # the ckpt's conf PREDATES the flag (key absent). A conf that sets
        # the flag explicitly is respected -- the v4-NR generation sets
        # dealias_correct_pi: FALSE on purpose (the coarse leg is dealiased
        # in-build since f071eb8, so the load-time correction would apply a
        # second, wrong correction and change the target the model was
        # trained on). Forcing it on unconditionally would have silently
        # swapped the truth object out from under the a-priori comparison.
        self.conf.setdefault('data', {})
        if 'dealias_correct_pi' not in self.conf['data']:
            print("[forcing] dealias_correct_pi forced ON for the rollout "
                  "(ckpt conf predates the 2026-07-30 target ruling)")
            self.conf['data']['dealias_correct_pi'] = True
        else:
            print(f"[forcing] dealias_correct_pi = "
                  f"{bool(self.conf['data']['dealias_correct_pi'])} "
                  f"(explicit in the ckpt conf -- respected)")
        self.r = RunData(run_dir, self.conf)
        r = self.r
        self.D = float(r.D)

        # static planes (device tensors, batch-broadcast at call).
        # dtype = the CHECKPOINT'S OWN parameter dtype (L002: the artifact
        # defines its precision -- the v3p-era CNN is float64; hardcoded
        # f32 casts crashed the certify frame, job 19652153)
        self.mdt = (next(self.model.parameters()).dtype
                    if self.model is not None else torch.float32)
        f32 = self.mdt
        self.sdf_star_t = torch.from_numpy(r.sdf_star).to(device, f32)
        self.valid_t = torch.from_numpy(r.valid).to(device)
        self.reg_t = (torch.from_numpy(r.region.astype(np.int64)).to(device)
                      if getattr(r, 'need_reg', False) else None)
        self.sigc_t = (torch.from_numpy(r.sigc).to(device, f32)
                       if getattr(r, 'need_reg', False) else None)
        self.blend_t = (torch.from_numpy(
            r.upstream_blend.astype(np.float32)).to(device)
            if r.upstream_blend is not None else None)
        # wall-gate parity (review F2): if the ckpt was trained with the
        # wallv2 gate, the dataset's lap channel was exp(-max(sdf,0)/D)-gated
        # BEFORE scaling — replicate exactly, or the near-body lap input is
        # out-of-distribution precisely where |lap| peaks.
        self.wall_t = None
        if bool(self.conf.get('model', {}).get('use_wall_gate', False)):
            self.wall_t = torch.from_numpy(
                np.exp(-np.maximum(r.sdf, 0.0) / r.D)
            ).to(device, self.mdt)

        # geometry-derived channels (one-model-for-all-geometries, Sanaa
        # design 2026-08-11): RunData built r.geom from the SAME builder
        # module training uses (geom_channels.py — parity by code reuse,
        # L004). Static planes, appended to x in _build_inputs at channels
        # 4..8, exactly the dataset crop() order.
        self.geom_t = None
        if getattr(r, 'need_geom', False):
            # L008 cross-boundary startup assert: one side is the STORED
            # training-cache artifact loaded from disk, the other a fresh
            # rebuild from this rollout side's chi/sdf via the builder —
            # recompute-vs-stored, NOT f(x)==f(x) (RunData's in-memory
            # r.geom is deliberately not one of the operands).
            vtag_ = f'_{r.variant}' if r.variant else ''
            gcache = r.run_dir / f'GEOM_s{r.scale}{vtag_}.npz'
            stored = np.load(gcache)['geom']
            rebuilt = geom_channels.build_geom_channels(
                r.sdf, r.chi_obs, r.chi_sponge, r.dx, r.dy, r.D,
                _f(self.conf['data']['sdf_clip_D']), r.geom_kappa_clip)
            gdiff = float(np.max(np.abs(stored.astype(np.float64)
                                        - rebuilt.astype(np.float64))))
            if not (np.isfinite(gdiff) and gdiff <= 1.0e-6):
                raise SystemExit(
                    f"GEOM PARITY FAILED: stored {gcache.name} vs rollout "
                    f"rebuild max|diff|={gdiff:.3e} (> 1e-6) — the training "
                    f"cache and this session's geometry inputs disagree; "
                    f"refusing to inject on mismatched channels")
            print(f"[geom] parity check: stored {gcache.name} vs rebuild "
                  f"max|diff| = {gdiff:.3e} (5 planes, f32) — PASS",
                  flush=True)
            if self.model is not None:
                self.geom_t = torch.from_numpy(r.geom).to(device, self.mdt)

        # schedules: LINEAR interpolation in t of the manifest tables
        # (R1: state the interpolation used)
        self.times = r.times.astype(np.float64)
        self.U_tab = np.asarray([_f(v) for v in r.U_snap], dtype=np.float64) \
            if not isinstance(r.U_snap, np.ndarray) else r.U_snap.astype(np.float64)
        self.zeta_tab = r.zeta_snap.astype(np.float64)
        self.zdot_tab = r.zeta_dot_snap.astype(np.float64)
        print(f"[forcing] schedules U(t), zeta(t), zeta_dot(t): LINEAR "
              f"interpolation of the manifest tables "
              f"({self.times[0]:.2f} <= t <= {self.times[-1]:.2f}, "
              f"{self.times.size} nodes)")
        if mode == 'true_closure':
            print("[forcing] true_closure: stored Pi(x,t) series "
                  f"({self.conf['data'].get('variant')}), LINEAR interpolation "
                  "in t between bracketing stored frames; no extra gain chain "
                  "(build-variant filter already in the targets) [D3]")

        # frozen-calibration lambda map (sigma-only; eval_residual_gp
        # recipe: near/far by sdf split, wake override) -- built once
        self.lam_t = None
        if self.gp is not None or self.ens_sigma:
            dc_ = self.conf['data']
            split_D = _f(dc_.get('eval_split_D', 1.25))
            near_m = r.valid & (r.sdf <= split_D * r.D)
            xs_ = (np.arange(r.Nx) + 0.5) * r.dx
            ys_ = (np.arange(r.Ny) + 0.5) * r.dy
            wake_m = (r.valid
                      & (xs_[None, :] >= r.x_c + _f(dc_['wake_x_lo_D']) * r.D)
                      & (xs_[None, :] <= r.x_c + _f(dc_['wake_x_hi_D']) * r.D)
                      & (np.abs(ys_[:, None] - r.y_c)
                         <= _f(dc_['wake_y_half_D']) * r.D))
            # cal-mode PARITY with eval_residual_gp's default (review A):
            # --cal-mode auto maps to GLOBAL lambda there; region lambda is
            # explicit-opt-in only. Use global so the on-trajectory z2
            # coverage is comparable to the production eval's numbers.
            _ = (near_m, wake_m)      # geometry retained for region z2 use
            lam_px = np.full(r.valid.shape, self.cal['global'])
            if not self.ens_sigma:
                self.cal['mode'] = 'global (auto-parity with eval_residual_gp)'
            self.lam_t = torch.from_numpy(
                lam_px.astype(np.float32)).to(device)
            print(f"[gpres] frozen calibration loaded ({self.cal_path}): "
                  f"mode={self.cal['mode']} "
                  f"lambda_global={self.cal['global']:.4f} "
                  f"region={self.cal['region']} (sigma-only, logged)")

        # H2 gate (per member, from the stored targets over the val window)
        # -> kill_k0 for the lowk stage; recorded in the manifest.
        self.h2 = None
        gain = None
        if mode == 'nn_closure' and chain in (None, 'none', 'raw'):
            # c3pNNGPres spec (Sanaa 2026-08-04): NO prediction filter --
            # the ckpt's target convention is already in the trained
            # output; inject raw (valid-mask only)
            chain = 'none'
        elif mode == 'nn_closure':
            dc = self.conf['data']
            xs = (np.arange(r.Nx) + 0.5) * r.dx
            ys = (np.arange(r.Ny) + 0.5) * r.dy
            wake = (r.valid
                    & (xs[None, :] >= r.x_c + _f(dc['wake_x_lo_D']) * r.D)
                    & (xs[None, :] <= r.x_c + _f(dc['wake_x_hi_D']) * r.D)
                    & (np.abs(ys[:, None] - r.y_c)
                       <= _f(dc['wake_y_half_D']) * r.D))
            fis = r.frames_in(_f(dc['t_val_lo']), _f(dc['t_val_hi']) + 1e-9)
            s_t, n_t, s2w, n_w, e_lo, e_to = 0.0, 0, 0.0, 0, 0.0, 0.0
            kyf = np.fft.fftfreq(r.Ny) * r.Ny
            kxf = np.fft.fftfreq(r.Nx) * r.Nx
            kmf = np.sqrt(kyf[:, None] ** 2 + kxf[None, :] ** 2)
            lowm = kmf <= lowk_k2
            for fi in fis:
                U = _f(r.U_snap[fi])
                ts = r.pi[fi].astype(np.float64) * (r.D ** 2 / U ** 2)
                s_t += ts[r.valid].sum(); n_t += int(r.valid.sum())
                s2w += (ts[wake] ** 2).sum(); n_w += int(wake.sum())
                F = np.abs(np.fft.fft2(ts)) ** 2  # population: gain chain operator, full-field by definition (L001 waiver)
                e_lo += F[lowm].sum(); e_to += F.sum()
            wrms = float(np.sqrt(s2w / max(n_w, 1)))
            self.h2 = {'mean_abs_over_wake_rms':
                       float(abs(s_t / max(n_t, 1)) / max(wrms, 1e-300)),
                       'truth_energy_frac_k_le_k2':
                       float(e_lo / max(e_to, 1e-300))}
            self.h2['kill_k0'] = bool(
                self.h2['mean_abs_over_wake_rms'] < 1.0e-3)
            print(f"[H2] {r.name}: |<Pi>|/wake_rms "
                  f"{self.h2['mean_abs_over_wake_rms']:.3e} -> "
                  f"{'k0 killed' if self.h2['kill_k0'] else 'k0 kept'}; "
                  f"truth energy k<={lowk_k2:g}: "
                  f"{self.h2['truth_energy_frac_k_le_k2']:.3e}")
            gain = build_gain_rfft(r.Ny, r.Nx, chain, lowk_k1, lowk_k2,
                                   self.h2['kill_k0'])
        self.chain = chain if mode == 'nn_closure' else 'none(true)'
        self.gain_t = (torch.from_numpy(gain).to(device)
                       if gain is not None else None)
        self.lowk_k1, self.lowk_k2 = float(lowk_k1), float(lowk_k2)

        # LAP-CHANNEL CONSISTENCY one-off check (Sanaa order 2026-07-28):
        # the rollout lap input is the 5-point FD stencil (training parity —
        # the stencil version IS the feature; the recorded lap_scale/log1p
        # are applied inside model.features_in). Document the FD-vs-spectral
        # correlation on one frame so the choice is on record as deliberate.
        self.lap_check = None
        if mode == 'nn_closure' and self.model.use_lap_input:
            fi = int(np.argmin(np.abs(
                r.times - _f(self.conf['data']['t_val_lo']))))
            om = r.omega[fi].astype(np.float64)
            fd = np.abs(
                (np.roll(om, -1, 1) + np.roll(om, 1, 1) - 2 * om)
                / (r.dx * r.dx)
                + (np.roll(om, -1, 0) + np.roll(om, 1, 0) - 2 * om)
                / (r.dy * r.dy))
            ky = 2 * np.pi * np.fft.fftfreq(r.Ny, d=r.dy)
            kx = 2 * np.pi * np.fft.fftfreq(r.Nx, d=r.dx)
            k2 = ky[:, None] ** 2 + kx[None, :] ** 2
            sp = np.abs(np.fft.ifft2(-k2 * np.fft.fft2(om)).real)  # population: gain chain operator, full-field by definition (L001 waiver)
            cc = float(np.corrcoef(fd.ravel(), sp.ravel())[0, 1])
            rat = float(np.median(sp[fd > np.percentile(fd, 90)]
                                  / fd[fd > np.percentile(fd, 90)]))
            self.lap_check = {'frame': fi, 'corr_fd_vs_spectral': cc,
                              'spectral_over_fd_median_top10pct': rat,
                              'used': 'FD 5-point stencil (training parity)'}
            print(f"[lap-check] FD vs spectral |lap|: corr {cc:.4f}, "
                  f"spectral/FD (top-10% pixels) {rat:.3f} — FD stencil is "
                  f"the feature (deliberate, on record)")

    # ------------------------------------------------------------------ #
    def manifest(self):
        m = {'mode': self.mode, 'member': self.r.name,
             'gain_chain': self.chain,
             'lowk_k1': self.lowk_k1, 'lowk_k2': self.lowk_k2,
             'h2_gate': self.h2, 'dealias_bypass': True,
             'valid_masked': True, 'schedule_interp': 'linear-in-t',
             'true_series_interp': 'linear-in-t',
             'lap_channel': 'FD 5-point stencil, training parity '
                            '(log1p/lap_scale applied in features_in from '
                            'the ckpt buffer)',
             'lap_fd_vs_spectral_check': self.lap_check,
             'y_clamp': self.y_clamp,
             # CONVENTIONS 10 escape hatch, recorded so it can never be
             # used silently: if this is 1 in a run's manifest, that run
             # injected a STORED, frame-interpolated Pi and is NOT an
             # admissible rollout arm (2026-08-07 injection audit).
             'stored_injection_allowed': bool(int(
                 os.environ.get('NR_ALLOW_STORED_INJECTION', '0') or 0))}
        if self.is_ensemble:
            m['ensemble'] = {'K': int(self.model.K),
                             'manifest': self.ens_info.get('manifest'),
                             'member_sha256': self.ens_info.get('sha256'),
                             'sigma_source': 'unbiased K-member spread',
                             'calibration': getattr(self, 'cal', None)}
        if self.model is not None:
            m['sigma_loc_provenance'] = {
                'sig_rms_shape': list(self.model.sig_rms.shape),
                'use_region_sigma': bool(self.model.use_region_sigma),
                'region_x_bounds_D': [float(v) for v in
                                      self.r.region_bounds]
                if getattr(self.r, 'need_reg', False) else None}
        return m

    def _interp(self, tab, t):
        return float(np.interp(t, self.times, tab))

    # ------------------------------------------------------------------ #
    def __call__(self, state):
        t = float(state.t)
        if self.mode == 'true_closure':
            return self._true_forcing(state, t)
        return self._nn_forcing(state, t)

    def _true_forcing(self, state, t):
        # CONVENTIONS 10 (Sanaa 2026-08-07): nothing STORED is ever
        # injected during a rollout. This method builds Pi by linear
        # interpolation of stored frames, so the injected term is sampled
        # at the save cadence and is decoupled from the state it is meant
        # to close -- the arm then corresponds to no equation. Legitimate
        # uses of stored Pi (truth reference for a metric, training
        # target, post-hoc diagnostic) do not step the solver and can set
        # the escape hatch.
        # PROVENANCE (2026-08-07 injection audit, docs/INJECTION_AUDIT_
        # 2026-08-07.md): this guard was live on BOTH mseas and ORCD
        # (closure_forcing.py sha256 f6472a80..., identical on the two
        # hosts) but was ABSENT from this tracked file, so any redeploy
        # from the repo silently removed it. Do not delete it again.
        if not int(os.environ.get('NR_ALLOW_STORED_INJECTION', '0') or 0):
            raise SystemExit(
                'REFUSED (CONVENTIONS 10): true_closure would inject a '
                'STORED Pi interpolated between saved frames. Every '
                'injected term must be recomputed at time t from the live '
                'states -- use the live sub-grid term '
                'Pi_jac = Jbar(t) - j32(qbar(t)). If this is a post-hoc '
                'diagnostic that does NOT step the solver, set '
                'NR_ALLOW_STORED_INJECTION=1 explicitly.')
        r = self.r
        j = int(np.clip(np.searchsorted(self.times, t) - 1,
                        0, self.times.size - 2))
        t0, t1 = self.times[j], self.times[j + 1]
        w = float(np.clip((t - t0) / max(t1 - t0, 1e-12), 0.0, 1.0))
        pi = ((1.0 - w) * r.pi[j].astype(np.float64)
              + w * r.pi[j + 1].astype(np.float64))
        pi_t = torch.from_numpy(pi).to(self.device, state.qh.real.dtype)
        pi_t = torch.where(self.valid_t, pi_t,
                           torch.zeros_like(pi_t))          # D2
        fh = self.to_spectral(pi_t[None])
        self._budget(state, pi_t[None], fh)
        return fh

    def _build_inputs(self, state, t):
        """State -> training-parity input planes. SINGLE code path (L009):
        used by the per-step forcing AND the certification frame."""
        r, D = self.r, self.D
        U = self._interp(self.U_tab, t)
        zeta = self._interp(self.zeta_tab, t)
        zdot = self._interp(self.zdot_tab, t)
        om = self.to_physical(state.qh)                 # (B,H,W)
        u = self.to_physical(state.uh)
        v = self.to_physical(state.vh)
        psi = self.to_physical(state.ph)
        oms = (om * (D / U)).to(self.mdt)
        # TOTAL velocity convention (certify-frame catch, job 19653063:
        # u_s max-diff was EXACTLY 1.0): the dataset's u channel is
        # (u_rot + U_inf)/U -- the solver state carries the ROTATIONAL
        # velocity only, so add the free stream. v has no mean component
        # (matched at 6e-8 without correction).
        us = (u / U + 1.0).to(self.mdt)
        vs = (v / U).to(self.mdt)
        wcol = (self.blend_t[None, None, :]
                if self.blend_t is not None else None)
        if wcol is not None:                            # training conv.
            oms = oms * wcol
            us = us * wcol + (1.0 - wcol)
            vs = vs * wcol
        B = om.shape[0]
        sdf = self.sdf_star_t[None].expand(B, -1, -1)
        x = torch.stack([oms, us, vs, sdf], dim=1)      # (B,4,H,W)
        if self.geom_t is not None:
            # static geometry planes 4..8, NEVER upstream-blended — the
            # dataset crop() appends them after the blend for the same
            # reason (geometry, not state)
            x = torch.cat([x, self.geom_t[None].expand(B, -1, -1, -1)],
                          dim=1)                        # (B,9,H,W)
        lap = None
        if self.model.use_lap_input:
            # PARITY with training (closure-reviewer M2): the dataset's
            # lap channel is a centered 5-point FD stencil, periodic —
            # NOT the spectral laplacian (they diverge at grid scale,
            # exactly where |lap| is largest). Replicate the stencil.
            lx = (torch.roll(om, -1, dims=-1) + torch.roll(om, 1, dims=-1)
                  - 2.0 * om) / (self.r.dx * self.r.dx)
            ly = (torch.roll(om, -1, dims=-2) + torch.roll(om, 1, dims=-2)
                  - 2.0 * om) / (self.r.dy * self.r.dy)
            lap = ((lx + ly).abs() * (D ** 3 / U)).to(self.mdt)
            if self.wall_t is not None:                 # F2: gate parity
                lap = lap * self.wall_t[None]
            if wcol is not None:                        # M4: blend lap
                lap = lap * wcol
        # psi is deliberately NOT blended — the dataset's crop() blends
        # om/u/v/g/lap only (verified against dataset_piff.crop; the
        # review's psi-blend claim was checked and is wrong)
        ps = ((psi / (U * D)).to(self.mdt)
              if getattr(self.model, 'use_psi_input', False) else None)
        rg = (self.reg_t[None].expand(B, -1, -1)
              if self.reg_t is not None else None)
        sc = (self.sigc_t[None].expand(B, -1, -1)
              if self.sigc_t is not None else None)
        zt = torch.full((B,), zeta, device=self.device,
                        dtype=self.mdt)
        zd = (torch.full((B,), zdot, device=self.device,
                         dtype=self.mdt)
              if self.model.use_zeta_dot else None)
        return x, lap, ps, rg, sc, zt, zd, U, om

    def _gp_bdict(self, x, lap, ps, rg, sc, zt, zd, y=None):
        """Batch dict for the PRODUCTION feature builder
        (train_gp_residual.gp_inputs_and_residual).

        `y` is the TARGET plane in dataset units (Pi * D^2/U^2, spec
        S1.2 normalize_fields): pass it and the builder's second return
        is the production standardized residual y/sigma_loc - pred_std,
        computed by training's own code path (L004). y=None keeps the
        historical zeros plane (residual return then unused) and is
        bit-identical to the pre-2026-08-10 _gp_mean_sigma body.

        Split out (additive refactor, 2026-08-10) so the evaluate-only
        GP passenger in nr_perfect_run.py can reach the SAME bdict/
        feature/posterior path instead of assembling a second one."""
        B = x.shape[0]
        bdict = {'x': x,
                 'y': (torch.zeros(x.shape[0], x.shape[2], x.shape[3],
                                   device=self.device, dtype=self.mdt)
                       if y is None else y),
                 'mask': self.valid_t[None].expand(B, -1, -1),
                 'zeta': zt}
        if zd is not None:
            bdict['zeta_dot'] = zd
        if lap is not None:
            bdict['lap'] = lap
        if ps is not None:
            bdict['psi'] = ps
        if rg is not None:
            bdict['reg'] = rg
        if sc is not None:
            bdict['sigc'] = sc
        return bdict

    def _gp_posterior(self, z_feat):
        """Chunked SVGP + likelihood posterior on a (P, gp_dim) feature
        block -> (mean, variance). Variance is RAW; the frozen
        calibration lambda is applied by the caller (sigma-only)."""
        mu = torch.empty(z_feat.shape[0], device=self.device)
        var = torch.empty(z_feat.shape[0], device=self.device)
        for i0 in range(0, z_feat.shape[0], self.gp_chunk):
            p = self.lik(self.gp(z_feat[i0:i0 + self.gp_chunk]))
            mu[i0:i0 + self.gp_chunk] = p.mean
            var[i0:i0 + self.gp_chunk] = p.variance
        return mu, var

    def _gp_mean_sigma(self, x, lap, ps, rg, sc, zt, zd):
        """GPres mean + calibrated sigma at valid px (flattened, valid
        order). Production feature path (gp_inputs_and_residual); the
        second CNN forward inside it mirrors eval_residual_gp exactly."""
        z_feat, _, _ = self._gp_feats(
            self.model, self._gp_bdict(x, lap, ps, rg, sc, zt, zd),
            self.device)
        return self._gp_posterior(z_feat)

    def _ens_mean_sigma(self, x, lap, ps, rg, sc, zt, zd):
        """Ensemble analog of _gp_mean_sigma, SAME return contract:
        (mu, var) at valid pixels in valid order, standardized units.
        mu = 0 (the injected mean is already the member mean via
        self.model.forward); var = UNBIASED K-member variance -- the
        deep-ensemble epistemic spread. Calibration lambda is applied by
        the caller (sigma-only), exactly like the GP path."""
        stack = self.model.member_stack(x, zt, zd, lap, ps, rg)  # (K,B,H,W)
        var = stack.var(dim=0, unbiased=True)[0][self.valid_t]
        mu = torch.zeros_like(var)
        return mu, var

    def _nn_forcing(self, state, t):
        tic = time.perf_counter()
        D = self.D
        with torch.no_grad():
            x, lap, ps, rg, sc, zt, zd, U, om = self._build_inputs(state, t)
            y_std = self.model(x, zt, zd, lap, ps, rg)      # standardized
            if self.y_clamp is not None:
                self.last_clamp_frac = float(
                    (y_std.abs() > self.y_clamp).double().mean())
                y_std = y_std.clamp(-self.y_clamp, self.y_clamp)
            sig = self.model.sigma_loc(x, rg, sc)           # frozen table
            pi_phys = (y_std * sig).to(state.qh.real.dtype) \
                * (U * U / (D * D))                         # solver units
            if self.gp is not None or self.ens_sigma:
                # mean path: CNN + mu*sigma_loc (eval_residual_gp parity);
                # calibration is sigma-only, LOGGED, never in the mean.
                # Ensemble: mu = 0 (mean already injected via forward),
                # var = K-member spread -- same contract, one code path
                # downstream.
                mu, var = (self._ens_mean_sigma(x, lap, ps, rg, sc, zt, zd)
                           if self.ens_sigma else
                           self._gp_mean_sigma(x, lap, ps, rg, sc, zt, zd))
                sig_v = sig[0][self.valid_t].double()
                corr_phys = (mu.double() * sig_v) * (U * U / (D * D))
                pp0 = pi_phys[0]
                pp0[self.valid_t] = pp0[self.valid_t] \
                    + corr_phys.to(pp0.dtype)
                sig_gp_phys = (var.double().sqrt() * sig_v) \
                    * (U * U / (D * D))
                lam_v = self.lam_t[self.valid_t].double()
                self.last_gp = {
                    'mu_rms_nd': float(mu.double().pow(2).mean().sqrt()),
                    'sig_gp_phys': sig_gp_phys,          # valid-order, raw
                    'sig_gp_phys_cal': sig_gp_phys * lam_v,
                    'corr_phys_rms': float(
                        corr_phys.pow(2).mean().sqrt())}
            pi_phys = torch.where(self.valid_t[None], pi_phys,
                                  torch.zeros_like(pi_phys))  # D2
        self.timers['cnn_s'] += time.perf_counter() - tic

        tic = time.perf_counter()
        fh_raw = self.to_spectral(pi_phys)
        if self.gain_t is not None:
            # dtype guard (verified empirically): a float64 gain PROMOTES a
            # complex64 spectral field to complex128 — the wrapped source
            # would silently upcast the whole simulation after one step.
            # Cast the gain once to the state's real dtype and cache it.
            if self.gain_t.dtype != fh_raw.real.dtype:
                self.gain_t = self.gain_t.to(fh_raw.real.dtype)
            fh = fh_raw * self.gain_t
        else:
            fh = fh_raw
        self.timers['filter_s'] += time.perf_counter() - tic
        self.timers['calls'] += 1

        self._budget(state, pi_phys, fh, fh_raw)
        return fh

    def _budget(self, state, pi_phys, fh, fh_raw=None):
        """A3 online: net transfer <om Pi> and <Pi>, raw + filtered — the
        delta is the haze injection. Over the valid domain, physical space
        (one extra irfft for the filtered field)."""
        with torch.no_grad():
            om = self.to_physical(state.qh)
            v = self.valid_t[None]
            pf = self.to_physical(fh)
            nv = float(v.sum())
            b = {'mean_raw': float(pi_phys[0][self.valid_t].mean()),
                 'mean_filt': float(pf[0][self.valid_t].mean()),
                 'transfer_raw': float((om * pi_phys)[0][self.valid_t].mean()),
                 'transfer_filt': float((om * pf)[0][self.valid_t].mean())}
            if fh_raw is None:      # true mode: raw == handed field
                b['mean_raw'] = b['mean_filt']
                b['transfer_raw'] = b['transfer_filt']
            self.budget = b
