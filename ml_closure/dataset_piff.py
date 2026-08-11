"""
Manifest-driven Pi_FF crop loader (ML SPEC 01 S1).

Reads every path/shape/convention from <run_dir>/DATASET_MANIFEST.md (the fenced
yaml machine block written by make_dataset_manifest.py) and hard-fails loudly on
any mismatch — shapes are NEVER hard-coded. Snapshot times come from the dataset
`times` array (approved default 3: never assume uniform t). U(t_n) comes from
U_of_t.npz at step n = round(t/dt) — never from per-snapshot field statistics;
NO per-sample standardization anywhere.

Sample = 64x64 crop (config), channels [omega*, u*, v*, SDF*], target Pi*,
conditioning zeta = (Re(t_n) - 3900)/1700, loss mask excluding sponge + body.
Wake-biased sampling 80/20 (config). Time split train [30,100) / val [100,120];
LOMO split via data.lomo_holdout. Deterministic given (seed, epoch).

float32 throughout (spec S0 precision policy — intentional, differs from the
temporal-closure branch).
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

import geom_channels

MACHINE_BLOCK_BEGIN = '<!-- machine-block -->'


def load_conf(path):
    with open(path) as f:
        conf = yaml.safe_load(f)
    # ORCD portability (2026-07-31): confs carry mseas-absolute run paths.
    # If QG_SGS_DATA_ROOT is set AND a run path does not exist locally, its
    # prefix up to 'SGS_closure_ensemble' is swapped for the env root. On
    # mseas (env unset / paths exist) this is a no-op — confs stay
    # byte-identical across clusters, satisfying the identical-inputs
    # invariant without per-cluster conf copies.
    root = os.environ.get('QG_SGS_DATA_ROOT')
    if root and isinstance(conf.get('data', {}).get('runs'), list):
        anchor = 'SGS_closure_ensemble'
        remapped = []
        for p in conf['data']['runs']:
            if not Path(p).exists() and anchor in str(p):
                tail = str(p).split(anchor, 1)[1].lstrip('/')
                remapped.append(str(Path(root) / tail))
            else:
                remapped.append(p)
        conf['data']['runs'] = remapped
    return conf


def _f(x):
    """Explicit float cast (repo YAML rule)."""
    return float(x)


def parse_manifest(run_dir):
    p = Path(run_dir) / 'DATASET_MANIFEST.md'
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing — run make_dataset_manifest.py on {run_dir} first (Step 0)")
    text = p.read_text()
    if MACHINE_BLOCK_BEGIN not in text:
        raise ValueError(f"{p}: no machine block marker {MACHINE_BLOCK_BEGIN!r}")
    block = text.split(MACHINE_BLOCK_BEGIN, 1)[1]
    try:
        block = block.split('```yaml', 1)[1].split('```', 1)[0]
    except IndexError:
        raise ValueError(f"{p}: malformed fenced yaml machine block")
    return yaml.safe_load(block)


def normalize_fields(omega, u, v, pi, U, D):
    """Spec S1.2/S1.3 nondimensionalization. U from the inlet table, never stats."""
    U = _f(U); D = _f(D)
    return omega * (D / U), u / U, v / U, pi * (D * D / (U * U))


def lowk_box_keep(Ny, Nx, cut):
    """Boolean KEEP mask on the rfft grid (Ny, Nx//2+1) for the v4-NR
    target low-k BOX cut: zero modes with |kx| < cut AND |ky| < cut (mode
    INDEX units, the square-box convention -- Sanaa v4-NR ruling
    2026-08-05). Single source for training (RunData boxcut below) and
    deployment (nr_perfect_run truth-parity cut) -- L009. NOTE: this
    function was live on ORCD (nr_perfect_run imports it) but absent from
    the tracked file; restored 2026-08-11 so a redeploy cannot remove it
    again (the L017 tracked-vs-deployed trap)."""
    kxi = np.fft.rfftfreq(Nx) * Nx
    kyi = np.fft.fftfreq(Ny) * Ny
    return ~((np.abs(kxi)[None, :] < cut) & (np.abs(kyi)[:, None] < cut))


def signed_distance(chi_obs, dx, dy):
    """SDF from the filtered obstacle mask: >0 outside, <0 inside, ~0 boundary.
    Physical units. Computed once per run, cached by RunData."""
    inside = chi_obs > 0.5
    if not inside.any():
        raise ValueError("obstacle mask empty at threshold 0.5 — wrong chi_obs_bar?")
    d_out = distance_transform_edt(~inside, sampling=(dy, dx))
    d_in = distance_transform_edt(inside, sampling=(dy, dx))
    return np.where(inside, -d_in, d_out).astype(np.float64)


class RunData:
    """One run's canonical arrays + static masks. Everything validated against
    the manifest at load; hard-fails with the mismatch spelled out."""

    def __init__(self, run_dir, conf):
        self.run_dir = Path(run_dir)
        self.name = self.run_dir.name
        dc = conf['data']
        self.scale = int(dc['scale'])
        man = parse_manifest(self.run_dir)
        self.man = man

        npz_path = self.run_dir / man['files']['dataset']
        if npz_path.name != f"DNS_LES_s{self.scale}.npz":
            raise ValueError(f"{self.name}: manifest dataset {npz_path.name} != scale {self.scale}")
        # data.variant (Sanaa 2026-07-13 filter ruling): '' = the manifest's
        # sharp-filter canonical; 'gaussian' = DNS_LES_s<scale>_gaussian.npz
        # (all-Gaussian rebuild, same folder, same keys/shapes — the manifest
        # stays the linkage/shape authority, only the payload file swaps).
        self.variant = str(dc.get('variant') or '')
        if self.variant:
            npz_path = self.run_dir / f"DNS_LES_s{self.scale}_{self.variant}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"{npz_path} missing — "
                                    f"{'Gaussian rebuild' if self.variant else 'Step 0'} incomplete")
        z = np.load(npz_path)

        for key in ('omega_bar', 'pi_ff', 'ubar', 'vbar'):
            want = tuple(man['shapes'][key])
            got = z[key].shape
            if got != want:
                raise ValueError(f"{self.name}: {key} shape {got} != manifest {want}")

        self.omega = z['omega_bar'][0]     # (T, Ny, Nx) f32
        self.pi = z['pi_ff'][0]
        self.u = z['ubar'][0]
        self.v = z['vbar'][0]
        self.times = np.asarray(z['times'], dtype=np.float64)
        self.U_snap = np.asarray(z['U_snap'], dtype=np.float64)
        self.Re_snap = np.asarray(z['Re_snap'], dtype=np.float64)
        self.chi_obs = z['chi_obs_bar'][0]
        self.chi_sponge = z['chi_sponge_bar'][0]
        self.T, self.Ny, self.Nx = self.omega.shape
        if len(self.times) != self.T:
            raise ValueError(f"{self.name}: times ({len(self.times)}) != frames ({self.T})")

        g = man['grid']
        if [self.Ny, self.Nx] != list(g['N_LES']):
            raise ValueError(f"{self.name}: grid {self.Ny}x{self.Nx} != manifest {g['N_LES']}")
        self.Lx, self.Ly = _f(g['Lx']), _f(g['Ly'])
        self.dx, self.dy = self.Lx / self.Nx, self.Ly / self.Ny
        ph = man['physics']
        self.D = _f(ph['D'])
        self.x_c, self.y_c = _f(ph['x_c']), _f(ph['y_c'])

        # U(t_n) cross-check against the table at step index (spec S1.2)
        tab = np.load(self.run_dir / man['files']['u_table'])
        t_tab = np.asarray(tab['t'], dtype=np.float64)
        dt_tab = float(t_tab[1] - t_tab[0])
        # C3 (audit 2026-08-04): index relative to the table's own origin --
        # a table not starting at t=0 would silently offset zeta_dot
        # sampling (the U cross-check below only catches modulated members)
        steps = np.rint((self.times - t_tab[0]) / dt_tab).astype(np.int64)
        if steps.max() >= len(tab['U']):
            raise ValueError(f"{self.name}: snapshot beyond table end")
        U_from_tab = np.asarray(tab['U'], dtype=np.float64)[steps]
        if np.max(np.abs(U_from_tab - self.U_snap)) > 1e-9:
            raise ValueError(f"{self.name}: U_snap in npz disagrees with U_of_t.npz at step index")

        zc = conf['zeta']
        self.zeta_snap = ((self.Re_snap - _f(zc['re0'])) / _f(zc['re_scale'])).astype(np.float64)

        # zeta_dot = d(zeta)/dt from the table Re(t), boxcar-smoothed over
        # ~1 T_shed (ORDER 3c, 2026-07-13): the wake-state-lag coordinate.
        # O(N) running mean via cumsum (tables are ~1e6 rows), then centered
        # gradient at table resolution, sampled at the snapshot steps. The
        # ensemble-std normalization is a recorded MODEL buffer (zdot_sd),
        # not applied here — this stays a pure per-run physical quantity.
        tsm = _f(zc.get('tshed_smooth', 2.992))     # T_shed_mid, FPC ensemble
        Re_tab = np.asarray(tab['Re'], dtype=np.float64)
        w = max(1, int(round(tsm / dt_tab)))
        csum = np.cumsum(np.insert(Re_tab, 0, 0.0))
        idx = np.arange(len(Re_tab))
        lo = np.maximum(idx - w // 2, 0)
        hi = np.minimum(idx + (w - w // 2), len(Re_tab))
        Re_sm = (csum[hi] - csum[lo]) / (hi - lo)
        dRe_dt = np.gradient(Re_sm, dt_tab)
        self.zeta_dot_snap = (dRe_dt[steps] / _f(zc['re_scale'])).astype(np.float64)

        # |grad omega_bar| planes for the GP grad feature (ORDER 3c) — raw
        # physical magnitude, centered differences, periodic (the domain is;
        # obstacle/sponge pixels are excluded by the loss mask, not here).
        # Normalization D^2/U(t_n) applied at crop time with the frame's U.
        self.need_grad = bool(conf.get('model', {}).get('use_grad_feature', False))
        if self.need_grad:
            gm = np.empty_like(self.omega)
            for k in range(self.T):
                om = self.omega[k].astype(np.float64)
                gx = (np.roll(om, -1, axis=1) - np.roll(om, 1, axis=1)) / (2.0 * self.dx)
                gy = (np.roll(om, -1, axis=0) - np.roll(om, 1, axis=0)) / (2.0 * self.dy)
                gm[k] = np.sqrt(gx * gx + gy * gy).astype(np.float32)
            self.gradmag = gm

        # |laplacian omega_bar| planes for the GP lap feature — raw physical
        # magnitude, centered 5-point stencil, periodic (mirrors gradmag; same
        # mask/exclusion logic). Normalization D^3/U(t_n) applied at crop time
        # with the frame's U (one extra D vs the grad feature's D^2/U: the
        # laplacian of omega* in x/D coordinates).
        self.need_lap = bool(conf.get('model', {}).get('use_lap_feature', False))
        # v3 (Sanaa 2026-07-23): psi_bar = inverse-Laplacian of omega_bar as a
        # NONLOCAL input plane (Guan et al. 2022 use {psi,omega}; our RF-13
        # CNN cannot synthesize large scales locally). Spectral solve once per
        # frame at load; psi* = psi/(U*D) at crop time. k=0 mode set to 0.
        self.need_psi = bool(conf.get('model', {}).get('use_psi_input', False))
        if self.need_psi:
            ky = 2.0 * np.pi * np.fft.fftfreq(self.Ny, d=self.dy)
            kx = 2.0 * np.pi * np.fft.fftfreq(self.Nx, d=self.dx)
            k2 = ky[:, None] ** 2 + kx[None, :] ** 2
            invlap = np.zeros_like(k2)
            nz = k2 > 0
            invlap[nz] = -1.0 / k2[nz]
            ps = np.empty_like(self.omega)
            for k in range(self.T):
                ps[k] = np.fft.ifft2(
                    np.fft.fft2(self.omega[k].astype(np.float64)) * invlap  # population: target-build/psi operator, full-field by definition (L001 waiver)
                ).real.astype(np.float32)
            self.psi = ps
        # wallv2 wall gate (Sanaa GO 2026-07-18): multiply the RAW g and lap
        # planes by exp(-max(sdf,0)/D) — the diagnose_feature_candidates.py
        # winner features grad_om_wall / lap_om_wall promoted into the model
        # inputs. sdf here is the UNCLIPPED signed distance (not sdf_star), D
        # the body diameter. Applied below, right after the SDF is available
        # and BEFORE any consumer of gradmag/lapmag, so every downstream scale
        # calibration (g_scale, g2_scale, lap_scale in conditioning_stats)
        # sees gated data. Default OFF -> bit-identical arrays.
        self.use_wall_gate = bool(conf.get('model', {}).get('use_wall_gate', False))
        if self.use_wall_gate and not (self.need_grad and self.need_lap):
            raise ValueError(
                f"{self.name}: model.use_wall_gate=true requires "
                f"use_grad_feature and use_lap_feature both true "
                f"(got grad={self.need_grad}, lap={self.need_lap})")
        if self.need_lap:
            lm = np.empty_like(self.omega)
            for k in range(self.T):
                om = self.omega[k].astype(np.float64)
                lx = (np.roll(om, -1, axis=1) + np.roll(om, 1, axis=1)
                      - 2.0 * om) / (self.dx * self.dx)
                ly = (np.roll(om, -1, axis=0) + np.roll(om, 1, axis=0)
                      - 2.0 * om) / (self.dy * self.dy)
                lm[k] = np.abs(lx + ly).astype(np.float32)
            self.lapmag = lm

        # ---- static masks -------------------------------------------------- #
        # SDF cache keyed by variant too: the Gaussian chi_obs_bar is smoother
        # than the sharp one, so their distance maps differ
        vtag = f'_{self.variant}' if self.variant else ''
        sdf_cache = self.run_dir / f'SDF_s{self.scale}{vtag}.npy'
        if sdf_cache.exists():
            self.sdf = np.load(sdf_cache)
            if self.sdf.shape != (self.Ny, self.Nx):
                raise ValueError(f"{sdf_cache}: stale shape {self.sdf.shape}")
        else:
            self.sdf = signed_distance(self.chi_obs, self.dx, self.dy)
            np.save(sdf_cache, self.sdf)

        # wallv2 wall gate (see flag above): first point where the UNCLIPPED
        # sdf exists — gate the raw g/lap planes here, before sdf_star and
        # before ANY consumer (crop, conditioning_stats), float64 arithmetic.
        if self.use_wall_gate:
            wall = np.exp(-np.maximum(self.sdf, 0.0) / self.D)   # (Ny,Nx) f64
            for k in range(self.T):
                self.gradmag[k] = (self.gradmag[k].astype(np.float64)
                                   * wall).astype(np.float32)
                self.lapmag[k] = (self.lapmag[k].astype(np.float64)
                                  * wall).astype(np.float32)

        clipD = _f(dc['sdf_clip_D']) * self.D
        self.sdf_star = (np.clip(self.sdf, -clipD, clipD) / clipD).astype(np.float32)

        # ---- geometry-derived channels (one-model-for-all-geometries,
        # Sanaa design 2026-08-11; docs/OBSTACLE_ENCODING_2026-08-11.md).
        # model.geom_channels=true appends 5 STATIC planes to x after
        # sdf_star (channels 4..8): [nhat_x, nhat_y, kappa*, chi_obs_bar,
        # sponge-distance*], built by geom_channels.build_geom_channels —
        # the SAME module closure_forcing.py imports (training/inference
        # parity by code reuse, L004). Channel 3 (sdf_star) is untouched,
        # so sigma_loc / near-far splits / _pixel_task read x[:, 3]
        # unchanged. Default OFF => this block does not execute and crop()
        # emits the byte-identical 4-channel stack (verified: flag-off
        # epoch_hash on the synthetic member equals the pre-change hash,
        # tests_geom_channels.py). The kappa clip is CONF-STATED
        # (model.geom_kappa_clip, no default — a silent default would
        # hardcode the one number the design says must be on the record).
        mc_g = conf.get('model', {}) or {}
        self.need_geom = bool(mc_g.get('geom_channels', False))
        if self.need_geom:
            if 'geom_kappa_clip' not in mc_g:
                raise ValueError(
                    f"{self.name}: model.geom_channels=true requires an "
                    f"explicit model.geom_kappa_clip (the documented "
                    f"symmetric kappa* clip; measured corner values sit at "
                    f"the one-cell bound D/dx ~ 10-13 at 256^2 — see "
                    f"geom_channels.py)")
            self.geom_kappa_clip = _f(mc_g['geom_kappa_clip'])
            geom_cache = self.run_dir / f'GEOM_s{self.scale}{vtag}.npz'
            self.geom = geom_channels.load_or_build_cached(
                geom_cache, self.sdf, self.chi_obs, self.chi_sponge,
                self.dx, self.dy, self.D, _f(dc['sdf_clip_D']),
                self.geom_kappa_clip)

        # v3r streamwise region partition (Sanaa order 2026-07-27; Kim, Park &
        # Choi JFM 984 A6 (2024): the box -1 <= x/d <= 6 contains ALL distinct
        # regimes -- BL development, separation, shear-layer roll-up, turbulent
        # wake). Our finer 3-region split, streamwise in obstacle units:
        #   region 0 (body):      b0 <= (x-x_c)/D < b1
        #   region 1 (formation): b1 <= (x-x_c)/D < b2
        #   region 2 (rest):      (x-x_c)/D < b0  or  >= b2
        # b = model.region_x_bounds_D, default [-1.5, 1.5, 6.0]. The 6D bound
        # is validated for the CYLINDER at Re 3900 (the paper); for cape it is
        # the working default until measured. Static per run (x_c, D from the
        # manifest); streamwise-only => row-independent columns.
        mc_ = conf.get('model', {}) or {}
        self.need_reg = bool(mc_.get('use_region_input', False)
                             or mc_.get('use_region_sigma', False))
        self.region_bounds = [float(v) for v in
                              mc_.get('region_x_bounds_D', [-1.5, 1.5, 6.0])]
        if self.need_reg:
            b0, b1, b2 = self.region_bounds
            if not (b0 < b1 < b2):
                raise ValueError(f"{self.name}: region_x_bounds_D must be "
                                 f"strictly increasing: {self.region_bounds}")
            xrel = ((np.arange(self.Nx) + 0.5) * self.dx - self.x_c) / self.D
            colreg = np.full(self.Nx, 2, dtype=np.int8)
            colreg[(xrel >= b0) & (xrel < b1)] = 0
            colreg[(xrel >= b1) & (xrel < b2)] = 1
            self.region = np.broadcast_to(
                colreg[None, :], (self.Ny, self.Nx)).copy()
            # sigma_loc binning coordinate sigc in [0,1) per pixel, REGION-
            # RELATIVE (Sanaa order 2026-07-29): each region row of the
            # sigma_loc table is binned on its OWN coordinate so bin width
            # scales with the region (region_length/n_bins) — consistent
            # normalization neighborhoods under the non-stationary ensemble
            # (formation length moves with Re(t)).
            #   body (reg 0):      clip(sdf, 0, clipD)/clipD   [wall-normal
            #                      KEPT per ruling — its physical coordinate]
            #   formation (reg 1): (xrel - b1)/(b2 - b1)       [streamwise]
            #   rest (reg 2):      periodic streamwise arc from b2 wrapping
            #                      to b0, normalized by (Lx/D - (b2 - b0))
            # Static per run. Used ONLY for standardization (sigma_profile
            # accumulation + model.sigma_loc application) — NEVER a CNN input.
            Lx_D = self.Nx * self.dx / self.D
            arc = Lx_D - (b2 - b0)
            if arc <= 0:
                raise ValueError(f"{self.name}: rest region empty — "
                                 f"bounds {self.region_bounds} span the "
                                 f"whole domain (Lx/D={Lx_D:.3f})")
            col_form = np.clip((xrel - b1) / (b2 - b1), 0.0, 1.0)
            col_rest = np.mod(xrel - b2, Lx_D) / arc
            body_c = np.clip(self.sdf, 0.0, clipD) / clipD
            self.sigc = np.where(
                self.region == 0, body_c,
                np.where(self.region == 1, col_form[None, :],
                         col_rest[None, :])).astype(np.float32)

        # sponge exclusion: manifest analytic strips UNION filtered-mask support
        sxf = [_f(v) for v in man['sponge']['x_strip_frac']]
        syf = [_f(v) for v in man['sponge']['y_strip_frac']]
        xf = (np.arange(self.Nx) + 0.5) / self.Nx
        yf = (np.arange(self.Ny) + 0.5) / self.Ny
        strip = (xf[None, :] >= sxf[0]) | (yf[:, None] >= syf[0])
        strip |= self.chi_sponge > _f(dc['sponge_thresh'])
        # upstream exclusion (Sanaa 2026-07-13 night): the inlet sponge was
        # undersized, so upstream of the obstacle carries reflection + spurious
        # v — mask pixels with x < x_c + upstream_mask_x_lo_D * D from loss and
        # metrics (true Pi ~ 0 there anyway). Default None = no change; the
        # boundary layer/incident window survive (e.g. -1.5 keeps ~1 D ahead
        # of the leading edge). Loss-side only — inputs never zeroed (S1.5).
        up_lo = dc.get('upstream_mask_x_lo_D')
        self.upstream_blend = None
        if up_lo is not None:
            xs = (np.arange(self.Nx) + 0.5) * self.dx
            x_edge = self.x_c + _f(up_lo) * self.D
            strip |= (xs[None, :] < x_edge)
            # INPUT REPAIR (Sanaa 2026-07-13 night follow-up: "does the model
            # see those inputs with the fake vorticity?"): upstream of the
            # same line, replace inputs with the KNOWN freestream (omega*=0,
            # u*=1, v*=0) via an 8-px linear blend — the model's receptive
            # field then sees clean truth, never the reflection artifact.
            # w = 1 -> real data, 0 -> analytic freestream; per-COLUMN weights.
            #
            # DECOUPLED from the loss exclusion (v4-NR, 2026-08-05). These are
            # two separate decisions that this one switch used to bundle:
            #   (i)  exclude upstream pixels from the LOSS  -- always on here;
            #   (ii) REBUILD the upstream INPUTS as analytic freestream.
            # The v4-NR spec rules oppositely on them: item 1 forbids input
            # reconstruction outright ("no re-imposed v=0/omega=0 anywhere"),
            # while item 4 keeps the valid-mask policy unchanged (the canonical
            # training mask excludes obstacle interior, sponge AND the upstream
            # cut). data.upstream_reconstruct_inputs = false therefore keeps
            # (i) and drops (ii). Its DEFAULT IS TRUE, so every pre-v4 conf is
            # bit-identical.
            # Dropping (i) as well is NOT a neutral alternative: upstream the
            # target is ~0 while the region-relative sigma_loc collapses (rest
            # bins ~4.5e-3), so the standardized target -- the quantity the MSE
            # actually sees -- is amplified to O(1) there and would train the
            # model on near-zero content. Observed directly in the v4-NR
            # inspection figures before launch.
            if bool(dc.get('upstream_reconstruct_inputs', True)):
                bw = 8.0 * self.dx
                self.upstream_blend = np.clip(
                    (xs - (x_edge - bw)) / bw, 0.0, 1.0).astype(np.float64)
        self.valid = (~strip) & (self.sdf >= 0.0)          # (Ny, Nx) bool

        # DEALIAS CONSISTENCY correction (Sanaa ruling 2026-07-30): the
        # pre-2026-07-30 target builds computed the coarse leg J(omega_bar)
        # WITHOUT the solver's dealias, but the runtime Operator.source
        # zeroes that band — the stored Pi closes a slightly different
        # equation than the solver integrates. Correct at load:
        #   Pi' = Pi + kill_band(J(omega_bar)),
        # so dealias(J) + Pi' = filter(J_fine) exactly on retained modes.
        # J is rebuilt EXACTLY as the builder's coarse leg (u,v = puv of
        # omega_bar spectrally — NOT the stored ubar/vbar, which do not
        # commute with the avg-pool), same conservative-flux recipe, f64;
        # the kill mask replicates derivative.py: |k| > sqrt(2)*(2/3)*
        # min(max|kx|, max|ky|). ylp75 variants get the same y-band taper
        # applied to the correction (variant contract: no target content in
        # the tapered band). Cached per run+variant; magnitude printed —
        # the measurement that sizes what the old targets missed.
        if bool(dc.get('dealias_correct_pi', False)):
            ctag = f'_{self.variant}' if self.variant else ''
            corr_cache = self.run_dir / f'PI_DLZCORR_s{self.scale}{ctag}.npy'
            if corr_cache.exists():
                corr = np.load(corr_cache)
                if corr.shape != self.pi.shape:
                    raise ValueError(f"{corr_cache}: stale shape "
                                     f"{corr.shape} != {self.pi.shape}")
            else:
                ky_ = 2.0 * np.pi * np.fft.fftfreq(self.Ny, d=self.dy)
                kx_ = 2.0 * np.pi * np.fft.fftfreq(self.Nx, d=self.dx)
                k2 = ky_[:, None] ** 2 + kx_[None, :] ** 2
                kcut = np.sqrt(2.0) * (2.0 / 3.0) * min(
                    np.abs(kx_).max(), np.abs(ky_).max())
                kill = np.sqrt(k2) > kcut
                invlap = np.zeros_like(k2)
                nz = k2 > 0
                invlap[nz] = -1.0 / k2[nz]
                gain_y = None
                if 'ylp75' in str(self.variant or ''):
                    kN = self.Ny // 2
                    a = np.abs(np.fft.fftfreq(self.Ny) * self.Ny)
                    lo, hi = 0.70 * kN, 0.80 * kN
                    gain_y = np.where(a <= lo, 1.0,
                                      np.where(a >= hi, 0.0,
                                               0.5 * (1.0 + np.cos(
                                                   np.pi * (a - lo)
                                                   / (hi - lo)))))[:, None]
                corr = np.empty_like(self.pi)
                for k in range(self.T):
                    om = self.omega[k].astype(np.float64)
                    qh = np.fft.fft2(om)  # population: target-build/psi operator, full-field by definition (L001 waiver)
                    ph = invlap * qh
                    u = np.fft.ifft2(-1j * ky_[:, None] * ph).real
                    v = np.fft.ifft2(1j * kx_[None, :] * ph).real
                    Jh = (-1j * kx_[None, :] * np.fft.fft2(u * om)  # population: target-build/psi operator, full-field by definition (L001 waiver)
                          - 1j * ky_[:, None] * np.fft.fft2(v * om))  # population: target-build/psi operator, full-field by definition (L001 waiver)
                    Ch = np.where(kill, Jh, 0.0)
                    if gain_y is not None:
                        Ch = Ch * gain_y
                    corr[k] = np.fft.ifft2(Ch).real.astype(np.float32)
                np.save(corr_cache, corr)
            rms_c = float(np.sqrt((corr[:, self.valid].astype(np.float64)
                                   ** 2).mean()))
            rms_p = float(np.sqrt((self.pi[:, self.valid].astype(np.float64)
                                   ** 2).mean()))
            print(f"[dlz-corr] {self.name}: |kill-band J| / |Pi| = "
                  f"{rms_c / max(rms_p, 1e-30):.3e} over valid px "
                  f"(targets corrected: Pi' = Pi + kill_band(J))")
            self.pi = self.pi + corr
            self.dealias_corrected = True
        else:
            self.dealias_corrected = False
        # TARGET LOW-K BOX CUT (Sanaa v4-NR ruling 2026-08-05): zero the
        # target's modes with |kx| < cut AND |ky| < cut (the SQUARE box,
        # corner ~cut*sqrt2 -- her explicit convention; NOTE this differs
        # from the deployed injection cut, which is radial |k| < 5).
        # Applied FULL-FRAME at load, before any cropping (L013: a k<5
        # cut is meaningless on a crop; here the box modes are exactly
        # removable). Rationale: low-k Pi content shown unpredictable.
        # Default 0 = off = bit-exact legacy path.
        _boxcut = float(dc.get('target_lowk_boxcut', 0) or 0)
        if _boxcut > 0:
            keep = lowk_box_keep(self.Ny, self.Nx, _boxcut)
            pif = self.pi.astype(np.float64)
            before = float(np.sqrt((pif ** 2).mean()))
            pif = np.fft.irfft2(np.fft.rfft2(pif, axes=(-2, -1)) * keep,
                                s=(self.Ny, self.Nx), axes=(-2, -1))
            self.pi = pif.astype(self.pi.dtype)
            after = float(np.sqrt((pif ** 2).mean()))
            print(f"[boxcut] {self.name}: target |kx|,|ky|<{_boxcut:g} "
                  f"box zeroed; rms {before:.4e} -> {after:.4e} "
                  f"({100 * (1 - after / max(before, 1e-30)):.2f}% removed)",
                  flush=True)
        # TWO-BAND specialist training (Sanaa GO 2026-07-20). data.band =
        # {name, sdf_lo, sdf_hi} in units of D restricts the TRAIN/VAL valid
        # mask to a signed-distance band, intersected with the mask above.
        # null bound = unbounded on that side. ABSENT (default) => self.valid
        # and everything derived from it (loss mask, count_masked_pixels,
        # target_stats, conditioning_stats, tail_candidates,
        # signal_block_weights, crop sampling) are BIT-IDENTICAL to the
        # pre-band code — the block below does not execute at all.
        # WHY the whole valid mask and not just the loss: each band must get
        # its OWN y-standardization and feature scales (the 40x near/far RMS
        # gap is the measured failure mode of one shared GP), and those come
        # from target_stats/conditioning_stats over exactly this mask.
        bandc = dc.get('band')
        self.band = None
        if bandc:
            lo, hi = bandc.get('sdf_lo'), bandc.get('sdf_hi')
            if lo is None and hi is None:
                raise ValueError(f"{self.name}: data.band has both bounds null "
                                 f"— that is not a band, drop the block instead")
            bm = np.ones((self.Ny, self.Nx), dtype=bool)
            if lo is not None:
                bm &= (self.sdf >= _f(lo) * self.D)
            if hi is not None:
                bm &= (self.sdf <= _f(hi) * self.D)
            self.band = {'name': str(bandc.get('name') or 'unnamed'),
                         'sdf_lo': (None if lo is None else _f(lo)),
                         'sdf_hi': (None if hi is None else _f(hi))}
            self.band_mask = bm
            self.valid = self.valid & bm
        self.n_valid = int(self.valid.sum())
        if self.n_valid == 0:
            raise ValueError(f"{self.name}: empty valid mask"
                             + (f" (data.band {self.band} selects no pixel)"
                                if self.band else ""))

    def signal_block_weights(self, block):
        """Per-frame block-sampling weights ∝ sum of Pi^2 over (block x block)
        tiles of VALID pixels (Sanaa 2026-07-13: Jacobian-only targets carry
        90% of their energy in ~0.07% of pixels — geometric wake boxes no
        longer guarantee signal in a batch; sample where the energy actually
        is). Computed once, cached on the instance; float64 sums, tiny table
        (T x Ny/b x Nx/b)."""
        if getattr(self, '_sbw', None) is not None and self._sbw_block == block:
            return self._sbw
        b = int(block)
        Ny, Nx = self.Ny - self.Ny % b, self.Nx - self.Nx % b
        w = np.empty((self.T, Ny // b, Nx // b), dtype=np.float64)
        vm = self.valid[:Ny, :Nx].reshape(Ny // b, b, Nx // b, b)
        for t in range(self.T):
            p2 = (self.pi[t][:Ny, :Nx].astype(np.float64) ** 2)
            w[t] = (p2.reshape(Ny // b, b, Nx // b, b) * vm).sum(axis=(1, 3))
        s = w.sum(axis=(1, 2), keepdims=True)
        self._sbw = w / np.maximum(s, 1e-300)
        self._sbw_block = b
        return self._sbw

    def tail_candidates(self, frame, quantile):
        """(iy, ix) index arrays of the top-(1-quantile) |Pi| VALID pixels of
        one frame (wallv2 tail-biased crop sampling, Sanaa GO 2026-07-18).
        Threshold = the `quantile` quantile of |Pi| over valid pixels only
        (float64); cached per (frame, quantile) — tiny index tables."""
        key = (int(frame), float(quantile))
        cache = getattr(self, '_tailc', None)
        if cache is None:
            cache = self._tailc = {}
        if key not in cache:
            ap = np.abs(self.pi[frame].astype(np.float64))
            thr = float(np.quantile(ap[self.valid], float(quantile)))
            cache[key] = np.nonzero(self.valid & (ap >= thr))
        return cache[key]

    def band_candidates(self):
        """(iy, ix) index arrays of the run's in-band VALID pixels (two-band
        training, Sanaa GO 2026-07-20). Only ever called when data.band is
        present; cached (one static table per run)."""
        if self.band is None:
            raise ValueError(f"{self.name}: band_candidates() without data.band")
        c = getattr(self, '_bandc', None)
        if c is None:
            c = self._bandc = np.nonzero(self.valid)
        return c

    def frames_in(self, t_lo, t_hi):
        """Frame indices with t in [t_lo, t_hi). Times read from the record —
        no uniform-t assumption."""
        return np.where((self.times >= t_lo) & (self.times < t_hi))[0]

    def crop(self, frame, cy, cx, size):
        """Periodic (wrap) crop centered at (cy, cx). Returns x(4,s,s)
        (x(9,s,s) with model.geom_channels: +[nhat_x, nhat_y, kappa*,
        chi_obs_bar, sponge-dist*] as channels 4..8), y(s,s),
        mask(s,s), zeta, zeta_dot, g(s,s)|None, lap(s,s)|None — float32 torch
        tensors except mask (bool). g = |grad omega_bar|* = |grad omega_bar| *
        D^2/U (the gradient of omega* in x/D coordinates), None unless
        model.use_grad_feature. lap = |lap omega_bar|* = |lap omega_bar| *
        D^3/U (the laplacian of omega* in x/D coordinates), None unless
        model.use_lap_feature."""
        iy = (cy - size // 2 + np.arange(size)) % self.Ny
        ix = (cx - size // 2 + np.arange(size)) % self.Nx
        sl = np.ix_(iy, ix)
        U = self.U_snap[frame]
        om, u, v, pi = normalize_fields(
            self.omega[frame][sl].astype(np.float64), self.u[frame][sl].astype(np.float64),
            self.v[frame][sl].astype(np.float64), self.pi[frame][sl].astype(np.float64),
            U, self.D)
        if self.upstream_blend is not None:
            # blend to analytic freestream upstream (see __init__ note):
            # omega* -> 0, u* -> 1 (u = U(t)), v* -> 0. Column weights w=1
            # keep real data; w=0 = pure freestream. sdf channel untouched.
            w = self.upstream_blend[ix][None, :]           # (1, s) per column
            om = om * w
            u = u * w + (1.0 - w)
            v = v * w
        planes = [om, u, v, self.sdf_star[sl]]
        if self.need_geom:
            # static geometry planes (channels 4..8): cropped exactly like
            # sdf_star, NEVER upstream-blended (geometry, not state — the
            # same rule that keeps the sdf channel out of the blend above)
            planes += [self.geom[c][sl] for c in range(self.geom.shape[0])]
        x = np.stack(planes).astype(np.float32)
        g = None
        if self.need_grad:
            gs = self.gradmag[frame][sl].astype(np.float64) * (self.D * self.D / _f(U))
            if self.upstream_blend is not None:
                gs = gs * self.upstream_blend[ix][None, :]
            g = torch.from_numpy(gs.astype(np.float32))
        lap = None
        if self.need_lap:
            ls = self.lapmag[frame][sl].astype(np.float64) * (
                self.D * self.D * self.D / _f(U))
            if self.upstream_blend is not None:
                ls = ls * self.upstream_blend[ix][None, :]
            lap = torch.from_numpy(ls.astype(np.float32))
        psi = None
        if self.need_psi:
            pv = self.psi[frame][sl].astype(np.float64) / (_f(U) * self.D)
            psi = torch.from_numpy(pv.astype(np.float32))
        reg = None
        sigc = None
        if self.need_reg:
            # int64 planes: torch advanced indexing (sig_rms[reg, bin]) and
            # (reg == k) indicator channels both consume long tensors. The
            # periodic crop wraps the region plane exactly like sdf_star.
            reg = torch.from_numpy(self.region[sl].astype(np.int64))
            # region-relative sigma_loc coordinate (see __init__) — rides
            # with reg: any consumer standardizing by sigma_loc needs BOTH.
            sigc = torch.from_numpy(self.sigc[sl])
        return (torch.from_numpy(x),
                torch.from_numpy(pi.astype(np.float32)),
                torch.from_numpy(self.valid[sl]),
                torch.tensor(self.zeta_snap[frame], dtype=torch.float32),
                torch.tensor(self.zeta_dot_snap[frame], dtype=torch.float32),
                g, lap, psi, reg, sigc)

    def full_frame(self, frame):
        """Whole-domain channels/target/mask for a priori eval (model is
        convolutional + pointwise; crops are a training device only)."""
        return self.crop(frame, self.Ny // 2, self.Nx // 2, max(self.Ny, self.Nx))


def build_runs(conf):
    return [RunData(rd, conf) for rd in conf['data']['runs']]


def split_frames(runs, split, conf):
    """[(run_idx, frame_idx), ...] for a split. Time split per spec S1.7;
    LOMO hook: data.lomo_holdout = run basename -> that run is val (full usable
    window), the others are train (train window).

    PER-RUN WINDOWS (v4-NR, 2026-08-05): the noreflection ensemble contains
    members TRUNCATED at their NaN onset (FPC-ramp t=85.5, FPCape-ou t=90.0,
    FPCape-ramp t=60.75, FPCape-tel t=50.4 — L018 provenance). One global
    [t_val_lo, t_val_hi] window therefore selects ZERO val frames for them:
    they would contribute training data and never be validated, and the
    pooled val curve would silently describe only the long members. When
    data.per_run_windows maps a run name -> {train: [lo, hi], val: [lo, hi]}
    that run uses ITS OWN disjoint time windows; runs absent from the mapping
    keep the global windows. The split stays BY TIME and disjoint (never
    random — rule 7). ABSENT (default) => bit-identical to the pre-v4 code.
    """
    dc = conf['data']
    lomo = dc.get('lomo_holdout')
    per_run = dc.get('per_run_windows') or {}
    out = []
    for ri, r in enumerate(runs):
        if lomo:
            if (r.name == lomo) != (split == 'val'):
                continue
            lo, hi = ((_f(r.man['window']['t_usable_lo']), _f(dc['t_val_hi']) + 1e-9)
                      if split == 'val' else
                      (_f(dc['t_train_lo']), _f(dc['t_train_hi'])))
        elif r.name in per_run:
            w = per_run[r.name]
            if split not in w:
                raise ValueError(f"data.per_run_windows[{r.name!r}] has no "
                                 f"{split!r} window — every listed run needs "
                                 f"BOTH train and val (no silent drop)")
            lo, hi = _f(w[split][0]), _f(w[split][1])
            if split == 'val':
                hi = hi + 1e-9
            if lo >= hi:
                raise ValueError(f"data.per_run_windows[{r.name!r}][{split!r}]"
                                 f" = [{lo}, {hi}]: empty window")
        elif split == 'train':
            lo, hi = _f(dc['t_train_lo']), _f(dc['t_train_hi'])
        else:
            lo, hi = _f(dc['t_val_lo']), _f(dc['t_val_hi']) + 1e-9
        got = r.frames_in(lo, hi)
        if r.name in per_run and len(got) == 0:
            raise ValueError(
                f"{r.name}: per-run {split} window [{lo}, {hi}] selects no "
                f"frame (record spans [{r.times[0]:.3f}, {r.times[-1]:.3f}])")
        out += [(ri, int(fi)) for fi in got]
    if not out:
        raise ValueError(f"split {split!r}: no frames (check windows / lomo_holdout)")
    return out


def count_masked_pixels(runs, split, conf):
    """ELBO data count N = TOTAL masked (valid) pixels over all frames of the
    split — counted once at build, logged in every artifact (plan S4)."""
    return int(sum(runs[ri].n_valid for ri, _ in split_frames(runs, split, conf)))


def target_stats(runs, split, conf):
    """EXACT mean/var of the normalized target over every valid pixel of the
    split (float64 accumulation, deterministic — no sampling). Feeds the
    data-informed GP hyperparameter INIT (Sanaa ruling 2026-07-12): this is an
    initialization constant, NOT a normalization of the data — the spec-S1.2
    target definition (pi * D^2/U^2) is untouched."""
    n, s1, s2 = 0, 0.0, 0.0
    for ri, fi in split_frames(runs, split, conf):
        r = runs[ri]
        U = _f(r.U_snap[fi])
        y = r.pi[fi][r.valid].astype(np.float64) * (r.D * r.D / (U * U))
        n += y.size
        s1 += float(y.sum())
        s2 += float((y * y).sum())
    mean = s1 / n
    var = max(s2 / n - mean * mean, 0.0)
    return {'n': int(n), 'mean': float(mean), 'var': float(var)}


def multitask_split_D(conf):
    """Single-assignment near/far task boundary (in units of D) = the MIDPOINT
    of the two specialist bands (near sdf<=near_sdf_hi, far sdf>=far_sdf_lo).
    Same number the model recomputes from data.multitask_bands (Sanaa GO
    2026-07-21). Defaults mirror the two-band recipe (near 1.5, far 1.0 ->
    split 1.25)."""
    dc = conf.get('data', {}) or {}
    mtb = dc.get('multitask_bands', {}) or {}
    return 0.5 * (_f(mtb.get('near_sdf_hi', 1.5)) + _f(mtb.get('far_sdf_lo', 1.0)))


def target_stats_multitask(runs, split, conf):
    """PER-TASK exact mean/var of the normalized target over the split's valid
    pixels (float64, deterministic), split at multitask_split_D * D: task 0 =
    near (sdf <= split), task 1 = far (sdf > split). Feeds the coregionalized
    model's PER-TASK y-standardization (Sanaa GO 2026-07-21) -- each task gets
    its OWN (mean, var) from its OWN pixels, so the ~40x near/far amplitude gap
    is carried by the task structure, not one shared scale. Mirrors
    target_stats: an INIT constant, never a per-sample normalization."""
    split_D = multitask_split_D(conf)
    n = [0, 0]; s1 = [0.0, 0.0]; s2 = [0.0, 0.0]
    for ri, fi in split_frames(runs, split, conf):
        r = runs[ri]
        U = _f(r.U_snap[fi])
        yfull = r.pi[fi].astype(np.float64) * (r.D * r.D / (U * U))
        near = r.valid & (r.sdf <= split_D * r.D)
        far = r.valid & (r.sdf > split_D * r.D)
        for t, tm in enumerate((near, far)):
            yv = yfull[tm]
            n[t] += int(yv.size)
            s1[t] += float(yv.sum())
            s2[t] += float((yv * yv).sum())
    means, vars_ = [], []
    for t in range(2):
        if n[t] == 0:
            raise ValueError(f"multitask target_stats: task {t} "
                             f"({'near' if t == 0 else 'far'}) has no valid "
                             f"pixel in split {split!r} (split_D={split_D})")
        m = s1[t] / n[t]
        means.append(float(m))
        vars_.append(float(max(s2[t] / n[t] - m * m, 0.0)))
    return {'n': int(n[0] + n[1]), 'n_task': [int(n[0]), int(n[1])],
            'mean': means, 'var': vars_, 'split_D': float(split_D)}


def conditioning_stats(runs, split, conf):
    """Recorded normalization constants for the ORDER-3 conditioning inputs,
    exact over the split (float64): ensemble std of zeta_dot over frames
    (frame-level — zeta_dot is constant per frame) and mean of the normalized
    |grad omega_bar|* feature over every valid pixel. Mirrors target_stats:
    initialization/normalization constants, never per-sample statistics."""
    frames = split_frames(runs, split, conf)
    zd = np.array([runs[ri].zeta_dot_snap[fi] for ri, fi in frames], dtype=np.float64)
    out = {'zdot_sd': float(zd.std()), 'zdot_n_frames': int(zd.size)}
    # wallv2 NaN root cause (probe2, 2026-07-19): with use_wall_gate the
    # stored gradmag/lapmag are exp(-sdf/D)-gated, so a mean over ALL valid
    # pixels collapses (most of the domain gated to ~0) -> tiny scales ->
    # normalized g spread ~533 -> K_zz NotPSD -> ep-0 NaN ELBO. Scales are
    # therefore computed in the UNGATED convention (divide the gate back
    # out, f64 exact) - identical numbers to the proven lap-run scaling -
    # while the FEATURES stay gated: |gated/ungated_scale| <= the lap run's
    # trained range by construction (gate <= 1).
    wall_gate = bool(conf.get('model', {}).get('use_wall_gate', False))

    def _ungate(r, vals_valid):
        if not wall_gate:
            return vals_valid
        w = np.exp(-np.maximum(r.sdf, 0.0) / r.D)[r.valid]
        return vals_valid / w

    if all(getattr(r, 'need_grad', False) for r in runs):
        n, s1, s2 = 0, 0.0, 0.0
        for ri, fi in frames:
            r = runs[ri]
            U = _f(r.U_snap[fi])
            gv = r.gradmag[fi][r.valid].astype(np.float64) * (r.D * r.D / U)
            gv = _ungate(r, gv)
            n += gv.size
            s1 += float(gv.sum())
            s2 += float((gv * gv).sum())
        out['g_scale'] = s1 / n
        out['g2_scale'] = s2 / n          # s_feat normalization (structural prior)
        out['g_n_pixels'] = int(n)
    if all(getattr(r, 'need_lap', False) for r in runs):
        n, s1 = 0, 0.0
        for ri, fi in frames:
            r = runs[ri]
            U = _f(r.U_snap[fi])
            lv = r.lapmag[fi][r.valid].astype(np.float64) * (r.D * r.D * r.D / U)
            lv = _ungate(r, lv)
            n += lv.size
            s1 += float(lv.sum())
        out['lap_scale'] = s1 / n
        out['lap_n_pixels'] = int(n)
    return out


class PiffCropDataset(Dataset):
    """Deterministic crop sampler. call set_epoch(ep) each epoch — the crop
    table is a pure function of (seed, split, epoch)."""

    def __init__(self, runs, split, conf, seed, n_crops=None):
        self.runs, self.split, self.conf = runs, split, conf
        self.seed = int(seed)
        dc = conf['data']
        self.size = int(dc['crop'])
        # crop-border loss erosion (proof-check M1, 2026-07-30): circular
        # padding on a SUB-DOMAIN crop wraps the crop's own far edge in as
        # the "neighbor" — a physically distant location. Pixels within the
        # receptive-field half-width of the crop border therefore see
        # fabricated convolution context; training them against truth is a
        # train/eval mismatch (full_frame's wrap IS the true periodic
        # neighbor). Erode the LOSS mask by rf_half on crop borders; crops
        # spanning the full domain (full_frame path) are exempt.
        mc_ = conf.get('model', {}) or {}
        n_layers = len(mc_.get('channels', [32, 32, 16]))
        self.border_erode = n_layers * (int(mc_.get('kernel', 5)) // 2)
        self.frames = split_frames(runs, split, conf)
        self.n_crops = int(n_crops if n_crops is not None
                           else dc[f'crops_per_epoch_{split}'])
        self.wake_frac = _f(dc['wake_frac'])
        self.wxlo, self.wxhi = _f(dc['wake_x_lo_D']), _f(dc['wake_x_hi_D'])
        self.wyh = _f(dc['wake_y_half_D'])
        # signal-biased sampling (2026-07-13): fraction of TRAIN crops whose
        # centers are drawn from the per-frame Pi^2 block distribution. 0.0
        # (default) = EXACT legacy path, bit-identical crop tables. TRAIN-ONLY
        # (G4 finding 2): val crops keep the legacy distribution so the val
        # curve / T6 gate stay comparable across runs. In the train three-way
        # split the wake share is wake_frac*(1-signal_frac); remainder uniform.
        self.signal_frac = _f(dc.get('signal_frac', 0.0)) if split == 'train' else 0.0
        self.signal_block = int(dc.get('signal_block', 8))
        # tail-biased crop sampling (wallv2, Sanaa GO 2026-07-18):
        # data.tail_bias {frac, quantile}. frac = 0.0 (default) => the sampler
        # below is UNTOUCHED — bit-identical crop tables (same rng sequence).
        # frac > 0 (TRAIN-ONLY, like signal_frac; val/eval keep the legacy
        # distribution): that fraction of crops centers on a pixel drawn
        # uniformly from the top-(1-quantile) |Pi| valid pixels of the sampled
        # frame; the remaining (1-frac) follow the existing signal/wake/
        # uniform split with their conf shares unchanged (conditionally).
        tb = dc.get('tail_bias') or {}
        self.tail_frac = _f(tb.get('frac', 0.0)) if split == 'train' else 0.0
        self.tail_quantile = _f(tb.get('quantile', 0.999))
        # two-band redraw signal quantile (G4 MAJOR 3, 2026-07-20): when an
        # out-of-band crop center is redrawn, this fraction of the in-band
        # valid pixels' |Pi| distribution defines the "high-|Pi|" pool that
        # data.signal_frac of the redraws are taken from — the in-band
        # analogue of the Pi^2 block bias. Only read when data.band is
        # present; irrelevant (and unused) otherwise.
        self.band_signal_quantile = _f(dc.get('band_signal_quantile', 0.9))
        self.set_epoch(0)

    def set_epoch(self, epoch):
        # fixed split ids — never hash() (PYTHONHASHSEED randomization breaks T1)
        rng = np.random.default_rng([self.seed, {'train': 0, 'val': 1}[self.split], int(epoch)])
        tbl = np.empty((self.n_crops, 4), dtype=np.int64)
        pick = rng.integers(0, len(self.frames), size=self.n_crops)
        if self.tail_frac > 0.0:
            # wallv2 tail-biased split (TRAIN-ONLY; tail_frac 0.0 = the exact
            # legacy paths below, bit-identical). Crop i is a TAIL crop when
            # u[i] < tail_frac: center drawn uniformly from the frame's
            # top-(1-quantile) |Pi| valid pixels (periodic wrap handles the
            # crop boundary exactly as the legacy sampler). Otherwise u[i] is
            # rescaled to u2 uniform on [0,1) given non-tail, and the EXISTING
            # signal/wake/uniform thresholds apply unchanged — conf shares
            # keep their meaning conditionally on the (1-frac) remainder.
            wake_hi = self.signal_frac + self.wake_frac * (1.0 - self.signal_frac)
            u = rng.random(self.n_crops)
            for i in range(self.n_crops):
                ri, fi = self.frames[pick[i]]
                r = self.runs[ri]
                if u[i] < self.tail_frac:
                    iy_c, ix_c = r.tail_candidates(fi, self.tail_quantile)
                    if iy_c.size == 0:          # cannot happen while n_valid>0; uniform fallback
                        cy = int(rng.integers(0, r.Ny))
                        cx = int(rng.integers(0, r.Nx))
                    else:
                        j = int(rng.integers(0, iy_c.size))
                        cy = int(iy_c[j]); cx = int(ix_c[j])
                    tbl[i] = (ri, fi, cy, cx)
                    continue
                u2 = (u[i] - self.tail_frac) / (1.0 - self.tail_frac)
                if u2 < self.signal_frac:
                    b = self.signal_block
                    w = r.signal_block_weights(b)[fi]
                    wsum = float(w.sum())
                    if wsum <= 0.999:           # quiescent frame (G4 finding 1)
                        cy = int(rng.integers(0, r.Ny))
                        cx = int(rng.integers(0, r.Nx))
                        tbl[i] = (ri, fi, cy, cx)
                        continue
                    flat = rng.choice(w.size, p=w.ravel())
                    by, bx = divmod(int(flat), w.shape[1])
                    cy = (by * b + int(rng.integers(0, b))) % r.Ny
                    cx = (bx * b + int(rng.integers(0, b))) % r.Nx
                elif u2 < wake_hi:
                    x = r.x_c + rng.uniform(self.wxlo, self.wxhi) * r.D
                    y = r.y_c + rng.uniform(-self.wyh, self.wyh) * r.D
                    cy = int(round(y / r.dy)) % r.Ny
                    cx = int(round(x / r.dx)) % r.Nx
                else:
                    cy = int(rng.integers(0, r.Ny))
                    cx = int(rng.integers(0, r.Nx))
                tbl[i] = (ri, fi, cy, cx)
        elif self.signal_frac <= 0.0:
            # EXACT legacy path (signal_frac 0): same rng call sequence,
            # bit-identical crop tables to pre-2026-07-13 code
            wake = rng.random(self.n_crops) < self.wake_frac
            for i in range(self.n_crops):
                ri, fi = self.frames[pick[i]]
                r = self.runs[ri]
                if wake[i]:
                    x = r.x_c + rng.uniform(self.wxlo, self.wxhi) * r.D
                    y = r.y_c + rng.uniform(-self.wyh, self.wyh) * r.D
                    cy = int(round(y / r.dy)) % r.Ny
                    cx = int(round(x / r.dx)) % r.Nx   # window may pass the outlet: wrap; loss mask handles sponge
                else:
                    cy = int(rng.integers(0, r.Ny))
                    cx = int(rng.integers(0, r.Nx))
                tbl[i] = (ri, fi, cy, cx)
        else:
            # three-way split: signal-biased (Pi^2 block distribution) /
            # geometric wake box / uniform. Wake share scaled by
            # (1-signal_frac) so conf wake_frac keeps its legacy meaning.
            wake_hi = self.signal_frac + self.wake_frac * (1.0 - self.signal_frac)
            u = rng.random(self.n_crops)
            for i in range(self.n_crops):
                ri, fi = self.frames[pick[i]]
                r = self.runs[ri]
                if u[i] < self.signal_frac:
                    b = self.signal_block
                    w = r.signal_block_weights(b)[fi]
                    wsum = float(w.sum())
                    if wsum <= 0.999:
                        # quiescent/zero-energy frame (G4 finding 1): the
                        # normalized row cannot feed rng.choice — uniform crop
                        cy = int(rng.integers(0, r.Ny))
                        cx = int(rng.integers(0, r.Nx))
                        tbl[i] = (ri, fi, cy, cx)
                        continue
                    flat = rng.choice(w.size, p=w.ravel())
                    by, bx = divmod(int(flat), w.shape[1])
                    cy = (by * b + int(rng.integers(0, b))) % r.Ny
                    cx = (bx * b + int(rng.integers(0, b))) % r.Nx
                elif u[i] < wake_hi:
                    x = r.x_c + rng.uniform(self.wxlo, self.wxhi) * r.D
                    y = r.y_c + rng.uniform(-self.wyh, self.wyh) * r.D
                    cy = int(round(y / r.dy)) % r.Ny
                    cx = int(round(x / r.dx)) % r.Nx
                else:
                    cy = int(rng.integers(0, r.Ny))
                    cx = int(rng.integers(0, r.Nx))
                tbl[i] = (ri, fi, cy, cx)
        # ---- two-band crop-center restriction (Sanaa GO 2026-07-20) -------- #
        # Applied as a POST-PASS on the finished table, with its OWN rng
        # stream, so the legacy signal/wake/uniform/tail call sequence above is
        # untouched: with data.band ABSENT this loop does not run and the crop
        # table is bit-identical to the pre-band code. Centers that already
        # landed in-band are kept; out-of-band centers are REDRAWN.
        #
        # G4 MAJOR 3 (2026-07-20) — the redraw must PRESERVE SIGNAL CHARACTER.
        # A plain uniform-in-band redraw silently converted the NEAR
        # specialist's sampler to uniform: the near band is a thin collar, so
        # most signal/wake centers land outside it and were ALL replaced by
        # uniform draws — the near model lost the Pi^2 signal bias that is its
        # whole point, and the two specialists no longer differed only by band.
        # The redraw therefore mirrors the conf's own signal share: with
        # probability data.signal_frac the replacement center comes from the
        # HIGH-|Pi| in-band candidates (tail_candidates at
        # data.band_signal_quantile — its threshold is a quantile over the
        # BAND-RESTRICTED valid mask, so those pixels are in-band by
        # construction), otherwise uniformly from the in-band valid pixels.
        # Crops still WRAP periodically and still span out-of-band pixels —
        # those are excluded by the loss mask (the band-restricted self.valid),
        # never by zeroing inputs (spec S1.5).
        self.redraw_stats = None
        if any(r.band is not None for r in self.runs):
            brng = np.random.default_rng(
                [self.seed, {'train': 0, 'val': 1}[self.split], int(epoch), 7])
            u_rd = brng.random(self.n_crops)
            per_run, n_band, n_red, n_sig = {}, 0, 0, 0
            for i in range(self.n_crops):
                r = self.runs[int(tbl[i, 0])]
                if r.band is None:
                    continue
                st = per_run.setdefault(r.name,
                                        {'n': 0, 'redrawn': 0, 'signal': 0})
                st['n'] += 1
                n_band += 1
                if r.valid[int(tbl[i, 2]), int(tbl[i, 3])]:
                    continue                       # already in-band: keep it
                st['redrawn'] += 1
                n_red += 1
                cand = None
                if u_rd[i] < self.signal_frac:
                    iy_c, ix_c = r.tail_candidates(int(tbl[i, 1]),
                                                   self.band_signal_quantile)
                    if iy_c.size:                  # high-|Pi| in-band draw
                        cand = (iy_c, ix_c)
                        st['signal'] += 1
                        n_sig += 1
                if cand is None:                   # uniform in-band draw
                    cand = r.band_candidates()
                iy_c, ix_c = cand
                j = int(brng.integers(0, iy_c.size))
                tbl[i, 2], tbl[i, 3] = int(iy_c[j]), int(ix_c[j])
            for st in per_run.values():
                st['redraw_frac'] = st['redrawn'] / max(st['n'], 1)
                st['signal_frac_of_redraws'] = (st['signal']
                                                / max(st['redrawn'], 1))
            self.redraw_stats = {
                'split': self.split, 'epoch': int(epoch),
                'n_crops': int(self.n_crops), 'n_band_crops': int(n_band),
                'n_redrawn': int(n_red),
                'redraw_frac': n_red / max(n_band, 1),
                'n_redrawn_signal': int(n_sig),
                'signal_frac_of_redraws': n_sig / max(n_red, 1),
                'conf_signal_frac': float(self.signal_frac),
                'band_signal_quantile': float(self.band_signal_quantile),
                'per_run': per_run,
            }
            # ON THE RECORD BEFORE ANY GATE IS READ: a band result cannot be
            # interpreted without the crop distribution that produced it
            print(f"[dataset] band crop redraw {self.split} ep{int(epoch)}: "
                  f"{n_red}/{n_band} centers redrawn "
                  f"({100.0 * n_red / max(n_band, 1):.1f}%), of which {n_sig} "
                  f"({100.0 * n_sig / max(n_red, 1):.1f}%) from the high-|Pi| "
                  f"in-band tail (q={self.band_signal_quantile})", flush=True)
        self.table = tbl

    def __len__(self):
        return self.n_crops

    def __getitem__(self, i):
        ri, fi, cy, cx = self.table[i]
        r = self.runs[ri]
        x, y, m, zeta, zeta_dot, g, lap, psi, reg, sigc = \
            r.crop(fi, cy, cx, self.size)
        b = self.border_erode
        if b > 0 and self.size < min(r.Ny, r.Nx):
            m = m.clone()               # never mutate RunData's arrays
            m[:b, :] = False
            m[-b:, :] = False
            m[:, :b] = False
            m[:, -b:] = False
        out = {'x': x, 'y': y, 'mask': m, 'zeta': zeta, 'zeta_dot': zeta_dot,
               'run': int(ri), 'frame': int(fi)}
        if g is not None:
            out['g'] = g
        if lap is not None:
            out['lap'] = lap
        if psi is not None:
            out['psi'] = psi
        if reg is not None:
            out['reg'] = reg
        if sigc is not None:
            out['sigc'] = sigc
        return out

    def epoch_hash(self):
        """Regression hash of the full epoch's tensors (T1)."""
        h = hashlib.sha256()
        h.update(self.table.tobytes())
        for i in range(len(self)):
            s = self[i]
            for k in ('x', 'y', 'mask', 'zeta', 'zeta_dot', 'g', 'lap', 'psi',
                      'reg', 'sigc'):
                if k in s:
                    h.update(s[k].numpy().tobytes())
        return h.hexdigest()


def describe(runs, conf, seed):
    """Loggable dataset summary (seed logged in every artifact — spec S1.8)."""
    # per-run frame accounting (v4-NR): with per-run windows the pooled counts
    # can hide a member contributing zero val frames — state every member's
    # own train/val contribution explicitly (L001: populations are named).
    tr_f = split_frames(runs, 'train', conf)
    va_f = split_frames(runs, 'val', conf)
    per_run_frames = {}
    for ri, r in enumerate(runs):
        ntr = sum(1 for a, _ in tr_f if a == ri)
        nva = sum(1 for a, _ in va_f if a == ri)
        per_run_frames[r.name] = {
            'train': ntr, 'val': nva,
            't_span': [float(r.times[0]), float(r.times[-1])]}
    return {
        'seed': int(seed),
        'variant': conf['data'].get('variant') or 'sharp-canonical',
        'dealias_correct_pi': bool(
            conf['data'].get('dealias_correct_pi', False)),
        'target_lowk_boxcut': float(
            conf['data'].get('target_lowk_boxcut', 0) or 0),
        'runs': [r.name for r in runs],
        'per_run_windows': conf['data'].get('per_run_windows') or None,
        'per_run_frames': per_run_frames,
        'n_train_frames': len(tr_f),
        'n_val_frames': len(va_f),
        'N_train_pixels': count_masked_pixels(runs, 'train', conf),
        'N_val_pixels': count_masked_pixels(runs, 'val', conf),
        'valid_per_frame': {r.name: r.n_valid for r in runs},
        'lomo_holdout': conf['data'].get('lomo_holdout'),
        'band': (runs[0].band if runs and runs[0].band else None),
        'multitask': bool(conf.get('model', {}).get('multitask', False)),
        'geom_channels': bool(conf.get('model', {}).get('geom_channels',
                                                        False)),
        'geom_kappa_clip': (conf.get('model', {}).get('geom_kappa_clip')
                            if conf.get('model', {}).get('geom_channels',
                                                         False) else None),
    }


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description="loader smoke: build splits, print summary")
    ap.add_argument('--config', default=str(Path(__file__).parent / 'conf_piff.yaml'))
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    conf = load_conf(args.config)
    runs = build_runs(conf)
    print(json.dumps(describe(runs, conf, args.seed), indent=2))
    ds = PiffCropDataset(runs, 'train', conf, args.seed)
    s = ds[0]
    print({k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in s.items()})
    print('epoch_hash', ds.epoch_hash()[:16])
