"""
CNN-only Pi_FF closure: FiLM-CNN + 1x1 conv head, NO GP (Sanaa order
2026-07-22). Question under test: can the conditioned CNN alone train well?
Lock this, then re-add the GP head.

Prediction contract:
    yhat_std(x)        = head(FiLMCNN(x; zeta, zeta_dot))          [standardized]
    Pi_hat(x)          = yhat_std(x) * sigma_loc(x)                [physical Pi*]
                         (sigma_loc: legacy = sdf-binned profile; region-
                         resolved = per-(region, region-relative-bin) profile
                         on the dataset's sigc coordinate)
sigma_loc is a FROZEN per-pixel scale: the train-split rms of the normalized
target Pi* binned by sdf/D (piecewise-LINEAR interpolation between bin centers
— a step profile would print bin seams into the physical field), recorded as
buffers in every checkpoint, inverted exactly at prediction. Loss = plain MSE
in the standardized space = MSE weighted by 1/sigma_loc^2 in physical space.
This carries the ~40x near/far amplitude gap with ZERO learnable weighting —
the D/E ELBO-buy-out family and the mtgp task machinery cannot exist here.
"""

import numpy as np
import torch
import torch.nn as nn

from model_piff import FiLMCNN


class PiffCNN(nn.Module):
    """FiLM-CNN + 1x1 conv head. Inputs identical to PiffModel's CNN level:
    x (B,4,H,W) = [omega*, u*, v*, sdf*], conditioner (zeta, zeta_dot/zdot_sd)."""

    def __init__(self, conf):
        super().__init__()
        mc = conf['model']
        dc = conf.get('data', {}) or {}
        self.use_zeta_dot = bool(mc.get('use_zeta_dot', False))
        # v2 (Sanaa order 2026-07-22 night): |lap(omega_bar)|* as a 5th CNN
        # INPUT channel, log1p-compressed by the recorded lap_scale (the
        # 2026-07-16 heavy-tail lesson; raw range 0..332 -> ~[0, 5.9]).
        # Default OFF -> v1 checkpoints byte-identical (buffer non-persistent).
        self.use_lap_input = bool(mc.get('use_lap_input', False))
        # v3: psi* = (inv-lap omega)/(U D) as a NONLOCAL input channel
        self.use_psi_input = bool(mc.get('use_psi_input', False))
        # v3r (Sanaa order 2026-07-27, after Kim/Park/Choi JFM 984 A6): the
        # 3-region streamwise partition (body / formation / rest, bounds
        # model.region_x_bounds_D in obstacle units, built in dataset_piff).
        #   use_region_input: append the indicators (reg==1), (reg==2) as two
        #     CNN input channels (region 0 implied) -- with sdf (channel 3
        #     UNCHANGED) the network has a per-region distance variable.
        #   use_region_sigma: sigma_loc becomes region-resolved -- rms(Pi*)
        #     per (region, sdf-bin), each pixel standardized by ITS region's
        #     profile. Loss-side only: model I/O stays U,D-normalized (the
        #     paper's generalization argument against rms-normalized
        #     variables is respected).
        # Both default OFF -> pre-v3r checkpoints byte-identical.
        self.use_region_input = bool(mc.get('use_region_input', False))
        self.use_region_sigma = bool(mc.get('use_region_sigma', False))
        # one-model-for-all-geometries channels (Sanaa design 2026-08-11):
        # with model.geom_channels the DATASET already delivers x with 5
        # extra static planes at channels 4..8 (nhat_x, nhat_y, kappa*,
        # chi_obs_bar, sponge-dist*; built by geom_channels.py, one module
        # for training AND inference — L004). They ride inside x, so
        # features_in / forward / sigma_loc need no new argument and
        # x[:, 3] stays sdf_star. The model records the flag so ckpts
        # round-trip it via the saved conf; in_channels is VALIDATED
        # against the flag arithmetic below (a wrong count would otherwise
        # surface as an opaque conv0 shape error mid-batch). Default OFF
        # => byte-identical state_dict schema (no new buffers/params).
        self.use_geom_channels = bool(mc.get('geom_channels', False))
        if self.use_geom_channels:
            expected = (4 + 5 + int(self.use_lap_input)
                        + int(self.use_psi_input)
                        + 2 * int(self.use_region_input))
            if int(mc['in_channels']) != expected:
                raise ValueError(
                    f"model.in_channels={mc['in_channels']} but the flag "
                    f"arithmetic gives {expected} (4 base + 5 geom + "
                    f"{int(self.use_lap_input)} lap + "
                    f"{int(self.use_psi_input)} psi + "
                    f"{2 * int(self.use_region_input)} region)")
        self.n_regions = 3
        cond_dim = 1 + int(self.use_zeta_dot)
        self.cnn = FiLMCNN(in_channels=int(mc['in_channels']),
                           channels=mc['channels'], kernel=int(mc['kernel']),
                           film=bool(mc['film']),
                           film_hidden=int(mc['film_hidden']),
                           cond_dim=cond_dim)
        self.head = nn.Conv2d(self.cnn.out_dim, 1, kernel_size=1)
        self.sdf_clip_D = float(dc.get('sdf_clip_D', 2.0))
        nb = int(mc.get('sigma_loc_bins', 24))
        # sigma_loc profile buffers — recorded in every ckpt (same contract as
        # PiffModel.y_mu/y_sd). sig_rms init 1.0 = identity until
        # set_sigma_profile is called.
        # LEGACY (no region sigma): centers over s = clip(sdf/D, 0, clipD).
        # REGION-RELATIVE (Sanaa order 2026-07-29): each region row is binned
        # on its OWN normalized coordinate sigc in [0,1] (body: wall-normal
        # sdf/clipD KEPT per ruling; formation/rest: streamwise fraction of
        # the region, built in dataset_piff) — bin width scales with the
        # region, so normalization neighborhoods stay regime-consistent under
        # the non-stationary ensemble. Edges are then [0,1], NOT sdf/D; a
        # pre-2026-07-29 region ckpt (sdf-binned rows) has no sig_coord_ver
        # buffer and REFUSES to load (strict state_dict) — never silently
        # reinterpret an old profile on the new coordinate.
        if self.use_region_sigma:
            edges = torch.linspace(0.0, 1.0, nb + 1)
            self.register_buffer('sig_coord_ver', torch.ones(()))
        else:
            edges = torch.linspace(0.0, self.sdf_clip_D, nb + 1)
        self.register_buffer('sig_edges', edges)
        self.register_buffer('sig_centers', 0.5 * (edges[:-1] + edges[1:]))
        # region-resolved profile is (n_regions, nb); legacy profile is (nb,)
        self.register_buffer('sig_rms',
                             torch.ones(self.n_regions, nb)
                             if self.use_region_sigma else torch.ones(nb))
        self.register_buffer('sig_set', torch.zeros(()))
        self.register_buffer('zdot_sd', torch.ones(()),
                             persistent=self.use_zeta_dot)
        self.register_buffer('lap_scale', torch.ones(()),
                             persistent=self.use_lap_input)

    # ---- recorded constants ---------------------------------------------- #
    def set_sigma_profile(self, rms):
        """Install the train-split rms(Pi*) per sdf/D bin (train_cnn.sigma_profile
        output). Refuses non-positive values — empty bins must be filled by the
        caller (nearest non-empty), a zero rms would divide the loss by 0."""
        rms = torch.as_tensor(np.asarray(rms, dtype=np.float64),
                              dtype=self.sig_rms.dtype)
        if rms.shape != self.sig_rms.shape:
            raise ValueError(f"sigma profile shape {tuple(rms.shape)} != "
                             f"{tuple(self.sig_rms.shape)}")
        if not bool((rms > 0).all()):
            raise ValueError(f"sigma profile has non-positive bins: {rms.tolist()}")
        self.sig_rms.copy_(rms)
        self.sig_set.fill_(1.0)
        rec = (rms.tolist() if rms.dim() > 1
               else [float(v) for v in rms])
        return {'sigma_loc_rms': rec,
                'sigma_loc_edges': [float(v) for v in self.sig_edges]}

    def set_zdot_sd(self, zdot_sd):
        zdot_sd = float(zdot_sd)
        if not zdot_sd > 0.0:
            raise ValueError(f"zdot_sd={zdot_sd}: no zeta_dot variance in the "
                             f"pool — use_zeta_dot is meaningless, refuse loudly")
        self.zdot_sd.fill_(zdot_sd)
        return {'zdot_sd': zdot_sd}

    def set_lap_scale(self, lap_scale):
        lap_scale = float(lap_scale)
        if not lap_scale > 0.0:
            raise ValueError(f"bad lap_scale={lap_scale}")
        self.lap_scale.fill_(lap_scale)
        return {'lap_scale': lap_scale}

    # ---- forward ----------------------------------------------------------- #
    def _cond(self, zeta, zeta_dot):
        if self.use_zeta_dot:
            if zeta_dot is None:
                raise ValueError("use_zeta_dot=true but zeta_dot not supplied")
            return torch.stack([zeta, zeta_dot / self.zdot_sd], dim=-1)  # (B,2)
        return zeta

    def features_in(self, x, lap=None, psi=None, reg=None):
        """CNN input tensor: 4 canonical channels, +log1p(|lap|/scale) as
        channel 4 (use_lap_input), +psi* as channel 5 (use_psi_input),
        +(reg==1),(reg==2) indicators as channels 6,7 (use_region_input;
        region 0 = body box implied). sdf stays channel 3 — sigma_loc/region
        logic read x[:, 3] unchanged."""
        cols = [x]
        if self.use_lap_input:
            if lap is None:
                raise ValueError("use_lap_input=true but lap not supplied")
            cols.append(torch.log1p(lap / self.lap_scale).unsqueeze(1))
        if self.use_psi_input:
            if psi is None:
                raise ValueError("use_psi_input=true but psi not supplied")
            cols.append(psi.unsqueeze(1))
        if self.use_region_input:
            if reg is None:
                raise ValueError("use_region_input=true but reg not supplied")
            cols.append((reg == 1).to(x.dtype).unsqueeze(1))
            cols.append((reg == 2).to(x.dtype).unsqueeze(1))
        return x if len(cols) == 1 else torch.cat(cols, dim=1)

    def forward(self, x, zeta, zeta_dot=None, lap=None, psi=None, reg=None):
        """(B,4,H,W),(B,)[,...] -> standardized prediction."""
        f = self.cnn(self.features_in(x, lap, psi, reg),
                     self._cond(zeta, zeta_dot))
        return self.head(f).squeeze(1)

    def sigma_loc(self, x, reg=None, sigc=None):
        """Per-pixel frozen scale (B,H,W), piecewise-linear in the bin-center
        rms profile (constant beyond the first/last center).
        LEGACY path (no region sigma): coordinate from input channel 3,
        s = sdf_star * sdf_clip_D clamped to [0, clipD].
        REGION-RELATIVE path (use_region_sigma): coordinate is the dataset's
        sigc plane in [0,1] (body: wall-normal; formation/rest: streamwise
        region fraction) and each pixel reads ITS region's row. reg (B,H,W)
        long AND sigc (B,H,W) float are both required — refuse silently-wrong
        region-blind or coordinate-blind standardization. ONE code path for
        training loss, eval un-standardization and the GP residual (the
        seam-guard consistency rule: hard field in the loss + a different
        field at application = bias ring along every border)."""
        if not bool(self.sig_set):
            raise RuntimeError("sigma_loc profile not set — call "
                               "set_sigma_profile before any prediction")
        c = self.sig_centers
        if self.use_region_sigma:
            if reg is None or sigc is None:
                raise ValueError("use_region_sigma=true: sigma_loc needs BOTH "
                                 "reg and sigc (region-relative coordinate)")
            s = sigc.clamp(float(c[0]), float(c[-1]))
        else:
            s = (x[:, 3] * self.sdf_clip_D).clamp(float(c[0]), float(c[-1]))
        hi = torch.bucketize(s, c).clamp(1, c.numel() - 1)   # right center idx
        lo = hi - 1
        w = (s - c[lo]) / (c[hi] - c[lo])
        if self.use_region_sigma:
            return ((1.0 - w) * self.sig_rms[reg, lo]
                    + w * self.sig_rms[reg, hi])
        return (1.0 - w) * self.sig_rms[lo] + w * self.sig_rms[hi]

    def predict_physical(self, x, zeta, zeta_dot=None, lap=None, psi=None,
                         reg=None, sigc=None):
        """Physical-units prediction Pi_hat* (B,H,W): standardization inverted
        exactly by the recorded profile."""
        return (self.forward(x, zeta, zeta_dot, lap, psi, reg)
                * self.sigma_loc(x, reg, sigc))

    # ---- logging ----------------------------------------------------------- #
    def film_norms(self):
        """||dgamma||, ||beta|| at the conditioner-range midpoint 0 (same probe
        as PiffModel.film_norms — the FiLM-activity signal for the monitor)."""
        with torch.no_grad():
            gb = self.cnn.film_mlp(torch.zeros(
                1, self.cnn.cond_dim, device=self.sig_rms.device))
            dgamma, beta = gb.chunk(2, dim=-1)
            return float(dgamma.norm()), float(beta.norm())
