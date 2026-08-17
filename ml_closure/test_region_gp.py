"""
PLUMBING-ONLY sweep for the REGION-RESOLVED residual GP + FROZEN
heteroscedastic noise table (train_gp_residual --gp-input region;
ctx_features.RegionContextProvider; ood_summaries.frame_summary_region).

NO MEMBER DATA EXISTS ON THIS MACHINE. Every fixture is SYNTHETIC and
exercises code paths -- region-row indexing, the spectral-global vs
moments-regional split, table fit/interp/freeze, the 1/sigma_n^2 ELBO
weighting mechanism, loaders -- never science. Nothing here verifies
OOD-detection or calibration quality; those readings require the ORCD
member data.

Lesson compliance:
  L008  every numeric expectation is HAND-ROLLED in-test (independent
        operands): regional moments vs _moments on hand-built masks, bin
        variances vs np.var on hand-selected pixels, projector columns vs
        direct algebra.
  L004  identity checks that region consumers reuse the production
        objects: ContextProvider.for_member dispatch, replaced_projector
        dispatch, the shared standardize/whiten rules.

Run FROM ml_closure/:  python -m pytest test_region_gp.py -q
"""

import numpy as np
import pytest
import torch

import gpytorch

from ood_summaries import (N_REGIONS, _moments, feature_names,
                           frame_summary, frame_summary_region,
                           region_feature_names, window_summaries)
from ctx_features import (ContextProvider, RegionContextProvider,
                          window_context_region)
from train_gp_residual import (GP_EXTRA, REGION_PIX_NAMES,
                               RegionNoiseTable, RegionProjector,
                               ReplacedInputSVGP, apply_likelihood,
                               assemble_stratified_centers,
                               assert_replaced_frozen, ctx_decay_check,
                               ctx_val_nn_dist, fit_ctx_whitener,
                               fit_pix_scaler, fit_region_noise_table,
                               freeze_replaced_kernel,
                               gp_inputs_and_residual, load_gp_from_ckpt,
                               region_noise_table, replaced_projector,
                               resolve_ctx_lengthscale,
                               stratified_window_region_blocks)
from test_ctx_hybrid import CONF, _FakeRun
from test_replaced_gp import _FakeCNN, _materialize_variational


class _FakeRegionRun(_FakeRun):
    """_FakeRun + the sigma_loc region partition plane (3 streamwise
    bands) and a sigc-like coordinate. Synthetic by construction."""

    def __init__(self, seed=0, T=10, N=48):
        super().__init__(seed, T, N)
        col = np.full(N, 2, dtype=np.int8)
        col[:N // 3] = 0
        col[N // 3:2 * N // 3] = 1
        self.region = np.broadcast_to(col[None, :], (N, N)).copy()
        # region-relative coordinate in [0, 1): streamwise fraction within
        # the band (the dataset's sigc analog)
        frac = np.empty(N)
        for k, (lo, hi) in enumerate([(0, N // 3), (N // 3, 2 * N // 3),
                                      (2 * N // 3, N)]):
            frac[lo:hi] = (np.arange(lo, hi) - lo) / max(hi - lo, 1)
        self.sigc = np.broadcast_to(
            frac[None, :].astype(np.float32), (N, N)).copy()


class _FakeRegionRunFF(_FakeRegionRun):
    """full_frame for the end-to-end init-sequence test: 4 canonical
    channels + reg/sigc planes at the RunData.full_frame positions."""

    def full_frame(self, fi):
        fi = int(fi)
        om = torch.from_numpy(self.omega[fi]).float()
        u = torch.from_numpy(self.u[fi]).float()
        v = torch.from_numpy(self.v[fi]).float()
        sdf = torch.from_numpy((self.sdf / self.D)
                               .astype(np.float32)).clamp(max=1.25)
        x = torch.stack([om, u, v, sdf])
        y = om.clone()
        m = torch.from_numpy(self.valid)
        z0 = torch.zeros(())
        reg = torch.from_numpy(self.region.astype(np.int64))
        sigc = torch.from_numpy(self.sigc)
        return x, y, m, z0, z0.clone(), None, None, None, reg, sigc


# --------------------------------------------------------------------- #
#  CHANGE 1: spectral-global vs moments-regional split                  #
# --------------------------------------------------------------------- #

def test_region_names_and_split():
    names = region_feature_names()
    assert len(names) == 10
    # the 4 spectral names are the gate's own, in the gate's order
    assert names[:4] == feature_names(with_pi=False)[:4]
    # the near/far pairs collapsed to own-region moments
    assert names[4:] == ['om_mean', 'om_std', 'om_skew', 'om_kurt',
                         'u_std', 'v_std']


def test_frame_summary_region_values():
    r = _FakeRegionRun()
    fi = 3
    v = frame_summary_region(r, fi, CONF)
    assert v.shape == (4 + N_REGIONS * 6,)
    # spectral block == the GATE's own global spectral entries (L004: one
    # implementation, exercised through both callers)
    g = frame_summary(r, fi, CONF)
    assert np.allclose(v[:4], g[:4])
    # regional moments HAND-ROLLED (L008): _moments over valid & region==k
    U = 2.0
    om = r.omega[fi].astype(np.float64) * (r.D / U)
    u = r.u[fi].astype(np.float64) / U
    vv = r.v[fi].astype(np.float64) / U
    for k in range(N_REGIONS):
        m = r.valid & (r.region == k)
        exp = list(_moments(om[m])) + [float(u[m].std()), float(vv[m].std())]
        got = v[4 + 6 * k: 4 + 6 * (k + 1)]
        assert np.allclose(got, exp), k
    # regions genuinely differ on this fixture (the split is not a no-op)
    assert not np.allclose(v[4:10], v[10:16])
    # a run without the region plane is refused
    with pytest.raises(ValueError):
        frame_summary_region(_FakeRun(), 0, CONF)


def test_window_context_region_layout_and_join():
    r = _FakeRegionRun()
    frames = list(range(10))
    C, meta, f2w = window_context_region(r, frames, CONF, window_frames=4)
    assert C.shape == (3, N_REGIONS, len(region_feature_names()))
    # join map identical to the chunk arithmetic (independent expectation)
    assert f2w == {fi: fi // 4 for fi in frames}
    assert [m['frames'] for m in meta] == [[0, 1, 2, 3], [4, 5, 6, 7],
                                           [8, 9]]
    # SPECTRAL columns identical across a window's three region rows
    # (global by construction -- decision (a))
    for k in range(1, N_REGIONS):
        assert np.array_equal(C[:, 0, :4], C[:, k, :4])
    # regional columns differ between regions
    assert not np.allclose(C[:, 0, 4:], C[:, 1, 4:])
    # the chunk/median machinery IS window_summaries (L004): rows equal the
    # flat matrix reshaped
    X, _ = window_summaries(r, frames, CONF, window_frames=4,
                            summary_fn=frame_summary_region)
    for k in range(N_REGIONS):
        assert np.array_equal(C[:, k, 4:], X[:, 4 + 6 * k: 4 + 6 * (k + 1)])
        assert np.array_equal(C[:, k, :4], X[:, :4])


# --------------------------------------------------------------------- #
#  RegionContextProvider                                                #
# --------------------------------------------------------------------- #

def _region_provider():
    runs = [_FakeRegionRun(0), _FakeRegionRun(1)]
    return runs, RegionContextProvider.for_training(runs, CONF,
                                                    window_frames=4)


def test_region_provider_layout():
    runs, prov = _region_provider()
    assert prov.region_resolved and prov.n_regions == N_REGIONS
    assert prov.n_windows_train == 4 and prov.n_windows_val == 4
    assert prov.rows.dim() == 3 and prov.rows.shape[:2] == (8, N_REGIONS)
    assert prov.n_ctx == prov.rows.shape[-1]
    assert prov.axis_names_all() == region_feature_names()
    # standardization population: FLATTENED train (window, region) rows
    flat = prov.rows_flat_for_split('train').double().numpy()
    assert flat.shape == (4 * N_REGIONS, prov.n_ctx)
    assert np.allclose(flat.mean(axis=0), 0.0, atol=1e-5)
    # lookup returns the (N_REGIONS, C) row-triple per frame; one window's
    # frames share it, adjacent windows differ
    a = prov.lookup(torch.tensor([0, 0]), torch.tensor([0, 3]))
    assert a.shape == (2, N_REGIONS, prov.n_ctx)
    assert torch.equal(a[0], a[1])
    b = prov.lookup(torch.tensor([0, 0]), torch.tensor([3, 4]))
    assert not torch.equal(b[0], b[1])


def test_region_for_member_dispatch_and_roundtrip():
    runs, prov = _region_provider()
    meta = dict(prov.scaler_meta(), input_space='region')
    # L004: consumers keep calling ContextProvider.for_member and get the
    # region provider back
    m = ContextProvider.for_member(runs[0], list(range(10)), CONF, meta,
                                   run_key=0)
    assert isinstance(m, RegionContextProvider)
    a = prov.lookup(torch.tensor([0]), torch.tensor([0]))
    b = m.lookup(torch.tensor([0]), torch.tensor([0]))
    assert torch.allclose(a, b, atol=1e-6)
    # axis-list drift refused
    bad = dict(meta, names_all=list(meta['names_all'])[:-1])
    with pytest.raises(SystemExit):
        RegionContextProvider.for_member(runs[0], [0, 1], CONF, bad)


# --------------------------------------------------------------------- #
#  region-row indexing: a pixel gets EXACTLY its own region's row       #
# --------------------------------------------------------------------- #

class _FakeRegionProv:
    region_resolved = True
    n_regions = N_REGIONS
    extra_pixel_cols = 2

    def __init__(self, rows3):
        self.rows3 = torch.as_tensor(rows3, dtype=torch.float32)  # (R, C)
        self.n_ctx = int(self.rows3.shape[-1])

    def lookup(self, run_ids, frame_ids):
        B = len(torch.as_tensor(run_ids).reshape(-1))
        return self.rows3.unsqueeze(0).expand(B, -1, -1)


def _region_batch(H=4, W=6, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(1, 4, H, W)
    y = torch.randn(1, H, W)
    mask = torch.ones(1, H, W, dtype=torch.bool)
    mask[0, 0, 0] = False
    reg = torch.randint(0, N_REGIONS, (1, H, W), dtype=torch.int64)
    sigc = torch.rand(1, H, W)
    return {'x': x, 'y': y, 'mask': mask,
            'zeta': torch.zeros(1), 'zeta_dot': torch.zeros(1),
            'reg': reg, 'sigc': sigc,
            'run': torch.tensor([0]), 'frame': torch.tensor([0])}


def test_region_row_indexing_no_leakage():
    """THE region test: construct rows with DIFFERENT values per region and
    assert every pixel carries exactly its own region's row; perturbing
    the OTHER regions' rows must not move a pixel's block (no leakage, no
    concatenation)."""
    C = 5
    rows = np.stack([np.full(C, 10.0), np.full(C, 20.0),
                     np.full(C, 30.0)]) + np.arange(C)[None, :]
    prov = _FakeRegionProv(rows)
    cnn = _FakeCNN()
    F = cnn.cnn.out_dim
    b = _region_batch()
    z, r, _ = gp_inputs_and_residual(cnn, b, 'cpu', prov)
    m = b['mask'][0]
    P = int(m.sum())
    assert z.shape == (P, F + GP_EXTRA + 2 + C)
    reg_m = b['reg'][0][m]
    sigc_m = b['sigc'][0][m]
    xi_col, reg_col, ctx0 = F + GP_EXTRA, F + GP_EXTRA + 1, F + GP_EXTRA + 2
    # xi and reg id ride as per-pixel columns
    assert torch.allclose(z[:, xi_col], sigc_m)
    assert torch.equal(z[:, reg_col].long(), reg_m)
    # each pixel's ctx block == ITS OWN region's row, exactly
    for k in range(N_REGIONS):
        sel = reg_m == k
        if not bool(sel.any()):
            continue
        exp = torch.as_tensor(rows[k], dtype=torch.float32)
        assert torch.allclose(z[sel][:, ctx0:],
                              exp.expand(int(sel.sum()), -1))
    # NO LEAKAGE: perturb the rows of the regions a pixel does NOT belong
    # to -- its z row must be bit-unchanged
    k0 = int(reg_m[0])
    rows_pert = rows.copy()
    for k in range(N_REGIONS):
        if k != k0:
            rows_pert[k] += 1000.0
    z2, _, _ = gp_inputs_and_residual(cnn, b, 'cpu',
                                      _FakeRegionProv(rows_pert))
    sel0 = reg_m == k0
    assert torch.equal(z[sel0], z2[sel0])
    assert not torch.equal(z[~sel0], z2[~sel0])
    # missing reg/sigc planes refused
    b_bad = {k: v for k, v in b.items() if k not in ('reg', 'sigc')}
    with pytest.raises(SystemExit):
        gp_inputs_and_residual(cnn, b_bad, 'cpu', prov)


def test_region_projector_columns():
    F, n_ctx_std = 3, 4
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((60, n_ctx_std))
    wh = fit_ctx_whitener(rows)
    pix_mu = np.array([0.1, -0.5, 0.4])
    pix_sd = np.array([2.0, 0.5, 0.25])
    rep = RegionProjector(F, n_ctx_std, pix_mu, pix_sd,
                          wh['mean'], wh['W'])
    assert rep.input_space == 'region'
    assert rep.n_pix == 3 and rep.pix_cols == [F, F + 3, F + 4]
    assert rep.reg_col == F + GP_EXTRA + 1
    P = 9
    z = torch.randn(P, F + GP_EXTRA + 2 + n_ctx_std)
    out = rep(z)
    assert out.shape == (P, 3 + rep.n_ctx)
    zn = z.double().numpy()
    exp_pix = (zn[:, [F, F + 3, F + 4]] - pix_mu) / pix_sd
    exp_ctx = (zn[:, F + GP_EXTRA + 2:] - wh['mean']) @ wh['W'].T
    assert np.allclose(out[:, :3].numpy(), exp_pix, atol=1e-5)
    assert np.allclose(out[:, 3:].numpy(), exp_ctx, atol=1e-4)
    # dropped columns: encoder features, zeta, zdot AND the reg id column
    z2 = z.clone()
    z2[:, :F] += 100.0
    z2[:, F + 1] += 100.0
    z2[:, F + 2] += 100.0
    z2[:, rep.reg_col] += 100.0
    assert torch.allclose(rep(z2), out)
    with pytest.raises(SystemExit):
        rep(z[:, :-1])
    # dispatch: input_space 'region' in ckpt meta -> RegionProjector (L004)
    meta = {'input_space': 'region', 'n_ctx_std': n_ctx_std,
            'pix_scaler': {'mu': pix_mu, 'sd': pix_sd},
            'ctx_whiten': {'mean': wh['mean'], 'W': wh['W']}}
    rep2 = replaced_projector(meta, F)
    assert isinstance(rep2, RegionProjector)
    assert torch.allclose(rep2(z), out)


# --------------------------------------------------------------------- #
#  CHANGE 2: the frozen noise table                                     #
# --------------------------------------------------------------------- #

def _toy_table(nb=6):
    tab = np.arange(1, N_REGIONS * nb + 1, dtype=np.float64) \
        .reshape(N_REGIONS, nb) * 0.1
    n_px = np.full((N_REGIONS, nb), 500, np.int64)
    edges = np.linspace(0.0, 1.0, nb + 1)
    return RegionNoiseTable(tab, n_px, edges, {'fit_window': {'t': 0}})


def test_noise_table_interp_is_sigma_loc_pattern():
    nt = _toy_table()
    c = nt.centers.numpy()
    # at a bin center: the exact table value of the point's OWN region
    reg = torch.tensor([0, 1, 2])
    s = torch.tensor([c[2], c[2], c[2]])
    out = nt.interp(reg, s).numpy()
    assert np.allclose(out, nt.table.numpy()[[0, 1, 2], 2])
    # midway between centers: the average (piecewise linear)
    smid = torch.tensor([(c[2] + c[3]) / 2])
    exp = 0.5 * (nt.table[1, 2] + nt.table[1, 3])
    assert np.isclose(float(nt.interp(torch.tensor([1]), smid)),
                      float(exp))
    # clamped constant beyond the first/last center
    assert np.isclose(float(nt.interp(torch.tensor([0]),
                                      torch.tensor([-5.0]))),
                      float(nt.table[0, 0]))
    assert np.isclose(float(nt.interp(torch.tensor([2]),
                                      torch.tensor([5.0]))),
                      float(nt.table[2, -1]))
    # region isolation: same xi, different region -> that region's row only
    out2 = nt.interp(torch.tensor([0, 2]), torch.tensor([c[4], c[4]]))
    assert np.isclose(float(out2[0]), float(nt.table[0, 4]))
    assert np.isclose(float(out2[1]), float(nt.table[2, 4]))
    with pytest.raises(SystemExit):
        nt.interp(torch.tensor([3]), torch.tensor([0.5]))


def test_noise_table_continuity_at_bin_edges():
    nt = _toy_table()
    eps = 1e-9
    # continuous at every FIT bin edge AND every center (the interpolation
    # is piecewise linear in the centers -- no step at any seam)
    probes = list(nt.edges[1:-1]) + list(nt.centers.numpy())
    for x0 in probes:
        for k in range(N_REGIONS):
            lo = float(nt.interp(torch.tensor([k]),
                                 torch.tensor([x0 - eps], dtype=torch.float64)))
            hi = float(nt.interp(torch.tensor([k]),
                                 torch.tensor([x0 + eps], dtype=torch.float64)))
            assert abs(hi - lo) < 1e-6, (k, x0)


def test_noise_table_frozen_assert_and_roundtrip():
    nt = _toy_table()
    nt.assert_frozen('test')
    st = nt.state()
    nt2 = RegionNoiseTable.from_state(st)
    assert torch.equal(nt.table, nt2.table)
    assert np.array_equal(nt.n_px, nt2.n_px)
    assert nt2.meta == nt.meta
    # region_noise_table consumer path (L004)
    nt3 = region_noise_table({'noise_table': st})
    assert torch.equal(nt3.table, nt.table)
    assert region_noise_table({}) is None
    # ANY mutation is caught
    nt.table[1, 2] += 1e-6
    with pytest.raises(SystemExit):
        nt.assert_frozen('test')


def test_noise_table_fit_matches_hand_variance():
    """fit_region_noise_table on a synthetic run: Var per (region, bin)
    equals np.var over the hand-selected pixel population (L008)."""
    runs = [_FakeRegionRunFF(0, T=12)]
    conf = {'data': dict(CONF['data'], t_train_lo=0.0, t_train_hi=4.0,
                         t_val_lo=4.0, t_val_hi=5.9)}
    ctx = RegionContextProvider.for_training(runs, conf, window_frames=4)
    cnn = _FakeCNN()
    nb = 4
    nt = fit_region_noise_table(cnn, runs, ctx, conf, 'cpu', nb, min_px=5)
    assert nt.table.shape == (N_REGIONS, nb)
    # hand expectation: residual r = y - 2*x0 = om - 2*om = -om on valid
    # pixels of ALL train frames (t in [0, 4) -> frames 0..7)
    edges = np.linspace(0.0, 1.0, nb + 1)
    r0 = runs[0]
    for k in range(N_REGIONS):
        for j0 in range(nb):
            sel_sp = (r0.valid & (r0.region == k)
                      & (np.digitize(r0.sigc, edges) - 1 == j0))
            vals = np.concatenate([-r0.omega[fi][sel_sp].astype(np.float64)
                                   for fi in range(8)])
            if vals.size >= 5:
                assert np.isclose(float(nt.table[k, j0]),
                                  float(np.var(vals)), rtol=1e-5), (k, j0)
    assert nt.meta['fit_window']['n_frames'] == 8
    assert nt.meta['fit_window']['t_train_lo'] == 0.0
    st = nt.stats()
    assert st['ratio_max_min'] >= 1.0 and np.isfinite(st['ratio_max_min'])


def test_noise_table_thin_bin_fill():
    """A bin below min_px is filled from the nearest populated bin of the
    SAME region, and the fill is recorded."""
    runs = [_FakeRegionRunFF(0, T=12)]
    conf = {'data': dict(CONF['data'], t_train_lo=0.0, t_train_hi=4.0,
                         t_val_lo=4.0, t_val_hi=5.9)}
    ctx = RegionContextProvider.for_training(runs, conf, window_frames=4)
    # nb=5 over 16 discrete xi values per region -> bin 0 holds 4 columns,
    # bins 1-4 hold 3; min_px between the two counts leaves ONLY bin 0
    # populated per region -> bins 1-4 must be filled from it (recorded)
    nt = fit_region_noise_table(_FakeCNN(), runs, ctx, conf, 'cpu', 5,
                                min_px=1200)
    assert len(nt.meta['filled_bins']) > 0
    for f in nt.meta['filled_bins']:
        assert f['region'] in range(N_REGIONS)
        assert (nt.table[f['region'], f['bin']]
                == nt.table[f['region'], f['filled_from_bin']])
    assert (nt.table > 0).all()


# --------------------------------------------------------------------- #
#  1/sigma_n^2 weighting reaches the ELBO                               #
# --------------------------------------------------------------------- #

def _fit_two_point(noise, seed=0, iters=300):
    """One inducing point at the origin; two coincident training points
    with targets +1 / -1 and per-point noises `noise`. Returns the fitted
    posterior mean at the origin."""
    torch.manual_seed(seed)
    gp = ReplacedInputSVGP(torch.zeros(1, 3), n_ctx=1)
    freeze_replaced_kernel(gp, ls_pix=1.0, ls_ctx=1.0, outputscale=1.0)
    lik = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
        noise=torch.ones(1), learn_additional_noise=False)
    assert len(list(lik.parameters())) == 0     # ELBO cannot touch noise
    X = torch.zeros(2, 3)
    y = torch.tensor([1.0, -1.0])
    sn2 = torch.as_tensor(noise, dtype=torch.float32)
    mll = gpytorch.mlls.VariationalELBO(lik, gp, num_data=2)
    trainable = [p for p in gp.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=0.05)
    gp.train(); lik.train()
    for _ in range(iters):
        opt.zero_grad()
        loss = -mll(gp(X), y, noise=sn2)
        loss.backward()
        opt.step()
    gp.eval()
    with torch.no_grad():
        return float(gp(torch.zeros(1, 3)).mean)


def test_elbo_per_point_weighting_two_point_toy():
    """The noisy point must influence the mean LESS: with noise
    [0.01, 10] the fit sits near +1; with the noises swapped, near -1.
    This verifies the 1/sigma_n^2 weighting actually reaches the ELBO
    data term through the FixedNoise likelihood kwarg."""
    m_up = _fit_two_point([0.01, 10.0])
    m_dn = _fit_two_point([10.0, 0.01])
    assert m_up > 0.5, m_up
    assert m_dn < -0.5, m_dn
    # equal noise: symmetric problem, mean near 0
    m_eq = _fit_two_point([1.0, 1.0])
    assert abs(m_eq) < 0.2, m_eq


def test_predictive_variance_adds_sn2():
    torch.manual_seed(0)
    gp = ReplacedInputSVGP(torch.randn(8, 5), n_ctx=3)
    freeze_replaced_kernel(gp, 1.0, 1.0, 0.7)
    _materialize_variational(gp, shrink=0.1)
    gp.eval()
    lik = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
        noise=torch.ones(1), learn_additional_noise=False)
    lik.eval()
    x = torch.randn(6, 5)
    sn2 = torch.rand(6) + 0.5
    with torch.no_grad():
        post = gp(x)
        pred = apply_likelihood(lik, post, sn2)
        # predictive variance = v_GP + sigma_n^2(phi), per point
        assert torch.allclose(pred.variance, post.variance + sn2,
                              rtol=1e-5)
        assert torch.allclose(pred.mean, post.mean)
        # a heteroscedastic likelihood without its per-point noise is
        # REFUSED (the silent-placeholder trap)
        with pytest.raises(SystemExit):
            apply_likelihood(lik, post)
        # homoscedastic checkpoints pass through unchanged
        lik_h = gpytorch.likelihoods.GaussianLikelihood()
        lik_h.noise = 0.3
        lik_h.eval()
        pred_h = apply_likelihood(lik_h, post)
        assert torch.allclose(pred_h.variance, post.variance + 0.3,
                              rtol=1e-4)


# --------------------------------------------------------------------- #
#  ckpt roundtrip                                                       #
# --------------------------------------------------------------------- #

def test_ckpt_roundtrip_region():
    F, n_ctx_std = 4, 4
    rng = np.random.default_rng(1)
    rows = rng.standard_normal((60, n_ctx_std))
    wh = fit_ctx_whitener(rows)
    pix_mu, pix_sd = np.array([0.0, 0.5, 0.2]), np.array([1.0, 2.0, 0.3])
    rep0 = RegionProjector(F, n_ctx_std, pix_mu, pix_sd,
                           wh['mean'], wh['W'])
    gp = ReplacedInputSVGP(torch.randn(10, 3 + rep0.n_ctx),
                           n_ctx=rep0.n_ctx, pix_names=REGION_PIX_NAMES)
    freeze_replaced_kernel(gp, 0.9, 1.3, 0.4)
    _materialize_variational(gp, shrink=0.2)
    lik = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
        noise=torch.ones(1), learn_additional_noise=False)
    nt = _toy_table()
    ctx_meta = {'n_ctx': rep0.n_ctx, 'n_ctx_std': n_ctx_std,
                'input_space': 'region', 'F_dim': F, 'n_pix': 3,
                'n_regions': N_REGIONS,
                'pix_names': list(REGION_PIX_NAMES),
                'pix_scaler': {'mu': pix_mu, 'sd': pix_sd},
                'ctx_whiten': {'mean': wh['mean'], 'W': wh['W']}}
    ck = {'gp': gp.state_dict(), 'lik': lik.state_dict(),
          'n_inducing': 10, 'ctx': ctx_meta, 'noise_table': nt.state()}
    gp2, lik2, meta = load_gp_from_ckpt(ck, 'cpu')
    assert isinstance(gp2, ReplacedInputSVGP)
    assert gp2.n_pix == 3 and gp2.pix_names == REGION_PIX_NAMES
    assert isinstance(lik2,
                      gpytorch.likelihoods.FixedNoiseGaussianLikelihood)
    gp.eval()
    x = torch.randn(7, 3 + rep0.n_ctx)
    with torch.no_grad():
        p1, p2 = gp(x), gp2(x)
    assert torch.allclose(p1.mean, p2.mean, atol=1e-6)
    assert torch.allclose(p1.variance, p2.variance, atol=1e-6)
    # projector + noise table rebuild faithfully from the ckpt (L004)
    rep2 = replaced_projector(meta, F)
    assert isinstance(rep2, RegionProjector)
    z = torch.randn(5, F + GP_EXTRA + 2 + n_ctx_std)
    assert torch.allclose(rep0(z), rep2(z), atol=1e-6)
    nt2 = region_noise_table(ck)
    assert torch.equal(nt2.table, nt.table)
    # the frozen metric survived the roundtrip
    assert_replaced_frozen(gp2, 0.9, 1.3, 0.4, 'roundtrip')


# --------------------------------------------------------------------- #
#  end-to-end init sequence on synthetic members                        #
# --------------------------------------------------------------------- #

def test_region_init_sequence_with_real_provider():
    """Wires main()'s region branch end to end on synthetic members:
    region provider -> (window, region)-stratified blocks -> 3-axis pix
    scaler -> whitener on FLATTENED rows -> RegionProjector ->
    cell-stratified centers (exact whitened region rows present) -> frozen
    GP -> noise-table fit -> one weighted ELBO step -> frozen asserts.
    Plumbing-only: no science reading."""
    runs = [_FakeRegionRunFF(0, T=120), _FakeRegionRunFF(1, T=120)]
    conf = {'data': dict(CONF['data'],
                         t_train_lo=0.0, t_train_hi=30.0,
                         t_val_lo=30.0, t_val_hi=60.0)}
    ctx = RegionContextProvider.for_training(runs, conf, window_frames=4)
    n_win = len(ctx.train_windows())
    n_cells = n_win * N_REGIONS
    assert n_cells >= ctx.n_ctx + 2          # whitener estimable
    cnn = _FakeCNN()
    F = cnn.cnn.out_dim
    blocks, rows_std = stratified_window_region_blocks(cnn, runs, ctx, 12,
                                                       'cpu', 0)
    assert len(blocks) == n_cells and rows_std.shape == (n_cells, ctx.n_ctx)
    for blk in blocks:
        assert blk.shape[1] == 3             # raw [pred_std, sdf/D, xi]
    raw_pix = torch.cat(blocks).double().numpy()
    ps = fit_pix_scaler(raw_pix, names=REGION_PIX_NAMES)
    assert ps['names'] == list(REGION_PIX_NAMES)
    wh = fit_ctx_whitener(ctx.rows_flat_for_split('train').double().numpy())
    rep = RegionProjector(F, ctx.n_ctx, ps['mu'], ps['sd'],
                          wh['mean'], wh['W'])
    std_blocks = [rep.standardize_pix(blk.double()).float()
                  for blk in blocks]
    rows_w = rep.whiten_ctx(torch.from_numpy(rows_std).double()).numpy()
    M = 2 * n_cells
    Z = assemble_stratified_centers(std_blocks, rows_w, M, seed=0)
    assert Z.shape == (M, 3 + rep.n_ctx)
    # every (window, region) cell's EXACT whitened row is present
    for i in range(n_cells):
        row = torch.as_tensor(rows_w[i], dtype=torch.float32)
        assert (Z[:, 3:] == row).all(dim=1).any(), i
    gp = ReplacedInputSVGP(Z, n_ctx=rep.n_ctx, pix_names=REGION_PIX_NAMES)
    d_nn = ctx_val_nn_dist(ctx, whiten=rep.whiten_ctx)
    # val operand = the FLATTENED (window, region) val rows
    assert d_nn.numel() == ctx.rows_for_split('val').shape[0] * N_REGIONS
    ls_ctx = resolve_ctx_lengthscale('auto', float(d_nn.median()))
    freeze_replaced_kernel(gp, 1.0, ls_ctx, 0.5)
    assert_replaced_frozen(gp, 1.0, ls_ctx, 0.5, 'region init-seq')
    # noise table on the same synthetic members
    nt = fit_region_noise_table(cnn, runs, ctx, conf, 'cpu', 4, min_px=5)
    nt.assert_frozen('init')
    # one WEIGHTED ELBO step through the region z path end to end
    lik = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
        noise=torch.ones(1), learn_additional_noise=False)
    mll = gpytorch.mlls.VariationalELBO(lik, gp, num_data=1000)
    b = _region_batch(H=6, W=6, seed=3)
    prov_rows = ctx.lookup(torch.tensor([0]), torch.tensor([0]))[0]
    prov = _FakeRegionProv(prov_rows.numpy())
    z, r, _ = gp_inputs_and_residual(cnn, b, 'cpu', prov, rep)
    assert z.shape[1] == 3 + rep.n_ctx
    sn2 = nt.interp(b['reg'][b['mask']], b['sigc'][b['mask']]).float()
    trainable = [p for p in gp.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=1e-2)
    gp.train()
    loss = -mll(gp(z), r, noise=sn2)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
    # the frozen contract held through the optimizer step
    assert_replaced_frozen(gp, 1.0, ls_ctx, 0.5, 'post-step')
    nt.assert_frozen('post-step')
    # decay gate runs on the region provider (either outcome legitimate on
    # an iid synthetic fixture)
    try:
        repdict = ctx_decay_check(gp, ctx, ls_ctx, 0.5,
                                  whiten=rep.whiten_ctx)
        assert 'per-(WINDOW, REGION)' in repdict['statistic']
    except SystemExit:
        pass


if __name__ == '__main__':
    import sys
    sys.exit(pytest.main([__file__, '-q']))
