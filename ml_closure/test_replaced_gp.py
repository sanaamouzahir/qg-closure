"""
PLUMBING-ONLY sweep for the REPLACED-input residual GP
(train_gp_residual.ReplacedInputSVGP / ReplacedProjector / fit_ctx_whitener
+ vgp_window_auroc).

NO MEMBER DATA EXISTS ON THIS MACHINE. Every fixture is SYNTHETIC and
exercises code paths -- column selection, whitening algebra, freezes,
kernel math, loaders, the AUROC pure functions -- never science. Nothing
here verifies OOD-detection performance; that reading requires the ORCD
member data.

Lesson compliance:
  L011  the AUROC statistic is asserted to BE pp_uq_gate._auroc (imported
        object identity, not a lookalike); the projector's standardize/
        whiten rules are the same objects the trainer and every consumer
        share.
  L008  kernel and whitener tests compare gpytorch/np.linalg output against
        HAND-ROLLED numpy (independent operands).

Run FROM ml_closure/:  python -m pytest test_replaced_gp.py -q
"""

import numpy as np
import pytest
import torch

import gpytorch

from train_gp_residual import (GP_EXTRA, REP_PIX_NAMES, ReplacedInputSVGP,
                               ReplacedProjector, _assert_id_only,
                               assert_replaced_frozen, ctx_decay_check,
                               fit_ctx_whitener, fit_pix_scaler,
                               freeze_replaced_kernel, gp_inputs_and_residual,
                               load_gp_from_ckpt, pixel_kernel,
                               prior_variance, replaced_projector)
from ctx_features import ctx_feature_names


# --------------------------------------------------------------------- #
#  whitener                                                             #
# --------------------------------------------------------------------- #

def _correlated_rows(n=200, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 5))
    # full-rank but strongly correlated mix (om_std_near ~ om_std_far analog)
    A = (np.eye(5) + 0.6 * np.ones((5, 5)) / 5
         + 0.3 * np.diag(np.ones(4), 1))
    X = z @ A
    return X / X.std(axis=0)          # standardized, like ctx rows


def test_whitener_identity_covariance():
    X = _correlated_rows()
    wh = fit_ctx_whitener(X)
    W, mu = wh['W'], wh['mean']
    Z = (X - mu) @ W.T
    C = np.cov(Z, rowvar=False)
    # whitened TRAIN rows have identity covariance (the Mahalanobis intent)
    assert np.allclose(C, np.eye(Z.shape[1]), atol=1e-8)
    assert wh['n_dropped'] == 0 and wh['rank_kept'] == 5
    assert wh['cond_kept'] >= 1.0 and np.isfinite(wh['cond_kept'])
    # HAND-ROLLED Mahalanobis distance (L008): |W(x-mu)|^2 == d_M^2
    S = np.cov(X, rowvar=False)
    xi = X[7]
    d2_ref = (xi - mu) @ np.linalg.solve(S, xi - mu)
    d2_w = float(((xi - mu) @ W.T) @ ((xi - mu) @ W.T))
    assert abs(d2_w - d2_ref) < 1e-8 * max(d2_ref, 1.0)


def test_whitener_truncates_collinear_axis():
    X = _correlated_rows()
    X2 = np.concatenate([X, X[:, :1]], axis=1)     # exact duplicate axis
    wh = fit_ctx_whitener(X2)
    # the null direction is REMOVED (never ridge-amplified: the measured
    # ridge-null-space artifact manufactured fake separation)
    assert wh['n_dropped'] == 1 and wh['rank_kept'] == 5
    Z = (X2 - wh['mean']) @ wh['W'].T
    assert Z.shape[1] == 5
    assert np.allclose(np.cov(Z, rowvar=False), np.eye(5), atol=1e-7)
    assert np.isfinite(wh['cond_kept'])
    assert wh['cond_full'] > 1e10                  # singular pre-truncation


def test_whitener_refuses_too_few_windows():
    with pytest.raises(SystemExit):
        fit_ctx_whitener(np.random.default_rng(0).standard_normal((5, 5)))


def test_pix_scaler():
    rng = np.random.default_rng(1)
    X = np.stack([rng.standard_normal(500) * 3 + 1,
                  rng.uniform(0, 2, 500)], axis=1)
    s = fit_pix_scaler(X)
    assert s['names'] == list(REP_PIX_NAMES)
    assert np.allclose(s['mu'], X.mean(0)) and np.allclose(s['sd'], X.std(0))
    bad = X.copy()
    bad[:, 1] = 7.0                                # degenerate axis
    with pytest.raises(SystemExit):
        fit_pix_scaler(bad)


# --------------------------------------------------------------------- #
#  projector                                                            #
# --------------------------------------------------------------------- #

def _projector(F=4, n_ctx=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((60, n_ctx))
    wh = fit_ctx_whitener(rows)
    pix_mu, pix_sd = np.array([0.5, -1.0]), np.array([2.0, 0.25])
    return (ReplacedProjector(F, n_ctx, pix_mu, pix_sd,
                              wh['mean'], wh['W']),
            wh, pix_mu, pix_sd)


def test_projector_column_selection_and_scaling():
    F, n_ctx = 4, 3
    rep, wh, pix_mu, pix_sd = _projector(F, n_ctx)
    P = 11
    z = torch.arange(P * (F + GP_EXTRA + n_ctx),
                     dtype=torch.float32).reshape(P, -1) * 0.1
    out = rep(z)
    assert out.shape == (P, 2 + rep.n_ctx)
    zn = z.double().numpy()
    # HAND-ROLLED expectation (L008): pred_std = col F, sdf/D = col F+3,
    # ctx = last n_ctx cols whitened
    exp_pix = (zn[:, [F, F + 3]] - pix_mu) / pix_sd
    exp_ctx = (zn[:, F + GP_EXTRA:] - wh['mean']) @ wh['W'].T
    assert np.allclose(out[:, :2].numpy(), exp_pix, atol=1e-6)
    assert np.allclose(out[:, 2:].numpy(), exp_ctx, atol=1e-5)
    # the zeta/zeta_dot columns (F+1, F+2) and features (0..F-1) are GONE:
    # perturbing them must not change the projection
    z2 = z.clone()
    z2[:, :F] += 100.0
    z2[:, F + 1] += 100.0
    z2[:, F + 2] += 100.0
    assert torch.allclose(rep(z2), out)
    # wrong layout refused
    with pytest.raises(SystemExit):
        rep(z[:, :-1])


def test_projector_shared_rules():
    # the inducing init and every forward share ONE standardization rule
    rep, _, _, _ = _projector()
    p = torch.randn(20, 2).double()
    a = rep.standardize_pix(p)
    full = torch.zeros(20, 4 + GP_EXTRA + 3)
    full[:, [4, 7]] = p.float()
    assert torch.allclose(rep(full)[:, :2], a.float(), atol=1e-6)


# --------------------------------------------------------------------- #
#  kernel / freeze / loader                                             #
# --------------------------------------------------------------------- #

def _replaced_gp(n_ctx=3, m=12, seed=0):
    torch.manual_seed(seed)
    return ReplacedInputSVGP(torch.randn(m, 2 + n_ctx), n_ctx=n_ctx)


def _materialize_variational(gp, shrink=None):
    vd = gp.variational_strategy._variational_distribution
    vd.variational_mean.data.zero_()
    if shrink is not None:
        vd.chol_variational_covar.data.mul_(0.0)
        vd.chol_variational_covar.data.add_(
            shrink * torch.eye(vd.chol_variational_covar.shape[-1]))
    gp.variational_strategy.variational_params_initialized.fill_(1)


def test_replaced_kernel_vs_numpy():
    gp = _replaced_gp(n_ctx=3)
    freeze_replaced_kernel(gp, ls_pix=0.8, ls_ctx=1.7, outputscale=0.6)
    x1 = torch.randn(5, 5, dtype=torch.double)
    x2 = torch.randn(6, 5, dtype=torch.double)
    K = gp.covar_module(x1, x2).to_dense().detach().numpy()
    a, b = x1.numpy(), x2.numpy()
    # HAND-ROLLED two-group RBF (L008)
    d_pix = ((a[:, None, :2] - b[None, :, :2]) / 0.8) ** 2
    d_ctx = ((a[:, None, 2:] - b[None, :, 2:]) / 1.7) ** 2
    K_ref = 0.6 * np.exp(-0.5 * (d_pix.sum(-1) + d_ctx.sum(-1)))
    assert np.allclose(K, K_ref, rtol=1e-5, atol=1e-8)
    # single kernel: prior variance is the one outputscale, no double count
    assert np.isclose(prior_variance(gp), 0.6, rtol=1e-5)
    assert pixel_kernel(gp) is gp.covar_module
    assert gp.n_pix == 2 and gp.n_ctx == 3


def test_replaced_dim_guard():
    with pytest.raises(ValueError):
        ReplacedInputSVGP(torch.randn(8, 6), n_ctx=3)   # 3 pixel axes != 2


def test_replaced_freeze_survives_adam():
    torch.manual_seed(0)
    n_ctx = 3
    gp = _replaced_gp(n_ctx, m=16)
    freeze_replaced_kernel(gp, 1.0, 1.5, 0.5)
    lik = gpytorch.likelihoods.GaussianLikelihood()
    X = torch.randn(256, 2 + n_ctx)
    y = torch.sin(X[:, 0]) + 0.1 * torch.randn(256)
    mll = gpytorch.mlls.VariationalELBO(lik, gp, num_data=256)
    trainable = [p for p in (list(gp.parameters()) + list(lik.parameters()))
                 if p.requires_grad]
    n_all = len(list(gp.parameters())) + len(list(lik.parameters()))
    assert n_all - len(trainable) == 2   # exactly raw_lengthscale+raw_outsc
    vm0 = gp.variational_strategy._variational_distribution \
        .variational_mean.detach().clone()
    opt = torch.optim.Adam(trainable, lr=5e-2)
    gp.train(); lik.train()
    for _ in range(30):
        opt.zero_grad()
        loss = -mll(gp(X), y)
        loss.backward()
        opt.step()
    # the WHOLE kernel held under optimizer pressure...
    assert_replaced_frozen(gp, 1.0, 1.5, 0.5, 'test')
    # ...and the variational posterior did train
    assert (gp.variational_strategy._variational_distribution
            .variational_mean.detach() - vm0).abs().max() > 1e-3


def test_assert_replaced_frozen_detects_drift():
    gp = _replaced_gp()
    freeze_replaced_kernel(gp, 1.0, 1.5, 0.5)
    with torch.no_grad():
        gp.covar_module.outputscale = 0.4
    with pytest.raises(SystemExit):
        assert_replaced_frozen(gp, 1.0, 1.5, 0.5, 'test')


def test_replaced_ood_ctx_raises_vgp_plumbing_only():
    # MECHANISM check on synthetic data: a whitened context far from every
    # inducing context must raise the latent variance toward the frozen
    # outputscale (k(x, Z) -> 0 while k(x, x) = outputscale stays).
    torch.manual_seed(1)
    n_ctx, out = 3, 0.6
    Z = torch.randn(32, 2 + n_ctx)
    Z[:, 2:] = torch.randn(8, n_ctx).repeat_interleave(4, 0)   # window-ish
    gp = ReplacedInputSVGP(Z, n_ctx=n_ctx)
    freeze_replaced_kernel(gp, 1.0, 1.0, out)
    _materialize_variational(gp, shrink=0.05)
    gp.eval()
    xid = Z[:8].clone()
    xood = xid.clone()
    xood[:, 2:] += 6.0
    with torch.no_grad():
        v_id = gp(xid).variance
        v_ood = gp(xood).variance
    assert float(v_ood.median()) > float(v_id.median())
    assert float((v_ood - v_id).min()) > 0.5 * out


def test_ckpt_roundtrip_replaced():
    F, n_ctx_std = 4, 3
    rep0, wh, pix_mu, pix_sd = _projector(F, n_ctx_std)
    gp = _replaced_gp(n_ctx=rep0.n_ctx)
    freeze_replaced_kernel(gp, 1.0, 1.4, 0.3)
    _materialize_variational(gp, shrink=0.2)
    lik = gpytorch.likelihoods.GaussianLikelihood()
    ctx_meta = {'n_ctx': rep0.n_ctx, 'n_ctx_std': n_ctx_std,
                'input_space': 'replaced', 'F_dim': F,
                'pix_names': list(REP_PIX_NAMES),
                'pix_scaler': {'mu': pix_mu, 'sd': pix_sd},
                'ctx_whiten': {'mean': wh['mean'], 'W': wh['W']}}
    ck = {'gp': gp.state_dict(), 'lik': lik.state_dict(),
          'n_inducing': 12, 'ctx': ctx_meta}
    gp2, lik2, meta = load_gp_from_ckpt(ck, 'cpu')
    assert isinstance(gp2, ReplacedInputSVGP)
    assert gp2.n_pix == 2 and gp2.n_ctx == rep0.n_ctx
    gp.eval()
    x = torch.randn(10, 2 + rep0.n_ctx)
    with torch.no_grad():
        p1, p2 = gp(x), gp2(x)
    assert torch.allclose(p1.mean, p2.mean, atol=1e-6)
    assert torch.allclose(p1.variance, p2.variance, atol=1e-6)
    # the consumer projector rebuild is byte-faithful
    rep2 = replaced_projector(meta, F)
    z = torch.randn(7, F + GP_EXTRA + n_ctx_std)
    assert torch.allclose(rep0(z), rep2(z), atol=1e-7)
    # hybrid/production metas do NOT produce a projector
    assert replaced_projector({'n_ctx': 3}, F) is None
    assert replaced_projector(None, F) is None


# --------------------------------------------------------------------- #
#  decay gate with the whitener                                         #
# --------------------------------------------------------------------- #

class _FakeCtx:
    def __init__(self, val_rows, n_named):
        self._v = torch.as_tensor(val_rows, dtype=torch.float32)
        kept = np.zeros(len(ctx_feature_names()), bool)
        kept[:n_named] = True
        self.scaler = {'kept': kept}

    def rows_for_split(self, split):
        return self._v if split == 'val' else self._v[:0]


def test_ctx_decay_check_with_whitener():
    torch.manual_seed(2)
    n_ctx_std, m = 3, 12
    rows = np.random.default_rng(0).standard_normal((80, n_ctx_std)) * 0.5
    wh = fit_ctx_whitener(rows)
    rep = ReplacedProjector(4, n_ctx_std, [0.0, 0.0], [1.0, 1.0],
                            wh['mean'], wh['W'])
    val = torch.as_tensor(rows[:20], dtype=torch.float32)
    Z = torch.zeros(m, 2 + rep.n_ctx)
    Z[:, 2:] = rep.whiten_ctx(val[:m].double()).float()
    gp = ReplacedInputSVGP(Z, n_ctx=rep.n_ctx)
    freeze_replaced_kernel(gp, 1.0, 1.0, 0.5)
    rep_ok = ctx_decay_check(gp, _FakeCtx(val, n_ctx_std), 1.0, 0.5,
                             whiten=rep.whiten_ctx)
    assert rep_ok['near_med_kctx_over_out'] > 0.9
    assert all(row['far_4sd'] < 0.5 * rep_ok['near_med_kctx_over_out']
               for row in rep_ok['per_axis'].values())
    assert 'per-WINDOW' in rep_ok['statistic']
    # inducing ctx far from every val row (in whitened space) -> ID looks
    # novel -> coverage gate must hard-fail
    Z_off = Z.clone()
    Z_off[:, 2:] += 25.0
    gp_off = ReplacedInputSVGP(Z_off, n_ctx=rep.n_ctx)
    freeze_replaced_kernel(gp_off, 1.0, 1.0, 0.5)
    with pytest.raises(SystemExit):
        ctx_decay_check(gp_off, _FakeCtx(val, n_ctx_std), 1.0, 0.5,
                        whiten=rep.whiten_ctx)


# --------------------------------------------------------------------- #
#  ID-only guard                                                        #
# --------------------------------------------------------------------- #

def test_assert_id_only():
    class _P:
        members = ['A', 'B']
    conf = {'data': {'runs': ['/d/A', '/d/B']}}
    _assert_id_only(_P(), conf)                    # matching: passes
    conf_bad = {'data': {'runs': ['/d/A', '/d/B', '/d/OODMEMBER']}}
    with pytest.raises(SystemExit):
        _assert_id_only(_P(), conf_bad)


# --------------------------------------------------------------------- #
#  gp_inputs_and_residual replaced path (fake CNN, end-to-end columns)  #
# --------------------------------------------------------------------- #

class _FakeInner:
    out_dim = 3

    def __call__(self, feats, cond):
        return feats[:, :3] * 1.0                  # (B, 3, H, W)


class _FakeCNN:
    """Duck-typed PiffCNN exposing exactly what gp_inputs_and_residual
    reads. Deterministic outputs so the expected z is hand-computable."""
    use_zeta_dot = False
    use_lap_input = False
    use_psi_input = False
    use_region_input = False
    use_region_sigma = False
    sdf_clip_D = 2.0
    zdot_sd = 1.0

    def __init__(self):
        self.cnn = _FakeInner()

    def features_in(self, x, lp, ps, rg):
        return x

    def _cond(self, zeta, zd):
        return zeta

    def head(self, f):
        return f[:, :1] * 2.0                      # pred_std = 2*x[:,0]

    def sigma_loc(self, x, rg, sc):
        return torch.ones(x.shape[0], x.shape[2], x.shape[3])


class _FakeProv:
    def __init__(self, row, n_ctx):
        self.row = torch.as_tensor(row, dtype=torch.float32)
        self.n_ctx = n_ctx

    def lookup(self, run_ids, frame_ids):
        B = len(torch.as_tensor(run_ids).reshape(-1))
        return self.row.unsqueeze(0).expand(B, -1)


def test_gp_inputs_replaced_columns_end_to_end():
    torch.manual_seed(3)
    F, n_ctx_std, H, W = 3, 3, 4, 5
    rows = np.random.default_rng(0).standard_normal((40, n_ctx_std))
    wh = fit_ctx_whitener(rows)
    pix_mu, pix_sd = np.array([0.1, 0.2]), np.array([1.5, 0.5])
    rep = ReplacedProjector(F, n_ctx_std, pix_mu, pix_sd,
                            wh['mean'], wh['W'])
    cnn = _FakeCNN()
    x = torch.randn(1, 4, H, W)
    y = torch.randn(1, H, W)
    mask = torch.ones(1, H, W, dtype=torch.bool)
    mask[0, 0, 0] = False
    row = rows[5]
    b = {'x': x, 'y': y, 'mask': mask,
         'zeta': torch.zeros(1), 'zeta_dot': torch.zeros(1),
         'run': torch.tensor([0]), 'frame': torch.tensor([0])}
    prov = _FakeProv(row, n_ctx_std)
    z, r, ps = gp_inputs_and_residual(cnn, b, 'cpu', prov, rep)
    P = int(mask.sum())
    assert z.shape == (P, 2 + rep.n_ctx)
    # hand-rolled expectation: pred_std = 2*x[:,0], sdf = x[:,3]*2.0,
    # both standardized; ctx = whiten(row), constant over pixels
    xm = x[0].permute(1, 2, 0)[mask[0]]            # (P, 4)
    exp_pred = (2.0 * xm[:, 0].double() - pix_mu[0]) / pix_sd[0]
    exp_sdf = (2.0 * xm[:, 3].double() - pix_mu[1]) / pix_sd[1]
    assert torch.allclose(z[:, 0].double(), exp_pred, atol=1e-6)
    assert torch.allclose(z[:, 1].double(), exp_sdf, atol=1e-6)
    exp_ctx = (torch.as_tensor(row) - torch.as_tensor(wh['mean'])) \
        @ torch.as_tensor(wh['W']).T
    assert torch.allclose(z[:, 2:].double(),
                          exp_ctx.expand(P, -1).double(), atol=1e-5)
    # target r is untouched by the projection (same code path, L004)
    assert torch.allclose(r, (y[0][mask[0]] - 2.0 * xm[:, 0].float()))
    # rep without ctx is refused
    with pytest.raises(SystemExit):
        gp_inputs_and_residual(cnn, b, 'cpu', None, rep)


# --------------------------------------------------------------------- #
#  detection-test pure functions                                        #
# --------------------------------------------------------------------- #

def test_auroc_is_the_production_implementation():
    import vgp_window_auroc as VA
    import pp_uq_gate
    assert VA._auroc is pp_uq_gate._auroc         # L011: imported, not copied


def test_lomo_null_and_pooled_reading():
    from vgp_window_auroc import lomo_null, pooled_ood_auroc
    ids = {'A': np.array([1.0, 2.0, 3.0]),
           'B': np.array([1.5, 2.5, 3.5]),
           'C': np.array([2.0, 3.0, 4.0])}
    null = lomo_null(ids)
    assert [m for m, _, _, _ in null] == ['A', 'B', 'C']
    for m, a, n1, n0 in null:
        assert 0.0 <= a <= 1.0 and n1 == 3 and n0 == 6
    # perfectly separated OOD scores -> AUROC 1 and it beats any null
    a, n_id, n_ood = pooled_ood_auroc(ids, np.array([10.0, 11.0]))
    assert a == 1.0 and n_id == 9 and n_ood == 2
    # OOD scores drawn below every ID score -> 0
    a2, _, _ = pooled_ood_auroc(ids, np.array([-5.0]))
    assert a2 == 0.0
    # single-member checkpoint: null undefined, empty list (stated, not
    # fabricated)
    assert lomo_null({'A': np.array([1.0, 2.0])}) == []


# --------------------------------------------------------------------- #
#  replaced init sequence against a REAL ContextProvider (synthetic runs) #
# --------------------------------------------------------------------- #

def test_replaced_init_sequence_with_real_provider():
    """Wires main()'s replaced branch end to end on synthetic members:
    stratified window blocks -> pix scaler -> whitener -> projector ->
    stratified centers (exact WHITENED rows present) -> frozen GP forward.
    The decay gate is exercised for plumbing (its pass/fail semantics are
    unit-tested above; on an iid synthetic fixture either outcome is
    legitimate). Plumbing-only: no science reading."""
    from test_ctx_hybrid import _FakeRun, CONF
    from ctx_features import ContextProvider
    from train_gp_residual import (assemble_stratified_centers,
                                   ctx_val_nn_dist, resolve_ctx_lengthscale,
                                   stratified_window_blocks)

    class _FakeRunFF(_FakeRun):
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
            return x, y, m, z0, z0.clone(), None, None, None, None, None

    runs = [_FakeRunFF(0, T=120), _FakeRunFF(1, T=120)]
    conf = {'data': dict(CONF['data'],
                         t_train_lo=0.0, t_train_hi=30.0,
                         t_val_lo=30.0, t_val_hi=60.0)}
    ctx = ContextProvider.for_training(runs, conf, window_frames=4)
    n_win = len(ctx.train_windows())
    assert n_win >= ctx.n_ctx + 2       # whitener estimable
    cnn = _FakeCNN()
    F = cnn.cnn.out_dim
    blocks, rows_std = stratified_window_blocks(cnn, runs, ctx, 12,
                                                'cpu', 0)
    assert len(blocks) == n_win and rows_std.shape == (n_win, ctx.n_ctx)
    raw_pix = torch.cat([blk[:, [F, F + 3]] for blk in blocks]) \
        .double().numpy()
    ps = fit_pix_scaler(raw_pix)
    wh = fit_ctx_whitener(ctx.rows_for_split('train').double().numpy())
    rep = ReplacedProjector(F, ctx.n_ctx, ps['mu'], ps['sd'],
                            wh['mean'], wh['W'])
    std_blocks = [rep.standardize_pix(blk[:, [F, F + 3]].double()).float()
                  for blk in blocks]
    rows_w = rep.whiten_ctx(torch.from_numpy(rows_std).double()).numpy()
    M = 2 * n_win
    Z = assemble_stratified_centers(std_blocks, rows_w, M, seed=0)
    assert Z.shape == (M, 2 + rep.n_ctx)
    # every train window's EXACT whitened row is present among the centers
    for i in range(n_win):
        row = torch.as_tensor(rows_w[i], dtype=torch.float32)
        assert (Z[:, 2:] == row).all(dim=1).any(), i
    gp = ReplacedInputSVGP(Z, n_ctx=rep.n_ctx)
    d_nn = ctx_val_nn_dist(ctx, whiten=rep.whiten_ctx)
    ls_ctx = resolve_ctx_lengthscale('auto', float(d_nn.median()))
    assert ls_ctx >= 1.0
    freeze_replaced_kernel(gp, 1.0, ls_ctx, 0.5)
    assert_replaced_frozen(gp, 1.0, ls_ctx, 0.5, 'init-seq test')
    gp.eval()
    with torch.no_grad():
        post = gp(Z[:5])
    assert torch.isfinite(post.mean).all() \
        and torch.isfinite(post.variance).all()
    try:
        repdict = ctx_decay_check(gp, ctx, ls_ctx, 0.5,
                                  whiten=rep.whiten_ctx)
        assert 'near_med_kctx_over_out' in repdict
    except SystemExit:
        pass    # gate firing on an iid synthetic fixture is legitimate


if __name__ == '__main__':
    import sys
    sys.exit(pytest.main([__file__, '-q']))
