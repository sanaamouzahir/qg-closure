"""
PLUMBING-ONLY sweep for the hybrid residual-GP context block
(ctx_features.py + train_gp_residual.HybridResidualSVGP).

NO MEMBER DATA EXISTS ON THIS MACHINE. Every fixture below is SYNTHETIC and
exercises code paths -- joins, shapes, freezes, kernel math, loaders --
never science. Nothing here verifies OOD-detection performance; that
reading requires the ORCD member data (stage0_vgp_ood on a hybrid
checkpoint against the cape/island OOD members).

Lesson compliance:
  L011  baselines come from the production path: window chunking and
        feature order from ood_summaries (window_summaries/feature_names),
        the scaler from ctx_features -- which ood_gate itself imports
        (identity-checked below), so the gate and the GP share ONE rule.
  L008  the kernel test compares gpytorch's covariance against a
        HAND-ROLLED numpy RBF (independent implementation), and the join
        test compares window_context's map against an expectation computed
        in-test from the chunk arithmetic alone.

Run FROM ml_closure/:  python -m pytest test_ctx_hybrid.py -q
"""

import numpy as np
import pytest
import torch

import gpytorch

from ctx_features import (ContextProvider, CTX_EXCLUDED, apply_axis_scaler,
                          ctx_feature_names, fit_axis_scaler, window_context)
from ood_summaries import feature_names, window_summaries
from train_gp_residual import (CTX_LS_CEILING, SQRT_2LN2, HybridResidualSVGP,
                               assemble_stratified_centers, assert_ctx_frozen,
                               freeze_ctx_kernel, load_gp_from_ckpt,
                               pixel_kernel, prior_variance,
                               resolve_ctx_lengthscale)

CONF = {'data': {'target_lowk_boxcut': 5, 'eval_split_D': 1.25,
                 't_train_lo': 0.0, 't_train_hi': 2.4,
                 't_val_lo': 2.5, 't_val_hi': 4.5,
                 'lomo_holdout': None, 'per_run_windows': None}}


class _FakeRun:
    """Minimal RunData-alike exposing exactly what frame_summary /
    split_frames read. Fields are smooth random noise -- synthetic by
    construction (plumbing only)."""

    def __init__(self, seed=0, T=10, N=48):
        rng = np.random.default_rng(seed)
        self.name = f'FAKE-{seed}'
        self.Ny = self.Nx = N
        ky = np.fft.fftfreq(N) * N
        kx = np.fft.rfftfreq(N) * N
        km = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)

        def smooth():
            a = rng.standard_normal((T, N, N))
            F = np.fft.rfft2(a) * np.exp(-(km / 6.0) ** 2)[None]
            return np.fft.irfft2(F, s=(N, N)).astype(np.float32)

        self.omega, self.u, self.v = smooth(), smooth(), smooth()
        self.valid = np.ones((N, N), bool)
        self.valid[:2, :] = False
        yy, xx = np.mgrid[0:N, 0:N]
        # radial "sdf" spanning [0, ~2.8] so near/far both non-empty at 1.25
        self.sdf = np.hypot(yy - N / 2, xx - N / 2) * (4.0 / N)
        self.D = 1.0
        self.times = np.arange(T) * 0.5
        self.U_snap = np.full(T, 2.0)
        self.zeta_snap = np.zeros(T)
        self.zeta_dot_snap = np.zeros(T)

    def frames_in(self, t_lo, t_hi):
        return np.where((self.times >= t_lo) & (self.times < t_hi))[0]


# --------------------------------------------------------------------- #
#  feature list / join                                                  #
# --------------------------------------------------------------------- #

def test_ctx_names_exclude_schedule_axes():
    names = ctx_feature_names()
    for n in CTX_EXCLUDED:
        assert n not in names
    # order preserved from the gate's own list (production baseline, L011)
    gate = [n for n in feature_names(with_pi=False) if n not in CTX_EXCLUDED]
    assert names == gate
    assert len(names) == 14           # 17 gate features minus the 3 excluded


def test_window_join_exact():
    r = _FakeRun()
    frames = list(range(10))
    C, meta, f2w = window_context(r, frames, CONF, window_frames=4)
    # expected count + map computed IN-TEST from chunk arithmetic alone
    # (independent of window_summaries' meta -- L008)
    assert C.shape == (int(np.ceil(10 / 4)), len(ctx_feature_names()))
    assert f2w == {fi: fi // 4 for fi in frames}
    assert [m['frames'] for m in meta] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert np.isfinite(C).all()


def test_window_join_tail_short():
    # the FPCape-tel analog: member shorter than one full window
    r = _FakeRun()
    C, meta, f2w = window_context(r, [3, 4], CONF, window_frames=4)
    assert C.shape[0] == 1
    assert f2w == {3: 0, 4: 0}
    assert meta[0]['frames'] == [3, 4]


def test_window_join_errors():
    r = _FakeRun()
    with pytest.raises(ValueError):
        window_context(r, [], CONF, window_frames=4)
    with pytest.raises(ValueError):
        window_context(r, [2, 1, 0], CONF, window_frames=4)     # unsorted
    with pytest.raises(ValueError):
        window_context(r, [0, 0, 1], CONF, window_frames=4)     # duplicate


def test_ctx_columns_match_gate_windows():
    # column-SELECTION check: window_context's rows must equal the
    # production window_summaries matrix at the kept names' indices
    # (baseline = the production full matrix; this verifies the subset
    # indexing, not the feature values themselves)
    r = _FakeRun()
    frames = list(range(8))
    X, _ = window_summaries(r, frames, CONF, window_frames=4, with_pi=False)
    C, _, _ = window_context(r, frames, CONF, window_frames=4)
    names = feature_names(with_pi=False)
    for j, n in enumerate(ctx_feature_names()):
        assert np.array_equal(C[:, j], X[:, names.index(n)]), n


def test_gate_uses_shared_scaler():
    # L011: the gate must consume the SAME production scaler object
    import ood_gate
    import ctx_features
    assert ood_gate.fit_axis_scaler is ctx_features.fit_axis_scaler
    assert ood_gate.apply_axis_scaler is ctx_features.apply_axis_scaler


def test_scaler_zero_variance_drop():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 4))
    X[:, 2] = 7.5                                  # zero-variance axis
    s = fit_axis_scaler(X)
    assert list(s['kept']) == [True, True, False, True]
    Z = apply_axis_scaler(X, s)
    assert Z.shape == (50, 3)
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(Z.std(axis=0), 1.0, atol=1e-12)


# --------------------------------------------------------------------- #
#  ContextProvider                                                      #
# --------------------------------------------------------------------- #

def _training_provider():
    runs = [_FakeRun(0), _FakeRun(1)]
    return runs, ContextProvider.for_training(runs, CONF, window_frames=4)


def test_provider_training_split_layout():
    runs, prov = _training_provider()
    # per member: train frames 0-4 (2 windows: 4+1 tail), val 5-9 (2 windows)
    assert prov.n_windows_train == 4 and prov.n_windows_val == 4
    assert prov.rows.shape[0] == 8
    assert prov.rows.dtype == torch.float32
    # standardization population: TRAIN windows only
    tr = prov.rows_for_split('train').double().numpy()
    assert np.allclose(tr.mean(axis=0), 0.0, atol=1e-5)
    # every (run, frame) of both splits resolves; keys are exact
    for ri in (0, 1):
        for fi in range(10):
            assert (ri, fi) in prov.key2row
    # frames of one window share one row; adjacent windows differ
    a = prov.lookup(torch.tensor([0, 0]), torch.tensor([0, 3]))
    assert torch.equal(a[0], a[1])
    b = prov.lookup(torch.tensor([0, 0]), torch.tensor([3, 4]))
    assert not torch.equal(b[0], b[1])


def test_provider_lookup_missing_key():
    _, prov = _training_provider()
    with pytest.raises(SystemExit):
        prov.lookup(torch.tensor([0]), torch.tensor([99]))
    with pytest.raises(SystemExit):
        prov.lookup(torch.tensor([7]), torch.tensor([0]))


def test_provider_for_member_roundtrip():
    runs, prov = _training_provider()
    meta = {'n_ctx': prov.n_ctx, 'window_frames': 4,
            'names_all': ctx_feature_names(),
            'scaler_mu': prov.scaler['mu'], 'scaler_sd': prov.scaler['sd'],
            'scaler_kept': prov.scaler['kept']}
    m = ContextProvider.for_member(runs[0], list(range(10)), CONF, meta,
                                   run_key=0)
    # the member provider (stored scaler) must reproduce the training rows
    # for the SAME frames where the windows coincide (train frames 0-3)
    a = prov.lookup(torch.tensor([0]), torch.tensor([0]))
    b = m.lookup(torch.tensor([0]), torch.tensor([0]))
    assert torch.allclose(a, b, atol=1e-6)
    # feature-list drift is refused
    bad = dict(meta, names_all=list(meta['names_all'])[:-1])
    with pytest.raises(SystemExit):
        ContextProvider.for_member(runs[0], [0, 1], CONF, bad)


# --------------------------------------------------------------------- #
#  hybrid kernel / freeze / loader                                      #
# --------------------------------------------------------------------- #

def _hybrid(n_pix=4, n_ctx=3, m=8, seed=0):
    torch.manual_seed(seed)
    gp = HybridResidualSVGP(torch.randn(m, n_pix + n_ctx), n_ctx=n_ctx)
    return gp


def _materialize_variational(gp, shrink=None):
    """Give the variational distribution EXPLICIT state, as a trained
    checkpoint has (buffer=1). Without this, gpytorch lazily initializes it
    on the first forward WITH a randn*1e-3 perturbation -- two lazily
    initialized copies of the same state_dict then disagree at the 1e-4
    level, and an untrained whitened posterior sits exactly at the prior
    (v_GP == k(x,x) everywhere -- the stage0 'degenerate control')."""
    vd = gp.variational_strategy._variational_distribution
    vd.variational_mean.data.zero_()
    if shrink is not None:
        # a CONFIDENT posterior (S << prior): v_GP dips near the inducing
        # points -- the stage0 'positive control' geometry
        vd.chol_variational_covar.data.mul_(0.0)
        vd.chol_variational_covar.data.add_(
            shrink * torch.eye(vd.chol_variational_covar.shape[-1]))
    gp.variational_strategy.variational_params_initialized.fill_(1)


def test_hybrid_kernel_vs_numpy():
    gp = _hybrid()
    ls_pix = np.array([0.7, 1.3, 0.9, 2.0])
    gp.k_pix.base_kernel.lengthscale = torch.tensor(ls_pix)
    gp.k_pix.outputscale = 0.5
    freeze_ctx_kernel(gp, 1.25, 0.8)
    x1 = torch.randn(5, 7, dtype=torch.double)
    x2 = torch.randn(6, 7, dtype=torch.double)
    K = gp.covar_module(x1, x2).to_dense().detach().numpy()
    a, b = x1.numpy(), x2.numpy()
    # HAND-ROLLED RBF (independent operand, L008)
    d_pix = ((a[:, None, :4] - b[None, :, :4]) / ls_pix) ** 2
    d_ctx = ((a[:, None, 4:] - b[None, :, 4:]) / 1.25) ** 2
    K_ref = (0.5 * np.exp(-0.5 * d_pix.sum(-1))
             + 0.8 * np.exp(-0.5 * d_ctx.sum(-1)))
    assert np.allclose(K, K_ref, rtol=1e-5, atol=1e-7)
    assert np.isclose(prior_variance(gp), 0.5 + 0.8, rtol=1e-5)
    assert pixel_kernel(gp) is gp.k_pix


def test_freeze_survives_adam_and_pixel_moves():
    torch.manual_seed(0)
    n_pix, n_ctx = 3, 2
    gp = _hybrid(n_pix, n_ctx, m=16)
    freeze_ctx_kernel(gp, 1.0, 0.6)
    lik = gpytorch.likelihoods.GaussianLikelihood()
    X = torch.randn(256, n_pix + n_ctx)
    X[:, n_pix:] = torch.randn(8, n_ctx).repeat_interleave(32, 0)  # window-ish
    y = torch.sin(X[:, 0]) + 0.1 * torch.randn(256)
    mll = gpytorch.mlls.VariationalELBO(lik, gp, num_data=256)
    trainable = [p for p in (list(gp.parameters()) + list(lik.parameters()))
                 if p.requires_grad]
    n_all = len(list(gp.parameters())) + len(list(lik.parameters()))
    assert n_all - len(trainable) == 2      # exactly the two ctx tensors
    ls0 = gp.k_pix.base_kernel.lengthscale.detach().clone()
    opt = torch.optim.Adam(trainable, lr=5e-2)
    gp.train(); lik.train()
    for _ in range(30):
        opt.zero_grad()
        loss = -mll(gp(X), y)
        loss.backward()
        opt.step()
    # the freeze held under real optimizer pressure...
    assert_ctx_frozen(gp, 1.0, 0.6, 'test')
    # ...and it was SELECTIVE: the pixel kernel did train
    assert (gp.k_pix.base_kernel.lengthscale.detach()
            - ls0).abs().max() > 1e-4


def test_ood_ctx_raises_vgp_plumbing_only():
    # MECHANISM check on synthetic data (plumbing-only, not a science
    # verification): a context far from every inducing context must raise
    # the latent variance toward (and past) the frozen ctx outputscale
    # share, because k_ctx(x, Z) -> 0 while k_ctx(x, x) stays.
    torch.manual_seed(1)
    n_pix, n_ctx, out_ctx = 3, 2, 0.6
    Z = torch.randn(32, n_pix + n_ctx)
    Z[:, n_pix:] = torch.randn(8, n_ctx).repeat_interleave(4, 0)
    gp = HybridResidualSVGP(Z, n_ctx=n_ctx)
    freeze_ctx_kernel(gp, 1.0, out_ctx)
    gp.k_pix.outputscale = 0.4
    _materialize_variational(gp, shrink=0.05)
    gp.eval()
    xid = Z[:8].clone()                     # on the inducing manifold
    xood = xid.clone()
    xood[:, n_pix:] += 6.0                  # far ctx, same pixel block
    with torch.no_grad():
        v_id = gp(xid).variance
        v_ood = gp(xood).variance
    assert float(v_ood.median()) > float(v_id.median())
    assert float((v_ood - v_id).min()) > 0.5 * out_ctx


def test_train_windows_meta():
    runs, prov = _training_provider()
    wins = prov.train_windows()
    assert len(wins) == prov.n_windows_train == 4
    for row, ri, frames in wins:
        assert prov.split_of_row[row] == 'train'
        for fi in frames:
            assert prov.key2row[(ri, fi)] == row
    # scaler_meta round-trips into for_member (the ckpt-dict contract)
    m = ContextProvider.for_member(runs[0], [0, 1], CONF, prov.scaler_meta())
    assert m.n_ctx == prov.n_ctx


def test_assemble_stratified_centers():
    torch.manual_seed(0)
    pix = [torch.randn(1, 5), torch.randn(30, 5), torch.randn(30, 5)]
    ctxr = np.arange(6, dtype=np.float64).reshape(3, 2)
    Z = assemble_stratified_centers(pix, ctxr, 7, seed=0)
    assert Z.shape == (7, 7) and Z.dtype == torch.float32
    # every window's EXACT ctx row is present among the centers
    for i in range(3):
        row = torch.tensor(ctxr[i], dtype=torch.float32)
        assert (Z[:, 5:] == row).all(dim=1).any(), i
    # window 0 has a single pixel -> exactly one center carries its row
    # (its surplus allocation was redistributed, not fabricated)
    row0 = torch.tensor(ctxr[0], dtype=torch.float32)
    assert int((Z[:, 5:] == row0).all(dim=1).sum()) == 1
    with pytest.raises(SystemExit):
        assemble_stratified_centers(pix, ctxr, 2, seed=0)     # M < n_win
    with pytest.raises(SystemExit):
        assemble_stratified_centers([torch.randn(1, 5)] * 3, ctxr, 7,
                                    seed=0)                   # too few px


def test_resolve_ctx_lengthscale():
    assert resolve_ctx_lengthscale('1.5', None) == 1.5
    assert resolve_ctx_lengthscale(2.0, None) == 2.0
    assert resolve_ctx_lengthscale('auto', 0.4) == 1.0        # floor binds
    assert abs(resolve_ctx_lengthscale('auto', 2.4)
               - 2.4 / SQRT_2LN2) < 1e-9
    with pytest.raises(SystemExit):
        resolve_ctx_lengthscale('auto', None)


def test_probe_verdict():
    from ctx_distance_probe import probe_verdict
    rng = np.random.default_rng(0)
    d_val = rng.uniform(0.5, 1.2, 40)
    d_sep = rng.uniform(3.5, 5.0, 60)
    v = probe_verdict(d_val, d_sep)
    assert v['verdict'] == 'WORKABLE' and v['ls_auto'] == 1.0
    d_ovl = rng.uniform(0.5, 1.3, 60)
    assert probe_verdict(d_val, d_ovl)['verdict'] == 'NOT_SEPARABLE'
    d_far_val = rng.uniform(3.2, 4.0, 40)     # ls_auto ~ 3.06 > 2.402
    v = probe_verdict(d_far_val, d_sep)
    assert v['verdict'] == 'NO_WORKABLE_LS'
    assert v['ls_auto'] > CTX_LS_CEILING


class _FakeCtx:
    """Provider stand-in for ctx_decay_check: controlled val rows + kept
    mask (2 kept axes of the real name list, so the axis naming path runs)."""

    def __init__(self, val_rows):
        self._v = torch.as_tensor(val_rows, dtype=torch.float32)
        kept = np.zeros(len(ctx_feature_names()), bool)
        kept[:2] = True
        self.scaler = {'kept': kept}

    def rows_for_split(self, split):
        return self._v if split == 'val' else self._v[:0]


def test_ctx_decay_check_gates():
    from train_gp_residual import ctx_decay_check
    torch.manual_seed(2)
    n_pix, n_ctx, m = 3, 2, 12
    val = torch.randn(20, n_ctx) * 0.3
    # inducing contexts ON the val manifold -> near ~ 1, far(4sd) ~ 0: PASS
    Z = torch.zeros(m, n_pix + n_ctx)
    Z[:, n_pix:] = val[:m]
    gp = HybridResidualSVGP(Z, n_ctx=n_ctx)
    freeze_ctx_kernel(gp, 1.0, 0.5)
    rep = ctx_decay_check(gp, _FakeCtx(val), 1.0, 0.5)
    assert rep['near_med_kctx_over_out'] > 0.9
    assert all(row['far_4sd'] < 0.05 for row in rep['per_axis'].values())
    # inducing contexts ALSO covering +4 std on axis 0 -> that axis cannot
    # flag novelty -> the gate must hard-fail
    Z_bad = Z.clone()
    Z_bad[m // 2:, n_pix] += 4.0
    gp_bad = HybridResidualSVGP(Z_bad, n_ctx=n_ctx)
    freeze_ctx_kernel(gp_bad, 1.0, 0.5)
    with pytest.raises(SystemExit):
        ctx_decay_check(gp_bad, _FakeCtx(val), 1.0, 0.5)
    # inducing contexts far from EVERY val row -> ID looks novel -> fail
    Z_off = Z.clone()
    Z_off[:, n_pix:] += 10.0
    gp_off = HybridResidualSVGP(Z_off, n_ctx=n_ctx)
    freeze_ctx_kernel(gp_off, 1.0, 0.5)
    with pytest.raises(SystemExit):
        ctx_decay_check(gp_off, _FakeCtx(val), 1.0, 0.5)


def test_ckpt_roundtrip_loader():
    gp = _hybrid()
    freeze_ctx_kernel(gp, 1.0, 0.3)
    _materialize_variational(gp, shrink=0.2)
    lik = gpytorch.likelihoods.GaussianLikelihood()
    ck = {'gp': gp.state_dict(), 'lik': lik.state_dict(),
          'n_inducing': 8, 'ctx': {'n_ctx': 3}}
    gp2, lik2, meta = load_gp_from_ckpt(ck, 'cpu')
    assert isinstance(gp2, HybridResidualSVGP) and meta == {'n_ctx': 3}
    gp.eval()
    x = torch.randn(10, 7)
    with torch.no_grad():
        p1, p2 = gp(x), gp2(x)
    assert torch.allclose(p1.mean, p2.mean, atol=1e-6)
    assert torch.allclose(p1.variance, p2.variance, atol=1e-6)
    # production checkpoints still load as the production class
    from train_gp_residual import ResidualSVGP
    gp3 = ResidualSVGP(torch.randn(8, 7))
    ck3 = {'gp': gp3.state_dict(), 'lik': lik.state_dict(), 'n_inducing': 8}
    gp3b, _, meta3 = load_gp_from_ckpt(ck3, 'cpu')
    assert isinstance(gp3b, ResidualSVGP) and meta3 is None


if __name__ == '__main__':
    import sys
    sys.exit(pytest.main([__file__, '-q']))
