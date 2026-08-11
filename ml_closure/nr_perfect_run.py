"""nr_perfect_run.py -- the LONG 'perfect fake experiment' (coordinator
order 2026-08-05): fine 2048^2 + coarse 256^2 R-arm lockstep (true
RHS-difference injection; the coarse trajectory lands on filtered truth
at machine eps -- certified separately, order 5) run for >= 20 shedding
periods with the full paper recorder (S1-S28).

Definitions recorded in meta (the plotting loader reads them there too):
* Pi_arm  := the field ACTUALLY INJECTED this step (== p_n only for
  NR_SGS=exact; see the recorder note). Formerly p_n unconditionally,
  AB2+CN2 (the scheme-true closure; SOURCE convention).
* Pi_truth:= the A-PRIORI product-convention commutator
  G[dealias_f(J_fine_rot)] - J32(omega_bar) (rotational both legs, the
  jac32_full convention of DNS_LES_s8_specg_jac32_dl15).
  The joint histogram / scatter pairs are (Pi_truth, Pi_arm) in THIS
  sense -- scheme-true vs a-priori closure, stated per S7/S28.
* arm state == truth state to ~1e-16 by construction (R-arm); both are
  recorded so the suite's arm/truth loader machinery applies unchanged.
* u, v moment accumulators are ROTATIONAL (mean-free); U_inf(t) is
  recorded per stats frame; probe series store TOTAL u = u_rot + U_inf
  (S14 ambiguity resolved in meta strings).
* Forces: RAW integrals I_u = sum(chi*u_tot)*dA, I_v = sum(chi*v)*dA
  (S26; multiply by penalty offline for the Brinkman proxy). Fine-chi
  columns are the physical ones; coarse-chi columns carry the
  UNPHYSICAL_ prefix (L010/S25).
Population: valid = production build_valid_mask (chi<=0.5 &
sponge<=1e-2, no upstream cut); spectra valid-zeroed (L013).

2026-08-10 additions (BOTH default OFF / unchanged-behaviour):
* NR_GP_PROBE -- an EVALUATE-ONLY GP/CNN passenger. It rides whatever
  arm is running (built for NR_SGS=sgs_brink, where the injected field
  is truth) and records what a trained residual-GP WOULD have said.
  Nothing it computes is ever injected: it reads a CLONE of the coarse
  state, writes only gp_probe.csv / gp_probe.npz / meta['gp_probe'],
  and no state update, source term or accumulator reads it.
* NR_FLUSH_EVERY -- periodic partial write of the end-of-loop products
  (stats/joint_hist/probes/snapshots/meta) through the SAME writer the
  final write uses. Partial writes are stamped complete=false with
  steps_done and t_reached; only the post-loop call sets complete=true.
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import CoarseRollout, make_state_direct, sha256_file

STATS_EVERY = 100          # 0.025 t; ~119 stats frames per shedding period
PROBE_EVERY = 2            # S19
HIST_SUB_EVERY = 50        # S8: every 50th stats step
SUB_N = 20000
SUB_SEED = 7
REGION_XD = (-1.5, 1.5, 6.0)   # region 0: [-1.5,1.5]D, 1: (1.5,6]D, 2: rest


def signed_log_edges():
    """S7 pre-registered bins: +-logspace(-6,1,60) + zero bin."""
    pos = np.logspace(-6, 1, 60)
    return np.concatenate([-pos[::-1], [0.0], pos])   # 121 edges -> 120 bins


# --------------------------------------------------------------------- #
# GP-passenger reducers. L016: every one of them selects on np.isfinite
# EXPLICITLY and returns nan on an empty population -- never a bare truth
# test, never a silent zero.
# --------------------------------------------------------------------- #
def _fin(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    return a[np.isfinite(a)]


def _pct(a, qs=(10.0, 50.0, 90.0)):
    f = _fin(a)
    if f.size == 0:
        return tuple(float('nan') for _ in qs)
    return tuple(float(v) for v in np.percentile(f, qs))


def _med_abs(a):
    f = _fin(np.abs(np.asarray(a, dtype=np.float64)))
    return float(np.median(f)) if f.size else float('nan')


def _rms(a):
    f = _fin(a)
    return float(np.sqrt((f ** 2).mean())) if f.size else float('nan')


def _cov(zs, thr):
    f = _fin(zs)
    return float((np.abs(f) <= thr).mean()) if f.size else float('nan')


def _atomic_savez(path, **arrays):
    """Write .tmp.npz then os.replace: a crash DURING a flush can leave a
    stale complete-stamped file or a stray .tmp, never a half-written
    archive under the authoritative name."""
    tmp = str(path) + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, str(path))


def _atomic_text(path, text):
    tmp = str(path) + '.tmp'
    Path(tmp).write_text(text)
    os.replace(tmp, str(path))


def main():
    member = Path(sys.argv[1])
    ic_npz = Path(sys.argv[2])
    product = sys.argv[3] if len(sys.argv) > 3 else \
        'DNS_LES_s8_specg_jac32_dl15.npz'
    n_periods = float(sys.argv[4]) if len(sys.argv) > 4 else 21.0
    out = member / os.environ.get('NR_SGS_OUT', 'NR_perfect_long')
    assert (os.environ.get('NR_SGS', 'exact') == 'exact'
            or os.environ.get('NR_SGS_OUT')), \
        'a non-exact SGS mode must set NR_SGS_OUT -- refusing to \
overwrite the certified R-arm'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    assert torch.cuda.is_available(), 'perfect run needs the GPU'
    dev = 'cuda'

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(member / 'config.yaml')
    if not Path(str(cfg.qg.bc.get('inlet_table', ''))).exists():
        cfg.qg.bc.inlet_table = str(member / 'U_of_t.npz')
    assert (member / 'U_of_t.npz').exists(), 'S27: inlet table missing'

    # ---- coarse first (process-global ic cache), then fine, then filter
    C = CoarseRollout(member, product, device=dev, with_U=True)
    solver_c, dt, N = C.solver, C.dt, C.N
    import qg.solver.qg as qgmod
    from qg.solver.qg import QG
    from qg.solver.integrator.imex import AB
    from qg.solver.opt.basis import to_physical, to_spectral, puv
    from qg.solver.opt.operator.jacobian import jacobian_pq
    from qg._output.filter import LESFilter
    from qg._input.sources.bc import _per_side_sponge_mask
    from refilter_specg import SpecGaussFilter
    cfg_f = OmegaConf.merge(cfg); cfg_f.qg.grid.device = dev
    solver_f = QG(cfg_f.qg)                    # no init()
    Nf = int(cfg.qg.grid.Nx)
    scale = Nf // N
    cfg_cpu = OmegaConf.merge(cfg); cfg_cpu.qg.grid.device = 'cpu'
    qf = QG(cfg_cpu.qg)
    filt = SpecGaussFilter(LESFilter, qf.grid, qf.derivative, scale,
                           1.5, 1.5, to_physical, to_spectral)
    filt._gaussian = filt._gaussian.to(dev)
    del qf

    zic = np.load(ic_npz)
    om0f = np.asarray(zic['omega'], dtype=np.float64)
    t_start = float(zic['t'])
    st_f = make_state_direct(
        to_spectral(torch.from_numpy(om0f)[None].to(dev)),
        dt, solver_f.derivative, t_start)
    qc0 = filt.from_spectral(st_f.qh, output='spectral')
    st_c = C.make_state(to_physical(qc0)[0].cpu().numpy(), t_start)
    st_c.qh = qc0.clone(); st_c.update_uv()

    # fine chi + fine areas for physical forces (S25/S26); the 7GB
    # DNS_FR.npz lives on mseas only -- the extracted fine_chi_obs.npz
    # (same array, sha-stamped) is the ORCD-side source
    chi_src = member / 'fine_chi_obs.npz'
    if not chi_src.exists():
        chi_src = member / 'DNS_FR.npz'
    zfr = np.load(chi_src)
    chi_f = torch.from_numpy(
        np.asarray(zfr['chi_obs'], np.float64).squeeze()).to(dev)
    dA_f = (float(solver_f.grid.Lx) / Nf) ** 2
    dA_c = (float(solver_c.grid.Lx) / N) ** 2
    chi_c = torch.from_numpy(C.chi_obs).to(dev)
    penalty = float(cfg.qg.pde.penalty)

    # ---- geometry, periods, windows (R0/R3)
    Uv = C.U_of(t_start)
    D_ob = C.D
    T_shed = D_ob / (0.21 * Uv)
    T_shed_source = 'D / (0.21 * U(t_start)) [INSTANTANEOUS U]'
    T_shed_window = None
    # NR_TSHED_MEAN=1 (Sanaa ruling 2026-08-07, modulated members): the
    # rigs must share ONE shedding-period unit, \bar{T}_shed. The
    # instantaneous value is meaningless on a member whose U(t) ramps
    # across the window (FPC-ramp: U 2.0 -> 2.8718 over t in [30, 45], so
    # D/(0.21 U(t_start)) differs from the mseas rig's nominal-U value by
    # 42%). Both rigs call the SAME nr_common helper on the SAME member
    # files -- no number is copied between hosts. Default OFF =
    # bit-identical to every constant-U run.
    if int(os.environ.get('NR_TSHED_MEAN', '0') or 0):
        from nr_common import mean_shed_period
        T_shed_window = (t_start, float(C.times[-1]))
        T_shed = mean_shed_period(C.t_tab, C.U_tab, D_ob, *T_shed_window)
        T_shed_source = ('MEAN of D/(0.21 U(t)) over [t_start, '
                         'product record end] -- \\bar{T}_shed, shared '
                         'with the mseas reference rig (nr_common.'
                         'mean_shed_period, one definition, both hosts)')
        print(f'[perfect] \\bar(T)_shed={T_shed:.6f} over '
              f'[{T_shed_window[0]:.4f}, {T_shed_window[1]:.4f}] '
              f'(instantaneous at t_start would be '
              f'{D_ob / (0.21 * Uv):.6f}); NR_TSHED_MEAN=1', flush=True)
    n_steps = int(round(n_periods * T_shed / dt))
    t0_stats = t_start + T_shed              # transient exclusion: 1 period
    print(f'[perfect] T_shed={T_shed:.4f} periods={n_periods} '
          f'steps={n_steps} t_start={t_start:.3f} '
          f't0_stats={t0_stats:.3f} (transient=1 T_shed)', flush=True)

    # ---- injection wiring (as certified in nr_rarm_lockstep)
    ab_f, ab_c = AB(2), AB(2)
    pih = {'v': None}
    base = C._base_source

    # ---- HYBRID SGS ARM (2026-08-06, Sanaa). See module docstring.
    SGS_MODE = os.environ.get('NR_SGS', 'exact').strip().lower()
    _MODES = ('exact', 'cert', 'p_minus_sgs', 'p_swap_nn',
              'commut', 'sgsonly', 'nosgs', 'hybrid', 'nn', 'nosource',
              'nnonly', 'sgs_brink', 'sgsonly_chain')
    assert SGS_MODE in _MODES, f'NR_SGS must be one of {_MODES}, got {SGS_MODE!r}'
    SGS_CLAMP = float(os.environ.get('NR_SGS_CLAMP', '0') or 0)
    # sgs_brink: steps over which the exactness of the
    # Brinkman/BC/mean-adv split is asserted against p_nonjac_open
    BRINK_VERIFY = int(os.environ.get('NR_BRINK_VERIFY', '200') or 0)
    sgs_forcing = None
    # sgsonly_chain builds ClosureForcing ONLY to borrow its valid
    # mask (L011: import the production mask, never re-derive it);
    # the network is never evaluated in that mode.
    if SGS_MODE in ('nn', 'hybrid', 'p_swap_nn', 'nnonly',
                    'sgsonly_chain'):
        rundir = os.environ['NR_SGS_RUNDIR']
        ckpt = os.environ['NR_SGS_CKPT']
        from closure_forcing import ClosureForcing
        sgs_forcing = ClosureForcing(
            'nn_closure', rundir, ckpt_path=ckpt, device=dev,
            chain='none', gp=False, to_physical=to_physical,
            to_spectral=to_spectral)
        assert SGS_CLAMP == 0, (
            'F3: y_clamp is not verified to be read by ClosureForcing; '
            'refusing to set an attribute that may be a silent no-op')
    print(f'[perfect] SGS_MODE={SGS_MODE} '
          f'(exact = certified R-arm, bit-identical)', flush=True)
    print('[patchlist] fine=' +
          ','.join(getattr(f, '__name__', repr(f))
                   for f in solver_f.operator.patch_list) +
          ' | coarse=' +
          ','.join(getattr(f, '__name__', repr(f))
                   for f in solver_c.operator.patch_list), flush=True)

    # ---- EVALUATE-ONLY GP/CNN PASSENGER (Sanaa 2026-08-10) -----------
    # Two questions, both asked WITHOUT touching the trajectory:
    #   Exp 1  frozen CNN at the current coarse state -> Pi_CNN; GP mean
    #          mu1 + calibrated sigma1 at [state inputs, Pi_CNN].
    #   Exp 2  same state inputs, Pi-hat slot filled with TRUTH instead
    #          of the CNN output -> mu2, sigma2. Hypothesis: mu2 ~ 0.
    # Everything is read-only: see gp_probe_step's docstring.
    GP_PROBE = bool(int(os.environ.get('NR_GP_PROBE', '0') or 0))
    GP_EVERY = int(os.environ.get('NR_GP_EVERY', '10') or 10)
    # ENS_MODE (UQ METHOD 1, 2026-08-11): NR_GP_CKPT may point at an
    # anchored-ensemble MANIFEST (.json, ensemble_eval schema) instead of a
    # gpres bundle. Same evaluate-only passenger contract -- NOTHING is
    # ever injected -- with sigma = the calibrated K-member spread and NO
    # Pi-hat-slot swap (the ensemble has no feature slot to fill), so it
    # records the leaner ens_probe.csv/npz schema instead of gp_probe's.
    ENS_MODE = False
    gp_probe = None
    gp_pi_keep = None
    gp_boxcut = 0.0
    gp_m = gp_m_np = gp_sel_rig = None
    GP_POPS = ('GPVALID', 'RIGxGPVALID')
    # 'inj' = the field ACTUALLY INJECTED this step (Sanaa's Pi_true for
    # the sgs_brink arm: Pi_jac + the Brinkman commutator).
    # 'jac' = the sub-grid Jacobian commutator ALONE, i.e. the object the
    # CNN/GP were trained to predict (product convention). The two differ
    # by ~O(300) in norm on this member, so BOTH are recorded, explicitly
    # named -- neither is silently substituted for the other.
    GP_VARIANTS = (('inj', 'jac') if SGS_MODE not in ('exact', 'nosource')
                   else ('inj',))
    if GP_PROBE:
        _gpck = os.environ.get('NR_GP_CKPT', '').strip()
        assert _gpck, ('NR_GP_PROBE=1 requires NR_GP_CKPT (a gpres bundle: '
                       'cnn/model + gp + lik + n_inducing, with '
                       'calibration.npz beside it -- OR an ensemble '
                       'manifest .json, ensemble_eval schema)')
        assert Path(_gpck).exists(), f'NR_GP_CKPT does not exist: {_gpck}'
        ENS_MODE = _gpck.endswith('.json')
        _gprd = (os.environ.get('NR_GP_RUNDIR', '').strip()
                 or os.environ.get('NR_SGS_RUNDIR', '').strip())
        assert _gprd, ('NR_GP_PROBE=1 needs the member run dir for the '
                       'production input planes: set NR_GP_RUNDIR (or '
                       'NR_SGS_RUNDIR)')
        assert GP_EVERY > 0, 'NR_GP_EVERY must be >= 1'
        from closure_forcing import ClosureForcing as _CF
        # chain='none': the passenger NEVER injects, so no prediction
        # filter is built (and the H2 gate over stored targets is skipped)
        gp_probe = _CF('nn_closure', _gprd, ckpt_path=_gpck, device=dev,
                       chain='none', gp=True, to_physical=to_physical,
                       to_spectral=to_spectral)
        if ENS_MODE:
            # ensemble passenger: sigma = calibrated K-member spread; no
            # GP object exists (and none is needed)
            assert getattr(gp_probe, 'is_ensemble', False) \
                and gp_probe.ens_sigma and gp_probe.lam_t is not None, \
                'ensemble passenger did not build its spread-sigma path'
        else:
            # calibration is MANDATORY -- ClosureForcing refuses to build
            # the gp leg without calibration.npz; assert the object it
            # produced so a future refactor there cannot silently give us
            # raw sigma
            assert gp_probe.gp is not None and gp_probe.lam_t is not None, \
                'GP passenger has no calibrated sigma path -- refusing to run'
        assert tuple(gp_probe.valid_t.shape) == (N, N), (
            f'GP run-dir grid {tuple(gp_probe.valid_t.shape)} != coarse '
            f'grid {(N, N)}')
        gp_m = gp_probe.valid_t                       # TRAINING mask
        gp_m_np = gp_m.cpu().numpy()
        # the rig's own certification population, intersected with where
        # the GP is defined at all (L001: the intersection IS the
        # population, and it is named as such in every column)
        gp_sel_rig = C.valid_t[gp_m]
        # training-parity low-k box cut on the TRUTH plane: the v4 targets
        # were box-zeroed at load, so the residual the GP was fit to used
        # a box-cut y. Same helper as training (L004); 0 = no cut.
        gp_boxcut = float((gp_probe.conf.get('data', {}) or {})
                          .get('target_lowk_boxcut', 0) or 0)
        if gp_boxcut > 0:
            from dataset_piff import lowk_box_keep
            gp_pi_keep = torch.from_numpy(
                lowk_box_keep(N, N, gp_boxcut).astype(np.float64)).to(dev)
        print(f'[gp-probe] EVALUATE-ONLY passenger ON '
              f'({"ANCHORED-ENSEMBLE spread" if ENS_MODE else "gpres"}): '
              f'ckpt={_gpck} '
              f'rundir={_gprd} every={GP_EVERY} steps; variants='
              f'{GP_VARIANTS}; populations={GP_POPS} '
              f'(GPVALID={int(gp_m_np.sum())} px, RIGxGPVALID='
              f'{int((gp_m_np & C.valid).sum())} px, rig-valid-but-not-GP='
              f'{int((C.valid & ~gp_m_np).sum())} px NOT evaluated); '
              f'target_lowk_boxcut={gp_boxcut:g}; NOTHING IS INJECTED',
              flush=True)

    def src_inject(st):
        s = base(st)
        return s if pih['v'] is None else s + pih['v']
    solver_c.operator.source = src_inject
    Lv = solver_c.implicit_linear_operator.value
    prev_W = None

    # ---- rings / spectra machinery (S9-S11, S18)
    iy = np.fft.fftfreq(N) * N
    ix = np.fft.rfftfreq(N) * N
    km_idx = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    kint = torch.from_numpy(np.rint(km_idx).astype(np.int64)).to(dev)
    nk = int(kint.max()) + 1
    w2 = np.ones((N, N // 2 + 1)); w2[:, 1:] = 2.0; w2[:, -1] = 1.0
    w2_t = torch.from_numpy(w2).to(dev)
    kflat = kint.reshape(-1)
    shell_count = np.bincount(kint.cpu().numpy().ravel(),
                              minlength=nk)[:nk]

    # ---- per-step band-error log (NR_BANDLOG=1); see module docstring
    BANDLOG = bool(int(os.environ.get('NR_BANDLOG', '0')))
    bl_eps_f = bl_eps_v = bl_amp_f = bl_den = bl_t = bl_step = None
    bl_i = 0
    if BANDLOG:
        bl_eps_f = np.full((n_steps + 1, nk), np.nan, dtype=np.float32)
        bl_eps_v = np.full((n_steps + 1, nk), np.nan, dtype=np.float32)
        bl_amp_f = np.full((n_steps + 1, nk), np.nan, dtype=np.float32)
        bl_den = np.full((n_steps + 1, nk), np.nan, dtype=np.float32)
        bl_t = np.full(n_steps + 1, np.nan, dtype=np.float64)
        bl_step = np.zeros(n_steps + 1, dtype=np.int64)
        print(f'[bandlog] enabled: {n_steps + 1} steps x {nk} shells '
              f'(eps full + eps valid-zeroed + amplitude)', flush=True)

    # ---- NR_SGS_KMIN_PHYS: withhold the NN closure below k_phys ----
    _kmin_phys = float(os.environ.get('NR_SGS_KMIN_PHYS', '0') or 0)
    _ktap_phys = float(os.environ.get('NR_SGS_KTAPER_PHYS', '0') or 0)
    sgs_lowcut = None
    if _kmin_phys > 0:
        _Lx = float(solver_c.grid.Lx)
        _kp = 2.0 * np.pi * km_idx / _Lx          # PHYSICAL k per shell cell
        if _ktap_phys > 0:
            _w = np.clip((_kp - _kmin_phys) / _ktap_phys, 0.0, 1.0)
            _m = 0.5 * (1.0 - np.cos(np.pi * _w))   # raised cosine
        else:
            _m = (_kp >= _kmin_phys).astype(np.float64)
        sgs_lowcut = torch.from_numpy(_m).to(dev)
        print(f'[sgs-lowcut] NN closure withheld below k_phys='
              f'{_kmin_phys:g} (k_index={_kmin_phys * _Lx / (2 * np.pi):.1f}), '
              f'taper={_ktap_phys:g}; kept fraction of cells='
              f'{float(_m.mean()):.3f}', flush=True)

    # ---- NR_SGS_LOWCUT=box: the TRAINING low-k box, on the injection.
    # The v4 targets were box-zeroed at load, so |kx|<c AND |ky|<c carry
    # no supervision; injecting the model there is extrapolation onto the
    # energy-containing band (L001/L004). Same code path as training.
    _lowcut_form = os.environ.get('NR_SGS_LOWCUT', '').strip().lower()
    _boxcut = 0.0
    _boxcut_src = 'n/a'
    sgs_keep = None
    if _lowcut_form == 'box':
        assert sgs_forcing is not None, \
            'NR_SGS_LOWCUT=box is meaningless without an NN arm'
        _env_c = float(os.environ.get('NR_SGS_BOXCUT', '0') or 0)
        if _env_c > 0:
            _boxcut, _boxcut_src = _env_c, 'env NR_SGS_BOXCUT'
        else:
            _ck = torch.load(os.environ['NR_SGS_CKPT'], map_location='cpu',
                             weights_only=False)
            _boxcut = float((_ck.get('conf', {}) or {}).get('data', {})
                            .get('target_lowk_boxcut', 0) or 0)
            _boxcut_src = 'ckpt conf.data.target_lowk_boxcut'
            del _ck
        assert _boxcut > 0, (
            'NR_SGS_LOWCUT=box but no cut value: the ckpt records no '
            'conf.data.target_lowk_boxcut and NR_SGS_BOXCUT is unset -- '
            'refusing to guess the trained-on mode population')
        from dataset_piff import lowk_box_keep
        _keep = lowk_box_keep(N, N, _boxcut)         # TRAINING code path
        # byte-identity against the ruling's literal expression, so a
        # future edit to the shared helper cannot silently change the
        # deployed population (prints 0.0 or the run dies)
        _kxi = np.fft.rfftfreq(N) * N
        _kyi = np.fft.fftfreq(N) * N
        _ref = ~((np.abs(_kxi)[None, :] < _boxcut)
                 & (np.abs(_kyi)[:, None] < _boxcut))
        _dmax = float(np.abs(_keep.astype(np.float64)
                             - _ref.astype(np.float64)).max())
        assert _dmax == 0.0, \
            f'deployed box keep != training box keep (max diff {_dmax})'
        sgs_keep = torch.from_numpy(_keep.astype(np.float64)).to(dev)
        print(f'[sgs-boxcut] BOX |kx|<{_boxcut:g} AND |ky|<{_boxcut:g} '
              f'(k_phys < {2 * np.pi * _boxcut / float(solver_c.grid.Lx):.4g} '
              f'on axis, corner {2 * np.pi * _boxcut * np.sqrt(2.0) / float(solver_c.grid.Lx):.4g}) '
              f'withheld from Pi_NN; cut source: {_boxcut_src}; '
              f'withheld cells={int((~_keep).sum())}/{_keep.size}; '
              f'max|deployed_keep - training_keep| = {_dmax:.1f}', flush=True)
    assert not (sgs_lowcut is not None and sgs_keep is not None), \
        ('radial NR_SGS_KMIN_PHYS and box NR_SGS_LOWCUT are different mode '
         'populations -- set one, never both')
    if sgs_keep is not None:
        sgs_lowcut = sgs_keep

    # ---- Hou-Li exponential filter (NR_HOULI=1); see module docstring
    _houli_a = float(os.environ.get('NR_HOULI_ALPHA', '36') or 36)
    _houli_p = float(os.environ.get('NR_HOULI_POW', '36') or 36)
    houli = None
    if int(os.environ.get('NR_HOULI', '0') or 0):
        _kmax = float(N // 2)                    # coarse Nyquist INDEX
        _r = np.exp(-_houli_a * (np.minimum(km_idx / _kmax, 1.0)
                                 ** _houli_p))
        houli = torch.from_numpy(_r).to(dev)
        _at = lambda q: float(np.exp(-_houli_a * (q ** _houli_p)))
        print(f'[hou-li] rho(k)=exp(-{_houli_a:g}(k/{_kmax:g})^{_houli_p:g}) '
              f'on the COARSE arm each step | rho at 0.78/0.85/0.94/1.0 of '
              f'Nyquist = {_at(0.78):.4f}/{_at(0.85):.4f}/{_at(0.94):.4f}/'
              f'{_at(1.0):.2e} | fine twin NOT filtered (it is the truth '
              f'reference)', flush=True)

    # ---- NR_HOULI_BRINK_ONLY (Sanaa 2026-08-07): the rolloff on the
    # BRINKMAN SOURCE TERM only, built in nr_common (the one place the
    # coarse source is assembled). Guards here so the targeting claim is
    # asserted on the live objects, not just documented.
    _brink_only = bool(getattr(C, 'brink_only', False))
    if _brink_only:
        assert houli is None, (
            'NR_HOULI_BRINK_ONLY filters the BRINKMAN SOURCE; NR_HOULI '
            'filters the STATE. They are different experiments and must '
            'not be combined -- the A/B would confound them.')
        assert C.brink_rho is not None, 'brink-only requested but no rho'
        assert SGS_MODE != 'sgs_brink', (
            'sgs_brink recomputes the coarse Brinkman patch separately for '
            'its split identity; with the source rolloff active the two '
            'legs would disagree and the identity assert would fire. Run '
            'the brink-only filter with sgsonly/commut/nosource, not '
            'sgs_brink.')
        print('[houli-brink] guards PASSED: state filter OFF (houli is '
              f'None), SGS_MODE={SGS_MODE!r} compatible; the Jacobian, the '
              'sponge/BC patch and the injected closure are untouched by '
              'construction (nr_common._source applies rho to patch_list[1] '
              'only, BEFORE the coarse dealias -- L007 still binds)',
              flush=True)

    def _shell_sum(x):
        # multiply BEFORE flattening: w2_t may be (Nh,) or (N, Nh) and
        # both broadcast against |x|^2 of shape (N, Nh). Flattening first
        # breaks that and was the original defect.
        return torch.zeros(nk, dtype=torch.float64, device=dev).index_add_(
            0, kflat, ((x.abs() ** 2) * w2_t).reshape(-1))

    def _shell_eps(qa, qt):
        num = _shell_sum(qa[0] - qt[0])
        den = _shell_sum(qt[0])
        return torch.sqrt(num / torch.clamp(den, min=1e-300))

    def _shell_amp(qa, qt):
        return torch.sqrt(_shell_sum(qa[0])
                          / torch.clamp(_shell_sum(qt[0]), min=1e-300))

    def _bandlog_save():
        if not BANDLOG or bl_i == 0:
            return
        np.savez(out / 'band_error.npz',
                 eps_full=bl_eps_f[:bl_i], eps_valid=bl_eps_v[:bl_i],
                 amp_full=bl_amp_f[:bl_i], den_truth=bl_den[:bl_i], t=bl_t[:bl_i],
                 step=bl_step[:bl_i], k_index=np.arange(nk),
                 k_phys=(2.0 * np.pi * np.arange(nk)
                         / float(solver_c.grid.Lx)),
                 shell_count=shell_count,
                 note='per-shell, paired at t_{n+1}. eps=||arm-truth||/'
                      '||truth||; amp=||arm||/||truth||; den_truth=||truth(k)||^2. '
                      'Band aggregate: eps_band = sqrt(sum(eps^2*den)/sum(den)) '
                      '-- NEVER a mean of per-shell eps. coh via eps^2=1+amp^2-2*amp*coh')
    L_dom = float(solver_c.grid.Lx)
    k_phys_shell = np.arange(nk) * 2.0 * np.pi / L_dom
    ones = torch.ones((1, N, N // 2 + 1), dtype=torch.complex128,
                      device=dev)
    kept = solver_c.derivative.dealias(ones.clone())[0].abs() > 0.5
    k_dealias_idx = float(km_idx[kept.cpu().numpy()].max())

    def shellsum(x2d):                       # x2d real (N, Nh) on dev
        return torch.bincount(kflat, (x2d * w2_t).reshape(-1),
                              minlength=nk)[:nk].cpu().numpy()

    valid_t = C.valid_t
    vmask_t = torch.from_numpy(C.valid.astype(np.float64)).to(dev)
    # apodized companion window (plotting-agent ruling 2026-08-05: the
    # sharp valid window inflates the VELOCITY spectrum up to 17x at
    # Nyquist; Hann ramp of 0.3 D from the valid boundary, width in
    # DIAMETERS so cross-grid runs taper the same physical annulus)
    import metrics as M
    tap = torch.from_numpy(M.taper_window(
        C.valid, M.taper_width_cells(C.D, L_dom / N))).to(dev)
    taper_w2 = float((tap ** 2).mean())

    # regions (x-bands in D units around xc; convention recorded)
    x1d = np.arange(N) * L_dom / N
    xd = (x1d - C.xc) / D_ob
    reg_of_col = np.where(np.abs(xd) <= REGION_XD[1], 0,
                          np.where((xd > REGION_XD[1])
                                   & (xd <= REGION_XD[2]), 1, 2))
    region_map = np.broadcast_to(reg_of_col[None, :], (N, N)).copy()

    # ---- probes (S19/S20)
    yy = np.arange(N) * L_dom / N
    ob = C.chi_obs > 0.5
    yc = float(np.mgrid[0:N, 0:N][0][ob].mean()) * (L_dom / N)
    probe_spec = [(1, 0), (2, 0), (3, 0), (5, 0), (8, 0),
                  (1, 1), (1, -1), (3, 1), (3, -1), (5, 1.5), (5, -1.5),
                  (-1.4, 0), (8, 4)]
    probes = []
    probes_dropped = []          # S20: digest-visible, not stdout-only
    for (pxD, pyD) in probe_spec:
        px = C.xc + pxD * D_ob; py = yc + pyD * D_ob
        ixp = int(np.argmin(np.abs(x1d - px)))
        iyp = int(np.argmin(np.abs(yy - py)))
        if not C.valid[iyp, ixp]:
            print(f'[perfect] WARN probe ({pxD},{pyD})D -> ({iyp},{ixp}) '
                  f'outside valid mask -- DROPPED (S20)', flush=True)
            probes_dropped.append(dict(xD=pxD, yD=pyD, iy=iyp, ix=ixp))
            continue
        probes.append(dict(xD=pxD, yD=pyD, iy=iyp, ix=ixp,
                           x=float(x1d[ixp]), y=float(yy[iyp])))
    piy = torch.tensor([p['iy'] for p in probes], device=dev)
    pix = torch.tensor([p['ix'] for p in probes], device=dev)
    n_probe_samp = n_steps // PROBE_EVERY + 2
    probe_t = np.zeros(n_probe_samp)
    probe_dat = {f'{tag}_{f}': np.zeros((n_probe_samp, len(probes)),
                                        np.float32)
                 for tag in ('arm', 'truth') for f in ('u', 'v', 'om')}
    np_i = 0

    # ---- accumulators (S1-S6, S12-S13, spectra)
    Z = lambda: torch.zeros((N, N), dtype=torch.float64, device=dev)
    tags = ('arm', 'truth')
    A = {}
    for tg in tags:
        for key in ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv',
                    's_Pi', 's_Pi2', 's_Pi_pos', 's_Pi_neg', 's_PiZ',
                    's_PiE', 's_epsZ_pos', 's_epsZ_neg'):
            A[f'{tg}_{key}'] = Z()
        for key in ('s_Zk', 's_Ek', 's_TZ', 's_TE',
                    's_Zk_ap', 's_Ek_ap', 's_TZ_ap', 's_TE_ap'):
            A[f'{tg}_{key}'] = np.zeros(nk)
    A['s_Jf_bar'] = Z(); A['s_Jc'] = Z()
    n_stats = 0
    stat_times = []
    U_series = []
    err_rel_series = []

    # joint histogram (S7) + subsample (S8)
    edges = signed_log_edges()
    nb = len(edges) - 1
    JH = np.zeros((4, nb, nb), np.float64)      # full + 3 regions
    # reviewer MAJOR-1: histogram2d silently DROPS |Pi|>10; count that
    # mass per region so the offline PDF can state its truncation
    JH_overflow = np.zeros(4, np.float64)
    JH_total = np.zeros(4, np.float64)
    rng = np.random.default_rng(SUB_SEED)
    vidx = np.flatnonzero(C.valid.ravel())
    sub_idx = np.sort(rng.choice(vidx, size=min(SUB_N, len(vidx)),
                                 replace=False))
    sub_pairs = []                              # (t, Pi_truth, Pi_arm) f32
    region_flat = region_map.ravel()[sub_idx]

    # forces CSV (S25/S26)
    fcsv = open(out / 'forces.csv', 'w', newline='')
    fw = csv.writer(fcsv)
    # Pi_NN budget (instrumentation gap found 2026-08-07: ClosureForcing
    # keeps .budget but nothing ever logged it, so 'is the injection
    # growing with the state?' could not be answered post-mortem).
    bver_max = 0.0
    bcsv = bw = None
    if SGS_MODE == 'sgs_brink' and BRINK_VERIFY > 0:
        bcsv = open(out / 'brink_split.csv', 'w', newline='')
        bw = csv.writer(bcsv)
        bw.writerow(['step', 't', 'n_p_nonjac_open', 'n_commut_brink',
                     'n_commut_bc', 'n_mean_adv', 'n_jac_order',
                     'max_abs_residual', 'rel_residual'])
        bcsv.flush()
    pinn_csv = pinn_w = None
    if sgs_forcing is not None:
        pinn_csv = open(out / 'pinn.csv', 'w', newline='')
        pinn_w = csv.writer(pinn_csv)
        pinn_w.writerow(['step', 't', 'rms_Pi_NN_valid_injected',
                         'rms_Pi_NN_valid_raw', 'lowk_box_energy_frac_raw',
                         'rms_omega_arm_valid'])
        pinn_csv.flush()
    fw.writerow(['t', 'U_inf', 'I_u_fine', 'I_v_fine',
                 'UNPHYSICAL_I_u_coarse_chi', 'UNPHYSICAL_I_v_coarse_chi'])

    # ---- gp_probe.csv (evaluate-only passenger; incremental, flushed
    # every row so a killed run still yields a usable partial record).
    # EVERY column carries its population suffix (L001):
    #   _GPVALID      = ClosureForcing.valid_t (RunData.valid) -- the mask
    #                   the CNN/GP were trained and masked with, and the
    #                   only place the GP is defined at all
    #   _RIGxGPVALID  = that mask AND the rig's own certification valid
    #                   mask (chi<=0.5 & sponge<=1e-2, no upstream cut)
    # sigma/mu/Pi columns are in SOLVER (physical) units; ratio, z and
    # coverage are dimensionless.
    gp_csv = gp_w = None
    gp_cols = []
    if GP_PROBE and ENS_MODE:
        # ensemble passenger: leaner schema, SEPARATE file (ens_probe.csv)
        # -- a different column set under the gp_probe.csv name would be a
        # schema collision for every existing reader (L009).
        gp_cols = ['step', 't_probe', 'U_inf']
        for _P in GP_POPS:
            gp_cols += [f'n_px_{_P}', f'n_finite_{_P}',
                        f'sigE_p10_{_P}', f'sigE_p50_{_P}',
                        f'sigE_p90_{_P}', f'piENS_abs_p50_{_P}']
            for _V in GP_VARIANTS:
                gp_cols += [f'piT_abs_p50_{_V}_{_P}',
                            f'r_rms_{_V}_{_P}',
                            f'z2mean_{_V}_{_P}', f'cov68_{_V}_{_P}',
                            f'cov95_{_V}_{_P}']
        gp_csv = open(out / 'ens_probe.csv', 'w', newline='')
        gp_w = csv.writer(gp_csv)
        gp_w.writerow(gp_cols)
        gp_csv.flush()
    elif GP_PROBE:
        gp_cols = ['step', 't_probe', 'U_inf']
        for _P in GP_POPS:
            gp_cols += [f'n_px_{_P}', f'n_finite_{_P}',
                        f'sig1_p10_{_P}', f'sig1_p50_{_P}',
                        f'sig1_p90_{_P}', f'mu1_abs_p50_{_P}',
                        f'piCNN_abs_p50_{_P}']
            for _V in GP_VARIANTS:
                gp_cols += [f'piT_abs_p50_{_V}_{_P}',
                            f'r_rms_{_V}_{_P}',
                            f'sig2_p10_{_V}_{_P}', f'sig2_p50_{_V}_{_P}',
                            f'sig2_p90_{_V}_{_P}',
                            f'ratio21_p10_{_V}_{_P}',
                            f'ratio21_p50_{_V}_{_P}',
                            f'ratio21_p90_{_V}_{_P}',
                            f'z2mean_{_V}_{_P}', f'cov68_{_V}_{_P}',
                            f'cov95_{_V}_{_P}',
                            f'mu2abs_over_piTabs_{_V}_{_P}']
        gp_csv = open(out / 'gp_probe.csv', 'w', newline='')
        gp_w = csv.writer(gp_csv)
        gp_w.writerow(gp_cols)
        gp_csv.flush()

    # ASK-2 (B11/C3/C5): tandem-schema metric rows at metric cadence
    # (M.metric_due includes the arms' fine early sampling), same column
    # names as the tandem arms -> progress.csv next to stats.npz
    kd_idx = M.k_dealias_of(solver_c.derivative, N, dev)
    bmasks = M.band_masks(N, dev, kd_idx)
    mcsv = None
    mwriter = None

    # snapshots (S15/S16)
    snap_phases = [0, 0.25, 0.5, 0.75, 1, 2, 3]
    snap_steps = sorted({int(round((t0_stats + p * T_shed - t_start) / dt))
                         for p in snap_phases} | {n_steps})
    _snap_every = int(os.environ.get('NR_SNAP_EVERY', '0') or 0)
    if _snap_every > 0:
        snap_steps = sorted(set(snap_steps)
                            | set(range(_snap_every, n_steps + 1,
                                        _snap_every)))
        print(f'[snapshots] every {_snap_every} steps -> {len(snap_steps)} '
              f'captures (phase-locked frames kept)', flush=True)
    snaps = {}

    # timers (S21) + finiteness (R2)
    tm = {k: [] for k in ('fine', 'filter', 'closure', 'coarse', 'diag')}
    # reviewer MAJOR-2: initialize from the IC so a transient-phase NaN
    # still dumps a last-clean pair
    last_clean = (to_physical(st_c.qh)[0].cpu().numpy().astype(np.float32),
                  to_physical(qc0)[0].cpu().numpy().astype(np.float32))
    torch.cuda.reset_peak_memory_stats()

    def sync():
        torch.cuda.synchronize()

    t_wall = time.time()
    utab_t, utab_U = C.t_tab, C.U_tab
    if BANDLOG:
        # runs AFTER _shell_eps/_shell_amp are bound (see module docstring)
        _probe = torch.randn(1, N, N // 2 + 1, dtype=torch.complex128,
                             device=dev)
        _e0 = _shell_eps(_probe, _probe)
        _a0 = _shell_amp(_probe, _probe)
        _pop = torch.from_numpy(shell_count > 0).to(dev)
        assert torch.allclose(_e0[_pop], torch.zeros_like(_e0[_pop]),
                              atol=1e-12), 'bandlog self-test: eps(x,x) != 0'
        assert torch.allclose(_a0[_pop], torch.ones_like(_a0[_pop]),
                              atol=1e-12), 'bandlog self-test: amp(x,x) != 1'
        print('[bandlog] self-test OK (eps(x,x)=0, amp(x,x)=1 on all '
              f'{int(_pop.sum())} populated shells)', flush=True)

    # ================================================================== #
    # GP PASSENGER -- evaluate only, never injected
    # ================================================================== #
    gp_maps = {}
    gp_wall_s = 0.0
    gp_n_probes = 0
    gp_zcheck_done = False
    gp_resid_rel = float('nan')
    gp_pihat_col = -1
    gp_last_step = -1

    def _gp_map(vec_t):
        """valid-order vector -> full (N,N) f32 map, NaN where the GP is
        not defined (outside the training mask). NaN is the label, not a
        number: every reader must gate on np.isfinite (L016)."""
        m = np.full((N, N), np.nan, dtype=np.float32)
        m[gp_m_np] = vec_t.detach().cpu().numpy().astype(np.float32)
        return m

    def gp_probe_step(it_, t_probe, inj_h, pijac_h, want_maps):
        """EVALUATE-ONLY GP/CNN passenger.

        NOTHING COMPUTED HERE IS EVER INJECTED. Every value produced
        below lives in a local or in the gp_* recorder containers
        (gp_maps, gp_probe.csv); none of them is read by `pih`, by
        `prev_W`, by `inj`, by `base`, by solver_c/solver_f, or by any
        accumulator in `A`. The coarse state is read through a CLONE
        (make_state_direct + update_uv), so even the non-idempotent
        uh/vh mutation a patch call performs cannot reach the live
        trajectory.

        Registration: the probe runs BEFORE the coarse step, so the
        state, Pi_CNN and both Pi_true variants are all at t_n -- the
        same PRE-STEP convention as Pi_arm.

        L007: the coarse state fields are the solver's own (already
        coarse-dealiased) and the truth variants are used exactly as
        assembled by the arm -- G[dealias_f(.)] filtered fine-side legs
        are NOT dealiased again here. The only spectral operation
        applied is the TRAINING target low-k box cut (parity, not a
        band limiter), and only when the ckpt declares one.
        """
        nonlocal gp_wall_s, gp_n_probes, gp_zcheck_done, gp_resid_rel
        nonlocal gp_pihat_col, gp_last_step
        if inj_h is None:                 # NR_SGS=nosource: no truth field
            return
        t0g = time.perf_counter()
        with torch.no_grad():
            stq = make_state_direct(st_c.qh.clone(), dt,
                                    solver_c.derivative, t_probe)
            stq.update_uv()               # u/v/psi from qh on the CLONE
            x, lap, psi_in, rg, sc, zt, zd, U_, _om = \
                gp_probe._build_inputs(stq, t_probe)
            sig = gp_probe.model.sigma_loc(x, rg, sc)      # (B,H,W), nd
            sig_v = sig[0][gp_m].double()
            u2d2 = (U_ * U_) / (gp_probe.D * gp_probe.D)   # nd -> solver
            nd = 1.0 / u2d2                                # solver -> nd

            pairs = [('inj', inj_h)]
            if 'jac' in GP_VARIANTS and pijac_h is not None:
                pairs.append(('jac', pijac_h))
            feats, pi_phys = {}, {}
            z0 = pred0 = None
            for nm, fh in pairs:
                fh_c = fh if gp_pi_keep is None else fh * gp_pi_keep
                pp = to_physical(fh_c)[0].double()         # solver units
                pi_phys[nm] = pp
                y_nd = (pp * nd).to(gp_probe.mdt)[None]    # dataset units
                z_, r_, pd_ = gp_probe._gp_feats(
                    gp_probe.model,
                    gp_probe._gp_bdict(x, lap, psi_in, rg, sc, zt, zd,
                                       y=y_nd),
                    dev)
                feats[nm] = (z_, r_, pd_)
                if z0 is None:
                    z0, pred0 = z_, pd_
                elif not gp_zcheck_done:
                    assert torch.equal(z_, z0) and torch.equal(pd_, pred0), (
                        'the GP feature block depends on the target plane '
                        '-- filling the Pi-hat slot would not be a '
                        'controlled swap')
            # feature layout (train_gp_residual.gp_inputs_and_residual):
            # [cnn features (16), pred_std, zeta, zeta_dot/zdot_sd, sdf/D]
            # -> the Pi-hat slot is the 4th column from the end. ASSERTED
            # against the builder's own pred_std, never assumed.
            i_ph = z0.shape[1] - 4
            if not gp_zcheck_done:
                assert torch.equal(z0[:, i_ph], pred0), (
                    f'column {i_ph} of the {z0.shape[1]}-dim GP feature '
                    'vector is not pred_std -- refusing to fill the '
                    'Pi-hat slot blindly')
                gp_pihat_col = int(i_ph)
            mu1, var1 = gp_probe._gp_posterior(z0)
            lam_v = gp_probe.lam_t[gp_m].double()
            sig1 = (var1.double().sqrt() * lam_v) * sig_v * u2d2
            mu1_ph = mu1.double() * sig_v * u2d2
            pi_cnn = pred0.double() * sig_v * u2d2

            res = {}
            for nm, (_z, r_, _pd) in feats.items():
                z2 = z0.clone()
                z2[:, i_ph] = ((pi_phys[nm][gp_m] * nd) / sig_v).to(z2.dtype)
                mu2, var2 = gp_probe._gp_posterior(z2)
                sig2 = (var2.double().sqrt() * lam_v) * sig_v * u2d2
                mu2_ph = mu2.double() * sig_v * u2d2
                # r = Pi_true - Pi_CNN, from the PRODUCTION residual
                # (y/sigma_loc - pred_std) rescaled back to solver units
                r_ph = r_.double() * sig_v * u2d2
                zsc = (r_ph - mu1_ph) / sig1
                res[nm] = dict(mu2=mu2_ph, sig2=sig2, z=zsc, r=r_ph,
                               piT=pi_phys[nm][gp_m])
            if not gp_zcheck_done:
                # consistency check before any verdict: the production
                # residual must equal Pi_true - Pi_CNN pixelwise
                _d = (res['inj']['r'] - (res['inj']['piT'] - pi_cnn)).abs()
                _s = res['inj']['piT'].abs().max().clamp_min(1e-300)
                gp_resid_rel = float((_d.max() / _s).item())
                assert gp_resid_rel < 1e-5, (
                    'GP residual identity broken: |r - (Pi_true - Pi_CNN)|'
                    f' / max|Pi_true| = {gp_resid_rel:.3e} -- units or '
                    'sigma_loc mismatch')
                print(f'[gp-probe] startup checks OK at step {it_}: '
                      f'Pi-hat slot = column {i_ph} of {z0.shape[1]}; '
                      f'residual identity rel {gp_resid_rel:.2e}; '
                      f'lambda_cal={gp_probe.cal["global"]:.4f} '
                      f'({gp_probe.cal["mode"]})', flush=True)
                gp_zcheck_done = True

            # ---- reduce, per explicitly named population (L001)
            row = [it_, '%.6f' % t_probe, '%.6f' % U_]
            sel = {'GPVALID': None, 'RIGxGPVALID': gp_sel_rig}
            npy = {k: v.cpu().numpy() for k, v in
                   dict(sig1=sig1, mu1=mu1_ph, cnn=pi_cnn).items()}
            for nm in res:
                for k, v in res[nm].items():
                    npy[f'{nm}_{k}'] = v.cpu().numpy()
            selnp = {k: (None if v is None else v.cpu().numpy())
                     for k, v in sel.items()}
            for P in GP_POPS:
                s = selnp[P]
                g = (lambda a: a) if s is None else (lambda a: a[s])
                s1 = g(npy['sig1'])
                row += [int(s1.size), int(np.isfinite(s1).sum())]
                row += ['%.6e' % v for v in _pct(s1)]
                row += ['%.6e' % _med_abs(g(npy['mu1'])),
                        '%.6e' % _med_abs(g(npy['cnn']))]
                for V in GP_VARIANTS:
                    if V not in res:
                        row += ['nan'] * 12
                        continue
                    piT = g(npy[f'{V}_piT'])
                    s2 = g(npy[f'{V}_sig2'])
                    zz = g(npy[f'{V}_z'])
                    m2 = g(npy[f'{V}_mu2'])
                    ratio = s2 / np.where(np.isfinite(s1) & (s1 != 0),
                                          s1, np.nan)
                    zf = _fin(zz)
                    row += ['%.6e' % _med_abs(piT),
                            '%.6e' % _rms(g(npy[f'{V}_r']))]
                    row += ['%.6e' % v for v in _pct(s2)]
                    row += ['%.6e' % v for v in _pct(ratio)]
                    row += ['%.6e' % (float((zf ** 2).mean())
                                      if zf.size else float('nan')),
                            '%.6f' % _cov(zz, 1.0),
                            '%.6f' % _cov(zz, 2.0),
                            '%.6e' % (_med_abs(m2)
                                      / max(_med_abs(piT), 1e-300))]
            assert len(row) == len(gp_cols), (
                f'gp_probe row has {len(row)} fields but the header '
                f'declares {len(gp_cols)} -- a column would be '
                'mislabelled, and a mislabelled population is a lesson '
                'violation (L001)')
            gp_w.writerow(row)
            gp_csv.flush()
            gp_n_probes += 1
            gp_last_step = it_

            if want_maps:
                k = f'step{it_ + 1}'
                gp_maps[k] = dict(t_probe=np.float64(t_probe),
                                  U_inf=np.float64(U_),
                                  sigma1=_gp_map(sig1),
                                  mu1=_gp_map(mu1_ph),
                                  Pi_CNN=_gp_map(pi_cnn))
                for V in res:
                    gp_maps[k][f'sigma2_{V}'] = _gp_map(res[V]['sig2'])
                    gp_maps[k][f'mu2_{V}'] = _gp_map(res[V]['mu2'])
                    gp_maps[k][f'Pi_true_{V}'] = _gp_map(res[V]['piT'])
        gp_wall_s += time.perf_counter() - t0g

    def ens_probe_step(it_, t_probe, inj_h, pijac_h, want_maps):
        """EVALUATE-ONLY ANCHORED-ENSEMBLE passenger (UQ METHOD 1,
        2026-08-11). Same read-only contract as gp_probe_step: the coarse
        state is read through a CLONE; every value lands in the gp_*
        recorder containers only -- nothing reaches `pih`, the solvers or
        any accumulator. Records the calibrated K-member spread
        sigma_E = lambda * std_K(Pi_k) * sigma_loc * U^2/D^2 and, per
        truth variant, z = (Pi_true - Pi_ENS)/sigma_E. There is NO
        Pi-hat-slot experiment here: the ensemble has no target-
        conditioned feature slot to fill (that swap is a gpres-only
        construct). Registration/L007 notes as in gp_probe_step."""
        nonlocal gp_wall_s, gp_n_probes, gp_zcheck_done, gp_last_step
        if inj_h is None:                 # NR_SGS=nosource: no truth field
            return
        t0g = time.perf_counter()
        with torch.no_grad():
            stq = make_state_direct(st_c.qh.clone(), dt,
                                    solver_c.derivative, t_probe)
            stq.update_uv()
            x, lap, psi_in, rg, sc, zt, zd, U_, _om = \
                gp_probe._build_inputs(stq, t_probe)
            sig = gp_probe.model.sigma_loc(x, rg, sc)      # (B,H,W), nd
            sig_v = sig[0][gp_m].double()
            u2d2 = (U_ * U_) / (gp_probe.D * gp_probe.D)   # nd -> solver
            stack = gp_probe.model.member_stack(x, zt, zd, lap, psi_in,
                                                rg)        # (K,B,H,W)
            mean_std = stack.mean(0)[0][gp_m].double()
            spread_std = stack.std(0, unbiased=True)[0][gp_m].double()
            lam_v = gp_probe.lam_t[gp_m].double()
            pi_ens = mean_std * sig_v * u2d2               # solver units
            sigE = (spread_std * lam_v * sig_v * u2d2).clamp_min(1e-300)
            if not gp_zcheck_done:
                # consistency before any verdict (L003): the wrapper's
                # forward must BE the member mean the spread is around
                f0 = gp_probe.model(x, zt, zd, lap, psi_in, rg)[0][gp_m]
                dmax = float((f0.double() - mean_std).abs().max())
                assert dmax < 1e-5, (
                    f'ensemble mean identity broken: max|forward - '
                    f'member_mean| = {dmax:.3e}')
                print(f'[ens-probe] startup checks OK at step {it_}: '
                      f'K={gp_probe.model.K}, forward==member-mean to '
                      f'{dmax:.2e}; lambda_cal='
                      f'{gp_probe.cal["global"]:.4f} '
                      f'({gp_probe.cal["mode"]})', flush=True)
                gp_zcheck_done = True

            pairs = [('inj', inj_h)]
            if 'jac' in GP_VARIANTS and pijac_h is not None:
                pairs.append(('jac', pijac_h))
            res = {}
            for nm, fh in pairs:
                fh_c = fh if gp_pi_keep is None else fh * gp_pi_keep
                piT = to_physical(fh_c)[0].double()[gp_m]  # solver units
                r_ph = piT - pi_ens
                res[nm] = dict(piT=piT, r=r_ph, z=r_ph / sigE)

            # ---- reduce, per explicitly named population (L001)
            row = [it_, '%.6f' % t_probe, '%.6f' % U_]
            selnp = {'GPVALID': None,
                     'RIGxGPVALID': gp_sel_rig.cpu().numpy()}
            npy = {'sigE': sigE.cpu().numpy(), 'ens': pi_ens.cpu().numpy()}
            for nm in res:
                for k, v in res[nm].items():
                    npy[f'{nm}_{k}'] = v.cpu().numpy()
            for P in GP_POPS:
                s = selnp[P]
                g = (lambda a: a) if s is None else (lambda a: a[s])
                sE = g(npy['sigE'])
                row += [int(sE.size), int(np.isfinite(sE).sum())]
                row += ['%.6e' % v for v in _pct(sE)]
                row += ['%.6e' % _med_abs(g(npy['ens']))]
                for V in GP_VARIANTS:
                    if V not in res:
                        row += ['nan'] * 5
                        continue
                    zz = g(npy[f'{V}_z'])
                    zf = _fin(zz)
                    row += ['%.6e' % _med_abs(g(npy[f'{V}_piT'])),
                            '%.6e' % _rms(g(npy[f'{V}_r'])),
                            '%.6e' % (float((zf ** 2).mean())
                                      if zf.size else float('nan')),
                            '%.6f' % _cov(zz, 1.0),
                            '%.6f' % _cov(zz, 2.0)]
            assert len(row) == len(gp_cols), (
                f'ens_probe row has {len(row)} fields but the header '
                f'declares {len(gp_cols)} -- a column would be '
                'mislabelled (L001)')
            gp_w.writerow(row)
            gp_csv.flush()
            gp_n_probes += 1
            gp_last_step = it_

            if want_maps:
                k = f'step{it_ + 1}'
                gp_maps[k] = dict(t_probe=np.float64(t_probe),
                                  U_inf=np.float64(U_),
                                  sigma_ens=_gp_map(sigE),
                                  Pi_ENS=_gp_map(pi_ens))
                for V in res:
                    gp_maps[k][f'Pi_true_{V}'] = _gp_map(res[V]['piT'])
                    gp_maps[k][f'z_{V}'] = _gp_map(res[V]['z'])
        gp_wall_s += time.perf_counter() - t0g

    def _gp_arrays(complete, steps_done, t_reached):
        a = {}
        for nm, dd in gp_maps.items():
            for f_, v_ in dd.items():
                a[f'{nm}_{f_}'] = v_
        a.update(
            complete=bool(complete), steps_done=int(steps_done),
            t_reached=float(t_reached), n_probes=int(gp_n_probes),
            last_probe_step=int(gp_last_step),
            gp_valid_mask=gp_m_np if gp_m_np is not None else np.zeros(0),
            rig_valid_mask=C.valid,
            map_steps=np.array(sorted(int(k[4:]) for k in gp_maps),
                               dtype=np.int64),
            pihat_column=int(gp_pihat_col),
            residual_identity_rel=float(gp_resid_rel),
            passenger_mode=('anchored_ensemble_spread' if ENS_MODE
                            else 'gpres'),
            note=('EVALUATE ONLY -- nothing here was injected. Maps are '
                  'full (N,N) f32 with NaN where the model is undefined '
                  '(outside gp_valid_mask); gate on np.isfinite. '
                  'ENS mode: sigma_ens = calibrated unbiased K-member '
                  'spread; pihat_column/residual_identity_rel are '
                  'gpres-only fields (sentinel -1/nan in ENS mode). Keys '
                  "step<k>_* are registered at the PRE-step time "
                  't_probe = t_{k-1}, matching Pi_arm; the rig snapshot '
                  'of the same name is post-step t_k. Units: sigma, mu, '
                  'Pi in SOLVER units. Populations: GPVALID = the '
                  'training/CNN valid mask; RIGxGPVALID = that AND the '
                  "rig's certification valid mask."))
        return a

    # ================================================================== #
    # ONE serialisation path for the end-of-loop products (L009), called
    # periodically (NR_FLUSH_EVERY) and once at the end. It is READ-ONLY
    # on every accumulator: torch tensors go through .cpu().numpy() (a
    # copy) and numpy accumulators are COPIED on the way into stats_out
    # (see the FACT note there -- they used to go in by reference, so the
    # read-onlyness of M.energy_from_enstrophy /
    # M.spectral_identity_residual was load-bearing; it no longer is).
    # Nothing here rebinds or mutates A / JH / snaps / probe_dat, so
    # flushing cannot change the final products.
    # ================================================================== #
    FLUSH_EVERY = int(os.environ.get('NR_FLUSH_EVERY', '50000') or 0)
    flush_wall_s = 0.0
    n_flush = 0

    def _snap_arrays(complete, steps_done, t_reached):
        sn = {}
        for nm, dd in snaps.items():
            for f_, v_ in dd.items():
                sn[f'{nm}_{f_}'] = v_
        sn.update(complete=bool(complete), steps_done=int(steps_done),
                  t_reached=float(t_reached),
                  snap_steps=np.array(snap_steps, dtype=np.int64))
        return sn

    def write_products(complete, steps_done, t_reached):
        """Write stats/joint_hist/probes/snapshots/meta. `complete=False`
        marks a PARTIAL accumulation: every file carries complete,
        steps_done and t_reached so a truncated record can never be read
        under the same authoritative keys as a finished run (L016 -- a
        value from a partial flush is 'at step N', never 'final')."""
        stats_out = {}
        for k, v in A.items():
            # FACT (review 2026-08-10): the torch accumulators leave a copy
            # behind (.cpu().numpy() allocates), but the numpy accumulators
            # -- every <tag>_s_Zk / s_Ek / s_TZ / s_TE and their _ap twins --
            # were placed in stats_out BY REFERENCE. stats_out[k] WAS the
            # live array that the stats block keeps adding into, and it is
            # then passed to M.energy_from_enstrophy and
            # M.spectral_identity_residual. Those two are read-only TODAY,
            # which was the only thing keeping a mid-run flush from
            # corrupting the accumulation; nothing in the flush path
            # enforced it. The .copy() removes that dependency on a helper's
            # current internals -- 182 shells, cost nil.
            stats_out[k] = (v.cpu().numpy() if torch.is_tensor(v)
                            else np.array(v, copy=True))
        # metric-v4 ruling: E_from_Z is the REPORTED energy spectrum; the
        # identity residual is its mandatory companion
        for tg in tags:
            stats_out[f'{tg}_E_from_Z'] = M.energy_from_enstrophy(
                stats_out[f'{tg}_s_Zk'], k_phys_shell)
            r_, kb_ = M.spectral_identity_residual(
                stats_out[f'{tg}_s_Zk'], stats_out[f'{tg}_s_Ek'],
                k_phys_shell)
            stats_out[f'{tg}_identity_residual'] = r_
            stats_out[f'{tg}_identity_kbreak'] = kb_
        _atomic_savez(
            out / 'stats.npz', n_stats=n_stats,
            stat_times=np.array(stat_times), U_series=np.array(U_series),
            valid=C.valid, region_map=region_map.astype(np.int8),
            taper=tap.cpu().numpy(), taper_w2=taper_w2,
            shell_count=shell_count, k_phys_shell=k_phys_shell,
            k_dealias_idx=k_dealias_idx,
            err_rel=np.array(err_rel_series),
            complete=bool(complete), steps_done=int(steps_done),
            t_reached=float(t_reached), **stats_out)
        _atomic_savez(
            out / 'joint_hist.npz', JH=JH, edges=edges,
            JH_overflow=JH_overflow, JH_total=JH_total,
            overflow_note=('histogram2d DROPS |Pi|>10 pairs; '
                           'JH_overflow/JH_total = dropped fraction per '
                           'region; sub_pairs are UNCLIPPED'),
            regions='0: |x-xc|<=1.5D; 1: 1.5D<x-xc<=6D; 2: rest '
                    '(x-bands, region_x_bounds_D convention)',
            sub_idx=sub_idx, sub_seed=SUB_SEED,
            sub_region=region_flat.astype(np.int8),
            sub_pairs=np.array(sub_pairs) if sub_pairs else np.zeros(0),
            complete=bool(complete), steps_done=int(steps_done),
            t_reached=float(t_reached))
        _atomic_savez(
            out / 'probes.npz', t=probe_t[:np_i],
            probe_table=json.dumps(probes),
            complete=bool(complete), steps_done=int(steps_done),
            t_reached=float(t_reached),
            **{k: v[:np_i] for k, v in probe_dat.items()})
        _atomic_savez(out / 'snapshots.npz',
                      **_snap_arrays(complete, steps_done, t_reached))
        if GP_PROBE:
            _atomic_savez(out / ('ens_probe.npz' if ENS_MODE
                                 else 'gp_probe.npz'),
                          **_gp_arrays(complete, steps_done, t_reached))
        # band_error.npz belongs to the SAME point-in-time snapshot as the
        # products above. Before this call it was saved only on its own
        # 500-row cadence and at the two exits, so a kill between writes
        # left band_error.npz at a different simulation time than
        # stats/probes/snapshots. Its in-loop cadence calls are kept.
        _bandlog_save()

        def tstat(x):
            a = np.array(x)
            if a.size == 0:
                return dict(mean=float('nan'), median=float('nan'),
                            p95=float('nan'), n=0)
            return dict(mean=float(a.mean()), median=float(np.median(a)),
                        p95=float(np.percentile(a, 95)), n=len(a))
        e = np.array(err_rel_series)
        meta = dict(
            member=str(member), product=product, ic_npz=str(ic_npz),
            t_start=t_start, t0_stats=t0_stats, transient='1 T_shed',
            T_shed=T_shed, T_shed_source=T_shed_source,
            T_shed_mean_window=T_shed_window,
            T_shed_instantaneous_at_t_start=float(D_ob / (0.21 * Uv)),
            U_at_t_start=float(Uv),
            n_periods=n_periods, n_steps=n_steps, dt=dt,
            steps_per_period=T_shed / dt, stats_every=STATS_EVERY,
            probe_every=PROBE_EVERY, compute_dtype='float64',
            device=torch.cuda.get_device_name(0),
            torch_version=torch.__version__,
            peak_gpu_mem_GB=torch.cuda.max_memory_allocated() / 1e9,
            timers_per_step_s={k: tstat(v) for k, v in tm.items()},
            timers_note=('(a) solver step = coarse; fine timer = the DNS '
                         'reference cost (S22); (d) diag EXCLUDED from '
                         'model cost'),
            fine=dict(N=Nf, dt=dt, steps=n_steps,
                      wall_s=float(np.sum(tm['fine']))),
            err_rel=dict(median=(float(np.median(e)) if e.size
                                 else float('nan')),
                         max=(float(e.max()) if e.size else float('nan'))),
            # ---- PARTIAL-RECORD STAMP (2026-08-10). complete=false means
            # every accumulated product in this directory is the state AT
            # STEP steps_done, not the finished run (L016).
            complete=bool(complete), steps_done=int(steps_done),
            t_reached=float(t_reached),
            partial_note=('written by write_products(); the same function '
                          'produces the final record. complete=false =>'
                          ' stats/joint_hist/probes/snapshots are a '
                          'PARTIAL accumulation at step steps_done '
                          '(t=t_reached) and must not be compared with a '
                          'finished run.'),
            flush_every=FLUSH_EVERY, n_partial_flushes=int(n_flush),
            flush_wall_s=float(flush_wall_s),
            Pi_convention=dict(
                # L014 fix 2026-08-07 (injection audit): this string
                # asserted "Pi_arm = p_n" while the code records the field
                # actually injected. A false justification is a defect
                # even when the code is right -- it is how the next editor
                # "repairs" correct code back into the bug.
                arm=('THE FIELD ACTUALLY INJECTED at each step (SOURCE '
                     'convention), i.e. the NR_SGS branch\'s own `inj`; it '
                     'equals the exact per-step residual p_n only for '
                     'NR_SGS=exact/cert. NOTE the scale: any arm whose inj '
                     'carries the Brinkman commutator is O(200) against a '
                     'product-convention Pi_truth of O(1) (measured '
                     'FPC-const t=45.09: |commut_brink|=196.72 vs '
                     '|Pi_jac|=0.606) -- that is physics, not a recorder '
                     'fault, and a MAGNITUDE gate must NOT be applied to '
                     'it. See docs/INJECTION_AUDIT_2026-08-07.md'),
                arm_is_injected_field=True,
                truth='a-priori jac32_full commutator '
                      'G[dealias_f(J_fine_rot)] - J32(omega_bar), '
                      'rotational both legs (product convention)'),
            sign_conventions=dict(
                TZ='s_TZ(k)=shellsum Re{conj(FFT(om*m)) FFT(Pi*m)}; '
                   'positive = injection into the ring',
                TE='s_TE(k)=shellsum -Re{conj(FFT(psi*m)) FFT(Pi*m)}'),
            velocity_convention=('moment maps s_u,s_u2,s_v,s_v2,s_uv are '
                                 'ROTATIONAL (mean-free); U_inf(t) stored '
                                 'per stats frame (U_series); probe u is '
                                 'TOTAL u_rot+U_inf; forces I_u use '
                                 'TOTAL u'),
            # Convention sweep 2026-08-07 (F7): s_uv and s_u are BOTH
            # rotational here, so <u'v'> = s_uv/n - <u><v> is correct as
            # written. Declared rather than left to the consumer to infer
            # -- the tandem rig paired a TOTAL s_u with a ROTATIONAL s_uv,
            # which leaves a spurious -U<v> that changes sign across the
            # centreline and is invisible in the stored arrays.
            # pp_data.Case.reynolds_stress refuses to serve <u'v'> w/o it.
            uv_convention='rotational',
            population=('valid = production build_valid_mask (chi<=0.5 & '
                        'sponge<=1e-2, no upstream cut); spectra '
                        'valid-zeroed (L013)'),
            windowing='valid-zeroed before FFT on all spectral '
                      'accumulators',
            probes=probes, snap_steps=snap_steps,
            joint_hist_bins='+-logspace(-6,1,60) + zero bin '
                            '(pre-registered); |Pi|>10 dropped, fraction '
                            'in JH_overflow',
            geometry=dict(xc=C.xc, yc=yc, D=D_ob, L=L_dom),
            # L009: the 2026-08-06 arm-Pi recorder change (p_n -> the
            # injected field) shipped WITHOUT a version bump, so pre-fix
            # and post-fix runs are indistinguishable from their metadata
            # alone and the 2026-08-07 audit had to separate them by file
            # mtime. Bumped here so that can never happen again; the gate
            # keys off this string.
            recorder_version='nr_perfect_v4_injrec',
            ask_additions=dict(
                epsZ_split=('s_epsZ_pos/neg = pixelwise sign split of '
                            '-omega*Pi (KPC24 eps_SGS convention), '
                            'per tag'),
                metric_rows=('progress.csv: tandem-schema metric_row at '
                             'M.metric_due(it, 100) cadence + true final '
                             'step; both fields registered at t_{n+1}')),
            metric_version=M.METRIC_VERSION,
            sgs_mode=SGS_MODE,
            brink_split=(dict(
                injected=('Pi_jac + (G[dealias_f(Brinkman_fine)] '
                          '- dealias_c(Brinkman_coarse))'),
                withheld=('the BC-patch commutator (param.bc bundles '
                          'SPONGE with the inlet/BC treatment -- they are '
                          'one solver callable, so the separable split is '
                          'Brinkman vs BC-patch, not Brinkman vs sponge '
                          'alone) AND the coarse-only mean-flow '
                          'restoration U(t) i kx omega'),
                legs=('fine patch evaluated on a clone (F1), dealiased on '
                      'the FINE grid, filtered ONCE and never '
                      're-dealiased (L007); coarse patch dealiased with '
                      'the coarse solver mask, the same 0/1 mask '
                      '_base_source applies to the patch sum'),
                identity=('p_nonjac_open == commut_brink + commut_bc + '
                          'U i kx omega asserted in-run for the first '
                          '%d steps' % BRINK_VERIFY),
                max_rel_residual=bver_max)
                if SGS_MODE == 'sgs_brink' else None),
            sgs_arm_label=(SGS_MODE + (
                ' + low-k BOX cut on Pi_NN (|kx|,|ky| < %g, the TRAINING '
                'target_lowk_boxcut population)' % _boxcut
                if sgs_keep is not None else
                (' + RADIAL low-k cut on Pi_NN (|k| < k_phys %g) -- NOTE '
                 'this is NOT the training box population' % _kmin_phys
                 if sgs_lowcut is not None
                 else ' (no low-k cut on Pi_NN)'))),
            lowk_cut=dict(form=('box' if sgs_keep is not None else
                                ('radial' if sgs_lowcut is not None
                                 else 'none')),
                          value=(_boxcut if sgs_keep is not None
                                 else _kmin_phys),
                          units=('mode index |kx|,|ky|'
                                 if sgs_keep is not None else 'k_phys'),
                          source=_boxcut_src,
                          matches_training_population=bool(
                              sgs_keep is not None)),
            chain_control=(dict(
                what=('LIVE Pi_jac through the NN arm conditioning: the '
                      'ClosureForcing D2 valid-mask zeroing in physical '
                      'space, then the low-k cut, in that order'),
                valid_mask_applied=True,
                valid_mask_source=('ClosureForcing.valid_t == '
                                   'RunData.valid: body interior + sponge '
                                   '+ upstream strip; the SAME object the '
                                   'NN arm masks with'),
                valid_mask_px=(int(sgs_forcing.valid_t.sum().item())
                               if sgs_forcing is not None else None),
                lowk_cut_applied=bool(sgs_lowcut is not None),
                lowk_cut_form=('box' if sgs_keep is not None else
                               ('radial' if sgs_lowcut is not None
                                else 'none')),
                lowk_cut_value=(_boxcut if sgs_keep is not None
                                else _kmin_phys),
                lowk_cut_units=('mode index |kx|,|ky|'
                                if sgs_keep is not None else 'k_phys'),
                dealias_as_source=False,
                dealias_note=('this rig has no dealias-as-source step '
                              '(the mseas nr_nn_run chain does); the '
                              'control isolates mask + low-k cut only'),
                houli_applied=bool(houli is not None),
                reanchored=('Pi_jac recomputed every step from the live '
                            'fine and coarse states; nothing stored, '
                            'nothing interpolated'))
                if SGS_MODE == 'sgsonly_chain' else None),
            # ---- EVALUATE-ONLY GP/CNN PASSENGER (Sanaa 2026-08-10) ----
            gp_probe=(dict(
                enabled=True,
                passenger_mode=('anchored_ensemble_spread' if ENS_MODE
                                else 'gpres'),
                ensemble=(dict(
                    K=int(gp_probe.model.K),
                    manifest=os.environ.get('NR_GP_CKPT', ''),
                    member_sha256=gp_probe.ens_info.get('sha256'),
                    sigma=('lambda * unbiased K-member std * sigma_loc '
                           '* U^2/D^2'),
                    no_pihat_slot=('the Exp2 truth-in-the-Pi-hat-slot '
                                   'swap is a gpres-only construct; the '
                                   'ensemble records z per truth variant '
                                   'instead'),
                    files='ens_probe.csv / ens_probe.npz')
                    if ENS_MODE else None),
                what=('Exp1: frozen CNN at the coarse state -> Pi_CNN, '
                      'then GP mean mu1 + CALIBRATED sigma1 at [state '
                      'inputs, Pi_CNN]. Exp2: same state inputs with the '
                      'Pi-hat slot filled with TRUTH -> mu2, sigma2; the '
                      'hypothesis under test is mu2 ~ 0, and sigma2 / '
                      'sigma2/sigma1 are the answer.'),
                injected=False,
                injection_note=('NOTHING from this passenger reaches the '
                                'state, the source term or any '
                                'accumulator: it reads a CLONE of the '
                                'coarse state and writes only '
                                'gp_probe.csv / gp_probe.npz / this '
                                'sub-dict.'),
                ckpt=os.environ.get('NR_GP_CKPT', ''),
                ckpt_sha256=(sha256_file(Path(
                    os.environ['NR_GP_CKPT']))
                    if os.environ.get('NR_GP_CKPT') else None),
                rundir=(os.environ.get('NR_GP_RUNDIR', '')
                        or os.environ.get('NR_SGS_RUNDIR', '')),
                every=GP_EVERY, n_probes=int(gp_n_probes),
                last_probe_step=int(gp_last_step),
                wall_s=float(gp_wall_s),
                calibration=dict(
                    path=gp_probe.cal_path, mode=gp_probe.cal['mode'],
                    lambda_global=gp_probe.cal['global'],
                    lambda_region=gp_probe.cal['region'],
                    mandatory=('ClosureForcing refuses to build the GP '
                               'leg without calibration.npz; sigma1 and '
                               'sigma2 reported here are CALIBRATED '
                               '(lambda * raw), never raw')),
                feature_path=('train_gp_residual.gp_inputs_and_residual '
                              'via ClosureForcing._gp_bdict/_gp_feats '
                              '(the production 20-dim builder; no '
                              'hand-built feature vector, L004)'),
                pihat_column=int(gp_pihat_col),
                pihat_column_note=('asserted equal to the builder\'s own '
                                   'pred_std before any substitution'),
                residual_identity_rel=float(gp_resid_rel),
                residual_definition=('r = Pi_true - Pi_CNN, taken from '
                                     'the production residual '
                                     'y/sigma_loc - pred_std and '
                                     'rescaled by sigma_loc*U^2/D^2'),
                z_definition=('z = (r - mu1*sigma_loc*U^2/D^2) / sigma1 '
                              'with sigma1 CALIBRATED; identical to the '
                              'standardized (r_std - mu)/ (lambda '
                              'sqrt(var))'),
                truth_variants=dict(
                    inj=('the field ACTUALLY INJECTED this step (the '
                         'NR_SGS branch\'s own `inj`; for sgs_brink = '
                         'Pi_jac + the Brinkman commutator) -- Sanaa\'s '
                         'Pi_true'),
                    jac=('the sub-grid Jacobian commutator ALONE, '
                         'Jbar(t) - j32(qbar(t)): the object the CNN/GP '
                         'were TRAINED on. Recorded alongside because on '
                         'this member |commut_brink| ~ 300 |Pi_jac|, so '
                         'the inj variant puts the Pi-hat slot far '
                         'outside the trained range.'),
                    available=list(GP_VARIANTS)),
                target_lowk_boxcut=gp_boxcut,
                target_lowk_boxcut_note=('training-parity cut applied to '
                                         'BOTH truth variants when the '
                                         'ckpt conf declares one '
                                         '(dataset_piff.lowk_box_keep, '
                                         'the training code path); 0 = '
                                         'no cut'),
                dealias_note=('L007: coarse-grid inputs carry the coarse '
                              'dealias from the solver itself; the '
                              'filtered fine-side legs inside the truth '
                              'variants are NOT dealiased again here'),
                registration=('PRE-step: state, Pi_CNN and both truth '
                              'variants are at t_n, the same convention '
                              'as Pi_arm. Map keys step<k>_* therefore '
                              'carry t_probe = t_{k-1} while the rig '
                              'snapshot of the same name is post-step.'),
                populations=dict(
                    GPVALID=('ClosureForcing.valid_t (RunData.valid) -- '
                             'the mask the CNN/GP were trained and masked '
                             'with; the GP is undefined outside it'),
                    RIGxGPVALID=('GPVALID AND the rig valid mask '
                                 '(chi<=0.5 & sponge<=1e-2)'),
                    n_px_GPVALID=int(gp_m_np.sum()),
                    n_px_RIGxGPVALID=int((gp_m_np & C.valid).sum()),
                    n_px_rig_valid_not_GPVALID=int(
                        (C.valid & ~gp_m_np).sum()),
                    not_evaluated_note=('rig-valid pixels outside GPVALID '
                                        'are NOT evaluated -- the GP has '
                                        'no prediction there')),
                units=('sigma, mu, Pi columns in SOLVER units; ratio, z '
                       'and coverage dimensionless'))
                if GP_PROBE else dict(enabled=False)),
            sgs_flags=dict(
                NR_SGS=SGS_MODE,
                NR_SGS_OUT=os.environ.get('NR_SGS_OUT', ''),
                NR_SGS_RUNDIR=os.environ.get('NR_SGS_RUNDIR', ''),
                NR_SGS_CKPT=os.environ.get('NR_SGS_CKPT', ''),
                NR_SGS_CLAMP=SGS_CLAMP,
                NR_SGS_KMIN_PHYS=_kmin_phys,
                NR_SGS_KTAPER_PHYS=_ktap_phys,
                NR_HOULI=int(os.environ.get('NR_HOULI', '0') or 0),
                NR_HOULI_ALPHA=_houli_a,
                NR_HOULI_POW=_houli_p,
                NR_HOULI_BRINK_ONLY=int(_brink_only),
                NR_DEALIAS_JAC=int(
                    os.environ.get('NR_DEALIAS_JAC', '0') or 0),
                NR_BANDLOG=int(bool(BANDLOG)),
                NR_TSHED_MEAN=int(
                    os.environ.get('NR_TSHED_MEAN', '0') or 0),
                NR_SNAP_EVERY=_snap_every,
                NR_GP_PROBE=int(bool(GP_PROBE)),
                NR_GP_EVERY=GP_EVERY,
                NR_GP_CKPT=os.environ.get('NR_GP_CKPT', ''),
                NR_GP_RUNDIR=os.environ.get('NR_GP_RUNDIR', ''),
                NR_FLUSH_EVERY=FLUSH_EVERY),
            houli_brink_only=(None if not _brink_only else dict(
                enabled=True, **C.brink_houli,
                applied=('rho(k) multiplies the BRINKMAN patch output '
                         '(patch_list[1], the gmask '
                         'brinkman_no_slip_penalty) inside '
                         'nr_common._source, on EVERY source() call, '
                         'BEFORE the coarse dealias'),
                never=('the coarse STATE, the Jacobian J32, the BC/sponge '
                       'patch (patch_list[0]), the injected closure, and '
                       'the fine twin are all UNFILTERED'),
                l007=('NOT an L007 exemption: the Brinkman term still '
                      'receives the coarse dealias with the rest of the '
                      'patch sum. This rolloff is an ADDITIONAL smoothing '
                      'on top of it.'),
                rationale=('512 study, this member t=45.09: source r.m.s. '
                           'Brinkman 277.1 vs U-adv 5.77, J32 4.40, '
                           'sponge 3.19; aliasing of chi*u (3.6% of RHS) '
                           'moves the solution more than the L007 '
                           'band-restoration (13.4%), and J32 is '
                           'grid-invariant to 2.2e-15. The contamination '
                           'is penalization content folding into the '
                           'resolved band, so the rolloff targets that '
                           'term alone rather than damping resolved '
                           'dynamics.'))),
            sgs_mode_note=('closure arm actually injected; see the NR_SGS'
                           ' branch table in nr_perfect_run.py'),
            code_sha=os.environ.get('NR_CODE_SHA', 'unset'),
            taper=dict(kind='Hann ramp from valid boundary', taper_D=0.3,
                       width_cells=M.taper_width_cells(D_ob, L_dom / N),
                       taper_w2=taper_w2,
                       note='apodized channels *_ap; E_from_Z is the '
                            'REPORTED E(k) (metric v4); sharp s_Ek is a '
                            'diagnostic channel only (17x Nyquist '
                            'inflation)'),
            probes_dropped=probes_dropped,
            review_notes=dict(
                # L014 fix 2026-08-07 (injection audit): see
                # Pi_convention.arm
                pi_arm_registration=('Pi_arm = the field INJECTED at the '
                                     'PRE-STEP time t_n (== p_n only for '
                                     'NR_SGS=exact/cert); all fields it '
                                     'is paired with (om_tru, psi_tru, '
                                     'states) are t_{n+1} -- one-dt skew, '
                                     'dt/T_shed ~ 8e-5, immaterial but '
                                     'differs from the rig pre-step '
                                     'parity convention. THIS RUN IS '
                                     'POST-FIX. Runs whose meta LACKS '
                                     'this clause predate 2026-08-06 '
                                     '~23:00 EDT and recorded the scheme '
                                     'residual p_n under the arm name: '
                                     'for any NR_SGS other than '
                                     'exact/cert their Pi_arm and every '
                                     'Pi-derived channel (s_Pi*, s_PiZ, '
                                     's_PiE, s_epsZ*) is a different '
                                     'physical object and is NOT '
                                     'comparable to a post-fix run '
                                     '(docs/INJECTION_AUDIT_2026-08-07'
                                     '.md).'),
                arm_s_PiZ=('both tags multiply by TRUTH omega/psi per the '
                           'S3/S4 spec (omega_bar*Pi); arm state == truth '
                           'state to ~1e-16 anyway'),
                err_rel_sampling=('err_rel sampled at stats cadence '
                                  '(every 100 steps, post-transient), not '
                                  'every step; every-step certification = '
                                  'order-5 short run at 1.79e-16'),
                solver_vintage=('deployed qg solver is the 3-arg _state '
                                'vintage (L012 pin asserts it); the '
                                'worktree external/qg-simple checkout is '
                                '4-arg and NOT what ran'),
                pi_truth_crosscheck=('recomputed Pi_truth == stored '
                                     'product pi_ff[166] to rel 3.8e-7 '
                                     '(f32 floor), L004 check '
                                     '2026-08-05')),
            naming_note=('single stats.npz, keys <arm|truth>_s_*; tandem '
                         'loader mapping: arm_s_* ~ old arm stats, '
                         'truth_s_* ~ old truth stats; forces are RAW '
                         'integrals I_u/I_v (multiply by penalty for the '
                         'Brinkman proxy)'),
            hashes={p: sha256_file(HERE / p) for p in
                    ('nr_common.py', 'jacobian32.py', 'refilter_specg.py',
                     'nr_perfect_run.py')})
        _atomic_text(out / 'meta.json', json.dumps(meta, indent=1))
        return meta

    for it in range(n_steps):
        t_n = t_start + it * dt
        # ---- fine step
        sync(); t0_ = time.perf_counter()
        # HYBRID: the explicit AB2 group takes its source at t_n, so the
        # fine Jacobian must be read BEFORE the fine step.
        Jbar_n = None
        RHSf_bar_n = None
        brinkf_bar_n = None
        bcf_bar_n = None
        jmutf_bar_n = None
        # per-iteration reset so the GP passenger can never read a STALE
        # Pi_jac from a previous step in a mode that does not compute one
        # (it is assigned before any use in the branch below)
        Pi_jac = None
        _brink_ver = (SGS_MODE == 'sgs_brink' and it < BRINK_VERIFY)
        if SGS_MODE == 'sgs_brink':
            # F1 clone. The patches are NOT independent: Operator.source
            # evaluates them IN ORDER on ONE state and the BC patch
            # mutates st.uh/vh before Brinkman reads them, so Brinkman
            # must be read after BC on the SAME clone or the split misses
            # by ~6% (measured, job 19819217). Dealias on the FINE grid,
            # filter ONCE, never re-dealias (L007).
            _stb = make_state_direct(st_f.qh.clone(), dt,
                                     solver_f.derivative, st_f.t)
            _p0f = solver_f.operator.patch_list[0](solver_f.operator, _stb)
            _p1f = solver_f.operator.patch_list[1](solver_f.operator, _stb)
            brinkf_bar_n = filt.from_spectral(
                solver_f.derivative.dealias(_p1f), output='spectral')
            if _brink_ver:
                bcf_bar_n = filt.from_spectral(
                    solver_f.derivative.dealias(_p0f), output='spectral')
                # jacobian_pq is LAST in patch_list, so inside source() it
                # sees the state AFTER the patches -- read it the same way
                jmutf_bar_n = filt.from_spectral(
                    solver_f.derivative.dealias(
                        jacobian_pq(solver_f.operator, _stb)),
                    output='spectral')
        if SGS_MODE not in ('exact', 'nosource'):
            # F2: st_f.uh is ROTATIONAL here -- step() ends with
            # update_uv(), and no source() has run on it this iteration.
            _Jf = jacobian_pq(solver_f.operator, st_f)
            _Jf = solver_f.derivative.dealias(_Jf)      # fine grid (L007)
            Jbar_n = filt.from_spectral(_Jf, output='spectral')
        if SGS_MODE in ('commut', 'nosgs', 'hybrid', 'nn') or _brink_ver:
            # F1: a CLONE -- obstacle.py reassigns state.uh/vh
            # non-idempotently, so the live fine state must never see an
            # extra source() call. source() = dealias_f(patches + J_fine).
            _stp = make_state_direct(st_f.qh.clone(), dt,
                                     solver_f.derivative, st_f.t)
            RHSf_bar_n = filt.from_spectral(
                solver_f.operator.source(_stp), output='spectral')
        qgmod.AB2 = ab_f
        solver_f.step(st_f)
        sync(); tm['fine'].append(time.perf_counter() - t0_)
        # ---- filter
        t0_ = time.perf_counter()
        T_next = filt.from_spectral(st_f.qh, output='spectral')
        sync(); tm['filter'].append(time.perf_counter() - t0_)
        # ---- closure (residual solve)
        t0_ = time.perf_counter()
        src_needed = (T_next * (1 - 0.5 * dt * Lv)
                      - st_c.qh * (1 + 0.5 * dt * Lv)) / dt
        pih['v'] = None
        S_n = base(st_c)
        if prev_W is None:
            p_n = src_needed - S_n
        else:
            p_n = (2.0 / 3.0) * (src_needed + 0.5 * prev_W) - S_n
        if SGS_MODE == 'exact':
            inj = p_n
        elif SGS_MODE == 'nosource':
            inj = None                            # same-rig no-closure
        else:
            Pi_jac = Jbar_n - C.j32(st_c.qh)
            commut = None if RHSf_bar_n is None else (RHSf_bar_n - S_n)
            p_nonjac_open = None if commut is None else (commut - Pi_jac)
            if SGS_MODE == 'cert':
                inj = (p_n - Pi_jac) + Pi_jac     # == p_n, arithmetic gate
            elif SGS_MODE == 'p_minus_sgs':
                inj = p_n - Pi_jac                # CLOSED LOOP (a)
            elif SGS_MODE == 'p_swap_nn':
                st_c.update_uv()                  # staleness guard (F2)
                _pnn = sgs_forcing(st_c)
                if sgs_lowcut is not None:
                    _pnn = _pnn * sgs_lowcut
                inj = (p_n - Pi_jac) + _pnn                # CLOSED (c)
            elif SGS_MODE == 'commut':
                inj = commut
            elif SGS_MODE == 'sgsonly':
                inj = Pi_jac                      # Sanaa experiment (b)
            elif SGS_MODE == 'sgsonly_chain':
                # CONTROL (Sanaa 2026-08-07): the LIVE sub-grid term
                # through the NN's conditioning, so the ONLY difference
                # from `sgsonly` is the chain. Pi_jac is re-anchored
                # every step from the live states -- nothing stored,
                # nothing interpolated (that is why this is not
                # ClosureForcing's true_closure mode).
                # Order matches nnonly: D2 valid-mask zeroing in
                # PHYSICAL space first, then the radial low-k cut.
                _pj = to_physical(Pi_jac)
                _pj = torch.where(sgs_forcing.valid_t[None], _pj,
                                  torch.zeros_like(_pj))
                _pjh = to_spectral(_pj)
                if sgs_lowcut is not None:
                    _pjh = _pjh * sgs_lowcut
                inj = _pjh
            elif SGS_MODE == 'nnonly':
                # exact counterpart of sgsonly: the MODEL's Pi alone, same
                # coarse solver, same rig, same live twin. sgsonly vs
                # nnonly differs in Pi_jac vs Pi_NN and nothing else.
                st_c.update_uv()                  # staleness guard
                _p = sgs_forcing(st_c)
                if sgs_lowcut is not None:
                    _p = _p * sgs_lowcut
                inj = _p
            elif SGS_MODE == 'sgs_brink':
                # TRUE Jacobian SGS + TRUE Brinkman commutator; the
                # BC/sponge commutator is deliberately WITHHELD (this arm
                # exists to decide which of the two makes the slab).
                _stbc = make_state_direct(st_c.qh.clone(), dt,
                                          solver_c.derivative, st_c.t)
                _p0c = solver_c.operator.patch_list[0](solver_c.operator,
                                                       _stbc)
                _p1c = solver_c.operator.patch_list[1](solver_c.operator,
                                                       _stbc)
                _brink_c = solver_c.derivative.dealias(_p1c)
                commut_brink = brinkf_bar_n - _brink_c
                inj = Pi_jac + commut_brink
                if _brink_ver:
                    _bc_c = solver_c.derivative.dealias(_p0c)
                    commut_bc = bcf_bar_n - _bc_c
                    _madv = ((C.U_of(float(st_c.t))
                              * (solver_c.derivative.dx * st_c.qh))
                             if C.with_U else 0.0 * st_c.qh)
                    _jord = jmutf_bar_n - Jbar_n
                    _res = p_nonjac_open - (commut_brink + commut_bc
                                            + _madv + _jord)
                    _mx = float(_res.abs().max())
                    _den = max(float(p_nonjac_open.abs().max()), 1e-300)
                    _rel = _mx / _den
                    if it == 0:
                        _q = lambda x: float(x.abs().pow(2).sum().sqrt())
                        print('[brink-budget] |RHSf_bar|=%.6e '
                              '|G d(BC_f)|=%.6e |G d(Brink_f)|=%.6e '
                              '|G d(J_after)|=%.6e |Jbar_pristine|=%.6e '
                              '|source_decomp_resid|=%.3e'
                              % (_q(RHSf_bar_n), _q(bcf_bar_n),
                                 _q(brinkf_bar_n), _q(jmutf_bar_n),
                                 _q(Jbar_n),
                                 _q(RHSf_bar_n - (bcf_bar_n + brinkf_bar_n
                                                  + jmutf_bar_n))),
                              flush=True)
                        print('[brink-budget] |p_nonjac|=%.6e '
                              '|commut_brink|=%.6e |commut_bc|=%.6e '
                              '|mean_adv|=%.6e |jac_order|=%.6e'
                              % (_q(p_nonjac_open), _q(commut_brink),
                                 _q(commut_bc), _q(_madv), _q(_jord)),
                              flush=True)
                    bver_max = max(bver_max, _rel)
                    if bw is not None:
                        _n = lambda x: float(x.abs().pow(2).sum().sqrt())
                        bw.writerow([it, '%.6f' % float(st_c.t),
                                     '%.6e' % _n(p_nonjac_open),
                                     '%.6e' % _n(commut_brink),
                                     '%.6e' % _n(commut_bc),
                                     '%.6e' % _n(_madv),
                                     '%.6e' % _n(_jord),
                                     '%.6e' % _mx, '%.6e' % _rel])
                        bcsv.flush()
                    assert _rel < 1e-9, (
                        'sgs_brink split is NOT exact at step '
                        f'{it}: rel residual {_rel:.3e} '
                        '(p_nonjac_open != commut_brink + commut_bc '
                        '+ U i kx omega)')
                    if it % 50 == 0 or it == BRINK_VERIFY - 1:
                        print(f'[brink-split] it={it} rel_resid={_rel:.3e} '
                              f'|p_nonjac|={_n(p_nonjac_open):.6e} '
                              f'|brink|={_n(commut_brink):.6e} '
                              f'|bc/sponge|={_n(commut_bc):.6e} '
                              f'|mean_adv|={_n(_madv):.6e} '
                              f'|jac_order|={_n(_jord):.6e}', flush=True)
            elif SGS_MODE == 'nosgs':
                inj = p_nonjac_open
            else:                                 # 'hybrid' / 'nn'
                st_c.update_uv()                  # staleness guard (F2)
                _pnn_raw = sgs_forcing(st_c)
                _pnn = (_pnn_raw if sgs_lowcut is None
                        else _pnn_raw * sgs_lowcut)
                inj = p_nonjac_open + _pnn
                if pinn_w is not None and it % STATS_EVERY == 0:
                    # population = the training valid mask, on the
                    # INJECTED field as much as on the losses (L001)
                    _nv = float(vmask_t.sum())
                    _e2 = (_pnn_raw.abs() ** 2) * w2_t
                    _et = float(_e2.sum())
                    _eb = (float((_e2 * (1.0 - sgs_lowcut)).sum())
                           if sgs_lowcut is not None else float('nan'))
                    _pi_i = to_physical(_pnn)[0] * vmask_t
                    _pi_r = to_physical(_pnn_raw)[0] * vmask_t
                    _om_a = to_physical(st_c.qh)[0] * vmask_t
                    pinn_w.writerow(
                        [it, '%.6f' % (t_start + (it + 1) * dt),
                         '%.6e' % (float((_pi_i ** 2).sum() / _nv) ** 0.5),
                         '%.6e' % (float((_pi_r ** 2).sum() / _nv) ** 0.5),
                         '%.6e' % (_eb / max(_et, 1e-300)),
                         '%.6e' % (float((_om_a ** 2).sum() / _nv) ** 0.5)])
                    pinn_csv.flush()
            if it % STATS_EVERY == 0:
                _npn = float(p_n.abs().pow(2).sum().sqrt())
                _has_c = commut is not None
                _nco = (float(commut.abs().pow(2).sum().sqrt())
                        if _has_c else None)
                _npj = float(Pi_jac.abs().pow(2).sum().sqrt())
                if _has_c:
                    _num = float((p_n.conj() * commut).real.sum())
                    _cc = _num / max(_npn * _nco, 1e-300)
                    _cs = f'|commut|={_nco:.6e} corr={_cc:+.6f}'
                else:
                    # 'n/a', never nan: a NaN on this line must mean a
                    # real numerical failure, not "this mode does not
                    # compute it" (L016a).
                    _cs = '|commut|=n/a corr=n/a'
                print(f'[split] it={it} |p_n|={_npn:.6e} '
                      f'{_cs} |Pi_jac|={_npj:.6e}', flush=True)
        pih['v'] = inj
        prev_W = S_n if inj is None else (S_n + inj)
        sync(); tm['closure'].append(time.perf_counter() - t0_)
        # ---- EVALUATE-ONLY GP passenger (never injected; see the
        # gp_probe_step docstring). Runs on the PRE-step coarse state, so
        # it must sit here: after `inj` exists, before solver_c.step. Its
        # cost is outside every reported timer.
        if GP_PROBE and (it % GP_EVERY == 0 or (it + 1) in snap_steps):
            (ens_probe_step if ENS_MODE else gp_probe_step)(
                it, t_n, inj, Pi_jac, (it + 1) in snap_steps)
        # ---- coarse step
        t0_ = time.perf_counter()
        qgmod.AB2 = ab_c
        solver_c.step(st_c)
        if houli is not None:
            st_c.qh = st_c.qh * houli       # coarse arm only
            st_c.update_uv()                # keep uh/vh/ph consistent
        sync(); tm['coarse'].append(time.perf_counter() - t0_)

        if BANDLOG:
            with torch.no_grad():
                bl_eps_f[bl_i] = _shell_eps(st_c.qh, T_next).cpu().numpy()
                bl_amp_f[bl_i] = _shell_amp(st_c.qh, T_next).cpu().numpy()
                bl_den[bl_i] = _shell_sum(T_next[0]).cpu().numpy()
                _av = to_spectral((to_physical(st_c.qh)[0] * valid_t)[None])
                _tv = to_spectral((to_physical(T_next)[0] * valid_t)[None])
                bl_eps_v[bl_i] = _shell_eps(_av, _tv).cpu().numpy()
            bl_t[bl_i] = t_start + (it + 1) * dt
            bl_step[bl_i] = it + 1
            bl_i += 1
            if bl_i % 500 == 0:
                _bandlog_save()

        t_np1 = t_start + (it + 1) * dt
        # ---- diagnostics
        t0_ = time.perf_counter()
        # R2 finiteness on the cheapest scalars, every step
        f_ok = bool(torch.isfinite(st_c.qh[0, 0, 0]).item()
                    and torch.isfinite(st_f.qh[0, 0, 0]).item())
        if it % 100 == 0:
            f_ok = f_ok and bool(torch.isfinite(st_c.qh).all().item()
                                 and torch.isfinite(st_f.qh).all().item())
        if not f_ok:
            print(f'[perfect] NON-FINITE at step {it} t={t_np1:.4f} -- '
                  f'dumping last-clean + poisoned (L018/R2)', flush=True)
            np.savez(out / 'nan_dump.npz',
                     last_clean_arm=last_clean[0],
                     last_clean_truth=last_clean[1],
                     poisoned_arm=to_physical(st_c.qh)[0].cpu().numpy(),
                     poisoned_truth=to_physical(T_next)[0].cpu().numpy(),
                     step=it, t=t_np1)
            _bandlog_save()
            fcsv.close()
            if gp_csv is not None:
                gp_csv.close()
            # keep whatever was accumulated up to the poisoned step,
            # stamped PARTIAL. Guarded: a writer failure here must not
            # mask the non-finite exit code.
            try:
                write_products(False, it + 1, t_np1)
            except Exception as _we:                      # noqa: BLE001
                print(f'[perfect] partial write FAILED after NaN: {_we}',
                      flush=True)
            sys.exit(3)
        # tandem-schema metric row (ASK-2); registration: BOTH fields at
        # t_{n+1} (post-step arm vs post-step filtered fine)
        if M.metric_due(it, STATS_EVERY) or it == n_steps - 1:
            mrow = M.metric_row(to_physical(st_c.qh)[0],
                                to_physical(T_next)[0], valid_t, bmasks)
            mrow.update(step=it + 1, t=t_np1)
            if mwriter is None:
                mcsv = open(out / 'progress.csv', 'w', newline='')
                mwriter = csv.DictWriter(mcsv,
                                         fieldnames=list(mrow.keys()))
                mwriter.writeheader()
            mwriter.writerow(mrow)
            mcsv.flush()
        # probes every PROBE_EVERY steps (TOTAL u; S14 stated)
        if it % PROBE_EVERY == 0:
            U_now = float(np.interp(t_np1, utab_t, utab_U))
            for tg, stx, qh_src in (('arm', st_c, st_c.qh),
                                    ('truth', None, T_next)):
                ph_, uh_, vh_ = puv(qh_src, solver_c.derivative)
                up = to_physical(uh_)[0][piy, pix] + U_now
                vp = to_physical(vh_)[0][piy, pix]
                op_ = to_physical(qh_src)[0][piy, pix]
                probe_dat[f'{tg}_u'][np_i] = up.cpu().numpy()
                probe_dat[f'{tg}_v'][np_i] = vp.cpu().numpy()
                probe_dat[f'{tg}_om'][np_i] = op_.cpu().numpy()
            probe_t[np_i] = t_np1
            np_i += 1
        # stats frames
        if it % STATS_EVERY == 0 and t_np1 >= t0_stats:
            U_now = float(np.interp(t_np1, utab_t, utab_U))
            # certification tracking (order-5 continuity over the long run)
            den = float(torch.abs(T_next).max())
            err_rel_series.append(
                float(torch.abs(st_c.qh - T_next).max()) / max(den, 1e-300))
            # Pi fields: arm = injected p_n; truth = a-priori commutator
            # the field actually injected this step, NOT p_n: for every
            # mode but 'exact' they differ, and p_n is dominated by a
            # (T-omega)/dt restoring term once the arm drifts.
            _inj_rec = pih['v']
            pi_arm = (torch.zeros_like(to_physical(p_n)[0])
                      if _inj_rec is None else to_physical(_inj_rec)[0])
            # fine rotational Jacobian, fine-dealiased, filtered (product
            # convention); st_f.uh is mean-free at loop bottom (update_uv)
            Jf = jacobian_pq(solver_f.operator, st_f)
            Jf = solver_f.derivative.dealias(Jf)
            Jf_bar = filt.from_spectral(Jf, output='spectral')
            Jc_sp = C.j32(T_next)
            pi_tru = to_physical(Jf_bar - Jc_sp)[0]
            om_tru_sp = T_next
            om_tru = to_physical(om_tru_sp)[0]
            ph_t, uh_t, vh_t = puv(om_tru_sp, solver_c.derivative)
            psi_tru = to_physical(ph_t)[0]
            for tg, qh_s, pi_ in (('arm', st_c.qh, pi_arm),
                                  ('truth', om_tru_sp, pi_tru)):
                ph_, uh_, vh_ = puv(qh_s, solver_c.derivative)
                om_ = to_physical(qh_s)[0]
                u_ = to_physical(uh_)[0]
                v_ = to_physical(vh_)[0]
                ps_ = to_physical(ph_)[0]
                A[f'{tg}_s_om'] += om_
                A[f'{tg}_s_om2'] += om_ ** 2
                A[f'{tg}_s_u'] += u_
                A[f'{tg}_s_u2'] += u_ ** 2
                A[f'{tg}_s_v'] += v_
                A[f'{tg}_s_v2'] += v_ ** 2
                A[f'{tg}_s_uv'] += u_ * v_
                A[f'{tg}_s_Pi'] += pi_
                A[f'{tg}_s_Pi2'] += pi_ ** 2
                A[f'{tg}_s_Pi_pos'] += pi_.clamp(min=0)
                A[f'{tg}_s_Pi_neg'] += pi_.clamp(max=0)
                A[f'{tg}_s_PiZ'] += om_tru * pi_
                A[f'{tg}_s_PiE'] += -psi_tru * pi_
                # ASK-1 (A2 backscatter row): sign split of the enstrophy
                # transfer DENSITY eps = -omega*Pi, pixelwise BEFORE
                # averaging ([KPC24] eps^-_SGS convention) -- NOT the
                # same as the Pi sign split wherever omega changes sign
                A[f'{tg}_s_epsZ_pos'] += torch.clamp(-om_ * pi_, min=0)
                A[f'{tg}_s_epsZ_neg'] += torch.clamp(-om_ * pi_, max=0)
                omh_m = torch.fft.rfft2(om_ * vmask_t, norm='forward')
                psh_m = torch.fft.rfft2(ps_ * vmask_t, norm='forward')
                pih_m = torch.fft.rfft2(pi_ * vmask_t, norm='forward')
                A[f'{tg}_s_Zk'] += shellsum(omh_m.abs() ** 2)
                # E(k) on ROTATIONAL velocity (M4 convention: U_inf DC
                # excluded), valid-zeroed like all spectra here. SHARP
                # channel = diagnostic only (17x Nyquist inflation);
                # E_from_Z is the reported spectrum (metric v4 ruling)
                A[f'{tg}_s_Ek'] += shellsum(
                    torch.fft.rfft2(u_ * vmask_t, norm='forward').abs() ** 2
                    + torch.fft.rfft2(v_ * vmask_t, norm='forward')
                    .abs() ** 2)
                A[f'{tg}_s_TZ'] += shellsum(
                    torch.real(torch.conj(omh_m) * pih_m))
                A[f'{tg}_s_TE'] += shellsum(
                    -torch.real(torch.conj(psh_m) * pih_m))
                # apodized companions (Hann-tapered window; the only
                # channel that cannot be recovered post hoc)
                omh_a = torch.fft.rfft2(om_ * tap, norm='forward')
                psh_a = torch.fft.rfft2(ps_ * tap, norm='forward')
                pih_a = torch.fft.rfft2(pi_ * tap, norm='forward')
                A[f'{tg}_s_Zk_ap'] += shellsum(omh_a.abs() ** 2)
                A[f'{tg}_s_Ek_ap'] += shellsum(
                    torch.fft.rfft2(u_ * tap, norm='forward').abs() ** 2
                    + torch.fft.rfft2(v_ * tap, norm='forward').abs() ** 2)
                A[f'{tg}_s_TZ_ap'] += shellsum(
                    torch.real(torch.conj(omh_a) * pih_a))
                A[f'{tg}_s_TE_ap'] += shellsum(
                    -torch.real(torch.conj(psh_a) * pih_a))
            A['s_Jf_bar'] += to_physical(Jf_bar)[0]
            A['s_Jc'] += to_physical(Jc_sp)[0]
            # joint histogram + subsample
            pt = pi_tru.cpu().numpy().ravel()
            pa = pi_arm.cpu().numpy().ravel()
            vsel = C.valid.ravel()
            ovf = (np.abs(pt) > 10.0) | (np.abs(pa) > 10.0)
            hfull, _, _ = np.histogram2d(pt[vsel], pa[vsel], bins=[edges,
                                                                   edges])
            JH[0] += hfull
            JH_overflow[0] += float((ovf & vsel).sum())
            JH_total[0] += float(vsel.sum())
            for rgi in (0, 1, 2):
                rsel = vsel & (region_map.ravel() == rgi)
                h, _, _ = np.histogram2d(pt[rsel], pa[rsel],
                                         bins=[edges, edges])
                JH[1 + rgi] += h
                JH_overflow[1 + rgi] += float((ovf & rsel).sum())
                JH_total[1 + rgi] += float(rsel.sum())
            if n_stats % HIST_SUB_EVERY == 0:
                sub_pairs.append(np.stack(
                    [np.full(len(sub_idx), t_np1, np.float32),
                     pt[sub_idx].astype(np.float32),
                     pa[sub_idx].astype(np.float32)]))
            # forces (raw integrals, S26)
            st_f.update_uv()
            uf = to_physical(st_f.uh)[0] + U_now
            vf = to_physical(st_f.vh)[0]
            uc = to_physical(st_c.uh)[0] + U_now
            vc = to_physical(st_c.vh)[0]
            fw.writerow([t_np1, U_now,
                         float((chi_f * uf).sum() * dA_f),
                         float((chi_f * vf).sum() * dA_f),
                         float((chi_c * uc).sum() * dA_c),
                         float((chi_c * vc).sum() * dA_c)])
            fcsv.flush()
            stat_times.append(t_np1)
            U_series.append(U_now)
            n_stats += 1
            last_clean = (to_physical(st_c.qh)[0].cpu().numpy()
                          .astype(np.float32),
                          om_tru.cpu().numpy().astype(np.float32))
            if n_stats % 200 == 1:
                print(f'[perfect] t={t_np1:.2f} stats#{n_stats} '
                      f'err_rel={err_rel_series[-1]:.2e} '
                      f'({time.time()-t_wall:.0f}s)', flush=True)
        # snapshots (S15/S16)
        if (it + 1) in snap_steps:
            ph_t2, uh_t2, vh_t2 = puv(st_c.qh, solver_c.derivative)
            snaps[f'step{it+1}'] = dict(
                t=t_np1, step=it + 1,
                omega_arm=to_physical(st_c.qh)[0].cpu().numpy()
                .astype(np.float32),
                omega_truth=to_physical(T_next)[0].cpu().numpy()
                .astype(np.float32),
                Pi=((torch.zeros_like(to_physical(p_n)[0])
                     if pih['v'] is None else to_physical(pih['v'])[0])
                    .cpu().numpy().astype(np.float32)),
                u=to_physical(uh_t2)[0].cpu().numpy().astype(np.float32),
                v=to_physical(vh_t2)[0].cpu().numpy().astype(np.float32),
                psi=to_physical(ph_t2)[0].cpu().numpy().astype(np.float32))
            if _snap_every > 0 and len(snaps) % 20 == 0:
                # same serialiser as the final write; stamped PARTIAL
                _atomic_savez(out / 'snapshots.npz',
                              **_snap_arrays(False, it + 1, t_np1))
                if GP_PROBE:
                    _atomic_savez(out / ('ens_probe.npz' if ENS_MODE
                                         else 'gp_probe.npz'),
                                  **_gp_arrays(False, it + 1, t_np1))
        tm['diag'].append(time.perf_counter() - t0_)
        # ---- periodic partial flush of the end-of-loop products, through
        # the SAME writer the final write uses (read-only on every
        # accumulator). Placed after the diag timer stops so it cannot
        # contaminate any reported per-step cost.
        if FLUSH_EVERY > 0 and (it + 1) % FLUSH_EVERY == 0:
            _t0f = time.perf_counter()
            fcsv.flush()
            if mcsv is not None:
                mcsv.flush()
            write_products(False, it + 1, t_np1)
            flush_wall_s += time.perf_counter() - _t0f
            n_flush += 1
            print(f'[flush] PARTIAL products written at step {it + 1} '
                  f't={t_np1:.4f} (complete=false, {n_stats} stats '
                  f'frames so far) in {time.perf_counter() - _t0f:.2f}s',
                  flush=True)

    fcsv.close()
    if mcsv is not None:
        mcsv.close()
    if gp_csv is not None:
        gp_csv.close()
    # ---- write products: the FINAL call of the same writer the
    # periodic flush uses. complete=true is set exactly here.
    write_products(True, n_steps, t_start + n_steps * dt)
    _bandlog_save()
    e = np.array(err_rel_series)
    print(f'[perfect] DONE: {n_stats} stats frames, err_rel median '
          f'{np.median(e):.2e} max {e.max():.2e}, wall '
          f'{time.time()-t_wall:.0f}s -> {out}', flush=True)
    print(f'[perfect] partial flushes: {n_flush} '
          f'(every {FLUSH_EVERY} steps, {flush_wall_s:.1f}s total); '
          f'gp probe: {gp_n_probes} evaluations, {gp_wall_s:.1f}s total, '
          f'{len(gp_maps)} map captures', flush=True)
    if SGS_MODE in ('exact', 'cert'):
        # ONLY these two claim to reproduce filtered truth. Every other
        # mode is a deliberate corruption and drifts BY DESIGN, so
        # asserting truth-tracking on them fires on a healthy run after
        # all output is written (observed on ol_none3P, ol_sgsonly,
        # bl_nosgs, bl_sgs, kc125, kc4, sgs20_fpc).
        assert e.max() < 1e-9, ('perfect run drifted off filtered truth: '
                                f'{e.max():.3e}')
    else:
        print(f'[perfect] mode={SGS_MODE}: err_rel median '
              f'{float(np.median(e)):.3e} max {float(e.max()):.3e} '
              f'(drift EXPECTED; no truth-tracking assert applies)',
              flush=True)


if __name__ == '__main__':
    main()
