"""nr_common.py -- shared construction for the noreflection 256^2 rollout
certification campaign (Sanaa order 2026-08-05, rollout-verification agent).

THE ONE PLACE the coarse rollout solver is built. Convention (ruled):
  source = dealias(BC + Brinkman) + J32(qh) - U(t)*ikx*qh
           `------ L007 coarse dealias ----'  `-- Jacobian-only no-mask --'
* Brinkman chi := the STORED chi_obs_bar (G[chi_fine], gmask convention).
* J32 = 3/2-padded divergence-form Jacobian (jacobian32.py, certified).
* The -U(t)*ikx*qh term is the MEAN-FLOW advection RESTORED 2026-08-05:
  the solver's own jacobian_pq carries U through the BC-pinned state.uh
  ((Jpq_pinned - Jpq_rot) == -U*ikx*qh, rel 2.7e-15, probe_meanflow.py on
  ORCD), while J32 derives velocity from psi alone -- the original jac32
  surgery therefore DROPPED U-advection (|U-term| ~ 1.6x |J_rot| on the
  t=45 state). The restored term is spectrally diagonal (no aliasing) and
  belongs to the Jacobian => applied UNMASKED per the Jacobian-only
  no-mask ruling. U(t) linear-interpolated from the member's inlet table
  (rig convention 'linear-in-t'); == inlet_velocity for const members.
* Valid population (L001): chi_obs_bar < 0.5, chi_sponge_bar < 1e-2,
  x >= xc - 1.5 D, geometry (xc, D) derived from the chi field itself
  (axis-1 = x, verified against the sponge column profile 2026-08-05).
Everything f64; states asserted complex128.
"""
import hashlib
import sys
import zipfile
from pathlib import Path

import os
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def sha256_file(p, blocks=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(blocks), b''):
            h.update(ch)
    return h.hexdigest()


def npz_frame(npz_path, member_name, idx):
    """Read ONE frame of a (T, Ny, Nx) f32/f64 array stored UNCOMPRESSED
    inside an .npz, without loading the whole member (zip-seek pattern).
    Returns (frame_f64, shape, dtype)."""
    with zipfile.ZipFile(npz_path) as z:
        # ZIP_STORED members seek in O(1); DEFLATE members seek by
        # decompressing forward (ZipExtFile.seek, py>=3.7) -- still reads
        # only up to the target frame, never the whole array
        with z.open(member_name) as f:
            version = np.lib.format.read_magic(f)
            shape, forder, dtype = np.lib.format._read_array_header(f, version)
            assert not forder and len(shape) >= 3
            fr_elems = int(np.prod(shape[-2:]))
            itype = np.dtype(dtype)
            f.seek(f.tell() + idx * fr_elems * itype.itemsize)
            buf = f.read(fr_elems * itype.itemsize)
    fr = np.frombuffer(buf, dtype=itype).reshape(shape[-2:])
    return fr.astype(np.float64), shape, itype


def load_inlet_table(member):
    zt = np.load(Path(member) / 'U_of_t.npz', allow_pickle=False)
    return (np.asarray(zt['t'], dtype=np.float64),
            np.asarray(zt['U'], dtype=np.float64))


def mean_shed_period(t_tab, U_tab, D, t0, t1, St=0.21):
    r"""\bar{T}_shed -- THE shedding-period unit for MODULATED members.

    Sanaa ruling 2026-08-07: a member whose inflow varies has no single
    instantaneous shedding period, so every rig uses ONE AVERAGED value,
    written \bar{T}_{shed} on every axis, and both hosts use the SAME one.

    DEFINITION (stated because it is a choice):
        \bar{T}_shed = (1/(t1-t0)) * \int_{t0}^{t1} D / (St*U(t)) dt
    i.e. the time-average of the INSTANTANEOUS shedding period, not
    D/(St*<U>).  The two differ because 1/U is convex (Jensen): the
    period-average is the larger of the two, and it is the one that makes
    "how many sheds fit in this window" come out right, which is what the
    axis t/\bar{T}_shed is for.

    WINDOW.  Callers pass [t0, t1] = [t_start, last stored frame of the
    member's own product].  That window is NON-CIRCULAR -- the executed
    horizon t_end = t_start + P*\bar{T}_shed depends on \bar{T}_shed, so
    averaging over it would need a fixed point, and the two rigs choose P
    by different routes (nr_ref_run reduces against the record,
    nr_perfect_run takes PER) and would then disagree again.  Averaging
    over the RECORD window depends only on (member, t_start), so both
    rigs get bit-identical numbers from the member's own files with no
    value copied between hosts.

    U(t) comes from the member's own inlet table (the same one the solver
    integrates), so this is exact to the table's own resolution.
    """
    t_tab = np.asarray(t_tab, dtype=np.float64)
    U_tab = np.asarray(U_tab, dtype=np.float64)
    t0, t1 = float(t0), float(t1)
    assert t1 > t0, f'empty averaging window [{t0}, {t1}]'
    m = (t_tab > t0) & (t_tab < t1)
    tt = np.concatenate(([t0], t_tab[m], [t1]))
    uu = np.concatenate(([np.interp(t0, t_tab, U_tab)], U_tab[m],
                         [np.interp(t1, t_tab, U_tab)]))
    assert np.all(uu > 0), 'inlet table has a non-positive U'
    Ti = D / (St * uu)
    trapz = getattr(np, 'trapezoid', None) or np.trapz      # L021 (numpy 2)
    return float(trapz(Ti, tt) / (t1 - t0))


def valid_mask_from_chi(chi_obs, chi_sp, L):
    """Valid population (L001) for the NORE FLECTION system: obstacle
    exterior (chi<=0.5) AND outside the sponge (chi_sp<=1e-2). NO upstream
    cut -- production ruling (Sanaa 2026-08-05) recorded in
    refilter_specg.build_valid_mask: noreflection members have no
    reflection issue, reflection-era steps skipped. Equality against the
    production function is asserted at build (cross-module, L008).
    Geometry (xc, D) still derived from chi for reporting."""
    N = chi_obs.shape[-1]
    yy, xx = np.mgrid[0:chi_obs.shape[0], 0:N]
    ob = chi_obs > 0.5
    dxg = float(L) / N
    xc = float(xx[ob].mean()) * dxg
    D = 2.0 * np.sqrt(ob.sum() * dxg * dxg / np.pi)
    valid = (chi_obs <= 0.5) & (chi_sp <= 1e-2)
    from refilter_specg import build_valid_mask
    assert np.array_equal(valid, build_valid_mask(chi_obs, chi_sp)), \
        'nr_common valid mask != production build_valid_mask'
    return valid, xc, D


class CoarseRollout:
    """The certified coarse rollout construction (one instance per run)."""

    def __init__(self, member, product='DNS_LES_s8_specg_jac32_dl15.npz',
                 device='cpu', with_U=True, N=256, dt_divisor=1,
                 dealias_jac=None):
        """dt_divisor D (default 1 = bit-identical legacy path).

        WHY IT ALSO SCALES penalty AND sponge (rollout agent 2026-08-06,
        verified against the deployed solver source, not assumed):
        both stiff explicit relaxation terms are parameterised in PER-STEP
        units, not in physical rate units --
            bc.Sponge.vorticity_sponge:      _eta = sponge * state.dt
            obstacle.brinkman_no_slip_penalty: eta = penalty * op.dt
        so each contributes a per-step damping factor ramp/(sponge) and
        chi/(penalty) whose product with dt is 1/sponge and 1/penalty --
        INDEPENDENT OF dt. Halving dt alone therefore does NOT improve the
        explicit stability margin at all: it doubles sigma_max and leaves
        sigma_max*dt exactly where it was. (Cape: 1/1.025 = 0.976. FPC:
        1/1.25 = 0.800. Both match the values the rig prints.)
        Dividing dt by D **and** multiplying penalty and sponge by D keeps
        the PHYSICAL rates 1/(penalty*dt) and 1/(sponge*dt) invariant while
        halving the per-step factor to 1/(D*penalty) -- the operator the
        coarse run integrates is unchanged, only its time discretisation is
        refined. That is the convention-preserving fix.
        """
        member = Path(member)
        self.member = member
        self.product = product
        torch.set_default_dtype(torch.float64)
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(member / 'config.yaml')
        try:
            tbl = cfg.qg.bc.get('inlet_table', None)
        except Exception:
            tbl = None
        if tbl is not None and not Path(str(tbl)).exists():
            cfg.qg.bc.inlet_table = str(member / 'U_of_t.npz')
        cfg.qg.grid.device = device
        cfg.qg.grid.Nx = cfg.qg.grid.Ny = N
        self.dt_divisor = int(dt_divisor)
        assert self.dt_divisor >= 1 and float(dt_divisor) == self.dt_divisor,             f'dt_divisor must be a positive integer, got {dt_divisor}'
        if self.dt_divisor != 1:
            D = self.dt_divisor
            for _k in ('qg.time.dt', 'qg.integrator.dt', 'qg.solver.dt',
                       'qg.dt'):
                _v = OmegaConf.select(cfg, _k, default=None)
                if _v is not None:
                    OmegaConf.update(cfg, _k, float(_v) / D)
            _pen = OmegaConf.select(cfg, 'qg.pde.penalty', default=None)
            _spg = OmegaConf.select(cfg, 'qg.bc.sponge', default=None)
            if _pen is not None:
                OmegaConf.update(cfg, 'qg.pde.penalty', float(_pen) * D)
            if _spg is not None:
                OmegaConf.update(cfg, 'qg.bc.sponge', float(_spg) * D)
            # the solver hard-refuses an inlet table whose spacing != the
            # solver dt ("no runtime interpolation by design", bc.py
            # _table_velocity). Refine the table onto the divided grid.
            # For the CONST members in scope U is constant, so this is
            # EXACT; for a modulated member it is linear-in-t, which is
            # already this rig's stated U convention (nr_common.U_of uses
            # np.interp on the same table).
            _tb = OmegaConf.select(cfg, 'qg.bc.inlet_table', default=None)
            if _tb is not None:
                _tp = Path(str(_tb))
                if not _tp.exists():
                    _tp = Path(member) / 'U_of_t.npz'
                _z = np.load(_tp, allow_pickle=False)
                _t0 = np.asarray(_z['t'], dtype=np.float64)
                _dt_old = float(_t0[1] - _t0[0])
                _tn = np.arange(len(_t0) * D - (D - 1)) * (_dt_old / D) + _t0[0]
                _out = {'t': _tn}
                for _k in _z.files:
                    if _k == 't':
                        continue
                    _raw = _z[_k]
                    # cape-family inlet tables carry a JSON metadata
                    # STRING (key 'meta'); it is not a time series and
                    # must be carried through verbatim. Casting it to
                    # float64 raised ValueError and killed every cape
                    # dt-divisor run (2026-08-06).
                    if _raw.dtype.kind in ('U', 'S', 'O'):
                        _out[_k] = _raw
                        continue
                    _v = np.asarray(_raw, dtype=np.float64)
                    _out[_k] = (np.interp(_tn, _t0, _v) if _v.shape == _t0.shape
                                else _v)
                _new = Path(member) / f'U_of_t_dtdiv{D}.npz'
                np.savez(_new, **_out)
                OmegaConf.update(cfg, 'qg.bc.inlet_table', str(_new))
                _umax = float(np.abs(np.asarray(_out['U'])
                                     - np.interp(_tn, _t0,
                                                 np.asarray(_z['U'],
                                                            np.float64))).max())
                print(f'[nr_common] inlet table refined to dt/{D} '
                      f'({len(_t0)} -> {len(_tn)} nodes) -> {_new.name}; '
                      f'const-member exactness check max|U_new - '
                      f'interp| = {_umax:.3e}', flush=True)
            print(f'[nr_common] dt_divisor={D}: dt/{D}; penalty '
                  f'{_pen}->{None if _pen is None else float(_pen) * D}, '
                  f'sponge {_spg}->'
                  f'{None if _spg is None else float(_spg) * D} '
                  f'(physical rates 1/(penalty*dt), 1/(sponge*dt) UNCHANGED; '
                  f'per-step explicit factors 1/penalty, 1/sponge -> '
                  f'{None if _pen is None else 1.0 / (float(_pen) * D):.4f}, '
                  f'{None if _spg is None else 1.0 / (float(_spg) * D):.4f} '
                  f'-- dt alone would NOT move these, see docstring)',
                  flush=True)
        from qg.solver.qg import QG
        import qg.solver.qg as qgmod
        from qg.solver.opt.basis import to_physical, to_spectral
        from qg.solver.opt.operator.obstacle import (
            brinkman_no_slip_penalty as _bnp)
        from qg.solver.opt.operator.jacobian import jacobian_pq
        self.qgmod = qgmod
        self.to_physical, self.to_spectral = to_physical, to_spectral
        self.jacobian_pq = jacobian_pq
        self.cfg = cfg
        solver = QG(cfg.qg)
        _ = solver.init()          # compiles param.bc + flow tables
        self.solver = solver
        self.dev = device
        self.N = N
        dt = None
        for key in ('qg.time.dt', 'qg.integrator.dt', 'qg.solver.dt',
                    'qg.dt'):
            v = OmegaConf.select(cfg, key, default=None)
            if v is not None:
                dt = float(v)
                break
        assert dt is not None, 'dt key not found in config'
        self.dt = dt

        z = np.load(member / product)
        self.z = z
        self.om_bar = z['omega_bar'][0]          # (T, N, N) f32 on disk
        self.times = np.asarray(z['times'], dtype=np.float64)
        chi_obs = np.squeeze(np.asarray(z['chi_obs_bar'], np.float64))
        chi_sp = np.squeeze(np.asarray(z['chi_sponge_bar'], np.float64))
        self.chi_obs, self.chi_sp = chi_obs, chi_sp
        assert self.om_bar.shape[-1] == N and chi_obs.shape == (N, N)

        # gmask Brinkman surgery (stored target-consistent chi)
        assert np.isfinite(chi_obs).all() and chi_obs.max() > 0.5
        chi_t = torch.from_numpy(chi_obs)[None].to(device, solver.grid.ftype)
        vel0 = torch.zeros(2, device=device, dtype=solver.grid.ftype)
        pl = solver.operator.patch_list
        assert len(pl) == 3, f'unexpected patch_list len {len(pl)}'
        assert pl[-1] is jacobian_pq, 'last patch is not jacobian_pq'
        from omegaconf import OmegaConf as _OC
        assert _OC.select(cfg, 'qg.forcing', default=None) is None and \
            float(_OC.select(cfg, 'qg.pde.penalty', default=0.0)) > 0
        pl[1] = lambda op, st: _bnp(op, st, chi_t, vel0)

        # jac32 + restored mean-flow advection
        from jacobian32 import Jacobian32
        self.j32 = Jacobian32(N, device, solver.grid.ftype,
                              solver.derivative.inv_laplacian,
                              float(solver.grid.Lx), float(solver.grid.Ly))
        self.t_tab, self.U_tab = load_inlet_table(member)
        self.with_U = bool(with_U)
        op = solver.operator
        ikx = solver.derivative.dx          # 1j*kx, physical, f64

        def _U_of(t):
            return float(np.interp(float(t), self.t_tab, self.U_tab))
        self.U_of = _U_of

        # DIAGNOSTIC (2026-08-06): optionally dealias the J32 output with
        # the solver's own coarse mask. Default OFF = the ruled jac32
        # no-mask convention, bit-identical to before. Enabled by env
        # NR_DEALIAS_JAC=1 as the controlled test of whether the blowup
        # is the un-dealiased Jacobian retaining high-k energy (cape
        # diverges at ~1.5/t with NO model and with the EXACT target
        # alike, so it is a scheme property, not a closure failure).
        # kwarg wins when given, else the env var (coordinator's hook);
        # ONE mechanism, in the one place the coarse source is built.
        self.dealias_jac = (bool(dealias_jac) if dealias_jac is not None
                            else bool(int(os.environ.get(
                                'NR_DEALIAS_JAC', '0'))))

        # ---- NR_HOULI_BRINK_ONLY (Sanaa 2026-08-07) ---------------------
        # Hou-Li rolloff applied to the BRINKMAN PENALIZATION SOURCE ONLY,
        # before it enters the RHS. NOT the state, NOT the Jacobian, NOT the
        # sponge/BC patch, NOT the injected closure.
        #
        # WHY (512 study, this member, t=45.09): full-frame source r.m.s. is
        # Brinkman 277.1 vs U-advection 5.77, J32 4.40, sponge 3.19 -- the
        # penalization dominates the RHS ~60x. The measured harm is ALIASING
        # of chi*u (3.6% of the RHS) folding penalization content DOWN into
        # the resolved band, which moves the solution more than the L007
        # band-restoration (13.4%); and J32 is grid-invariant to 2.2e-15, so
        # the Jacobian is not the source. Rolling off the penalization term
        # alone attacks that without damping the resolved dynamics the way a
        # STATE filter does.
        #
        # THIS IS IN ADDITION TO THE COARSE DEALIAS, NOT INSTEAD OF IT. The
        # Brinkman term still goes through solver.derivative.dealias with the
        # rest of the patch sum below -- L007 still binds. This is an extra
        # smoothing on top and must never be read as an L007 exemption.
        self.brink_rho = None
        self.brink_only = bool(int(os.environ.get('NR_HOULI_BRINK_ONLY', '0')
                                   or 0))
        self._brink_print = False
        if self.brink_only:
            assert not int(os.environ.get('NR_HOULI', '0') or 0), (
                'NR_HOULI (state filter) and NR_HOULI_BRINK_ONLY (source '
                'filter) are DIFFERENT experiments and are mutually '
                'exclusive -- set exactly one')
            _a = float(os.environ.get('NR_HOULI_ALPHA', '36') or 36)
            _p = float(os.environ.get('NR_HOULI_POW', '36') or 36)
            _iy = np.fft.fftfreq(N) * N
            _ix = np.fft.rfftfreq(N) * N
            _km = np.sqrt(_iy[:, None] ** 2 + _ix[None, :] ** 2)
            _kmax = float(N // 2)                 # coarse Nyquist INDEX
            _r = np.exp(-_a * (np.minimum(_km / _kmax, 1.0) ** _p))
            self.brink_rho = torch.from_numpy(_r).to(device)
            self.brink_houli = {'alpha': _a, 'p': _p, 'k_max_index': _kmax,
                                'rho_at': {f'{f:.2f}Nyq':
                                           float(np.exp(-_a * (f ** _p)))
                                           for f in (0.78, 0.85, 0.94, 1.0)}}
            print(f'[houli-brink] rho(k)=exp(-{_a:g}(k/{_kmax:g})^{_p:g}) on '
                  f'the BRINKMAN PATCH OUTPUT ONLY, every source() call, '
                  f'BEFORE the coarse dealias (L007 still applies to it); '
                  f'state NOT filtered, Jacobian NOT filtered, sponge/BC NOT '
                  f'filtered, injected closure NOT filtered | rho at '
                  f'0.78/0.85/0.94/1.00 Nyq = '
                  + '/'.join(f"{self.brink_houli['rho_at'][k]:.4g}"
                             for k in ('0.78Nyq', '0.85Nyq', '0.94Nyq',
                                       '1.00Nyq')), flush=True)

        def _source(st):
            if self.brink_rho is None:
                # UNCHANGED legacy path, byte-identical to every prior run
                s = sum(f(op, st) for f in op.patch_list[:-1])
            else:
                # Patches are NOT independent: Operator.source evaluates them
                # IN ORDER on ONE state and the BC patch mutates st.uh/vh
                # before Brinkman reads them (measured ~6% if reordered), so
                # patch 0 is evaluated FIRST and patch 1 on the same state.
                _p0 = op.patch_list[0](op, st)          # BC + sponge
                _p1 = op.patch_list[1](op, st)          # Brinkman (gmask)
                _p1f = _p1 * self.brink_rho
                if not self._brink_print:
                    self._brink_print = True
                    _n = lambda x: float(x.abs().pow(2).sum().sqrt())
                    print(f'[houli-brink] TARGETING CHECK at first source() '
                          f'call: |bc+sponge|={_n(_p0):.6e} (UNTOUCHED) '
                          f'|brinkman_raw|={_n(_p1):.6e} -> '
                          f'|brinkman_rolled|={_n(_p1f):.6e} '
                          f'(ratio {_n(_p1f) / max(_n(_p1), 1e-300):.6f}) '
                          f'|J32|={_n(self.j32(st.qh)):.6e} (UNTOUCHED) '
                          f'|U-adv|={_n(_U_of(st.t) * (ikx * st.qh)):.6e} '
                          f'(UNTOUCHED)', flush=True)
                s = _p0 + _p1f
            _j = self.j32(st.qh)
            if self.dealias_jac:
                _j = solver.derivative.dealias(_j)
            out = solver.derivative.dealias(s) + _j
            if self.with_U:
                out = out - _U_of(st.t) * (ikx * st.qh)
            return out
        self._base_source = _source
        solver.operator.source = _source
        print(f'[nr_common] source = dealias(BC+Brinkman) + J32'
              f'{"(DEALIASED-diag)" if self.dealias_jac else "(unmasked)"}'
              f'{" - U(t)*ikx*qh (mean-adv RESTORED)" if with_U else ""}; '
              f'chi := stored G[chi_fine] (gmask); dt={dt:g} N={N}',
              flush=True)

        self.valid, self.xc, self.D = valid_mask_from_chi(
            chi_obs, chi_sp, float(solver.grid.Lx))
        self.valid_t = torch.from_numpy(self.valid).to(device)
        print(f'[nr_common] valid px {int(self.valid.sum())} / {N*N} '
              f'(chi<=0.5 & sponge<=1e-2, NO upstream cut -- production '
              f'noreflection ruling; xc={self.xc:.3f} D={self.D:.3f})',
              flush=True)

    def frame_index(self, t0):
        return int(np.argmin(np.abs(self.times - t0)))

    def make_state(self, om2d_f64, t):
        qh0 = self.to_spectral(
            torch.from_numpy(np.ascontiguousarray(om2d_f64))[None]
            .to(self.dev))
        st = make_state_direct(qh0, self.dt, self.solver.derivative, t)
        return st

    def metric_pair(self, a2d, b2d):
        """corr and rel-L2 over the valid population (arrays (N,N) f64)."""
        av = a2d[self.valid]
        bv = b2d[self.valid]
        na, nb = np.linalg.norm(av), np.linalg.norm(bv)
        corr = float((av * bv).sum() / max(na * nb, 1e-300))
        rel = float(np.linalg.norm(av - bv) / max(nb, 1e-300))
        return corr, rel


def perturb_omega(om2d, eps, seed, pop_mask):
    """Sanaa seeding convention 2026-08-05: om + eps*rms*WHITE noise,
    full-field Gaussian, rms over the stated valid population; the caller
    re-derives u, v, psi via state.update_uv() (never hand-built)."""
    rng = np.random.default_rng(seed)
    rms = float(np.sqrt(np.mean(om2d[pop_mask] ** 2)))
    pert = om2d + eps * rms * rng.standard_normal(om2d.shape)
    realized = float(np.linalg.norm((pert - om2d)[pop_mask])
                     / max(np.linalg.norm(om2d[pop_mask]), 1e-300))
    return pert, rms, realized


def make_state_direct(qh0, dt, derivative, t):
    """Direct _state construction, BYPASSING solver.init(): the package
    caches the compiled ic function process-globally, so the second grid
    size in one process gets the FIRST grid's ic shape (crash observed
    job 19736787). L012 signature pin on the 3-arg vintage."""
    import inspect
    from qg.solver.opt import basis
    sig = list(inspect.signature(basis._state.__init__).parameters)
    assert sig[1:4] == ['qh', 'dt', 'derivative'], (
        f'_state signature changed ({sig}) -- re-pin before use (L012)')
    st = basis._state(qh0, dt, derivative)
    st.t = float(t)
    assert st.qh.dtype == torch.complex128, st.qh.dtype
    return st


def ab_isolated(qgmod, n):
    """n isolated AB2 caches (module-singleton trap: qg.solver.qg.AB2)."""
    from qg.solver.integrator.imex import AB
    return [AB(2) for _ in range(n)]


def step_with(qgmod, solver, ab, state):
    qgmod.AB2 = ab
    solver.step(state)
