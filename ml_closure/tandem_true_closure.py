"""tandem_true_closure.py -- ORDER R2b (Sanaa design 2026-08-03): co-running
fine DNS + coarse solver with the EXACT closure computed on the fly and
injected every step. No storage cadence, no time interpolation.

Per step (fine and coarse in lockstep, SAME dt):
  1. step the FINE solver (its own AB2 cache);
  2. omega_bar = G[omega_fine]  with G = the PRODUCTION all-Gaussian filter
     (make_all_gaussian_filter REUSED from compute_pi_ff_gaussian_rebuild --
     alpha=1.5, delta_les=2.0, avg-pool, sharp cutoff disabled: byte-the-same
     operator as the training-target build);
  3. J_f = fine dealias(jacobian_pq(fine state))     [dealiased ON THE FINE
     GRID, then filtered -- the order ruled long ago];
  4. J_c = coarse dealias(jacobian_pq(temp coarse state built from
     omega_bar)) -- the COARSE SOLVER'S OWN discrete Jacobian on its own
     grid, dealiased its way (the classic silent bug avoided);
  5. Pi_raw = G[J_f] - J_c   (physical, coarse grid, at the FINE trajectory);
  6. arm 'raw':   inject Pi_raw                     (pipeline verification --
                  should track filtered DNS at discretization-error level);
     arm 'ylp75': valid-mask zero THEN ky-taper 0.70-0.80 kNyq (the training
                  target's preprocessing, Sanaa order of ops) -- measures
                  what the preprocessing costs dynamically;
     arm 'none':  no injection (chaotic-divergence baseline);
  7. the injection is a PATCH on the coarse operator: it rides the solver's
     own source sum -> coarse dealias -> AB2 exactly like any explicit
     source. First step: AB(2) cache degrades to level-1 [1] = forward
     Euler (Sanaa-approved seeding).

AB2 CACHE ISOLATION (tandem-critical): qg.solver.qg.AB2 is a MODULE-LEVEL
singleton; two solvers stepping in turn would interleave their source
histories through the shared cache. Each solver gets its own AB(2), swapped
in around its step() call.

Metrics: corr + rel-L2 (omega_coarse vs omega_bar) on rd.valid, every
--metric-every steps; step-0 correlation asserted == 1 (registration).
--dump-pi appends Pi_raw (float32, coarse grid) EVERY step -> temporal
spectrum of the true closure (storage-cadence design input).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--ckpt', required=True,
                    help='conf source (variant/valid mask); model not used')
    ap.add_argument('--nn-ckpt', default=None,
                    help='gpres bundle ckpt for the nn/nngp arms (frozen '
                         'CNN + GP + lik; calibration.npz beside it)')
    ap.add_argument('--certify-frame', action='store_true',
                    help='c3pNNGPres section 3: run the t0 certification '
                         'frame (builder parity, NN/GP path parity, sponge '
                         'hash, meta constants) standalone and EXIT. Hard '
                         'stop on any failure.')
    ap.add_argument('--arm', required=True,
                    choices=['none', 'raw', 'ylp75', 'pres', 'rarm',
                             'nn', 'nngp'],
                    help="pres (Sanaa 2026-08-03 decomposition): inject the "
                         "FULL explicit defect G[S_f] - S_c(omega_bar) with "
                         "S = dealias(BC + Brinkman + J) -- by linearity "
                         "exactly Pi + P_res where P_res is the penalty+"
                         "sponge COMMUTATION residual (G and chi don't "
                         "commute). Gap raw->pres attributes ledger item "
                         "(b); gap pres->twin bounds (c)+state-band.")
    ap.add_argument('--t0', type=float, default=45.0)
    ap.add_argument('--periods', type=float, default=3.0,
                    help='run length in shedding periods T=D/(St*U_mid), St=0.21')
    ap.add_argument('--coarse-n', type=int, default=512)
    ap.add_argument('--metric-every', type=int, default=100)
    ap.add_argument('--dump-pi', action='store_true')
    ap.add_argument('--stats', action='store_true',
                    help='accumulate a-posteriori statistics (Sanaa '
                         '2026-08-03): mean/rms fields, valid-masked E(k)/'
                         'Z(k), Brinkman C_D/C_L time series, for the arm '
                         'state AND the filtered truth')
    ap.add_argument('--stats-every', type=int, default=10)
    ap.add_argument('--coarse-mask', default='gmask',
                    choices=['gmask', 'raster'],
                    help='gmask (DEFAULT, Sanaa retrofit 2026-08-03): '
                         'coarse Brinkman chi := G[chi_fine], byte-same '
                         'filter -- consistent with the stored targets '
                         'chi_obs_bar. raster = legacy independent coarse '
                         'rasterization (A/B baseline).')
    ap.add_argument('--ic-npz', default=None,
                    help='single-frame fine IC (omega/t/frame keys) -- the '
                         'ORCD-portable path; default: auto-discover, then '
                         'fall back to the DNS_FR series')
    ap.add_argument('--nn-dealias', action='store_true',
                    help='case #1 (Sanaa 2026-08-04): dealias the NN '
                         'injection with the coarse solver mask, like any '
                         'source term (bypass OFF for this arm).')
    ap.add_argument('--nn-lowk-cut', type=float, default=0.0,
                    help='case #3 (revised): zero the NN injection for '
                         'radial k < CUT (k<5; haze/reflection '
                         'hypothesis). NN otherwise un-dealiased. 0=off.')
    ap.add_argument('--nn-band-gain', default='',
                    help='k-dependent gain on the NN injection: comma list '
                         'lo:hi:g (ring-index bands, multiplicative). '
                         'Motivation: the 2026-08-05 v2 band table -- jac32 '
                         'has the correct transfer SIGN in every robust band '
                         'but gain 3-116x truth; this divides it back. '
                         'Applied AFTER --nn-lowk-cut, before injection.')
    ap.add_argument('--jac32', action='store_true',
                    help='case #2: 3/2-padded DIVERGENCE-form coarse '
                         'Jacobian (products at 768^2, full-Nyquist), NO '
                         '2/3 mask on the source sum, NN un-dealiased. '
                         'Four startup certification asserts hard-gate; '
                         'results recorded in the manifest.')
    ap.add_argument('--wrap-null', action='store_true',
                    help='item-28 rig control: install the injection '
                         'wrapper and inject EXACT ZEROS every step -- '
                         'must reproduce a plain none arm bit-for-bit '
                         '(exercises the wrapper/AB2-cache path).')
    ap.add_argument('--dump-fields', type=int, default=0,
                    help='every N steps store the VALID-MASKED coarse state '
                         'and filtered truth (f32) -> fields.npz, for the '
                         'field-pair plots (Sanaa 2026-08-04). 0 = off.')
    ap.add_argument('--clip-backscatter', action='store_true',
                    help='KPC24-style a-posteriori clip for nn/nngp arms '
                         '(Sanaa 2026-08-04): zero Pi at pixels where the '
                         'LOCAL energy transfer to the resolved flow is '
                         'positive (-psi*Pi > 0, psi from the ARM state; '
                         'same convention as the budget negpsiPi column). '
                         'Survival to 3p localizes the instability to the '
                         'backscatter channel. clip_frac recorded per '
                         'metric row (population: valid mask).')
    ap.add_argument('--probe-band', action='store_true',
                    help='D5-lite band forensics (audit 2026-08-04): record '
                         'PER STEP the state band power (unwindowed '
                         'spectral), the valid-windowed band power (the zb '
                         'numerator), and the injected pih band power -- '
                         'localizes where band content appears. Use with '
                         'small --periods.')
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    from omegaconf import OmegaConf
    cfgp = Path(args.run_dir) / 'config.yaml'
    cfg = OmegaConf.load(cfgp)
    # inlet table repoint (same rule as rollout_piff, 0cb06af)
    try:
        tbl = cfg.qg.bc.get('inlet_table', None)
    except Exception:
        tbl = None
    if tbl is not None and not Path(str(tbl)).exists():
        local_tbl = Path(args.run_dir) / 'U_of_t.npz'
        if not local_tbl.exists():
            sys.exit(f'inlet_table {tbl} missing, no {local_tbl}')
        cfg.qg.bc.inlet_table = str(local_tbl)

    import qg.solver.qg as qgmod
    from qg.solver.qg import QG
    from qg.solver.integrator.imex import AB
    from qg.solver.opt.basis import to_physical, to_spectral
    from qg.solver.opt.operator.jacobian import jacobian_pq
    from qg._output.filter import LESFilter
    from compute_pi_ff_gaussian_rebuild import make_all_gaussian_filter
    from dataset_piff import RunData
    from eval_cnn import ylp75_taper
    import metrics as tmetrics       # A1: single-source metric definitions

    cfg_f = OmegaConf.merge(cfg)
    cfg_c = OmegaConf.merge(cfg)
    Nf = int(cfg.qg.grid.Nx)
    cfg_c.qg.grid.Nx = args.coarse_n
    cfg_c.qg.grid.Ny = args.coarse_n
    scale = Nf // args.coarse_n
    solver_f = QG(cfg_f.qg)
    solver_c = QG(cfg_c.qg)
    dt = float(solver_f.dt)
    assert abs(dt - float(solver_c.dt)) < 1e-15, 'fine/coarse dt must match'
    # Review 2026-08-03 (M3/H2) + L012 correction (2026-08-04, probe job
    # 19644878 crash): the FORK keeps one LMS cache per Integrator
    # (self.int._lms) -- there the swap is inert and per-solver identity is
    # the invariant. The DEPLOYED solver has NO self.int: it steps through
    # the MODULE-GLOBAL qgmod.AB2, so the qgmod.AB2 = ab_f/ab_c swap below
    # is LOAD-BEARING cache isolation, not a leftover. Assert per-API:
    if hasattr(solver_f, 'int'):
        assert solver_f.int is not solver_c.int, 'shared Integrator!'
        _lf = getattr(solver_f.int, '_lms', None)
        _lc = getattr(solver_c.int, '_lms', None)
        if _lf is not None:
            assert _lf is not _lc, 'shared LMS cache between solvers!'
        print('[isolation] fork API: per-solver Integrator caches OK',
              flush=True)
    else:
        print('[isolation] deployed API: module-global AB2 -- the '
              'qgmod.AB2 swap provides cache isolation (load-bearing)',
              flush=True)
    # H2: with split_bc the BC and source arms SHARE the cache -> injected
    # pih would leak one-step-stale (weight -1/2) into the BC arm. Our
    # provenance claims a clean single-arm explicit source: enforce it.
    assert not bool(OmegaConf.select(cfg_c, 'qg.integrator.split_bc',
                                     default=False)), \
        'split_bc=True: injected source would leak into the BC arm ' \
        '(shared LMS cache) -- provenance claim would be false'
    ab_f, ab_c = AB(2), AB(2)      # LOAD-BEARING on the deployed solver
    assert ab_f is not ab_c

    # conf/valid mask via the training loader (truth === training pipeline)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    ck['conf'].setdefault('data', {})['dealias_correct_pi'] = True
    ck['conf'].setdefault('model', {})['use_region_input'] = True  # rd.region
    rd = RunData(args.run_dir, ck['conf'])
    if (rd.Ny, rd.Nx) != (args.coarse_n, args.coarse_n):
        sys.exit(f'dataset coarse {rd.Ny} != --coarse-n {args.coarse_n}')
    dev = solver_f.grid.device
    valid_t = torch.from_numpy(rd.valid).to(dev)

    # production filter, literally the build's operator
    meta_alpha, meta_dles = 1.5, 2.0    # variant meta (gaussian_jonly_ylp75)
    filt = make_all_gaussian_filter(LESFilter, solver_f.grid,
                                    solver_f.derivative, scale,
                                    meta_alpha, meta_dles)
    # device hygiene: some grid spectra tensors materialize on CPU (smoke
    # 1832733 device-mismatch) -- pin every filter internal to the solver
    # device once
    for _attr in ('_gaussian', '_cutoff_x', '_cutoff_y'):
        setattr(filt, _attr, getattr(filt, _attr).to(dev))

    # chi_coarse := G[chi_fine] retrofit (Sanaa 2026-08-03): solver-side
    # choice, valid for OLD data too (chi_fine and G unchanged; the stored
    # targets' chi_obs_bar used exactly this filtered mask). Replace the
    # coarse operator's Brinkman patch; the chi-part of the ring
    # commutator leaves the DYNAMICS, and the coarse force integral
    # becomes geometry-consistent with the fine truth force.
    from qg.solver.opt.operator.obstacle import (solve_mask as _sm,
                                                 brinkman_no_slip_penalty
                                                 as _bnp)
    _mf_f = _sm(solver_f.param.mask, solver_f.grid, solver_f.derivative)
    _chi_f_full, _ = _mf_f(solver_f.operator, None)
    chi_active = None
    if args.coarse_mask == 'gmask':
        _chi_cG = filt.from_physical(
            _chi_f_full.to(dev, torch.float64))          # (1, h, w)
        _mf_c = _sm(solver_c.param.mask, solver_c.grid, solver_c.derivative)
        _chi_c_raster, _ = _mf_c(solver_c.operator, None)
        _dmax = float((_chi_cG - _chi_c_raster.to(dev, _chi_cG.dtype))
                      .abs().max())
        # B1 (audit 2026-08-04, L008 cross-boundary assert): the recomputed
        # G[chi_fine] must equal the STORED chi_obs_bar the targets/valid
        # mask were built from -- independently-produced artifacts, refuse
        # to run on mismatch (also catches filter-param drift: wrong
        # alpha/delta/scale cannot reproduce the stored mask).
        import numpy as _np
        _chi_stored = torch.from_numpy(
            _np.squeeze(_np.asarray(rd.chi_obs, dtype=_np.float64))).to(dev)
        _dstored = float((_chi_cG[0].double() - _chi_stored).abs().max())
        assert _dstored <= 1e-6, (
            f'gmask wiring FAIL: max|G[chi_fine] - stored chi_obs_bar| = '
            f'{_dstored:.3e} > 1e-6 (f32 disk tolerance). The coarse '
            f'Brinkman mask would be inconsistent with the stored targets '
            f'and rd.valid -- check coarse_n/scale/filter params vs the '
            f'build meta.')
        print(f'[mask] B1 stored-mask assert OK: '
              f'max|G[chi_f] - stored chi_obs_bar| = {_dstored:.3e} '
              f'(f32 tolerance 1e-6)', flush=True)
        _chi_use = _chi_cG.to(dev, solver_c.grid.ftype)
        _vel0 = torch.zeros(2, device=dev, dtype=solver_c.grid.ftype)
        pl = solver_c.operator.patch_list
        assert len(pl) == 3, f'unexpected coarse patch_list len {len(pl)}'
        # C3 (audit 2026-08-04): pl[1]==Brinkman holds only for
        # [BC, Brinkman, jacobian_pq]; len==3 is ALSO satisfied by
        # [BC, forcing, jacobian_pq] when penalty==0 -- identify the term
        # by config, not by index arithmetic
        assert OmegaConf.select(cfg, 'qg.forcing', default=None) is None \
            and float(OmegaConf.select(cfg, 'qg.pde.penalty',
                                       default=0.0)) > 0, (
            'pl[1] is not the Brinkman patch for this config '
            '(forcing present or penalty==0) -- refusing the mask surgery')
        pl[1] = lambda op, st: _bnp(op, st, _chi_use, _vel0)
        chi_active = _chi_use[0].double()
        print(f'[mask] coarse chi := G[chi_fine] RETROFIT ACTIVE; '
              f'max|G[chi_f] - raster| = {_dmax:.3e}', flush=True)
    else:
        print('[mask] coarse chi = legacy raster (A/B baseline)', flush=True)

    # fine IC (ORCD portability, Sanaa 2026-08-03): the DNS_FR series is
    # needed ONLY for this one frame -- prefer the extracted single-frame
    # <member>_ic.npz (--ic-npz or auto-discovered next to run_dir / in
    # $QG_TANDEM_IC_DIR); fall back to the full mseas-resident series.
    import os
    ic_npz = args.ic_npz
    if ic_npz is None:
        cand = [Path(args.run_dir) / 'tandem_ic_t45.npz']
        icd = os.environ.get('QG_TANDEM_IC_DIR')
        if icd:
            cand.append(Path(icd) / f'{Path(args.run_dir).name}_ic.npz')
        for c in cand:
            if c.exists():
                ic_npz = str(c)
                break
    if ic_npz:
        z_ic = np.load(ic_npz)
        om0 = np.asarray(z_ic['omega'], dtype=np.float64)
        t_start = float(z_ic['t'])
        i0 = int(z_ic['frame'])
        print(f'[tandem] IC from single-frame npz {ic_npz}', flush=True)
    else:
        om_fr = np.load(Path(args.run_dir) / 'DNS_FR_omega.npy', mmap_mode='r')
        if om_fr.ndim == 4:            # stored as (1, T, H, W)
            om_fr = om_fr[0]
        t_fr = np.load(Path(args.run_dir) / 'DNS_FR_times.npy').reshape(-1)
        i0 = int(np.argmin(np.abs(t_fr - args.t0)))
        t_start = float(t_fr[i0])
        om0 = np.array(om_fr[i0], dtype=np.float64)
        if om0.ndim == 3:
            om0 = om0[0]
    print(f'[tandem] IC: DNS_FR frame {i0} t={t_start:.4f} '
          f'(requested {args.t0}); dt={dt:g}; scale={scale}', flush=True)

    state_f = solver_f.init()
    state_f.qh = to_spectral(torch.from_numpy(om0)[None].to(dev))
    state_f.update_uv()

    def filter_field(ph_fine):
        """physical fine (B,H,W) -> physical coarse (B,h,w) via G."""
        return filt.from_physical(ph_fine, output='physical')

    om_bar0 = filter_field(to_physical(state_f.qh))
    # solver_c.init() is UNUSABLE here: the config's ic callable resolves
    # against the FIRST-constructed grid (global registry) and returns a
    # fine-shaped field (smoke 1832732). The tandem overwrites the IC
    # anyway -- construct the state object directly on the coarse
    # derivative, bypassing param.ic entirely.
    _state_cls = type(state_f)
    # L012 (audit 2026-08-04): signature-assert the cross-repo _state API --
    # the deployed solver takes (qh, dt, derivative); the newer fork takes
    # (qh, dt, flow, derivative). Adapt explicitly; a silent positional
    # mis-bind would drop the BC/puv flow conditions from sync().
    import inspect as _inspect
    _sp = list(_inspect.signature(_state_cls.__init__).parameters)
    if _sp[1:4] == ['qh', 'dt', 'flow']:
        def _mk_state(qh):
            return _state_cls(qh, dt, solver_c.flow, solver_c.derivative)
    else:
        assert _sp[1:4] == ['qh', 'dt', 'derivative'], (
            f'unknown _state signature {_sp} -- refusing to guess (L012)')
        def _mk_state(qh):
            return _state_cls(qh, dt, solver_c.derivative)
    state_c = _mk_state(to_spectral(om_bar0))
    for st in (state_f, state_c):
        st.t = t_start

    # temp coarse state for J_c(omega_bar) evaluation (same bypass)
    state_tmp = _mk_state(to_spectral(om_bar0.clone()))

    # ---- case #2: 3/2-padded divergence-form Jacobian (Sanaa 2026-08-04)
    cert32 = None
    if args.jac32:
        from jacobian32 import Jacobian32, certify as _certify32
        assert not args.nn_dealias, (
            '--jac32 declares a NO-mask scheme; combining with '
            '--nn-dealias is contradictory (review F3) -- refusing')
        _j32 = Jacobian32(args.coarse_n, dev, solver_c.grid.ftype,
                          solver_c.derivative.inv_laplacian,
                          float(solver_c.grid.Lx), float(solver_c.grid.Ly))

        def _old_j(qh):
            state_tmp.qh = qh.clone()
            state_tmp.update_uv()
            return solver_c.derivative.dealias(
                jacobian_pq(solver_c.operator, state_tmp))
        cert32 = _certify32(_j32, _old_j, to_physical, to_spectral,
                            args.coarse_n, dev)
        print('[jac32] CERTIFIED: ' + json.dumps(
            {k: v for k, v in cert32.items() if k != 'scheme'}),
            flush=True)
        print('[jac32] ' + cert32['scheme'], flush=True)
        _plc = solver_c.operator.patch_list
        assert _plc[-1] is jacobian_pq, (
            'expected coarse jacobian_pq as the LAST patch -- refusing '
            'jac32 surgery on an unrecognized patch list')
        _plc[-1] = lambda op, st: _j32(st.qh)
        # Sanaa ruling 2026-08-04 (F2 resolution): the no-mask rule
        # applies to JACOBIAN-LIKE quantities ONLY. BC + Brinkman keep
        # their coarse dealias (L007 intact); the padded J is added
        # un-masked on top. Installed BEFORE the injection wrapper
        # captures source().
        _op_c = solver_c.operator

        def _source_j32(st):
            s = sum(f(_op_c, st) for f in _op_c.patch_list[:-1])
            return solver_c.derivative.dealias(s) + _j32(st.qh)
        solver_c.operator.source = _source_j32
        print('[jac32] source = dealias(BC + Brinkman) + J32(unmasked); '
              'no-mask rule is Jacobian-only (Sanaa ruling); NN injection '
              'un-dealiased (k<5 cut applies)', flush=True)

    # CONVENTION LOCK (Sanaa 2026-08-03 SS1/SS4): dealias applies to
    # pseudospectral PRODUCTS at formation (the solver's own terms; the
    # J_c inside Pi's construction) -- NEVER to assembled fields. Pi
    # therefore BYPASSES the source dealias: wrap operator.source
    # (closure_forcing D1 pattern) and add Pi AFTER its dealias, keeping
    # the (k_dealias, k_Nyq] band alive at injection.
    cur = {'pih': None}
    if args.arm != 'none' or args.wrap_null:
        _orig_source = solver_c.operator.source
        def _wrapped_source(state):
            s = _orig_source(state)
            return s if cur['pih'] is None else s + cur['pih']
        solver_c.operator.source = _wrapped_source

    # ---- c3pNNGPres arms (Sanaa spec 2026-08-04) ------------------------
    forcing = None
    art_hashes = {}
    if args.arm in ('nn', 'nngp') or args.certify_frame:
        assert args.nn_ckpt, 'nn/nngp arms need --nn-ckpt (gpres bundle)'
        import hashlib
        import json as _json
        from closure_forcing import ClosureForcing

        def _sha(p):
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                for ch in iter(lambda: f.read(1 << 20), b''):
                    h.update(ch)
            return h.hexdigest()
        art_hashes['nn_ckpt_sha256'] = _sha(args.nn_ckpt)
        _calp = Path(args.nn_ckpt).resolve().parent / 'calibration.npz'
        art_hashes['calibration_sha256'] = (_sha(_calp) if _calp.exists()
                                            else None)
        # section-1 sponge/vintage guard, CROSS-BOUNDARY (review B: the
        # first version compared cfg to its own clone -- vacuous, L008).
        # Compare the member config.yaml (what the rollout solver is built
        # from) against DNS_FR_params.yaml (the AS-RUN record the training
        # data's fine run wrote) on the physics-vintage keys.
        import yaml as _yaml
        _pp = Path(args.run_dir) / 'DNS_FR_params.yaml'
        assert _pp.exists(), (
            f'{_pp} missing -- no as-run vintage record to certify against')
        _prm = _yaml.safe_load(open(_pp))

        def _canon(d):
            return _json.dumps(d, sort_keys=True, default=str)
        _cfg_bc = OmegaConf.to_container(cfg.qg.bc, resolve=True)
        _cfg_pde = OmegaConf.to_container(cfg.qg.pde, resolve=True)
        _mismatch = []
        # path-valued keys are EXCLUDED from the value comparison (the
        # ORCD-portability repoint makes them differ legitimately); their
        # CONTENT is covered separately: inlet_table by RunData's hard
        # U-cross-check + the sha256 below
        _path_keys = {'inlet_table'}
        for _sect, _cfg_d in (('bc', _cfg_bc), ('pde', _cfg_pde)):
            _rec = _prm.get(_sect, {})
            for _k, _v in _rec.items():
                if _k in _path_keys:
                    continue
                if _k in _cfg_d and _canon(_cfg_d[_k]) != _canon(_v):
                    _mismatch.append(f'{_sect}.{_k}: run={_v} cfg={_cfg_d[_k]}')
        _tblp = Path(args.run_dir) / 'U_of_t.npz'
        if _tblp.exists():
            art_hashes['inlet_table_sha256'] = _sha(_tblp)
        assert not _mismatch, (
            'sponge/pde vintage MISMATCH between config.yaml and the '
            'as-run DNS_FR_params.yaml -- the rollout solver is NOT the '
            'training vintage, REFUSING (section 1): ' + '; '.join(_mismatch))
        art_hashes['sponge_pde_sha256'] = hashlib.sha256(
            (_canon(_cfg_bc) + _canon(_cfg_pde)).encode()).hexdigest()
        forcing = ClosureForcing(
            'nn_closure', args.run_dir, ckpt_path=args.nn_ckpt, device=dev,
            chain='none', gp=(args.arm == 'nngp' or args.certify_frame),
            to_physical=to_physical, to_spectral=to_spectral)
        # cross-boundary (L008): TWO independent RunData constructions
        # (tandem ckpt conf vs nn ckpt conf) must agree on the population
        assert np.array_equal(forcing.r.valid, rd.valid), (
            'valid-mask mismatch between the tandem RunData and the nn '
            'ckpt RunData -- conf drift, refusing')
        print(f'[nn] gpres bundle {args.nn_ckpt} '
              f'sha256={art_hashes["nn_ckpt_sha256"][:12]} '
              f'cal={str(art_hashes["calibration_sha256"])[:12]} '
              f'sponge={art_hashes["sponge_pde_sha256"][:12]}', flush=True)

    # ---- section-3 certification frame (standalone, hard gate) ----------
    if args.certify_frame:
        fr_ = forcing.r
        # CONTENT-registered frame selection (2026-08-04 finding, job
        # 19652680): the LES dataset's times axis is shifted ONE SAVE
        # INTERVAL against its own field content (G[fine IC @45.09] ==
        # omega_bar[166] == "t=44.82" per the LES axis). Time-indexed
        # selection lands on the wrong snapshot; register by content and
        # RECORD the offset -- const members are physics-immune, modulated
        # members' U/zeta pairing is a separate data-vintage finding.
        _ob0 = om_bar0[0].detach().cpu().numpy()
        fi_t = int(np.argmin(np.abs(fr_.times - t_start)))
        _cands = range(max(0, fi_t - 2), min(len(fr_.times), fi_t + 3))
        _dc = {fi: float(np.abs(_ob0 - np.asarray(
            fr_.omega[fi], np.float64)).max()) for fi in _cands}
        fi0 = min(_dc, key=_dc.get)
        assert _dc[fi0] < 1e-4, (
            f'no stored coarse frame matches the IC content '
            f'(best {fi0}: {_dc[fi0]:.3e}) -- registration broken')
        if fi0 != fi_t:
            print(f'[certify-frame] WARNING: times-axis offset -- time '
                  f'index {fi_t} (t={fr_.times[fi_t]:.4f}) vs CONTENT '
                  f'index {fi0} (t={fr_.times[fi0]:.4f}); LES times axis '
                  f'shifted {fi_t - fi0} frame(s) vs field content. '
                  f'Const member: physics immune. DATA-VINTAGE FLAG for '
                  f'modulated members.', flush=True)
        cert = {'fi0': fi0, 'fi0_by_time': fi_t, 't0': t_start,
                'frame_axis_offset': fi_t - fi0,
                'content_match_maxdiff': _dc[fi0]}
        # (a) rollout builders vs training builders, per channel
        xt, yt, mt, zt_t, zd_t, *rest = fr_.full_frame(fi0)
        lap_t, psi_t = rest[1], rest[2]
        with torch.no_grad():
            x_ro, lap_ro, ps_ro, rg_ro, sc_ro, zt_ro, zd_ro, U0, _ = \
                forcing._build_inputs(state_c, t_start)
        chans = ['om_s', 'u_s', 'v_s', 'sdf']
        tol = 2e-4          # f32 storage vs f64-state compute
        fails = []
        for ci, cn in enumerate(chans):
            d = float((x_ro[0, ci].cpu() - xt[ci]).abs().max())
            cert[f'builder_maxdiff_{cn}'] = d
            if d > tol:
                fails.append(f'{cn}={d:.3e}')
        if lap_ro is not None and lap_t is not None:
            d = float((lap_ro[0].cpu() - lap_t).abs().max()
                      / max(float(lap_t.abs().max()), 1e-30))
            cert['builder_reldiff_lap'] = d
            if d > 1e-3:
                fails.append(f'lap={d:.3e}')
        if ps_ro is not None and psi_t is not None:
            d = float((ps_ro[0].cpu() - psi_t).abs().max())
            cert['builder_maxdiff_psi'] = d
            if d > tol:
                fails.append(f'psi={d:.3e}')
        cert['zeta_diff'] = float(abs(float(zt_ro[0]) - float(zt_t)))
        # (b) NN forward parity: rollout path vs eval path on the SAME
        # training-builder inputs
        with torch.no_grad():
            fh0 = forcing(state_c)
            pi_ro = to_physical(fh0)[0]
            m = forcing.model
            _mdt = forcing.mdt      # full_frame planes are f32; the
            # in-process model dtype follows the solver default (f64) --
            # exact upcast, parity preserved
            xg = xt[None].to(dev, _mdt)
            pred_nd = m.predict_physical(
                xg, zt_t[None].to(dev, _mdt),
                zd_t[None].to(dev, _mdt) if m.use_zeta_dot else None,
                lap_t[None].to(dev, _mdt) if m.use_lap_input else None,
                psi_t[None].to(dev, _mdt)
                if getattr(m, 'use_psi_input', False) else None,
                rg_ro, sc_ro)[0]
            if forcing.gp is not None:
                mu_e, _ = forcing._gp_mean_sigma(
                    xg, lap_t[None].to(dev, _mdt) if m.use_lap_input
                    else None,
                    psi_t[None].to(dev, _mdt)
                    if getattr(m, 'use_psi_input', False) else None,
                    rg_ro, sc_ro, zt_t[None].to(dev, _mdt),
                    zd_t[None].to(dev, _mdt) if m.use_zeta_dot else None)
                sig_e = m.sigma_loc(xg, rg_ro, sc_ro)[0]
                pred_nd[forcing.valid_t] = pred_nd[forcing.valid_t] \
                    + (mu_e * sig_e[forcing.valid_t]).to(pred_nd.dtype)
            pi_ev = pred_nd.double() * (U0 * U0 / (forcing.D ** 2))
            dnn = float((pi_ro[valid_t].double()
                         - pi_ev[valid_t]).abs().max()
                        / max(float(pi_ev[valid_t].abs().max()), 1e-30))
            cert['nn_path_reldiff'] = dnn
            if dnn > 1e-3:
                fails.append(f'nn_path={dnn:.3e}')
            if forcing.gp is not None:
                with torch.no_grad():
                    mu_ro, _ = forcing._gp_mean_sigma(
                        x_ro, lap_ro, ps_ro, rg_ro, sc_ro, zt_ro, zd_ro)
                dgp = float((mu_ro - mu_e).abs().max()
                            / max(float(mu_e.abs().max()), 1e-30))
                cert['gp_mu_reldiff'] = dgp
                if dgp > 1e-2:
                    fails.append(f'gp_mu={dgp:.3e}')
        # (d) sponge hash already hard-asserted at load; (e) meta constants
        cert['sponge_pde_sha256'] = art_hashes['sponge_pde_sha256']
        _gz = np.load(sorted(Path(args.run_dir).glob(
            'DNS_LES*gaussian*.npz'))[0], allow_pickle=True)
        _meta = json.loads(str(_gz['meta']))
        cert['meta_alpha'] = float(_meta['alpha'])
        cert['meta_delta_les'] = float(_meta.get('gauss_delta_les',
                                                 _meta.get('delta_les')))
        assert (cert['meta_alpha'], cert['meta_delta_les']) == \
            (meta_alpha, meta_dles), (
            f'filter constants {meta_alpha},{meta_dles} != dataset meta '
            f'{cert["meta_alpha"]},{cert["meta_delta_les"]}')
        cert['verdict'] = 'PASS' if not fails else 'FAIL: ' + '; '.join(fails)
        (outdir / 'certify_frame.json').write_text(
            json.dumps({**cert, **art_hashes}, indent=1))
        print(f'[certify-frame] {cert["verdict"]}', flush=True)
        for k, v in cert.items():
            print(f'[certify-frame]   {k} = {v}', flush=True)
        if fails:
            sys.exit('[certify-frame] HARD STOP -- diffs in '
                     + str(outdir / 'certify_frame.json'))
        sys.exit(0)


    # ---- SS0 constants + SS8 startup asserts (code-derived) -------------
    _sp1 = torch.ones_like(to_spectral(om_bar0))
    _spd = solver_c.derivative.dealias(_sp1)
    # spectral layout is rfft2: (Ny, Nx//2+1) -- build the matching k-grid
    _kyc0 = torch.fft.fftfreq(args.coarse_n, device=dev) * args.coarse_n
    _kxc0 = torch.fft.rfftfreq(args.coarse_n, device=dev) * args.coarse_n
    _kmag0 = torch.sqrt(_kyc0[:, None] ** 2 + _kxc0[None, :] ** 2)
    k_dealias = float(_kmag0[(_spd[0].abs() > 0.5)].max())
    k_nyq = args.coarse_n // 2
    _gain2d = None   # lazy cache for --nn-band-gain
    _tsp = torch.abs(to_spectral(om_bar0)[0])
    # C3: RELATIVE floor (norm='forward' coefficients are absolutely tiny
    # at high k -- an absolute 1e-12 could false-fire on a cleanly
    # Gaussian-decayed truth)
    k_truth_max = float(_kmag0[(_tsp > 1e-12 * float(_tsp.max()))].max())
    assert k_truth_max >= k_nyq - 2, (
        f'truth spectrum truncated: max k {k_truth_max} < Nyquist {k_nyq}')
    band_convention = dict(k_nyq=k_nyq, k_dealias=k_dealias,
                           injection_dealias=False,
                           jacobian_dealias='solver_mask',
                           truth_kmax=k_truth_max)
    print(f'[convention] k_Nyq={k_nyq} k_dealias={k_dealias:.0f} '
          f'truth_kmax={k_truth_max:.0f} injection_dealias=False',
          flush=True)

    U_mid = 2.0
    D = float(rd.D)
    T_shed = D / (0.21 * U_mid)
    n_steps = int(round(args.periods * T_shed / dt))
    print(f'[tandem] arm={args.arm}: {n_steps} steps '
          f'({args.periods} shedding periods, T_shed={T_shed:.3f})', flush=True)

    # Pi time-series recording (Sanaa 2026-08-03: representative scalars,
    # NOT full fields -- ~10 MB not 38 GB): per-step valid-px scalars +
    # region-stratified probe values (temporal spectra of Pi), spatial
    # shell spectrum every 10th step.
    probe_iy, probe_ix, probe_reg = [], [], []
    for reg_id in (0, 1, 2):
        yy, xx = np.where((rd.region == reg_id) & rd.valid)
        if len(yy) == 0:      # C3: empty region -> negative linspace crash
            print(f'[tandem] WARNING: region {reg_id} has no valid pixels '
                  f'-- no probes placed there', flush=True)
            continue
        take = np.linspace(0, len(yy) - 1, 8).astype(int)
        probe_iy += list(yy[take]); probe_ix += list(xx[take])
        probe_reg += [reg_id] * len(take)
    probe_iy = torch.tensor(probe_iy, device=dev)
    probe_ix = torch.tensor(probe_ix, device=dev)
    pi_scal = []      # per step: [t, rms, <om,Pi>, -<psi,Pi>]
    pinn_spec = []    # nn arms: Pi_NN shell spectra every 10 steps
    pi_probe = []     # per step: Pi at the 24 probes
    pi_spec = []      # every 10th step: shell |Pi_h|^2
    kmagc = None
    if args.dump_pi:
        kyc = np.fft.fftfreq(args.coarse_n) * args.coarse_n
        kmagc = np.rint(np.sqrt(kyc[:, None] ** 2 +
                                kyc[None, :] ** 2)).astype(np.int64)

    # ---- a-posteriori statistics accumulators (Sanaa 2026-08-03) --------- #
    stats = None
    if args.stats:
        Nc = args.coarse_n
        _vm = valid_t.double()               # population: valid mask (L001)
        # shell binning: metrics.shell_index_fft2 is the single source
        # (L009); it reproduces the previous inline expression exactly
        # (rounded integer |k|, corner clamped into shell n//2).
        _shell, nsh, _shell_cnt = tmetrics.shell_index_fft2(Nc, dev)
        # E(k) FIX (order 1, Sanaa 2026-08-05 -- metrics.py THE E(k)
        # RULING). The sharp valid-window inflates the VELOCITY spectrum by
        # up to 17x at Nyquist (measured against the true spectra in the
        # synthetic control diag_Ek2.py: 1.15/2.49/9.18/17.1 at k =
        # 20/80/200/255) while leaving the VORTICITY spectrum clean
        # (0.88-1.17, no trend) -- velocity is nonlocal in omega and is
        # still O(1) at the mask edge. Sharp s_Z/s_E are kept BYTE-
        # UNCHANGED (old overlays stay valid); the apodized companion is
        # the independent check and E_from_Z = s_Z/k_phys^2 is what the
        # paper reports.
        _tap_cells = tmetrics.taper_width_cells(float(rd.D), float(rd.dx))
        _tap = torch.from_numpy(
            tmetrics.taper_window(rd.valid, _tap_cells)).to(dev).double()
        _tap_w2 = float((_tap ** 2).mean())
        # Brinkman chi: the SOLVER'S OWN mask (Kolomenskiy & Schneider 2009
        # Eq. 6 -- F = int (chi/eta)(u - u_s) dA integrates the SAME chi
        # that appears in the momentum equation). Rebuilding a disk from
        # training geometry put the integral on free stream (C_D ~ -3200
        # artifact, 2026-08-03) -- capture via the identical solve_mask
        # factory instead. Static cylinder: u_s = 0; the K&S V_c*xc_ddot
        # term is absent (fixed obstacle) and MUST return for moving cases.
        from qg.solver.opt.operator.obstacle import solve_mask as _solve_mask
        if chi_active is not None:
            chi_c = chi_active.squeeze()      # G[chi_fine]: same chi the
            _us_raw = torch.zeros(2, device=dev)   # dynamics now feel
        else:
            _mask_fn = _solve_mask(solver_c.param.mask, solver_c.grid,
                                   solver_c.derivative)
            _chi_raw, _us_raw = _mask_fn(solver_c.operator, state_c)
            chi_c = _chi_raw.double().squeeze()
        assert chi_c.shape == (Nc, Nc), f'chi shape {chi_c.shape}'
        _us = _us_raw.double().flatten()
        us_x = float(_us[0]) if _us.numel() >= 2 else 0.0
        us_y = float(_us[1]) if _us.numel() >= 2 else 0.0
        # TRUTH force reference on the FINE grid (Sanaa 2026-08-03 v2):
        # the Brinkman volume integral is valid ONLY for a field evolved
        # under that chi/eta -- the penalized u inside settles to O(eta),
        # so u/eta is O(1). The FILTERED field is not penalized-
        # equilibrated (G smears boundary-layer u into the ring -> ~50-100x
        # inflation at eta=penalty*dt). The fine state IS penalized ->
        # integrate there with the fine solver's own chi.
        _mask_fn_f = _solve_mask(solver_f.param.mask, solver_f.grid,
                                 solver_f.derivative)
        _chi_f_raw, _ = _mask_fn_f(solver_f.operator, state_f)
        chi_f = _chi_f_raw.double().squeeze()
        dA_f = (float(rd.dx) / scale) * (float(rd.dy) / scale)
        # eta exactly as brinkman_*_penalty computes it: op.params.penalty*dt
        try:
            _pen = float(solver_c.operator.params.penalty)
        except AttributeError:
            _pen = None
            for _k in ('qg.pde.penalty', 'qg.param.penalty'):
                _v = OmegaConf.select(cfg, _k, default=None)
                if _v is not None:
                    _pen = float(_v)
                    break
        eta_pen = (_pen * dt) if _pen is not None else None
        if eta_pen is None:
            print('[tandem][stats] penalty param not found -- Brinkman '
                  'forces skipped (momentum-deficit C_D still available)',
                  flush=True)
        dA = float(rd.dx) * float(rd.dy)
        # TOTAL velocity = rotational (update_uv/Biot-Savart, zero-mean) +
        # U_inf(t) x_hat (K&S Eq. 12). Diagnosed 2026-08-03: stored u had
        # global mean 1e-18 -> the free stream is NOT in state.uh; forces
        # on the rotational part alone gave |C_D| ~ 3200 (= chi integral
        # of -U_inf). Table-interp keeps modulated members correct.
        _ut = Path(args.run_dir) / 'U_of_t.npz'
        if _ut.exists():
            _uz = np.load(_ut)
            _ks = list(_uz.files)
            _tk = next((k for k in _ks if k.lower() in ('t', 'times', 'time')),
                       _ks[0])
            _ukk = next((k for k in _ks if k.lower() in ('u', 'u_of_t')),
                        _ks[1 if _ks[0] == _tk else 0])
            _utab = (_uz[_tk].reshape(-1), _uz[_ukk].reshape(-1))
        else:
            if OmegaConf.select(cfg, 'qg.bc.inlet_table',
                                default=None) is not None:
                sys.exit('M1: config declares an inlet_table but no '
                         'U_of_t.npz in run_dir -- refusing the silent '
                         'constant-U fallback (corrupts every U-dependent '
                         'statistic for modulated members)')
            _uv = float(OmegaConf.select(cfg, 'qg.bc.inlet_velocity',
                                         default=2.0))
            _utab = (np.array([0.0, 1e9]), np.array([_uv, _uv]))
        stats = {tag: dict(
            s_om=torch.zeros(Nc, Nc, dtype=torch.float64, device=dev),
            s_om2=torch.zeros(Nc, Nc, dtype=torch.float64, device=dev),
            s_u=torch.zeros(Nc, Nc, dtype=torch.float64, device=dev),
            s_u2=torch.zeros(Nc, Nc, dtype=torch.float64, device=dev),
            s_v=torch.zeros(Nc, Nc, dtype=torch.float64, device=dev),
            s_v2=torch.zeros(Nc, Nc, dtype=torch.float64, device=dev),
            s_Z=torch.zeros(nsh, dtype=torch.float64, device=dev),
            s_E=torch.zeros(nsh, dtype=torch.float64, device=dev),
            s_Z_ap=torch.zeros(nsh, dtype=torch.float64, device=dev),
            s_E_ap=torch.zeros(nsh, dtype=torch.float64, device=dev),
            s_uv=torch.zeros(Nc, Nc, dtype=torch.float64, device=dev),
            n=0, forces=[]) for tag in ('arm', 'truth')}
        stats['truth_fine_forces'] = []

        def _shellsum(P):
            return torch.bincount(_shell, weights=P.flatten(),
                                  minlength=nsh)[:nsh]

        def stats_step(tag, om2d, st):
            a = stats[tag]
            U_inf = float(np.interp(float(state_f.t), _utab[0], _utab[1]))
            u2d = to_physical(st.uh)[0].double() + U_inf
            v2d = to_physical(st.vh)[0].double()
            om2d = om2d.double()
            a['s_om'] += om2d; a['s_om2'] += om2d * om2d
            a['s_u'] += u2d; a['s_u2'] += u2d * u2d
            a['s_v'] += v2d; a['s_v2'] += v2d * v2d
            # S12: cross moment, so <u'v'> = s_uv/n - <u><v> is available
            # (Reynolds shear stress, gap plot B4; also the missing term in
            # the momentum-deficit drag).
            #
            # CONVENTION DEFECT FIXED 2026-08-07 (convention sweep, F7).
            # This line used to accumulate (u2d - U_inf) * v2d, i.e. the
            # ROTATIONAL product, while s_u two lines above accumulates the
            # TOTAL u2d. The consumer's central moment is then
            #     s_uv/n - <u><v> = <u'v'> - U <v>,
            # so every Reynolds-shear number carried a spurious free-stream
            # term of order U<v> (U = 2 here) which changes sign across the
            # centreline and can dominate and FLIP THE SIGN in the wake.
            # That is the exact 2026-08-07 incident CONVENTIONS section 13
            # was written after. Both accumulators are now TOTAL, so
            # <u'v'> = s_uv/n - <u><v> is true as written.
            #
            # (Adding a constant to u leaves the CENTRAL cross-moment
            # unchanged, so total-x-total and rotational-x-rotational are
            # equally valid -- what is not valid is one of each. The
            # spectra below stay on the rotational velocity for the
            # separate M4 reason stated there: excluding the U_inf DC.)
            a['s_uv'] += u2d * v2d
            a['s_Z'] += _shellsum(torch.abs(
                torch.fft.fft2(om2d * _vm)) ** 2)
            # M4: spectra on the ROTATIONAL velocity (U_inf DC excluded --
            # the uniform stream times the mask spectrum polluted low-k)
            a['s_E'] += _shellsum(
                torch.abs(torch.fft.fft2((u2d - U_inf) * _vm)) ** 2
                + torch.abs(torch.fft.fft2(v2d * _vm)) ** 2)
            # apodized companion (E(k) RULING item 3): identical fields,
            # Hann-tapered window instead of the sharp one. Restores
            # Z = k_phys^2 E to 1-3% for k >= 50 in the control; the
            # E_from_Z vs E_apod gap is the reported error bar on E.
            a['s_Z_ap'] += _shellsum(torch.abs(
                torch.fft.fft2(om2d * _tap)) ** 2)
            a['s_E_ap'] += _shellsum(
                torch.abs(torch.fft.fft2((u2d - U_inf) * _tap)) ** 2
                + torch.abs(torch.fft.fft2(v2d * _tap)) ** 2)
            a['n'] += 1
            if eta_pen is not None:
                # K&S Eq. 6, static obstacle: F = int (chi/eta)(u - u_s) dA
                a['forces'].append([
                    float(state_f.t),
                    float((chi_c * (u2d - us_x)).sum() * dA / eta_pen),
                    float((chi_c * (v2d - us_y)).sum() * dA / eta_pen),
                    U_inf])

    rows = []
    _band_masks = None
    _d1_masks = None
    probe_band_rows = []
    field_dump = []
    _region_valid_t = (torch.from_numpy(rd.region.astype(np.int64))
                       .to(dev)[valid_t]
                       if args.arm in ('nn', 'nngp') else None)
    # rarm state: previous WRAPPED source (S+p) for the AB cache inversion,
    # per-step float-tracking error, R transfer scalars + shell spectra
    rarm_prev_W = None
    rarm_err, rarm_scal, rarm_spec = [], [], []
    _kmagc_r = None
    if args.arm == 'rarm':
        _kyr = np.fft.fftfreq(args.coarse_n) * args.coarse_n
        _kmagc_r = np.rint(np.sqrt(_kyr[:, None] ** 2 + _kyr[None, :] ** 2)
                           ).astype(np.int64)
        _kmagc_r = np.clip(_kmagc_r, 0, args.coarse_n - 1)
    t_wall = time.time()
    vsum = int(rd.valid.sum())
    for it in range(n_steps):
        # ---- exact closure at the FINE trajectory ------------------------ #
        om_bar = filter_field(to_physical(state_f.qh))
        if args.arm != 'none' or args.dump_pi or it % args.metric_every == 0:
            J_f = solver_f.derivative.dealias(
                jacobian_pq(solver_f.operator, state_f))
            Jf_bar = filter_field(to_physical(J_f))
            state_tmp.qh = to_spectral(om_bar)
            state_tmp.update_uv()
            J_c = solver_c.derivative.dealias(
                jacobian_pq(solver_c.operator, state_tmp))
            pi_raw = Jf_bar - to_physical(J_c)
            if args.dump_pi:
                p0 = pi_raw[0]
                psi_c = to_physical(state_tmp.ph)[0]
                om_c = om_bar[0]
                pv = p0[valid_t].double()
                pi_scal.append([float(state_f.t),
                                float(pv.pow(2).mean().sqrt()),
                                float((om_c[valid_t].double() * pv).mean()),
                                float(-(psi_c[valid_t].double() * pv).mean())])
                pi_probe.append(p0[probe_iy, probe_ix].detach().cpu()
                                .numpy().astype(np.float32))
                if it % 10 == 0:
                    ph2 = np.abs(np.fft.fft2(
                        p0.detach().cpu().numpy())) ** 2
                    pi_spec.append(np.bincount(
                        kmagc.ravel(), weights=ph2.ravel(),
                        minlength=args.coarse_n)[:args.coarse_n]
                        .astype(np.float32))
                    if args.arm in ('nn', 'nngp') and cur['pih'] is not None:
                        # Pi_NN shell spectrum series (post-mortem item 8;
                        # population: full coarse field, same as pi spec)
                        _pn2 = np.abs(np.fft.fft2(to_physical(
                            cur['pih'])[0].detach().cpu().numpy())) ** 2
                        pinn_spec.append(np.bincount(
                            kmagc.ravel(), weights=_pn2.ravel(),
                            minlength=args.coarse_n)[:args.coarse_n]
                            .astype(np.float32))
            if args.arm == 'pres':
                # full explicit-source defect at the fine trajectory:
                # G[dealias_f(BC_f + Br_f + J_f)] - dealias_c(BC_c + Br_c
                # + J_c)(omega_bar) = Pi + P_res (linearity of dealias).
                # The coarse-side eval must not see our own injection
                # patch -- zero it for the call.
                Sf = solver_f.operator.source(state_f)
                if getattr(solver_f.operator, 'split_patch_list', None):
                    Sf = Sf + solver_f.operator.split_source(state_f)
                _save = cur['pih']
                cur['pih'] = torch.zeros_like(state_tmp.qh)
                Sc = solver_c.operator.source(state_tmp)
                if getattr(solver_c.operator, 'split_patch_list', None):
                    Sc = Sc + solver_c.operator.split_source(state_tmp)
                cur['pih'] = _save
                defect = filter_field(to_physical(Sf)) - to_physical(Sc)
                # same valid-mask ruling as raw: the sponge-region part of
                # P_res is excluded BY DESIGN (mask = corrupted zones; the
                # Brinkman ring's outer, valid part is retained)
                pi_inj = torch.where(valid_t, defect[0],
                                     torch.zeros_like(defect[0]))[None]
                pi_raw = defect            # probes/rms record the injected
            elif args.arm == 'raw':
                # VALID-mask ruling (Sanaa 2026-08-03): the mask exists to
                # exclude numerically corrupted zones from BOTH inputs and
                # closure fields -- the raw arm zeroes outside valid exactly
                # like rollout_piff D2 and the ylp75 arm.
                pi_inj = torch.where(valid_t, pi_raw[0],
                                     torch.zeros_like(pi_raw[0]))[None]
            elif args.arm == 'ylp75':
                z = torch.where(valid_t, pi_raw[0],
                                torch.zeros_like(pi_raw[0]))
                z = torch.from_numpy(
                    ylp75_taper(z.detach().cpu().numpy().astype(np.float64))
                ).to(dev, pi_raw.dtype)[None]
                pi_inj = z
            elif args.wrap_null and args.arm == 'none':
                cur['pih'] = torch.zeros_like(state_c.qh)
                pi_inj = None
            elif args.arm in ('nn', 'nngp'):
                # section-4 hook identity: the SAME cur['pih'] injection
                # point as every other arm -- only the source differs.
                # ClosureForcing returns spectral, valid-masked, no
                # dealias, no prediction filter (chain='none').
                cur['pih'] = forcing(state_c)
                if args.clip_backscatter:
                    _pcl = to_physical(cur['pih'])
                    _psc = to_physical(state_c.ph)
                    _bs = (-(_psc * _pcl)) > 0        # backscatter px
                    _clip_frac = float(_bs[0][valid_t].double().mean())
                    _pcl = torch.where(_bs, torch.zeros_like(_pcl), _pcl)
                    cur['pih'] = to_spectral(_pcl)
                if args.nn_dealias:
                    # case #1: injection dealiased LIKE A SOURCE (clone:
                    # the solver dealias mutates in place)
                    cur['pih'] = solver_c.derivative.dealias(
                        cur['pih'].clone())
                if args.nn_lowk_cut > 0:
                    # case #3 (revised): kill radial k < cut only; NO
                    # dealias otherwise
                    cur['pih'] = cur['pih'] * (
                        _kmag0 >= args.nn_lowk_cut)
                if args.nn_band_gain:
                    if _gain2d is None:
                        _gain2d = torch.ones_like(_kmag0)
                        for _seg in args.nn_band_gain.split(','):
                            _lo, _hi, _g = _seg.split(':')
                            _gain2d = torch.where(
                                (_kmag0 >= float(_lo))
                                & (_kmag0 < float(_hi)),
                                torch.full_like(_gain2d, float(_g)),
                                _gain2d)
                        print('[convention] nn band-gain ACTIVE: '
                              + args.nn_band_gain, flush=True)
                    cur['pih'] = cur['pih'] * _gain2d
                # A5 (Sanaa bug-check list): a single non-finite prediction
                # must never enter the state and get blamed on dynamics
                assert bool(torch.isfinite(cur['pih']).all()), (
                    f'Pi_NN non-finite BEFORE injection at step {it} -- '
                    f'model output, not dynamics')
                pi_inj = None
                if it == 0:
                    _bb = float(torch.abs(cur['pih'][0])[
                        _kmag0 > k_dealias].sum())
                    if args.nn_dealias:
                        assert _bb == 0.0, ('nn-dealias requested but '
                                            'band content survived')
                        print('[convention] nn injection DEALIASED like '
                              'a source (case #1)', flush=True)
                    else:
                        # weak guard by design (review B F4)
                        assert _bb > 0, 'nn bypass dead: field empty'
                        print(f'[convention] nn bypass LIVE: |coef|sum '
                              f'above k_dealias = {_bb:.3e}', flush=True)
                    if args.nn_lowk_cut > 0:
                        print(f'[convention] nn low-k cut: k < '
                              f'{args.nn_lowk_cut:g} zeroed (case #3)',
                              flush=True)
            else:
                pi_inj = None
            if pi_inj is not None:
                cur['pih'] = to_spectral(pi_inj)
                if it == 0:
                    _bb = float(torch.abs(cur['pih'][0])[
                        _kmag0 > k_dealias].sum())
                    assert _bb > 0, 'bypass dead: injected Pi has no '                         'content above k_dealias'
                    print(f'[convention] bypass LIVE: injected Pi band '
                          f'|coef|sum above k_dealias = {_bb:.3e}',
                          flush=True)
        # ---- D5-lite band forensics (per step, BEFORE stepping) ---------- #
        if args.probe_band:
            if _band_masks is None:
                _band_masks = tmetrics.band_masks(args.coarse_n, dev,
                                                  k_dealias)
            _sb = float(torch.abs(
                state_c.qh[0][_kmag0 > k_dealias]).pow(2).sum())
            _wb = tmetrics.windowed_bandpass(
                to_physical(state_c.qh)[0], valid_t,
                _band_masks['k240_nyq'])
            _wb2 = float(_wb[valid_t].double().pow(2).sum())
            _pb = (float(torch.abs(
                cur['pih'][0][_kmag0 > k_dealias]).pow(2).sum())
                   if args.arm != 'none' and cur['pih'] is not None
                   else 0.0)
            _tb = tmetrics.windowed_bandpass(
                om_bar[0], valid_t, _band_masks['k240_nyq'])
            probe_band_rows.append([it, float(state_f.t), _sb, _wb2, _pb,
                                    float(_tb[valid_t].double()
                                          .pow(2).sum())])
        # ---- field-pair dump (Sanaa 2026-08-04): VALID-MASKED, f32 ------- #
        # early-fine schedule (post-mortem item 12: steps 0/10/100 must
        # exist): every 10 to step 100, every 100 to step 1000, then the
        # requested cadence
        _fd_due = (args.dump_fields and (
            (it <= 100 and it % 10 == 0)
            or (it <= 1000 and it % 100 == 0)
            or it % args.dump_fields == 0))
        if _fd_due:
            _fa = torch.where(valid_t, to_physical(state_c.qh)[0],
                              torch.zeros_like(om_bar[0]))
            _ft = torch.where(valid_t, om_bar[0],
                              torch.zeros_like(om_bar[0]))
            field_dump.append((it, float(state_f.t),
                               _fa.detach().cpu().numpy().astype(np.float32),
                               _ft.detach().cpu().numpy().astype(np.float32)))
        # ---- metrics (BEFORE stepping: it=0 row must be the IC) ---------- #
        # A1/A4 (audit 2026-08-04): definitions live in metrics.py (single
        # source, L009); fine early cadence resolves the cliffs.
        if tmetrics.metric_due(it, args.metric_every):
            if _band_masks is None:
                _band_masks = tmetrics.band_masks(args.coarse_n, dev,
                                                  k_dealias)
            row = tmetrics.metric_row(to_physical(state_c.qh)[0], om_bar[0],
                                      valid_t, _band_masks)
            corr, rel = row['corr'], row['rel']
            corr_lp, rel_lp = row['corr_k100'], row['rel_k100']
            row.update(step=it, t=float(state_f.t),
                       pi_rms=float(pi_raw[0][valid_t].double().pow(2)
                                    .mean().sqrt())
                       if args.arm != 'none' or it % args.metric_every == 0
                       else float('nan'))
            if args.arm in ('nn', 'nngp'):
                # section-7 on-trajectory a-priori drift: Pi_NN(state(t))
                # vs the on-the-fly TRUE Pi(t) (pi_raw = Jf_bar - J_c);
                # population: valid mask. Under --clip-backscatter the
                # drift is of the INJECTED (clipped) field, stated.
                if args.clip_backscatter:
                    row['clip_frac'] = _clip_frac
                _pp = to_physical(cur['pih'])[0][valid_t].double()
                _tt = pi_raw[0][valid_t].double()
                row['pi_drift_corr'] = float(
                    (_pp * _tt).sum()
                    / (_pp.norm() * _tt.norm()).clamp_min(1e-30))
                row['pi_rms_ratio'] = float(
                    _pp.pow(2).mean().sqrt()
                    / _tt.pow(2).mean().sqrt().clamp_min(1e-30))
                # PURE a-priori along the trajectory (Sanaa 2026-08-04):
                # Pi_NN evaluated AT THE FILTERED TRUTH STATE (state_tmp
                # holds om_bar(t_n), uv-synced) vs true Pi at that same
                # state -- no state-feedback contamination. Separates
                # off-manifold model sensitivity (drift collapses, apriori
                # holds) from input breakage (both collapse).
                _sv_gp = forcing.last_gp
                with torch.no_grad():
                    _fh_ap = forcing._nn_forcing(state_tmp, float(state_f.t))
                forcing.last_gp = _sv_gp
                _pa = to_physical(_fh_ap)[0][valid_t].double()
                row['pi_apriori_corr'] = float(
                    (_pa * _tt).sum()
                    / (_pa.norm() * _tt.norm()).clamp_min(1e-30))
                row['pi_apriori_rms_ratio'] = float(
                    _pa.pow(2).mean().sqrt()
                    / _tt.pow(2).mean().sqrt().clamp_min(1e-30))
                # ---- standing battery (Sanaa list B3/C1/C2/D1) --------
                # populations: valid mask; conventions stated per column.
                _pinn2d = to_physical(cur['pih'])[0]
                _ptru2d = pi_raw[0]
                _omv = om_bar[0][valid_t].double()
                # C1: LOCAL enstrophy backscatter (om_bar*Pi > 0) fraction
                # + mean positive amplitude, NN vs true (Sanaa convention;
                # the CLIP uses the ENERGY criterion -psi*Pi>0 -- both
                # stated, deliberately different)
                for _tag, _f2 in (('nn', _pinn2d), ('true', _ptru2d)):
                    _wp = _omv * _f2[valid_t].double()
                    _pos = _wp > 0
                    row[f'c1_bsfrac_{_tag}'] = float(_pos.double().mean())
                    row[f'c1_bsamp_{_tag}'] = (
                        float(_wp[_pos].mean()) if bool(_pos.any())
                        else 0.0)
                # C2: formation-lobe (region 0) mean om*Pi, NN vs true
                _r0 = _region_valid_t == 0
                if bool(_r0.any()):
                    for _tag, _f2 in (('nn', _pinn2d), ('true', _ptru2d)):
                        _wp0 = (_omv * _f2[valid_t].double())[_r0]
                        row[f'c2_form_omPi_{_tag}'] = float(_wp0.mean())
                        # per-lobe pos/neg SEPARATE (L005: no sign-crossing
                        # net ratios)
                        row[f'c2_form_omPi_pos_{_tag}'] = (
                            float(_wp0[_wp0 > 0].mean())
                            if bool((_wp0 > 0).any()) else 0.0)
                        row[f'c2_form_omPi_neg_{_tag}'] = (
                            float(_wp0[_wp0 < 0].mean())
                            if bool((_wp0 < 0).any()) else 0.0)
                # B3: regional Pi_NN rms (formation/wake/rest)
                for _rid in (0, 1, 2):
                    _sr = _region_valid_t == _rid
                    row[f'b3_pinn_rms_reg{_rid}'] = (
                        float(_pinn2d[valid_t].double()[_sr]
                              .pow(2).mean().sqrt())
                        if bool(_sr.any()) else float('nan'))
                # D1: band-resolved energy injection -<psi,Pi> (k<=5,
                # 5-15, 15-30, >30; valid-windowed band-pass per L013;
                # psi = ARM state for NN (actual injection), TRUTH state
                # for true (reference) -- self-consistent pairs)
                if _d1_masks is None:
                    _kmf = tmetrics.kmag_full(args.coarse_n, dev)
                    _d1_masks = {'k5': _kmf <= 5.0,
                                 'k5_15': (_kmf > 5.0) & (_kmf <= 15.0),
                                 'k15_30': (_kmf > 15.0) & (_kmf <= 30.0),
                                 'k30p': _kmf > 30.0}
                _psi_arm = to_physical(state_c.ph)[0][valid_t].double()
                _psi_tru = to_physical(state_tmp.ph)[0][valid_t].double()
                for _bk, _bm in _d1_masks.items():
                    _bn = tmetrics.windowed_bandpass(
                        _pinn2d, valid_t, _bm)[valid_t].double()
                    _bt = tmetrics.windowed_bandpass(
                        _ptru2d, valid_t, _bm)[valid_t].double()
                    row[f'd1_inj_nn_{_bk}'] = float(-(_psi_arm * _bn).mean())
                    row[f'd1_inj_true_{_bk}'] = float(
                        -(_psi_tru * _bt).mean())
                    # enstrophy leg (Sanaa post-mortem block 1 item 4)
                    row[f'd1_ens_nn_{_bk}'] = float((_omv * _bn).mean())
                    row[f'd1_ens_true_{_bk}'] = float(
                        (om_bar[0][valid_t].double() * _bt).mean())
                if args.arm == 'nngp' and forcing.last_gp is not None:
                    # GP calibration coverage on-trajectory (logged, not
                    # gating): z = (Pi_true - Pi_pred)/sigma_cal per region
                    _z = ((_tt - _pp)
                          / forcing.last_gp['sig_gp_phys_cal']
                          .clamp_min(1e-30))
                    _regv = _region_valid_t
                    for _rid in (0, 1, 2):
                        _sel = _regv == _rid
                        row[f'z2_reg{_rid}'] = (
                            float(_z[_sel].pow(2).mean())
                            if bool(_sel.any()) else float('nan'))
            rows.append(row)
            if it == 0:
                assert corr > 0.999999, f'IC correlation {corr} != 1'
                print(f'[tandem] IC correlation = {corr:.9f} OK', flush=True)
            if it % (args.metric_every * 10) == 0:
                print(f'[tandem] step {it}/{n_steps} t={float(state_f.t):.3f} '
                      f'corr={corr:.4f} rel={rel:.3e} '
                      f'corr_k100={corr_lp:.4f} rel_k100={rel_lp:.3e} '
                      f'({(time.time()-t_wall):.0f}s)', flush=True)
        # ---- a-posteriori statistics (arm state + filtered truth) -------- #
        if stats is not None and it % args.stats_every == 0:
            state_tmp.qh = to_spectral(om_bar)
            state_tmp.update_uv()
            state_c.update_uv()
            stats_step('arm', to_physical(state_c.qh)[0], state_c)
            stats_step('truth', om_bar[0], state_tmp)
            if eta_pen is not None:
                # physical truth force: FINE penalized state, fine chi
                state_f.update_uv()
                _Uf = float(np.interp(float(state_f.t), _utab[0], _utab[1]))
                _uf = to_physical(state_f.uh)[0].double() + _Uf
                _vf = to_physical(state_f.vh)[0].double()
                stats['truth_fine_forces'].append([
                    float(state_f.t),
                    float((chi_f * _uf).sum() * dA_f / eta_pen),
                    float((chi_f * _vf).sum() * dA_f / eta_pen),
                    _Uf])
        # ---- lockstep, isolated AB caches -------------------------------- #
        qgmod.AB2 = ab_f
        solver_f.step(state_f)
        if args.arm == 'rarm':
            # R-ARM (Sanaa D5 spec, fired 2026-08-04): solve for the exact
            # per-step residual R_n such that the coarse step lands ON the
            # filtered truth, THROUGH the solver's own AB2+CN2 (deployed
            # semantics: step0 src_eff = W_0; else 3/2 W_n - 1/2 W_{n-1};
            # CN2: qh' = [qh(1+dt L/2) + dt src_eff]/(1 - dt L/2)).
            # Any deviation beyond float precision localizes a mechanical
            # bug -- this converts "components certified" to "loop
            # certified".
            T_next = to_spectral(filter_field(to_physical(state_f.qh)))
            _Lv = solver_c.implicit_linear_operator.value
            src_needed = (T_next * (1 - 0.5 * dt * _Lv)
                          - state_c.qh * (1 + 0.5 * dt * _Lv)) / dt
            cur['pih'] = None                    # S_n = bare dealiased sum
            S_n = _orig_source(state_c)
            if rarm_prev_W is None:              # AB cache startup: [1]
                p_n = src_needed - S_n
            else:                                # [3/2, -1/2]
                p_n = (2.0 / 3.0) * (src_needed + 0.5 * rarm_prev_W) - S_n
            cur['pih'] = p_n
            rarm_prev_W = S_n + p_n
            # transfers of R evaluated on FILTERED fields (Sanaa order):
            # same scalars as the true-closure eval, SAME time registration
            # (pre-step t_n fields -- review #1 parity fix): state_tmp
            # still holds om_bar(t_n) from the closure-calc block above.
            r_phys = to_physical(p_n)[0]
            _psb = to_physical(state_tmp.ph)[0]
            _omb = om_bar[0]
            rv_ = r_phys[valid_t].double()
            rarm_scal.append([
                float(state_f.t),
                float(rv_.pow(2).mean().sqrt()),
                float((_omb[valid_t].double() * rv_).mean()),
                float(-(_psb[valid_t].double() * rv_).mean())])
            if it % 10 == 0:
                _rp2 = np.abs(np.fft.fft2(
                    r_phys.detach().cpu().numpy())) ** 2
                rarm_spec.append(np.bincount(
                    _kmagc_r.ravel(), weights=_rp2.ravel(),
                    minlength=args.coarse_n)[:args.coarse_n]
                    .astype(np.float32))
        qgmod.AB2 = ab_c
        solver_c.step(state_c)
        if args.arm == 'rarm':
            _tden = float(torch.abs(T_next).max())
            rarm_err.append(float(torch.abs(state_c.qh - T_next).max())
                            / max(_tden, 1e-300))
        if not torch.isfinite(state_c.qh).all() or \
           not torch.isfinite(state_f.qh).all():
            print(f'[tandem] NON-FINITE at step {it} -- aborting', flush=True)
            break
    else:
        # L016: "final" must be evaluated at the ACTUAL final state -- one
        # closing row after the last step (old behaviour dropped up to
        # metric_every-1 evolved steps from the reported finals).
        if _band_masks is not None:
            # M1 (night sweep): om_bar was last computed BEFORE the final
            # step -- refresh it so 'final' truly compares same-time states
            om_bar = filter_field(to_physical(state_f.qh))
            row = tmetrics.metric_row(to_physical(state_c.qh)[0], om_bar[0],
                                      valid_t, _band_masks)
            row.update(step=n_steps, t=float(state_f.t), pi_rms=float('nan'))
            if args.arm in ('nn', 'nngp'):
                # consistent CSV schema (review B F3): closing row carries
                # the drift/z2 keys as nan, never blank cells
                _c2keys = (('c2_form_omPi_nn', 'c2_form_omPi_true',
                            'c2_form_omPi_pos_nn', 'c2_form_omPi_neg_nn',
                            'c2_form_omPi_pos_true', 'c2_form_omPi_neg_true')
                           if bool((_region_valid_t == 0).any()) else ())
                for _k in _c2keys:
                    row[_k] = float('nan')
                for _k in ('pi_drift_corr', 'pi_rms_ratio',
                           'pi_apriori_corr', 'pi_apriori_rms_ratio',
                           'c1_bsfrac_nn', 'c1_bsamp_nn', 'c1_bsfrac_true',
                           'c1_bsamp_true', 'b3_pinn_rms_reg0',
                           'b3_pinn_rms_reg1', 'b3_pinn_rms_reg2',
                           'd1_inj_nn_k5', 'd1_inj_true_k5',
                           'd1_inj_nn_k5_15', 'd1_inj_true_k5_15',
                           'd1_inj_nn_k15_30', 'd1_inj_true_k15_30',
                           'd1_inj_nn_k30p', 'd1_inj_true_k30p',
                           'd1_ens_nn_k5', 'd1_ens_true_k5',
                           'd1_ens_nn_k5_15', 'd1_ens_true_k5_15',
                           'd1_ens_nn_k15_30', 'd1_ens_true_k15_30',
                           'd1_ens_nn_k30p', 'd1_ens_true_k30p'):
                    row[_k] = float('nan')
                if args.clip_backscatter:
                    row['clip_frac'] = float('nan')
                if args.arm == 'nngp':
                    for _rid in (0, 1, 2):
                        row[f'z2_reg{_rid}'] = float('nan')
            rows.append(row)

    if args.arm == 'rarm' and rarm_err:
        _re = np.array(rarm_err, dtype=np.float64)
        np.savez(outdir / 'rarm_timeseries.npz',
                 scal=np.array(rarm_scal, dtype=np.float64),
                 scal_cols=np.array(['t', 'rms_R_valid', 'omR_valid',
                                     'negpsiR_valid']),
                 err_rel=_re,
                 spec_every10=np.array(rarm_spec, dtype=np.float32),
                 note='R = exact per-step residual through deployed AB2+CN2.'
                      ' Populations (L001): scal = valid mask;'
                      ' spec_every10 = FULL coarse field (unmasked), like'
                      ' pi_timeseries spec -- do not compare against'
                      ' valid-masked spectra.')
        print(f'[rarm] float-tracking rel err: median {np.median(_re):.3e} '
              f'max {_re.max():.3e} over {len(_re)} steps', flush=True)
        # certification: coarse == filtered truth to float precision.
        # f64 spectral ops through one solve: ~1e-13; 1e-10 ceiling leaves
        # margin without hiding a real leak (a term bug shows as >1e-6).
        assert _re.max() < 1e-10, (
            f'R-ARM CERTIFICATION FAIL: max per-step rel err {_re.max():.3e}'
            f' >= 1e-10 -- a stepping/injection term is mechanically '
            f'inconsistent; localize via the first step where err jumps.')
        print('[rarm] LOOP CERTIFIED: coarse tracks filtered truth to '
              'float precision through the deployed AB2+CN2', flush=True)
    if args.dump_fields and field_dump:
        np.savez_compressed(
            outdir / 'fields.npz',
            steps=np.array([f[0] for f in field_dump]),
            t=np.array([f[1] for f in field_dump]),
            om_arm=np.stack([f[2] for f in field_dump]),
            om_truth=np.stack([f[3] for f in field_dump]),
            note='VALID-MASKED (zeroed outside rd.valid) coarse state vs '
                 'filtered truth, f32 for display; population stated')
        print(f'[tandem] fields.npz written ({len(field_dump)} pairs)',
              flush=True)
    if args.probe_band and probe_band_rows:
        np.savez(outdir / 'probe_band.npz',
                 rows=np.array(probe_band_rows, dtype=np.float64),
                 cols=np.array(['it', 't', 'state_band_spec_p2',
                                'state_band_windowed_p2', 'pih_band_p2',
                                'truth_band_windowed_p2']),
                 note='spectral = rfft2 forward-norm |coef|^2 sum over '
                      'kmag>k_dealias (UNWINDOWED); windowed = L013 '
                      'valid-window band power (zb num/denominator)')
        print(f'[tandem] probe_band.npz written '
              f'({len(probe_band_rows)} steps)', flush=True)
    if not rows:
        sys.exit('[tandem] no metric rows recorded (n_steps too small?) '
                 '-- refusing to write empty outputs')
    with open(outdir / 'progress.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if args.dump_pi and pi_scal:
        np.savez_compressed(
            outdir / 'pi_timeseries.npz',
            scal=np.array(pi_scal, dtype=np.float64),
            scal_cols=np.array(['t', 'rms_valid', 'omPi_valid',
                                'negpsiPi_valid']),
            probes=np.array(pi_probe, dtype=np.float32),
            probe_iy=probe_iy.cpu().numpy(), probe_ix=probe_ix.cpu().numpy(),
            probe_region=np.array(probe_reg),
            spec_every10=np.array(pi_spec, dtype=np.float32),
            pinn_spec_every10=(np.array(pinn_spec, dtype=np.float32)
                               if pinn_spec else np.zeros(0, np.float32)))
    if stats is not None:
        sv = {}
        for tag in ('arm', 'truth'):
            a = stats[tag]
            n = max(a['n'], 1)
            for key in ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2',
                        's_uv', 's_Z', 's_E', 's_Z_ap', 's_E_ap'):
                sv[f'{tag}_{key}'] = (a[key] / n).cpu().numpy()
            sv[f'{tag}_n'] = a['n']
            # E(k) RULING: ship the reported E and the mandatory residual
            # NEXT TO the raw channels, so no consumer can plot a
            # contaminated tail without the evidence in the same file.
            _kps = tmetrics.k_phys_shell(nsh, float(solver_c.grid.Lx))
            sv[f'{tag}_E_from_Z'] = tmetrics.energy_from_enstrophy(
                sv[f'{tag}_s_Z'], _kps)
            sv[f'{tag}_E_from_Z_ap'] = tmetrics.energy_from_enstrophy(
                sv[f'{tag}_s_Z_ap'], _kps)
            _r, _kb = tmetrics.spectral_identity_residual(
                sv[f'{tag}_s_Z'], sv[f'{tag}_s_E'], _kps)
            _r_ap, _kb_ap = tmetrics.spectral_identity_residual(
                sv[f'{tag}_s_Z_ap'], sv[f'{tag}_s_E_ap'], _kps)
            sv[f'{tag}_identity_residual'] = _r
            sv[f'{tag}_identity_residual_ap'] = _r_ap
            sv[f'{tag}_k_identity_break'] = _kb
            sv[f'{tag}_k_identity_break_ap'] = _kb_ap
            print(f'[tandem][stats] {tag}: Z=k_phys^2 E holds to '
                  f'k={_kb} (sharp window), k={_kb_ap} (apodized) '
                  f'of {nsh - 1}', flush=True)
            # C1 (audit 2026-08-04, L010): the coarse-chi force integral on
            # the filtered (non-penalty-equilibrated) truth field is known
            # 50-100x inflated -- never store it under a neutral key
            fkey = (f'{tag}_forces' if tag != 'truth'
                    else 'truth_forces_UNPHYSICAL_coarsechi_debug')
            sv[fkey] = np.array(a['forces'], dtype=np.float64)
        sv['truth_fine_forces'] = np.array(stats['truth_fine_forces'],
                                           dtype=np.float64)
        sv['chi'] = chi_c.cpu().numpy()
        sv['geom'] = np.array([float(rd.x_c), float(rd.y_c),
                               float(rd.dx), float(rd.dy), float(rd.D)])
        sv['eta_pen'] = eta_pen if eta_pen is not None else np.nan
        sv['stats_every'] = args.stats_every
        sv['n_valid'] = int(valid_t.sum())
        sv['population'] = ('spectra valid-masked (m^2=m) [sharp] and '
                            'Hann-tapered on the same valid support '
                            '[_ap channels]; fields full coarse')
        # CONVENTIONS section 13 / convention sweep F7: the consumer cannot
        # tell from the arrays whether s_uv pairs with s_u, so the run
        # DECLARES it. 'total' means s_u, s_v and s_uv are all built from
        # the total velocity, so <u'v'> = s_uv/n - <u><v> holds as written.
        # pp_data.Case.reynolds_stress refuses to serve <u'v'> without
        # this key -- runs written before 2026-08-07 carry a mismatched
        # pair (s_u total, s_uv rotational) and are correctly withheld.
        sv['uv_convention'] = 'total'
        sv['velocity_convention'] = (
            'moment maps s_u,s_u2,s_v,s_v2,s_uv are TOTAL (u_rot + U_inf); '
            'spectra s_E/s_E_ap are on the ROTATIONAL velocity (M4: the '
            'U_inf DC times the mask spectrum polluted low-k)')
        sv['shell_count'] = _shell_cnt
        sv['taper_w2'] = _tap_w2
        sv['taper_cells'] = _tap_cells
        # self-describing axes + conventions (L009/L019): a consumer must
        # never re-derive k_phys or guess the corner handling
        for _k, _v in tmetrics.spectra_meta(
                args.coarse_n, float(solver_c.grid.Lx), float(rd.D),
                float(rd.dx), k_dealias=k_dealias).items():
            sv[f'spec_{_k}'] = _v
        np.savez_compressed(outdir / 'stats.npz', **sv)
        print(f'[tandem] stats.npz written ({stats["arm"]["n"]} samples)',
              flush=True)
    meta = dict(arm=args.arm, run_dir=str(args.run_dir), t_start=t_start,
                frame=int(i0),
                band_convention=band_convention,
                coarse_mask=args.coarse_mask,
                dt=dt, n_steps=n_steps, scale=scale, alpha=meta_alpha,
                delta_les=meta_dles, periods=args.periods,
                coarse_n=args.coarse_n, T_shed=T_shed,
                metric_version=tmetrics.METRIC_VERSION,
                final_corr=rows[-1]['corr'], final_rel=rows[-1]['rel'])
    if forcing is not None:
        meta['nn'] = {'ckpt': str(args.nn_ckpt), **art_hashes,
                      'forcing_manifest': forcing.manifest(),
                      'gp_active': forcing.gp is not None,
                      'nn_dealias': bool(args.nn_dealias),
                      'nn_lowk_cut': float(args.nn_lowk_cut),
                      'clip_backscatter': bool(args.clip_backscatter)}
    if cert32 is not None:
        meta['jac32_certification'] = cert32
    (outdir / 'summary.json').write_text(json.dumps(meta, indent=1))
    print(f"[tandem] done: final corr={rows[-1]['corr']:.4f} "
          f"rel={rows[-1]['rel']:.3e} -> {outdir}", flush=True)


if __name__ == '__main__':
    main()
