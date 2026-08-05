"""nr_cert_orders123.py -- ORDERS 1-3 of the noreflection 256^2 rollout
certification (Sanaa 2026-08-05). Runs on ORCD, CPU, ~2 min.

ORDER 1  SPONGE PARITY
  1a config vintage: member config.yaml (what the rollout solver is built
     from) vs DNS_FR_params.yaml (the AS-RUN record of the ensemble fine
     run) on qg.bc + qg.pde keys -- the rig's section-1 pattern
     (path-valued keys excluded from value comparison; L008
     cross-boundary: two independently produced files).
  1b implementation parity: sha256 of the installed bc.py recorded (the
     mseas ensemble copy hash is compared by the orchestrator).
  1c functional: the sponge term evaluated on one real state by the
     ROLLOUT solver (BC patch) vs an INDEPENDENT numpy reconstruction
     from the config-declared parameters (xi^3 per-side ramps + seam
     tent, MAX composition, term = -sigma_max * FFT[mask * omega]).
     rel < 1e-12 required. Cross-boundary: production torch path vs
     independent numpy path (L008, L011 note: this one check is a
     DELIBERATE independent reconstruction, per the order's wording).

ORDER 2  JAC32 GATES a-d + e, at 256^2, IN the rollout configuration
  (j32 built from the rollout solver's own derivative/inv_laplacian/L;
  gate-b reference = the rollout solver's own jacobian_pq patch on a
  BC-refreshed state; gate-c = rebuilt 2x-oversampled exact reference
  with vacuity guard). Gate-e (NEW, closes the 2026-08-05 certification
  gap): mean-advection parity -- the full rollout source minus the
  solver's own path (pinned jacobian_pq) on a band-limited state,
  rel < 1e-12. This is the machine check that would have caught the
  dropped-U defect.

ORDER 3  IC PROVENANCE + GRID + NO-JACOBIAN-DEALIAS
  IC state byte-derived from the NEW filtered product (frame content
  compare, FFT-roundtrip floor); product manifest fields recorded;
  grid 256^2 end-to-end; spectral probe: above-cut content injected
  through the Jacobian path is NOT masked (and the coarse dealias WOULD
  have zeroed it -- non-vacuity, L008).

L017: sha256 stamps of every load-bearing file recorded in the JSON.
Population statement (L001): functional checks use full-grid fields
(operator-level identities, not statistics); the IC compare reports both
full-grid and valid-population numbers.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import CoarseRollout, sha256_file, valid_mask_from_chi


def main():
    member = Path(sys.argv[1])
    product = sys.argv[2] if len(sys.argv) > 2 else \
        'DNS_LES_s8_specg_jac32_dl15.npz'
    out = member / 'NR_cert'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    R = {'when': time.strftime('%Y-%m-%d %H:%M:%S'),
         'member': str(member), 'product': product}

    # ---------- L017 provenance stamps ----------
    import qg
    qg_root = Path(qg.__file__).parent
    R['hashes'] = {
        'product_npz': sha256_file(member / product),
        'config_yaml': sha256_file(member / 'config.yaml'),
        'U_of_t_npz': sha256_file(member / 'U_of_t.npz'),
        'bc_py': sha256_file(qg_root / '_input/sources/bc.py'),
        'qg_solver_py': sha256_file(qg_root / 'solver/qg.py'),
        'imex_py': sha256_file(qg_root / 'solver/integrator/imex.py'),
        'operator_init_py': sha256_file(
            qg_root / 'solver/opt/operator/__init__.py'),
        'jacobian_py': sha256_file(qg_root / 'solver/opt/operator/jacobian.py'),
        'derivative_py': sha256_file(qg_root / 'solver/opt/derivative.py'),
        'jacobian32_py': sha256_file(HERE / 'jacobian32.py'),
        'nr_common_py': sha256_file(HERE / 'nr_common.py'),
        'this_script': sha256_file(__file__),
    }

    # ---------- build the rollout construction ----------
    C = CoarseRollout(member, product, device='cpu', with_U=True)
    solver, N = C.solver, C.N
    to_physical, to_spectral = C.to_physical, C.to_spectral

    # =========== ORDER 1a: config vintage vs as-run params ===========
    import yaml
    from omegaconf import OmegaConf
    pp = member / 'DNS_FR_params.yaml'
    assert pp.exists(), f'{pp} missing -- sync it from mseas first'
    R['hashes']['DNS_FR_params_yaml'] = sha256_file(pp)
    prm = yaml.safe_load(open(pp))
    cfg_bc = OmegaConf.to_container(C.cfg.qg.bc, resolve=True)
    cfg_pde = OmegaConf.to_container(C.cfg.qg.pde, resolve=True)
    path_keys = {'inlet_table'}
    mismatch = []
    compared = 0
    for sect, cfg_d in (('bc', cfg_bc), ('pde', cfg_pde)):
        rec = prm.get(sect, {})
        assert rec, f'as-run params has no {sect} section'
        for k, v in rec.items():
            if k in path_keys:
                continue
            if k in cfg_d:
                compared += 1
                if json.dumps(cfg_d[k], sort_keys=True, default=str) != \
                   json.dumps(v, sort_keys=True, default=str):
                    mismatch.append(f'{sect}.{k}: run={v} cfg={cfg_d[k]}')
    R['order1_vintage'] = {'keys_compared': compared, 'mismatches': mismatch}
    assert not mismatch, ('ORDER-1 VINTAGE MISMATCH (rollout solver is not '
                          'the ensemble vintage): ' + '; '.join(mismatch))
    print(f'[O1a] vintage OK: {compared} bc/pde keys equal between '
          f'config.yaml and DNS_FR_params.yaml', flush=True)

    # =========== ORDER 1c: functional sponge parity ===========
    j0 = C.frame_index(45.0)
    om0 = C.om_bar[j0].astype(np.float64)
    st = C.make_state(om0, C.times[j0])
    op = solver.operator
    bc_term = op.patch_list[0](op, st).clone()      # production path
    # independent numpy reconstruction from config-declared parameters
    bc = cfg_bc
    sig_max = float(bc['sigma_max'])
    x_left = float(bc.get('x_left', 0.05))
    width = float(bc.get('width', 0.025))
    seam = float(bc.get('seam_width', 0.025))
    x = np.linspace(0.0, 1.0, N)
    X = x[None, :]
    Y = np.linspace(0.0, 1.0, N)[:, None]
    ramps = [np.clip((x_left - X) / x_left, 0.0, None) ** 3 * np.ones((N, N)),
             np.clip((X - (1.0 - width)) / width, 0.0, None) ** 3
             * np.ones((N, N))]
    # seam tent: two adjacent bands at y in [1-2w, 1], up-then-down ramp
    y0 = 1.0 - 2.0 * seam
    m1 = ((Y > y0) & (Y < y0 + seam)) * (Y - y0) / seam
    m2 = ((Y > y0 + seam) & (Y < y0 + 2 * seam)) * ((y0 + 2 * seam) - Y) / seam
    ramps.append((np.ones((1, N)) * (m1 + m2)) ** 3)
    mask = np.clip(np.maximum.reduce(ramps), 0.0, 1.0)
    indep = -sig_max * np.fft.rfft2(mask * om0, norm='forward')
    got = bc_term[0].cpu().numpy()
    rel = float(np.abs(got - indep).max() / max(np.abs(indep).max(), 1e-300))
    R['order1_functional'] = {
        'rel': rel, 'sigma_max': sig_max, 'eta_eff': 1.0 / sig_max,
        'sigma_max_dt': sig_max * C.dt,
        'convention': ('-sigma_max*FFT[mask*omega], mask = max(xi^3 ramps: '
                       f'left {x_left}, right width {width}, seam {seam})')}
    assert rel < 1e-12, f'ORDER-1 FUNCTIONAL SPONGE MISMATCH rel={rel:.3e}'
    print(f'[O1c] functional sponge parity rel={rel:.3e} '
          f'(sigma_max={sig_max:g}, sigma_max*dt={sig_max*C.dt:.3f})',
          flush=True)

    # =========== ORDER 2: jac32 gates a-e in rollout config ===========
    j32 = C.j32
    rng = torch.Generator(device='cpu').manual_seed(0)
    iy = np.fft.fftfreq(N) * N
    ix = np.fft.rfftfreq(N) * N
    km = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    km_t = torch.from_numpy(km)

    def herm_field(amp_t):
        ph = torch.rand((N, N // 2 + 1), generator=rng,
                        dtype=torch.float64) * 2 * np.pi
        fh = (amp_t * torch.exp(1j * ph)).to(torch.complex128)[None]
        fh[:, 0, 0] = 0
        f = torch.fft.irfft2(fh, s=(N, N), norm='forward')
        return torch.fft.rfft2(f, norm='forward')

    g = {}
    # (a) conservation
    fh = herm_field(torch.exp(-((km_t - 30.0) / 25.0) ** 2))
    J = j32(fh)
    omf = to_physical(fh)[0]
    psf = to_physical(fh * j32.inv_lap)[0]
    jp = to_physical(J)[0]
    scale = float(jp.abs().max() * omf.abs().max())
    g['a_omJ'] = float((omf * jp).mean()) / max(scale, 1e-300)
    g['a_psiJ'] = float((psf * jp).mean()) / max(scale, 1e-300)
    assert abs(g['a_omJ']) < 1e-12 and abs(g['a_psiJ']) < 1e-12, g
    # (b) low-pass agreement vs the ROLLOUT solver's own jacobian_pq on a
    # rotational state (products <= 100 < k_cut ~120.7: mask-inert)
    fhb = herm_field(torch.exp(-((km_t - 15.0) / 12.0) ** 2)
                     * (km_t <= 50.0))
    stp = C.make_state(to_physical(fhb)[0].numpy(), 0.0)
    Jo = C.jacobian_pq(op, stp).clone()
    Jp = j32(stp.qh)
    g['b_lowpass_rel'] = (float((Jp - Jo).abs().max())
                          / max(float(Jo.abs().max()), 1e-300))
    assert g['b_lowpass_rel'] < 1e-12, g
    # (c) rebuilt alias gate vs 2x-oversampled exact reference
    from jacobian32 import _pad_rfft2, _trunc_rfft2
    ch_ = herm_field(torch.exp(-((km_t - 100.0) / 15.0) ** 2))
    Jc = j32(ch_)
    M2 = 2 * N
    dk = float(j32.ikx[0, 1].imag)
    idx_y = torch.arange(M2, dtype=torch.float64)
    idx_y = torch.where(idx_y < M2 // 2, idx_y, idx_y - M2)
    idx_x = torch.arange(M2 // 2 + 1, dtype=torch.float64)
    iky2 = (1j * (idx_y * dk)).to(torch.complex128)[:, None]
    ikx2 = (1j * (idx_x * dk)).to(torch.complex128)[None, :]
    om2 = _pad_rfft2(ch_, N, M2)
    ps2 = _pad_rfft2(ch_ * j32.inv_lap, N, M2)
    u2 = torch.fft.irfft2(-iky2 * ps2, s=(M2, M2), norm='forward')
    v2 = torch.fft.irfft2(ikx2 * ps2, s=(M2, M2), norm='forward')
    o2 = torch.fft.irfft2(om2, s=(M2, M2), norm='forward')
    f2 = (ikx2 * torch.fft.rfft2(u2 * o2, norm='forward')
          + iky2 * torch.fft.rfft2(v2 * o2, norm='forward'))
    Jref = -_trunc_rfft2(f2, M2, N)
    g['c_ref_max'] = float(Jref.abs().max())
    assert g['c_ref_max'] > 1e-8, f"(c) VACUOUS ref {g['c_ref_max']:.2e}"
    g['c_rel'] = float((Jc - Jref).abs().max()) / g['c_ref_max']
    assert g['c_rel'] < 1e-14, g
    # (d) divergence == advective
    Ja = j32.advective(fh)
    g['d_div_vs_adv_rel'] = (float((J - Ja).abs().max())
                             / max(float(Ja.abs().max()), 1e-300))
    assert g['d_div_vs_adv_rel'] < 1e-12, g
    # (e) NEW: mean-advection parity. Full rollout source vs the solver's
    # OWN path (dealias(BC+Brinkman+jacobian_pq with BC-pinned uh)) on the
    # band-limited state: identical below the cut when the U term is
    # restored. This gate FAILS on the pre-2026-08-05 surgery.
    U0 = C.U_of(stp.t)
    s_roll = C._base_source(stp).clone()
    # solver's own path, rebuilt: BC pins uh inside the patch sum
    stp2 = C.make_state(to_physical(fhb)[0].numpy(), 0.0)
    s_own = solver.derivative.dealias(
        sum(f(op, stp2) for f in
            [op.patch_list[0], op.patch_list[1], C.jacobian_pq]).clone())
    lo = torch.from_numpy(km <= 50.0)[None]  # compare band-limited content
    num = float((s_roll * lo - s_own * lo).abs().max())
    den = float((s_own * lo).abs().max())
    g['e_meanadv_rel'] = num / max(den, 1e-300)
    g['e_U_used'] = U0
    assert g['e_meanadv_rel'] < 1e-12, (
        f"GATE-E MEAN-ADVECTION PARITY FAIL rel={g['e_meanadv_rel']:.3e} "
        f"-- the rollout source does not match the solver's own physics")
    R['order2_gates'] = g
    print(f"[O2] gates a-e PASS: a=({g['a_omJ']:.1e},{g['a_psiJ']:.1e}) "
          f"b={g['b_lowpass_rel']:.1e} c={g['c_rel']:.1e} "
          f"(ref {g['c_ref_max']:.2e}) d={g['d_div_vs_adv_rel']:.1e} "
          f"e={g['e_meanadv_rel']:.1e} (U={U0:g})", flush=True)

    # =========== ORDER 3: IC provenance, grid, no-Jacobian-dealias =====
    z = C.z
    meta = {k: (np.asarray(z[k]).tolist() if np.asarray(z[k]).size < 8
                else f'<{np.asarray(z[k]).shape}>')
            for k in z.files if k.startswith('_')}
    ic = to_physical(st.qh)[0].numpy()          # st built from om_bar[j0]
    dif = np.abs(ic - om0)
    rel_full = float(dif.max() / max(np.abs(om0).max(), 1e-300))
    corr_v, rel_v = C.metric_pair(ic, om0)
    R['order3_ic'] = {
        'frame': j0, 't': float(C.times[j0]),
        'rel_full_maxabs': rel_full, 'valid_corr': corr_v,
        'valid_rel': rel_v, 'manifest': meta,
        'stored_dtype': str(C.om_bar.dtype)}
    assert rel_full < 1e-13, f'IC not byte-derived: rel {rel_full:.3e}'
    assert int(solver.grid.Nx) == 256 and int(solver.grid.Ny) == 256
    assert st.qh.shape == (1, 256, 129) and C.om_bar.shape[-2:] == (256, 256)
    # spectral probe: above-cut mode through the Jacobian path
    kept = solver.derivative.dealias(
        torch.ones((1, N, N // 2 + 1), dtype=torch.complex128))[0].abs() > .5
    above = ~kept.numpy()
    k_cut = float(km[kept.numpy()].max())
    amp_hi = torch.exp(-((km_t - 124.0) / 2.0) ** 2) * \
        torch.from_numpy(above)
    fh_hi = herm_field(amp_hi)
    st_hi = C.make_state(to_physical(fh_hi)[0].numpy(), C.times[j0])
    s_hi = C._base_source(st_hi).clone()
    Jhi = j32(st_hi.qh) - C.U_of(st_hi.t) * (solver.derivative.dx
                                             * st_hi.qh)
    above_t = torch.from_numpy(above)[None]
    pow_above_src = float((s_hi * above_t).abs().max())
    pow_above_J = float((Jhi * above_t).abs().max())
    # the dealias mask WOULD have zeroed it (non-vacuity, L008)
    zeroed = solver.derivative.dealias(Jhi.clone())
    pow_above_after_mask = float((zeroed * above_t).abs().max())
    R['order3_no_jac_dealias'] = {
        'k_cut_index': k_cut, 'above_cut_src_max': pow_above_src,
        'above_cut_J_max': pow_above_J,
        'above_cut_after_mask_max': pow_above_after_mask,
        'src_equals_J_above_cut_rel': float(
            ((s_hi - Jhi) * above_t).abs().max() / max(pow_above_J, 1e-300))}
    assert pow_above_J > 1e-12, 'probe vacuous: no above-cut J content'
    assert pow_above_after_mask == 0.0, 'dealias mask did not zero (?)'
    assert R['order3_no_jac_dealias']['src_equals_J_above_cut_rel'] < 1e-12, \
        'above-cut source content is not purely the Jacobian term'
    print(f"[O3] IC frame {j0} t={C.times[j0]:.3f} rel(full) {rel_full:.2e}"
          f" | grid 256^2 OK | no-Jac-dealias: k_cut={k_cut:.1f}, "
          f"above-cut J {pow_above_J:.3e} survives in source "
          f"(masked path would give 0), src==J above cut", flush=True)

    with open(out / 'cert_orders123.json', 'w') as f:
        json.dump(R, f, indent=1)
    print(f'[cert] ALL ORDERS 1-3 PASS -> {out}/cert_orders123.json',
          flush=True)


if __name__ == '__main__':
    main()
