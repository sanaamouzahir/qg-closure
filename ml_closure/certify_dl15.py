"""
certify_dl15.py — jac32 gates a-d rerun at dl=1.5 (Sanaa ruling 2026-08-05):
the certified run (job 1840643) used synthetic fields at dl=1.0-era states;
per L011 the gates must consume the artifact production actually uses, so
each gate here runs on the REAL dl=1.5-filtered state (FPC-const
DNS_LES_s8_specg_jac32_dl15.npz omega_bar frame 150) IN ADDITION to the
synthetic-field certification (rerun unchanged for broadband coverage).

Read-only: no products written; exit nonzero on any gate failure.
"""
import time
from pathlib import Path

import numpy as np
import torch
import yaml

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)

from compute_pi_ff_gaussian_rebuild import load_cpf
from jacobian32 import Jacobian32, _pad_rfft2, _trunc_rfft2
from refilter_specg import f64_indices
from refilter_specg_dual import f64_override_derivative, certify_jac32_256

MDIR = Path('/gdata/projects/ml_scope/Closure_modeling/QG-closure/'
            'qg-simple-package-stable/src/qg/outputs/'
            'SGS_closure_ensemble_noreflection/FPC-const')


def main():
    cpf = load_cpf()
    from qg.solver.opt.basis import to_physical, to_spectral

    z = np.load(MDIR / 'DNS_LES_s8_specg_jac32_dl15.npz')
    assert float(z['_delta_les'][0]) == 1.5
    ob = z['omega_bar'][0]
    fr = min(150, ob.shape[0] - 1)
    state = torch.from_numpy(ob[fr].astype(np.float64))
    with open(MDIR / 'DNS_FR_params.yaml') as f:
        params = yaml.safe_load(f)
    gp = dict(params['grid']); N = 256
    gp['Nx'] = N; gp['Ny'] = N
    L = float(gp['Lx'])
    grid, deriv = cpf._build_grid_and_derivative(gp, device='cpu')
    deriv = f64_override_derivative(deriv, N, N, L)
    j32 = Jacobian32(N, 'cpu', torch.float64, deriv.inv_laplacian, L, L)

    # ---- synthetic certification (unchanged, broadband coverage) ---------- #
    res_syn = certify_jac32_256(j32, cpf, deriv, to_physical, to_spectral, N, L)

    # ---- state-based gates on the REAL dl=1.5 product state (L011) -------- #
    qh = to_spectral(state)[None]
    res = {}
    J = j32(qh)
    om = to_physical(qh)[0]
    ps = to_physical(qh * j32.inv_lap)[0]
    jp = to_physical(J)[0]
    scale = float(jp.abs().max() * om.abs().max())
    res['a_omJ'] = float((om * jp).mean()) / max(scale, 1e-300)
    res['a_psiJ'] = float((ps * jp).mean()) / max(scale, 1e-300)
    assert abs(res['a_omJ']) < 1e-12 and abs(res['a_psiJ']) < 1e-12, \
        f"(a) state conservation FAIL: {res['a_omJ']:.2e}/{res['a_psiJ']:.2e}"

    iy, ix = f64_indices(N, N)
    km = torch.from_numpy(np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2))
    lo = (km <= 50.0)[None]
    ql = qh * lo
    Jp = j32(ql)
    Jo = cpf._sources_on_grid(to_physical(ql)[0], deriv, 1.0, 0.0, None, None, 0.0)
    res['b_lowpass_rel'] = (float((Jp - Jo).abs().max())
                            / max(float(Jo.abs().max()), 1e-300))
    assert res['b_lowpass_rel'] < 1e-12, \
        f"(b) state low-pass FAIL: {res['b_lowpass_rel']:.2e}"

    M2 = 2 * N
    dk = 2.0 * np.pi / L
    idx_y = torch.arange(M2, dtype=torch.float64)
    idx_y = torch.where(idx_y < M2 // 2, idx_y, idx_y - M2)
    idx_x = torch.arange(M2 // 2 + 1, dtype=torch.float64)
    iky2 = (1j * (idx_y * dk)).to(torch.complex128)[:, None]
    ikx2 = (1j * (idx_x * dk)).to(torch.complex128)[None, :]
    om2 = _pad_rfft2(qh, N, M2)
    ps2 = _pad_rfft2(qh * j32.inv_lap, N, M2)
    u2 = torch.fft.irfft2(-iky2 * ps2, s=(M2, M2), norm='forward')
    v2 = torch.fft.irfft2(ikx2 * ps2, s=(M2, M2), norm='forward')
    o2 = torch.fft.irfft2(om2, s=(M2, M2), norm='forward')
    f2 = (ikx2 * torch.fft.rfft2(u2 * o2, norm='forward')
          + iky2 * torch.fft.rfft2(v2 * o2, norm='forward'))
    Jref = -_trunc_rfft2(f2, M2, N)
    res['c_ref_max'] = float(Jref.abs().max())
    assert res['c_ref_max'] > 1e-8, "(c) VACUOUS on the real state"
    res['c_rel'] = float((J - Jref).abs().max()) / res['c_ref_max']
    assert res['c_rel'] < 1e-14, f"(c) state alias FAIL: {res['c_rel']:.2e}"

    Ja = j32.advective(qh)
    res['d_div_vs_adv_rel'] = (float((J - Ja).abs().max())
                               / max(float(Ja.abs().max()), 1e-300))
    assert res['d_div_vs_adv_rel'] < 1e-12, \
        f"(d) state form FAIL: {res['d_div_vs_adv_rel']:.2e}"

    print(f"[certify-dl15] SYNTHETIC gates: a=({res_syn['a_omJ']:.1e},"
          f"{res_syn['a_psiJ']:.1e}) b={res_syn['b_lowpass_rel']:.1e} "
          f"c={res_syn['c_rel']:.1e} d={res_syn['d_div_vs_adv_rel']:.1e}")
    print(f"[certify-dl15] REAL dl=1.5 STATE gates (frame {fr}, L011): "
          f"a=({res['a_omJ']:.1e},{res['a_psiJ']:.1e}) "
          f"b={res['b_lowpass_rel']:.1e} c={res['c_rel']:.1e} "
          f"(ref max {res['c_ref_max']:.3e}) d={res['d_div_vs_adv_rel']:.1e}")
    print("[certify-dl15] ALL GATES PASS at dl=1.5 — fleet is GO")


if __name__ == '__main__':
    main()
