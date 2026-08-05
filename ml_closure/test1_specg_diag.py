"""
test1_specg_diag.py — Sanaa's decisive TEST 1 for the FPC-const s8_specg pilot
(order 2026-08-05, via coordinator). READ-ONLY: writes nothing to product
files; all output to the job log.

Hypothesis under test (Sanaa): the rising high-k Pi shelf is the OBSTACLE's
spectral tail surviving the leg subtraction (fine leg carries the G-passed
broadband cylinder edge; coarse leg's J is dealias-masked at radial ~119.7 so
rings above that are un-cancellable by construction), not turbulence transfer.

Per frame (3 developed frames), recompute the pilot Pi exactly (same imported
machinery — L004) and report ring-power tables for:
  P0  pilot-convention Pi, valid-zeroed (reference; matches shipped spectra)
  A1  Pi windowed FAR from the body (Tukey box ~>6D away, clear of sponge)
  A2  Pi windowed on the NEAR WAKE (contrast)
  B   STRONG chi-consistent masking: each Jacobian leg multiplied by its own
      grid's valid mask BEFORE the filter/subtraction:
      Pi_B = G[ m_fine * J_fine_dealiased ] - m_coarse * J_coarse_dealiased
      (NOT linear-equivalent to masking the assembled Pi, which the pilot
      spectra already do and which does NOT collapse the shelf)
  L1/L2 the two legs of the baseline Pi separately (where cancellation fails)
plus the share of Pi spectral power in the un-cancellable annulus (rings
above the coarse dealias radius) and TEST-2 numbers (measured fine k_dealias
for 2048^2; ordering is audited in the report with line evidence).

Windowing statements (L013): A1/A2 are Tukey(0.5)-windowed — spectra are of
the WINDOWED field, leakage suppressed by the taper, convention stated on
every table. B is mask-multiplied (sharp) — stated. Population per table.
"""
import time
from pathlib import Path

import numpy as np
import torch
import yaml
try:
    from scipy.signal.windows import tukey
except ImportError:          # older scipy layout
    from scipy.signal import tukey


def spectralk0(qh):
    """k=0 (mean) mode of an rfft2 spectral tensor (…, Ny, Nx//2+1)."""
    return qh[..., 0, 0].reshape(-1)[0]

from compute_pi_ff_gaussian_rebuild import load_cpf
from refilter_specg import (SpecGaussFilter, f64_indices, ring_index,
                            rfft2_weights, SPONGE_THRESH)

torch.set_num_threads(4)

MDIR = Path('/gdata/projects/ml_scope/Closure_modeling/QG-closure/'
            'qg-simple-package-stable/src/qg/outputs/'
            'SGS_closure_ensemble_noreflection/FPC-const')
FRAMES = [150, 300, 430]
RINGS = [8, 16, 32, 64, 90, 110, 119, 124, 127]


def main():
    t0 = time.time()
    cpf = load_cpf()
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical, to_spectral
    from qg._input.sources.bc import _per_side_sponge_mask

    z = np.load(MDIR / 'DNS_FR.npz')
    with open(MDIR / 'DNS_FR_params.yaml') as f:
        params = yaml.safe_load(f)
    om_all = z['omega_FR']
    times = np.asarray(z['times'], dtype=np.float64)
    if om_all.shape[1] == len(times) + 1:
        om_all = om_all[:, :len(times)]      # trailing final-state frame dropped
    chi_f = np.asarray(z['chi_obs']).squeeze()
    B, Tn, Ny, Nx = om_all.shape[0], om_all.shape[1], om_all.shape[2], om_all.shape[3]
    dt = float(params['time']['dt'])
    gp = params['grid']
    L = float(gp['Lx'])

    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    cp = dict(gp); cp['Nx'] = Nx // 8; cp['Ny'] = Ny // 8
    grid_LES, deriv_LES = cpf._build_grid_and_derivative(cp, device='cpu')
    Nyc, Nxc = cp['Ny'], cp['Nx']
    filt = SpecGaussFilter(LESFilter, grid_FR, deriv_FR, 8, 1.5, 1.0,
                           to_physical, to_spectral)

    # TEST 2 + CHECK 5: measured fine dealias radius on the 2048^2 grid
    ones = torch.ones((1, Ny, Nx // 2 + 1), dtype=torch.complex128)
    keptf = deriv_FR.dealias(ones)[0].abs().numpy() > 0.5
    iyf, ixf = f64_indices(Ny, Nx)
    rf = np.sqrt(iyf[:, None] ** 2 + ixf[None, :] ** 2)
    ax_reach = ixf[keptf[0, :]].max()      # kept reach along the ky=0 axis
    print(f"[T2/C5] fine (2048^2) dealias measured: max kept radial index "
          f"{rf[keptf].max():.2f} (physical {rf[keptf].max()*2*np.pi/L:.2f}), "
          f"min dropped {rf[~keptf].min():.2f}, kept axis reach (ky=0) "
          f"{ax_reach:.0f}; expected radial sqrt(2)*(2/3)*1023.x ~ 964.5 "
          f"index / 241.1 physical (per-axis-683-equivalent corner). A ~170/"
          f"241-index cut would mean the 512^2-era constant leaked — it did "
          f"not if the measured value is ~964.")
    onesc = torch.ones((1, Nyc, Nxc // 2 + 1), dtype=torch.complex128)
    keptc = deriv_LES.dealias(onesc)[0].abs().numpy() > 0.5
    iyc, ixc = f64_indices(Nyc, Nxc)
    rc = np.sqrt(iyc[:, None] ** 2 + ixc[None, :] ** 2)
    k_dealias_c = rc[keptc].max()
    print(f"[T2] coarse (256^2) dealias measured: max kept radial index "
          f"{k_dealias_c:.2f}")

    # masks
    sponge_f = _per_side_sponge_mask(
        grid_FR,
        x_left=float(params['bc'].get('x_left', 0.05)),
        x_right=1.0 - float(params['bc'].get('width', 0.025)),
        seam_width=float(params['bc'].get('seam_width', 0.025))).numpy().squeeze()
    valid_f = ((chi_f <= 0.5) & (sponge_f <= SPONGE_THRESH)).astype(np.float64)
    zs = np.load(MDIR / 'DNS_LES_s8_specg.npz')
    chi_c = zs['chi_obs_bar'][0].astype(np.float64)
    spo_c = zs['chi_sponge_bar'][0].astype(np.float64)
    valid_c = ((chi_c <= 0.5) & (spo_c <= SPONGE_THRESH)).astype(np.float64)

    # windows (coarse grid). Cylinder center (0.25, 0.5)*L, r = 0.025*L.
    def tukey_box(x0, x1, y0, y1, alpha=0.5):
        wx = np.zeros(Nxc); wy = np.zeros(Nyc)
        i0, i1 = int(x0 * Nxc), int(x1 * Nxc)
        j0, j1 = int(y0 * Nyc), int(y1 * Nyc)
        wx[i0:i1] = tukey(i1 - i0, alpha)
        wy[j0:j1] = tukey(j1 - j0, alpha)
        return wy[:, None] * wx[None, :]
    W_far = tukey_box(0.55, 0.95, 0.06, 0.44)    # >= ~6D from the body, off-wake
    W_wake = tukey_box(0.28, 0.55, 0.38, 0.62)   # near wake, 0.6-6D downstream

    rings = ring_index(Nyc, Nxc)
    w2 = np.asarray(rfft2_weights(Nyc, Nxc))
    nring = int(rings.max()) + 1

    def shell(f2d):
        qh = np.fft.rfft2(f2d.astype(np.float64), norm='forward')
        return np.bincount(rings.ravel(), weights=((np.abs(qh) ** 2) * w2).ravel(),
                           minlength=nring)

    acc = {k: np.zeros(nring) for k in
           ('P0', 'A1_far', 'A2_wake', 'B_masklegs', 'L1_fine', 'L2_coarse',
            'L1_raw', 'L2_raw')}
    ann_share = []
    checks_done = False

    with torch.no_grad():
        for fi in FRAMES:
            om = torch.tensor(np.ascontiguousarray(om_all[0, fi]),
                              dtype=grid_FR.ftype)
            src_raw = cpf._sources_on_grid(om, deriv_FR, dt, 0.0, None, None, 0.0)
            src_deal = deriv_FR.dealias(src_raw)
            leg1 = filt.from_spectral(src_deal, output='physical')     # (1,256,256)
            om_bar = filt.from_physical(om)
            src_bar = cpf._sources_on_grid(om_bar, deriv_LES, dt, 0.0, None, None, 0.0)
            src_bar = deriv_LES.dealias(src_bar)                       # solver ruling
            leg2 = to_physical(src_bar)
            pi_b = (leg1 - leg2).numpy().squeeze()
            l1 = leg1.numpy().squeeze()
            l2 = leg2.numpy().squeeze()

            # STRONG variant B: mask each J leg on ITS OWN grid BEFORE G/subtraction
            Jf_phys = to_physical(src_deal)                             # fine grid
            Jf_m = Jf_phys * torch.from_numpy(valid_f)
            leg1B = filt.from_physical(Jf_m).numpy().squeeze()
            leg2B = l2 * valid_c
            pi_B = leg1B - leg2B

            acc['P0'] += shell(pi_b * valid_c)
            acc['A1_far'] += shell(pi_b * W_far)
            acc['A2_wake'] += shell(pi_b * W_wake)
            acc['B_masklegs'] += shell(pi_B)
            acc['L1_fine'] += shell(l1 * valid_c)
            acc['L2_coarse'] += shell(l2 * valid_c)
            acc['L1_raw'] += shell(l1)
            acc['L2_raw'] += shell(l2)

            if not checks_done:
                checks_done = True
                # ---- CHECK 4: velocity convention of the two legs --------- #
                st_f = cpf._make_state_from_omega(om, deriv_FR, dt)
                st_c = cpf._make_state_from_omega(om_bar, deriv_LES, dt)
                for comp in ('uh', 'vh'):
                    uf_filt = filt.from_spectral(getattr(st_f, comp),
                                                 output='physical')
                    uc = to_physical(getattr(st_c, comp))
                    num = float((uf_filt - uc).norm())
                    den = float(uc.norm())
                    k0_f = complex(spectralk0(getattr(st_f, comp)))
                    k0_c = complex(spectralk0(getattr(st_c, comp)))
                    print(f"[C4] frame {fi} {comp}: rel-L2( G[{comp}_fine], "
                          f"{comp}(coarse state) ) = {num/den:.3e}; "
                          f"k=0 mode fine {k0_f:.3e} / coarse {k0_c:.3e} "
                          f"(both legs rotational-only; U*grad commutes with "
                          f"the diagonal filter exactly -> zero commutator)")
                # ---- CHECK 6: Brinkman/forcing composition ---------------- #
                pen = float(params['pde']['penalty'])
                chi_t = torch.tensor(np.ascontiguousarray(z['chi_obs']),
                                     dtype=grid_FR.ftype)
                src_full = cpf._sources_on_grid(om, deriv_FR, dt, pen,
                                                chi_t, None, 0.0)
                dnum = float((src_full - src_raw).abs().square().sum().sqrt())
                dden = float(src_raw.abs().square().sum().sqrt())
                print(f"[C6] frame {fi}: fine FULL source (J+Brinkman, "
                      f"penalty={pen}) vs Jacobian-only: rel-L2 diff "
                      f"{dnum/dden:.3e} — nonzero proves the penalty flag "
                      f"path is live; BOTH legs of the shipped build call "
                      f"_sources_on_grid(penalty=0.0, chi=None, sponge=0.0), "
                      f"so no leg carries a Brinkman/sponge/forcing remnant "
                      f"(line evidence in the report)")

            sh_raw = shell(pi_b)                     # raw field, no mask (stated)
            above = sh_raw[int(np.floor(k_dealias_c)) + 1:].sum()
            ann_share.append(float(above / sh_raw.sum()))
            print(f"[T1] frame {fi} (t={times[fi]:.2f}) done "
                  f"({time.time()-t0:.0f}s); raw-Pi power share in rings > "
                  f"{k_dealias_c:.1f} (un-cancellable annulus): {ann_share[-1]:.4f}")

    n = len(FRAMES)
    for k in acc:
        acc[k] /= n

    hdr = '   '.join(f"{r:>9d}" for r in RINGS)
    print(f"[T1] ring-power tables (mean over frames {FRAMES}; L=8*pi, "
          f"k_phys=idx/4):")
    print(f"[T1]                      {hdr}    peak_ring   S(127)/S(64)  mono64-127")
    for k, lab in (('P0', 'Pi valid-zeroed (pilot conv)'),
                   ('A1_far', 'Pi FAR window (Tukey, >6D)'),
                   ('A2_wake', 'Pi WAKE window (Tukey)'),
                   ('B_masklegs', 'Pi chi-consistent legs'),
                   ('L1_fine', 'leg G[J_fine] valid-zeroed'),
                   ('L2_coarse', 'leg J_coarse valid-zeroed'),
                   ('L1_raw', 'leg G[J_fine] RAW'),
                   ('L2_raw', 'leg J_coarse RAW')):
        s = acc[k]
        vals = '  '.join(f"{s[r]:9.3e}" for r in RINGS)
        pk = int(np.argmax(s[:129]))
        ratio = s[127] / s[64] if s[64] > 0 else np.inf
        mono = bool(np.all(np.diff(s[64:128]) >= -1e-30))
        print(f"[T1] {lab:22s} {vals}    {pk:5d}      {ratio:9.3g}   {mono}")
    print(f"[T1] un-cancellable annulus share (raw Pi, per frame): "
          f"{['%.4f' % a for a in ann_share]}")

    # ---- CHECK 3: leg overlay/ratio at low rings (normalization test) ----- #
    print("[C3] leg shell RATIO G[J_fine]/J_coarse (RAW, full domain) and "
          "(valid-zeroed) at low rings — expect ~1 below ring 40; a constant "
          "offset = normalization bug:")
    print("[C3]   ring    raw ratio    valid-zeroed ratio")
    lowr = [5, 10, 15, 20, 25, 30, 35, 40]
    for r in lowr:
        rr = acc['L1_raw'][r] / acc['L2_raw'][r]
        rv = acc['L1_fine'][r] / acc['L2_coarse'][r]
        print(f"[C3]   {r:4d}    {rr:9.4f}    {rv:9.4f}")
    m_raw = np.mean([acc['L1_raw'][r] / acc['L2_raw'][r] for r in lowr])
    m_val = np.mean([acc['L1_fine'][r] / acc['L2_coarse'][r] for r in lowr])
    print(f"[C3]   mean ratio rings 5-40: raw {m_raw:.4f}, valid-zeroed "
          f"{m_val:.4f} (1.00 = legs normalized identically)")
    print("[T1] windowing conventions: P0/L1/L2 valid-zeroed (sharp mask, "
          "stated); A1/A2 Tukey(0.5) box windows (leakage-tapered); B is "
          "mask-multiplied legs (sharp) — spectra are of the windowed/masked "
          "fields (L013).")
    print("[probe] test1 done (read-only; nothing written)")


if __name__ == '__main__':
    main()
