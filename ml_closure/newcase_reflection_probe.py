"""newcase_reflection_probe.py -- what does the LEFT boundary actually do?

Sanaa's question (2026-08-07): the ensemble is called *_noreflection; is the
left boundary an ABSORBING sponge, or only a forcing layer?  Answered from
the operator AND from the stored fields, never from the flag name.

THE OPERATOR (read from the solver, quoted in the report):
    Sponge.vorticity_sponge:
        outlet_vorticity_sponge = -1 * to_spectral(_ramp * to_physical(qh)) / _eta
i.e.  d(omega)/dt += -(chi_sponge(x,y)/eta) * omega,  eta = 1/sigma_max.
That is RAYLEIGH DAMPING OF VORTICITY TOWARD ZERO -- an absorber.  The
(uh, vh) that Flow.const_x_flow returns are accepted and NEVER USED by
vorticity_sponge; const_x_flow's only effect is pinning the k=0 mode
(state.uh[...,0,0] = U(t)), which is a single GLOBAL DC mode, not a
localized forcing at the left strip.

WHAT THIS SCRIPT MEASURES
  A. sigma(x) = chi_sponge(x) * sigma_max from the PRODUCTION mask builder,
     and the advective optical depth tau = int sigma dx / U -- the
     e-foldings a disturbance advected at U loses crossing the layer.
  B. rms_y(omega)(x) on the outside-obstacle population: does vorticity
     actually decay through the layer, and by how much.
  C. THREE FIXED x-BANDS, IDENTICAL IN EVERY RUN:
       WALL  x in [0.00, 0.50]   inside the left layer
       POST  x in [1.00, 2.00]   just outside it, upstream of EVERY body
       FAR   x in [1.00, body_lo - 2D]   only where the geometry allows
     For each: rms(omega), rms(v), the same after the deployed LES filter G,
     and the fraction of kx power below the filter rolloff.
     Why the filter is the discriminator: a boundary REFLECTION is a
     large-scale returning wave and would survive G nearly intact;
     grid-scale Gibbs ringing off the penalized body is killed by G.
     The bands are FIXED (not keyed to the sponge edge) precisely so the
     old-vs-new A/B compares the same physical window -- an earlier version
     of this probe keyed the window to the sponge edge and let the
     near-body Brinkman sheet dominate the average, which made the two
     builds' numbers non-comparable (L001/L003).
  D. A/B against the SAME member in the OLD, reflection-era ensemble
     (SGS_closure_ensemble), whose bc is const-outlet-vorticity-rtd =
     right outlet + y-seam only, NO LEFT STRIP.  Same geometry, same U,
     same nu, same grid: the only difference is the inlet absorber.

POPULATION (L001).  Two, both named in the output:
  'outside_obstacle'  chi_obs <= 0.5  -- for the sigma/rms x-profiles and
                      the WALL/POST bands, because the sponge interior IS
                      the object of study and must not be masked away.
  'rig'               chi_obs <= 0.5 & chi_sponge <= 1e-2 -- for FAR.
Bands are zeroed before the transform; convention recorded (L013).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from newcase_preflight import read_params, stamp                  # noqa: E402
from refilter_specg import SpecGaussFilter, SPONGE_THRESH         # noqa: E402
from compute_pi_ff_gaussian_rebuild import load_cpf               # noqa: E402
from make_dataset_manifest import compute_uv_from_omega           # noqa: E402

SCALE, ALPHA, DELTA_LES = 8, 1.5, 1.5


def build(run_dir):
    """Grids, masks and the filter for one run, all from production paths."""
    from qg._input.sources.bc import _per_side_sponge_mask
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical, to_spectral
    cpf = load_cpf()
    p = read_params(run_dir)
    gp = dict(p['grid'])
    L = float(gp['Lx'])
    grid, deriv = cpf._build_grid_and_derivative(gp, device='cpu')
    bc = p.get('bc') or {}
    fn = str(bc.get('function', ''))
    dt = float(p['time']['dt'])

    if bc.get('sigma_max') is not None:
        sigma_max = float(bc['sigma_max'])
        sigma_src = 'bc.sigma_max'
    else:
        sigma_max = 1.0 / (float(bc.get('sponge', 4.0)) * dt)
        sigma_src = '1/(bc.sponge*dt) [the solver\'s own fallback]'

    if 'lrs' in fn:
        sp = _per_side_sponge_mask(grid,
                                   x_left=float(bc.get('x_left', 0.05)),
                                   x_right=1.0 - float(bc.get('width', 0.025)),
                                   seam_width=float(bc.get('seam_width', 0.025)))
        ramp_kind = 'lrs: per-side CUBIC ramps, MAX-composed (left|right|seam)'
    else:
        from qg._input.sources.bc import Region
        x = torch.linspace(0, 1, grid.Nx)
        y = torch.linspace(0, 1, grid.Ny)
        X, Y = x[None, :], y[:, None]
        w = float(bc.get('width', 0.05))
        out = Region.vertical_outlet_single_mask(grid, X, Y, 0.0, 1.0, 1 - w, w)
        bid = Region.horizontal_bidirectional_double_mask(grid, X, Y, 0.0, 1.0,
                                                          1 - 2 * w, w)
        sp = (out + bid).clamp(0.0, 1.0)
        ramp_kind = 'rtd: right LINEAR ramp + y-seam; NO LEFT STRIP'

    sp = np.asarray(sp.to(torch.float64).numpy(), dtype=np.float64).squeeze()
    filt = SpecGaussFilter(LESFilter, grid, deriv, SCALE, ALPHA, DELTA_LES,
                           to_physical, to_spectral)
    return dict(p=p, L=L, N=int(gp['Nx']), dt=dt, grid=grid, sp=sp, filt=filt,
                bc_fn=fn, sigma_max=sigma_max, sigma_src=sigma_src,
                ramp_kind=ramp_kind)


def one_run(run_dir, frame_from_end=0, name='DNS'):
    B = build(run_dir)
    L, N, sp = B['L'], B['N'], B['sp']
    dx = L / N
    xs = (np.arange(N) + 0.5) * dx

    z = np.load(Path(run_dir) / f'{name}_FR.npz')
    chi = np.asarray(z['chi_obs'], dtype=np.float64).squeeze()
    times = np.asarray(z['times'], dtype=np.float64)
    sol = np.load(Path(run_dir) / f'{name}.npy', mmap_mode='r')
    i = len(times) - 1 - frame_from_end
    om = np.asarray(sol[0, i, 0], dtype=np.float64)      # channel 0 = q
    t = float(times[i])

    tab = np.load(Path(run_dir) / 'U_of_t.npz', allow_pickle=True)
    t_tab = np.asarray(tab['t'], dtype=np.float64)
    # L024: tolerance one table step -- past that the frame is outside the
    # inlet table's coverage and the nearest U is a different time's U.
    from metrics import nearest_frame
    _steptab = (float(np.median(np.diff(t_tab))) if t_tab.size > 1
                else np.inf)
    _ju, _, _ = nearest_frame(t_tab, t, tol=_steptab,
                              where='reflection_probe U_of_t table')
    U = float(np.asarray(tab['U'], dtype=np.float64)[_ju])

    ob = chi > 0.5
    outside = ~ob
    rig = (chi <= 0.5) & (sp <= SPONGE_THRESH)
    D = 2.0 * np.sqrt(ob.sum() * dx * dx / np.pi)
    body_lo = float(xs[np.where(ob.any(axis=0))[0].min()])

    # ---- A. sigma(x) and the advective optical depth --------------------- #
    seam_lo = int(0.8 * N)          # exclude the y-seam band, which spans all x
    sig_x = sp[:seam_lo].max(axis=0) * B['sigma_max']
    on = sig_x > SPONGE_THRESH * B['sigma_max']
    left_cols = np.where(on[:N // 2])[0]
    has_left = bool(left_cols.size)
    if has_left:
        x_edge = float(xs[left_cols.max()])
        tau_total = float(np.sum(sig_x[:left_cols.max() + 1]) * dx / U)
        rms_edge_idx = int(left_cols.max())
    else:
        x_edge, tau_total, rms_edge_idx = 0.0, 0.0, 0

    # ---- B. rms_y(omega)(x) ---------------------------------------------- #
    wfield = np.where(outside, om, np.nan)
    with np.errstate(invalid='ignore'):
        rms_x = np.sqrt(np.nanmean(wfield ** 2, axis=0))

    # ---- C. fixed bands --------------------------------------------------- #
    _u, v = compute_uv_from_omega(om[None], L, L, np.array([U]))
    v = np.asarray(v[0], dtype=np.float64)
    om_bar = np.asarray(B['filt'].from_physical(
        torch.tensor(np.ascontiguousarray(om[None]),
                     dtype=B['grid'].ftype)).numpy(),
        dtype=np.float64).squeeze()
    Nc = om_bar.shape[-1]
    xsc = (np.arange(Nc) + 0.5) * (L / Nc)
    k_cut = 2.0 * np.pi * (Nc / 2) / L        # coarse Nyquist = filter rolloff

    def band(x0, x1, pop):
        if not (x1 > x0):
            return None
        lo = int(np.searchsorted(xs, x0))
        hi = int(np.searchsorted(xs, x1))
        m = np.zeros_like(om, dtype=bool)
        m[:, lo:hi] = True
        m &= pop
        n = int(m.sum())
        if n == 0 or hi <= lo:
            return None
        lc = int(np.searchsorted(xsc, x0))
        hc = int(np.searchsorted(xsc, x1))
        r_raw = float(np.sqrt(np.mean(om[m] ** 2)))
        r_bar = (float(np.sqrt(np.mean(om_bar[:, lc:hc] ** 2)))
                 if hc > lc else float('nan'))
        fsb = np.where(m, om, 0.0)[:, lo:hi]
        F = np.fft.rfft(fsb, axis=1, norm='forward')
        Pk = (np.abs(F) ** 2).mean(axis=0)
        kxp = 2.0 * np.pi * np.fft.rfftfreq(fsb.shape[1], d=dx)
        tot = float(Pk.sum())
        return dict(
            x_lo=x0, x_hi=float(x1), n_px=n,
            rms_omega=r_raw,
            rms_v=float(np.sqrt(np.mean(v[m] ** 2))),
            rms_omega_LES=r_bar,
            LES_attenuation=(r_raw / r_bar) if (r_bar and r_bar > 0)
            else float('nan'),
            frac_kx_below_rolloff=(float(Pk[kxp <= k_cut].sum() / tot)
                                   if tot > 0 else float('nan')))

    bands = {
        'WALL_0.00_0.50': band(0.0, 0.5, outside),
        'POST_1.00_2.00': band(1.0, 2.0, outside),
        'FAR_1.00_bodylo_minus_2D': band(1.0, body_lo - 2.0 * D, rig),
    }

    return dict(
        run=str(run_dir), t=t, U=U, frame=int(i),
        bc_function=B['bc_fn'], ramp_kind=B['ramp_kind'],
        sigma_max=B['sigma_max'], sigma_max_source=B['sigma_src'],
        sigma_max_dt=B['sigma_max'] * B['dt'], dt=B['dt'],
        D=float(D), L=L, N=N, dx=dx,
        has_left_sponge=has_left,
        left_sponge_inner_edge_x=x_edge,
        left_sponge_inner_edge_over_D=x_edge / D,
        left_optical_depth_tau=tau_total,
        body_x_lo=body_lo,
        gap_edge_to_body=body_lo - x_edge,
        gap_edge_to_body_over_D=(body_lo - x_edge) / D,
        population_profiles='outside_obstacle (chi_obs<=0.5)',
        population_FAR='rig (chi_obs<=0.5 & chi_sponge<=1e-2)',
        windowing='band-zeroed before rfft along x (L013)',
        bands=bands, k_cut_phys=k_cut,
        far_band_available=bool(bands['FAR_1.00_bodylo_minus_2D']),
        rms_x_at_x0=float(rms_x[0]),
        rms_x_at_left_edge=float(rms_x[rms_edge_idx]),
        rms_x_at_body_lo=float(rms_x[max(int(np.searchsorted(xs, body_lo)) - 1, 0)]),
        rms_x_profile_x=[float(q) for q in xs[::4]],
        rms_x_profile=[float(q) for q in rms_x[::4]],
        sigma_x_profile=[float(q) for q in sig_x[::4]],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--frame-from-end', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res = {'stamp': stamp(), 'runs': []}
    for r in a.runs:
        try:
            d = one_run(r, a.frame_from_end)
        except Exception as e:
            d = {'run': r, 'ERROR': f'{type(e).__name__}: {e}'}
        res['runs'].append(d)
        print(json.dumps({k: v for k, v in d.items()
                          if not k.endswith('_profile')
                          and k != 'rms_x_profile_x'}, default=float))
    Path(a.out).write_text(json.dumps(res, indent=2, default=float))
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
