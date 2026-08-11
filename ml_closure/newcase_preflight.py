"""newcase_preflight.py -- APPROVAL-GATE measurements for two NEW DNS cases.

Two cases are being set up for the noreflection ensemble:

  (a) FPSub-sail_6000  : the EXISTING FPSub-sail_3900 submarine-with-sail
                         geometry, constant inflow U = 2, at Re_D = 6000
                         instead of 3900 (nu lowered; geometry untouched).
  (b) FPCape-tall      : a cape at constant inflow whose bump is TALLER and
                         THINNER than FPCape-const's.

Nothing here launches a production run.  It measures the four numbers Sanaa
gates on -- grid adequacy, dt/CFL, the cape geometry, nu -- from the
EXISTING DNS records and from the PRODUCTION rasteriser/filter.

PROVENANCE (L011, L004).  Every physical object here comes from the
production code path:
  * chi_obs  : read from a run's own DNS_FR.npz, i.e. the array the SOLVER
               wrote after its own mask + obstacle-smoothing wrapper.  For
               the new cape it comes from a 40-step preflight run of the
               real solver with the real override string -- so the geometry
               PLOTTED is by construction the geometry the solver will USE.
               No rasteriser is re-implemented here.
  * G[.]     : refilter_specg.SpecGaussFilter, scale 8, alpha 1.5,
               delta_les 1.5 -- the deployed allgauss_dl1_spectral chain
               that produced DNS_LES_s8_specg_jac32_dl15.npz.
  * u, v     : make_dataset_manifest.compute_uv_from_omega (solver basis
               convention), plus U(t) from the member's own U_of_t.npz.
  * D        : nr_common.valid_mask_from_chi's formula
               D = 2*sqrt(area(chi_obs_bar > 0.5)/pi) on the COARSE chi --
               the rig's D, the one T_shed and every Pi* use.  NOT the
               manifest's nominal length scale.

POPULATION (L001, CONVENTIONS s2).  Flow diagnostics use the RIG mask
m_rig = {chi_obs <= 0.5 and chi_sponge <= 1e-2} on the FINE grid, built
from the run's own chi_obs and the production sponge builder.  Spectra are
valid-ZEROED before the transform and the convention is recorded (L013);
these are resolution diagnostics of a single solved field, not
model-vs-truth comparisons.

WAVENUMBERS (L019).  k_phys = 2*pi*index/L throughout, L read from the
run's own params yaml.  A resolution verdict compares a dissipation
wavenumber against a viscosity, so index k would be a factor 16 lie.

Usage (from ml_closure/, cluster, qg-env):
    python newcase_preflight.py flow <member_dir> [--n-frames 3] --out X.json
    python newcase_preflight.py geom --old <member_dir> --new <run_dir> \
        --out-json G.json --out-npz G.npz
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from refilter_specg import (SpecGaussFilter, f64_kphys, ring_index,   # noqa: E402
                            rfft2_weights, build_valid_mask, SPONGE_THRESH)
from compute_pi_ff_gaussian_rebuild import load_cpf                   # noqa: E402
from make_dataset_manifest import compute_uv_from_omega               # noqa: E402

SCALE = 8
ALPHA = 1.5
DELTA_LES = 1.5

# ---------------------------------------------------------------------------
# AB2 imaginary-axis stability index  S   (blow-up survey, 2026-08-07)
# ---------------------------------------------------------------------------
# Every DNS casualty in the noreflection ensemble is the SAME mechanism, and
# it is NOT resolution: AB2's imaginary-axis growth beating CN2's viscous
# damping at the top of the RETAINED band.  Per step at wavenumber k and
# advecting speed s,
#
#     AB2 growth  ~ (5/12) (k s dt)^4          CN2 damping ~ nu k^2 dt
#     S(k) = (5/12) (k s dt)^4 / (nu k^2 dt)
#
# evaluated at k_cut = sqrt(2) * (2/3) * k_nyq -- the 2/3-dealias ring taken
# on the DIAGONAL of the retained square, which is the largest |k| the
# solver actually carries.  L019: k is PHYSICAL (2 pi / L), because it meets
# nu.  Survivors sat below S = 1, casualties above.
#
# |U|_max is MEASURED on the rig valid population, never assumed: the
# Brinkman sheet inside the body is excluded by the mask, and the maximum is
# taken over frames (a modulated member's crest is the operating point that
# has to survive, not its mean).
#
# The convention for "|U|" is not free -- S goes as the FOURTH power, so a
# factor sqrt(2) in the speed is a factor 4 in S.  All three candidates are
# therefore recorded per frame and the calibration members fix which one
# reproduces the survey (see stab_summary.calibration in the output json).
K_CUT_DEALIAS_DIAG = np.sqrt(2.0) * (2.0 / 3.0)   # x k_nyq_phys
S_GATE = 0.8            # launch gate: above this, halve dt (S ~ dt^3)


def k_cut_phys(dx):
    """The physical wavenumber the AB2/CN2 competition is evaluated at."""
    return K_CUT_DEALIAS_DIAG * (np.pi / dx)


def ab2_stability_index(speed, dt, nu, dx):
    """S = (5/12)(k_cut |U| dt)^4 / (nu k_cut^2 dt).  Dimensionless."""
    kc = k_cut_phys(dx)
    growth = (5.0 / 12.0) * (kc * float(speed) * dt) ** 4
    damping = nu * kc ** 2 * dt
    return float(growth / damping)


def stamp():
    b = Path(__file__).read_bytes()
    return dict(script=Path(__file__).name,
                sha256=hashlib.sha256(b).hexdigest(),
                job=os.environ.get('JOB_ID', 'local'),
                host=os.environ.get('HOSTNAME', ''),
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def read_params(run_dir, name='DNS'):
    with open(Path(run_dir) / f'{name}_FR_params.yaml') as f:
        return yaml.safe_load(f)


def fine_masks(run_dir, params, name='DNS'):
    """(chi_obs, chi_sponge) on the FINE grid, both from production paths."""
    from qg._input.sources.bc import _per_side_sponge_mask
    cpf = load_cpf()
    z = np.load(Path(run_dir) / f'{name}_FR.npz')
    assert 'chi_obs' in z.files, f'{run_dir}: DNS_FR.npz has no chi_obs (L010)'
    chi_obs = np.asarray(z['chi_obs'], dtype=np.float64).squeeze()
    gp = dict(params['grid'])
    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    bc = params.get('bc') or {}
    sponge_kw = dict(x_left=float(bc.get('x_left', 0.05)),
                     x_right=1.0 - float(bc.get('width', 0.025)),
                     seam_width=float(bc.get('seam_width', 0.025)))
    chi_sp = _per_side_sponge_mask(grid_FR, **sponge_kw)
    chi_sp = np.asarray(chi_sp.to(torch.float64).numpy(), dtype=np.float64).squeeze()
    assert chi_obs.shape == chi_sp.shape
    return chi_obs, chi_sp, grid_FR, deriv_FR, cpf


def shell_enstrophy(om, valid, L):
    """Shell enstrophy spectrum Z(k_idx) of a valid-ZEROED field (L013:
    zeroing before the transform convolves the spectrum; recorded here and
    material only where the valid support has sharp edges -- the obstacle,
    which is 0.3% of the frame).  Returns (k_idx, k_phys, Z(k))."""
    Ny, Nx = om.shape
    f = np.where(valid, om, 0.0)
    qh = np.fft.rfft2(f, norm='forward')
    rings = ring_index(Ny, Nx)
    w = rfft2_weights(Ny, Nx)
    p = 0.5 * w * (qh.real ** 2 + qh.imag ** 2)
    nk = int(rings.max()) + 1
    Z = np.bincount(rings.ravel(), weights=p.ravel(), minlength=nk)
    kidx = np.arange(nk, dtype=np.float64)
    return kidx, kidx * (2.0 * np.pi / L), Z


def cmd_flow(args):
    run = Path(args.member_dir)
    member = run.name
    params = read_params(run)
    gp = params['grid']
    L = float(gp['Lx'])
    assert abs(L - float(gp['Ly'])) < 1e-12, 'anisotropic domain'
    N = int(gp['Nx'])
    dx = L / N
    dt = float(params['time']['dt'])
    nu = float(params['pde']['nu'])
    penalty = float(params['pde']['penalty'])
    bc = params.get('bc') or {}
    sponge_fac = float(bc.get('sponge', 0.0))

    chi_obs, chi_sp, _g, _d, _c = fine_masks(run, params)
    valid = build_valid_mask(chi_obs, chi_sp)
    npix = int(valid.sum())

    sol = np.load(run / 'DNS.npy', mmap_mode='r')      # (B,T,C,H,W), C0 = omega
    zt = np.load(run / f'DNS_FR.npz')
    times = np.asarray(zt['times'], dtype=np.float64)
    tab = np.load(run / 'U_of_t.npz', allow_pickle=True)
    t_tab = np.asarray(tab['t'], dtype=np.float64)
    U_tab = np.asarray(tab['U'], dtype=np.float64)

    if int(getattr(args, 'scan_stride', 0)) > 0:
        # SCAN mode: walk the whole record forward.  Needed for |U|_max --
        # a modulated member's crest is not in the last frames, and the
        # developed-flow maximum is what the stability gate must survive.
        t_min = float(getattr(args, 't_min', 0.0))
        idx = [i for i in range(0, len(times), int(args.scan_stride))
               if float(times[i]) >= t_min]
    else:
        nf = int(args.n_frames)
        idx = [len(times) - 1 - i * args.frame_stride for i in range(nf)][::-1]
        idx = [i for i in idx if 0 <= i < len(times)]

    ky_f, kx_f = f64_kphys(N, N, L)
    rows = []
    nan_first = None            # L018/L016: raw DNS.npy of a casualty holds
    nan_scanned = 0             # NaN past the last clean frame -- anything
    for i in idx:               # that globs raw frames ingests it silently.
        t = float(times[i])
        _om_probe = np.asarray(sol[0, i, 0], dtype=np.float64)
        nan_scanned += 1
        if not np.isfinite(_om_probe).all():
            nan_first = dict(frame=int(i), t=t,
                             n_nonfinite=int((~np.isfinite(_om_probe)).sum()))
            print(f'[flow] NON-FINITE omega at frame {i} t={t:.3f} '
                  f'-- stopping the scan here (L018)')
            break
        # L024: inlet-table lookup at a frame time.  Tolerance one table
        # step: an interior frame rounds within half a step; anything
        # further means the frame lies OUTSIDE the table's coverage and a
        # clipped/nearest read would serve U from a different time.
        from metrics import nearest_frame
        _steptab = (float(np.median(np.diff(t_tab))) if t_tab.size > 1
                    else np.inf)
        j, _, _ = nearest_frame(t_tab, t, tol=_steptab,
                                where='preflight U_of_t table')
        U = float(U_tab[j])
        om = _om_probe                      # already read + finiteness-checked
        u, v = compute_uv_from_omega(om[None], L, L, np.array([U]))
        u = np.asarray(u[0], dtype=np.float64)
        v = np.asarray(v[0], dtype=np.float64)

        umax = float(np.abs(u[valid]).max())
        vmax = float(np.abs(v[valid]).max())
        s = np.abs(u) + np.abs(v)
        sv = s[valid]
        smax = float(sv.max())
        # |U| as a SPEED MAGNITUDE -- the third candidate convention for the
        # stability index.  sqrt(u^2+v^2) <= |u|+|v| <= sqrt(2) sqrt(u^2+v^2),
        # and S ~ |U|^4, so the choice is worth up to a factor 4.
        spd_max = float(np.sqrt(u[valid] ** 2 + v[valid] ** 2).max())
        spd_p999 = float(np.percentile(np.sqrt(u[valid] ** 2 + v[valid] ** 2),
                                       99.9))
        # the max is a single near-body corner cell; the CFL that actually
        # governs the bulk is the tail, so both are reported (L012-style
        # "state the operating point", CONVENTIONS s12 spirit).
        sp = [float(x) for x in np.percentile(sv, [99.0, 99.9, 99.99])]

        # palinstrophy from the SPECTRAL gradient (same operator the solver
        # differentiates with), on the valid-zeroed field; k_phys (L019).
        f = np.where(valid, om, 0.0)
        qh = np.fft.rfft2(f, norm='forward')
        w2 = rfft2_weights(N, N)
        ksq = kx_f[None, :] ** 2 + ky_f[:, None] ** 2
        pal = float(0.5 * np.sum(w2 * ksq * (qh.real ** 2 + qh.imag ** 2)))
        ens = float(0.5 * np.sum(w2 * (qh.real ** 2 + qh.imag ** 2)))
        # NOTE these are per-DOMAIN-AREA means of the valid-zeroed field
        # (norm='forward' => Parseval gives the domain mean directly).
        eta_Z = 2.0 * nu * pal                      # enstrophy dissipation
        k_diss = float((eta_Z / nu ** 3) ** (1.0 / 6.0)) if eta_Z > 0 else float('nan')

        kidx, kphys, Z = shell_enstrophy(om, valid, L)
        kpk = int(np.argmax(Z[1:]) + 1)
        k23 = int(round(N / 3.0))                   # 2/3-dealias ring index
        rows.append(dict(
            frame=int(i), t=t, U=U,
            u_max=umax, v_max=vmax, sum_uv_max=smax,
            speed_max=spd_max, speed_p999=spd_p999,
            S_from_u_max=ab2_stability_index(umax, dt, nu, dx),
            S_from_speed_max=ab2_stability_index(spd_max, dt, nu, dx),
            S_from_sum_uv_max=ab2_stability_index(smax, dt, nu, dx),
            sum_uv_p99=sp[0], sum_uv_p999=sp[1], sum_uv_p9999=sp[2],
            CFL_grid=smax * dt / dx,
            CFL_grid_p999=sp[1] * dt / dx,
            CFL_spectral=smax * dt * (np.pi / dx),
            CFL_spectral_p999=sp[1] * dt * (np.pi / dx),
            enstrophy=ens, palinstrophy=pal,
            eta_Z=eta_Z, k_diss_phys=k_diss,
            Z_peak_kidx=kpk, Z_peak=float(Z[kpk]),
            Z_at_dealias=float(Z[k23]), Z_at_nyq=float(Z[N // 2]),
            Z_ratio_dealias_over_peak=float(Z[k23] / Z[kpk]),
            Z_ratio_nyq_over_peak=float(Z[N // 2] / Z[kpk]),
        ))
        print(f'[flow] {member} frame {i} t={t:.3f} U={U:.4f} '
              f'|u|max={umax:.4f} CFL_grid={rows[-1]["CFL_grid"]:.4g} '
              f'k_diss={k_diss:.2f} Z(k_23)/Z(peak)={rows[-1]["Z_ratio_dealias_over_peak"]:.3e}')

    k_nyq = np.pi / dx
    assert rows, f'{member}: no finite frames scanned (L016)'

    def _peak(key):
        j = int(np.argmax([r[key] for r in rows]))
        return dict(value=float(rows[j][key]), frame=int(rows[j]['frame']),
                    t=float(rows[j]['t']), U_inlet=float(rows[j]['U']))

    kc = k_cut_phys(dx)
    stab = dict(
        k_cut_phys=kc,
        k_cut_note=('sqrt(2)*(2/3)*k_nyq_phys -- the 2/3-dealias ring on the '
                    'diagonal of the retained square; PHYSICAL k (L019)'),
        formula='S = (5/12)(k_cut |U|_max dt)^4 / (nu k_cut^2 dt)',
        gate=S_GATE,
        dt=dt, nu=nu,
        n_frames_scanned=len(rows),
        t_range=[float(rows[0]['t']), float(rows[-1]['t'])],
        # L016: every reported scalar is checked finite before it is quoted.
        peak_u_max=_peak('u_max'),
        peak_speed_max=_peak('speed_max'),
        peak_sum_uv_max=_peak('sum_uv_max'),
        S_at_peak_u_max=max(r['S_from_u_max'] for r in rows),
        S_at_peak_speed_max=max(r['S_from_speed_max'] for r in rows),
        S_at_peak_sum_uv_max=max(r['S_from_sum_uv_max'] for r in rows),
        # S ~ dt^3 at fixed |U|_max: what the same flow would score at dt/2.
        S_at_half_dt_speed_max=max(r['S_from_speed_max'] for r in rows) / 8.0,
        nan_first=nan_first,
        nan_clean=bool(nan_first is None),
        last_clean_frame=(int(rows[-1]['frame']) if nan_first is None
                          else int(nan_first['frame']) - 1),
    )
    for k in ('S_at_peak_u_max', 'S_at_peak_speed_max',
              'S_at_peak_sum_uv_max'):
        assert np.isfinite(stab[k]), f'{member}: {k} is not finite (L016)'
    print(f'[stab] {member}  k_cut={kc:.2f}  dt={dt:g}  nu={nu:g}  '
          f'S(u_max)={stab["S_at_peak_u_max"]:.3f}  '
          f'S(speed_max)={stab["S_at_peak_speed_max"]:.3f}  '
          f'S(sum_uv_max)={stab["S_at_peak_sum_uv_max"]:.3f}  '
          f'nan_clean={stab["nan_clean"]}')

    out = dict(
        stamp=stamp(), member=member, run_dir=str(run), stab_summary=stab,
        population=dict(mask='m_rig fine (chi_obs<=0.5 & chi_sponge<=%g)' % SPONGE_THRESH,
                        n_pixels=npix, n_total=int(N * N),
                        windowing='valid-zeroed before rfft2 (L013)'),
        grid=dict(N=N, L=L, dx=dx, k_nyq_phys=k_nyq,
                  k_dealias_phys=(2.0 / 3.0) * k_nyq,
                  k_idx_nyq=N // 2, k_idx_dealias=int(round(N / 3.0))),
        numerics=dict(dt=dt, nu=nu, penalty_factor=penalty,
                      eta_penalty_phys=penalty * dt,
                      sponge_factor=sponge_fac,
                      dt_over_eta_penalty=dt / (penalty * dt) if penalty else None,
                      nu_ksq_dt_at_dealias=nu * ((2.0 / 3.0) * k_nyq) ** 2 * dt,
                      nu_ksq_dt_at_nyq=nu * k_nyq ** 2 * dt),
        frames=rows,
    )
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(f'[flow] wrote {args.out}')


def sponge_clearance(chi_obs, chi_sp, L, D, tag, out_arrays):
    """How close the body sits to the sponge/BC patch and to the y-seam.

    The cape is bottom-ATTACHED, so 'distance to the y-boundary' is measured
    the way PREREG_2026-08-07_cape_commut P3 measured it: the obstacle
    CENTROID height above y = 0, in units of D (FPCape-const: 0.53 D).  The
    sponge overlap is the operational question P3 actually raises -- does the
    bc patch touch the body -- so it is measured directly on the mask, not
    inferred from the config fractions.
    """
    N = chi_obs.shape[-1]
    d = L / N
    yy, xx = np.mgrid[0:chi_obs.shape[0], 0:N]
    ob = chi_obs > 0.5
    sp_on = chi_sp > SPONGE_THRESH
    ys = (yy + 0.5) * d
    xs = (xx + 0.5) * d
    y_c = float(ys[ob].mean())
    prof_y = chi_sp.max(axis=1)          # sponge strength vs y (seam band)
    prof_x = chi_sp.max(axis=0)
    out_arrays[f'{tag}_sponge_prof_y'] = prof_y
    out_arrays[f'{tag}_sponge_prof_x'] = prof_x
    # x clearance: gap between the body and the nearest sponge-supported column
    body_cols = np.where(ob.any(axis=0))[0]
    sp_cols = np.where(sp_on.any(axis=0))[0]
    left_sp = sp_cols[sp_cols < body_cols.min()]
    right_sp = sp_cols[sp_cols > body_cols.max()]
    gap_l = (float(xs[0, body_cols.min()] - xs[0, left_sp.max()])
             if left_sp.size else None)
    gap_r = (float(xs[0, right_sp.min()] - xs[0, body_cols.max()])
             if right_sp.size else None)
    return dict(
        y_centroid=y_c, y_centroid_over_D=y_c / D,
        y_top=float(ys[ob].max()), y_top_over_D=float(ys[ob].max()) / D,
        periodic_y_gap=float(L - ys[ob].max()),
        periodic_y_gap_over_D=float(L - ys[ob].max()) / D,
        n_body_cells_in_sponge=int((ob & sp_on).sum()),
        frac_body_in_sponge=float((ob & sp_on).sum() / max(ob.sum(), 1)),
        max_chi_sponge_on_body=float(chi_sp[ob].max()),
        x_gap_to_left_sponge=gap_l,
        x_gap_to_left_sponge_over_D=(gap_l / D) if gap_l is not None else None,
        x_gap_to_right_sponge=gap_r,
        x_gap_to_right_sponge_over_D=(gap_r / D) if gap_r is not None else None,
        sponge_y_support_lo=float(ys[np.argmax(prof_y > SPONGE_THRESH), 0])
        if (prof_y > SPONGE_THRESH).any() else None,
        sponge_max_at_y0=float(prof_y[0]),
        sponge_thresh=SPONGE_THRESH,
    )


def coarse_geometry(chi_obs_fine, params, label, out_arrays,
                    chi_sp_fine=None):
    """G[chi_fine] at scale 8 with the deployed filter, then the rig's D."""
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical, to_spectral
    cpf = load_cpf()
    gp = dict(params['grid'])
    Ny, Nx = int(gp['Ny']), int(gp['Nx'])
    L = float(gp['Lx'])
    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    filt = SpecGaussFilter(LESFilter, grid_FR, deriv_FR, SCALE, ALPHA,
                           DELTA_LES, to_physical, to_spectral)
    t = torch.tensor(np.ascontiguousarray(chi_obs_fine[None]), dtype=grid_FR.ftype)
    bar = np.asarray(filt.from_physical(t).numpy(), dtype=np.float64).squeeze()
    sp_bar = None
    if chi_sp_fine is not None:
        ts = torch.tensor(np.ascontiguousarray(chi_sp_fine[None]),
                          dtype=grid_FR.ftype)
        sp_bar = np.asarray(filt.from_physical(ts).numpy(),
                            dtype=np.float64).squeeze()
        out_arrays[f'{label}_chi_sponge_coarse'] = sp_bar.astype(np.float32)
    Nc = bar.shape[-1]
    dxc = L / Nc
    dxf = L / Nx

    ob = bar > 0.5
    assert ob.any(), f'{label}: coarse chi has no cell above 0.5'
    yy, xx = np.mgrid[0:Nc, 0:Nc]
    D = 2.0 * np.sqrt(ob.sum() * dxc * dxc / np.pi)
    xc = float(xx[ob].mean()) * dxc
    yc = float(yy[ob].mean()) * dxc

    obf = chi_obs_fine > 0.5
    Df = 2.0 * np.sqrt(obf.sum() * dxf * dxf / np.pi)
    # column height profile of the fine body (cape sits on y = 0)
    col = obf.sum(axis=0) * dxf
    xs = (np.arange(Nx) + 0.5) * dxf
    nzc = np.where(col > 0)[0]
    h_max = float(col.max())
    i_pk = int(np.argmax(col))
    half = col >= 0.5 * h_max
    ihalf = np.where(half)[0]
    out_arrays[f'{label}_chi_fine_col'] = col
    out_arrays[f'{label}_chi_coarse'] = bar.astype(np.float32)
    clear = None
    if chi_sp_fine is not None:
        clear = dict(
            fine=sponge_clearance(chi_obs_fine, chi_sp_fine, L, D,
                                  f'{label}_fine', out_arrays),
            coarse=sponge_clearance(bar, sp_bar, L, D,
                                    f'{label}_coarse', out_arrays))
    return dict(
        clearance=clear,
        label=label, N_fine=Nx, N_coarse=Nc, L=L, dx_fine=dxf, dx_coarse=dxc,
        area_fine=float(obf.sum() * dxf * dxf), area_coarse=float(ob.sum() * dxc * dxc),
        n_cells_fine=int(obf.sum()), n_cells_coarse=int(ob.sum()),
        D_coarse=float(D), D_fine=float(Df), x_c=xc, y_c=yc,
        height_max=h_max, x_at_peak=float(xs[i_pk]),
        base_x_lo=float(xs[nzc.min()]), base_x_hi=float(xs[nzc.max()]),
        base_width=float(xs[nzc.max()] - xs[nzc.min()] + dxf),
        width_at_half_height=float(xs[ihalf.max()] - xs[ihalf.min()] + dxf),
        aspect_h_over_base=float(h_max / (xs[nzc.max()] - xs[nzc.min()] + dxf)),
        aspect_h_over_halfwidth=float(h_max / (xs[ihalf.max()] - xs[ihalf.min()] + dxf)),
        cells_across_half_width_fine=float((xs[ihalf.max()] - xs[ihalf.min()] + dxf) / dxf),
        cells_across_half_width_coarse=float((xs[ihalf.max()] - xs[ihalf.min()] + dxf) / dxc),
        mask_cfg=params.get('mask'),
    )


def cmd_geom(args):
    arrays = {}
    res = {}
    for tag, d in (('old', args.old), ('new', args.new)):
        p = read_params(d)
        chi, chi_sp, _g, _dv, _c = fine_masks(d, p)
        res[tag] = coarse_geometry(chi, p, tag, arrays, chi_sp_fine=chi_sp)
        res[tag]['run_dir'] = str(d)
        print(f'[geom] {tag}: {d}\n       {json.dumps(res[tag], default=float)}')

    # L008 cross-boundary check: the recomputed G[chi_fine] for the OLD cape
    # must equal the chi_obs_bar STORED in that member's shipped product.
    prod = Path(args.old) / 'DNS_LES_s8_specg_jac32_dl15.npz'
    if prod.exists():
        stored = np.asarray(np.load(prod)['chi_obs_bar'], dtype=np.float64).squeeze()
        err = float(np.abs(stored - arrays['old_chi_coarse'].astype(np.float64)).max())
        res['chi_bar_vs_stored_maxdiff'] = err
        print(f'[geom] L008 check: recomputed G[chi_fine] vs STORED '
              f'chi_obs_bar  max|d| = {err:.3e}')
        assert err < 1e-5, 'recomputed coarse chi != the shipped chi_obs_bar'
    else:
        res['chi_bar_vs_stored_maxdiff'] = None

    o, n = res['old'], res['new']
    res['ratios'] = dict(
        height=n['height_max'] / o['height_max'],
        base_width=n['base_width'] / o['base_width'],
        width_at_half_height=n['width_at_half_height'] / o['width_at_half_height'],
        area_fine=n['area_fine'] / o['area_fine'],
        D_coarse=n['D_coarse'] / o['D_coarse'],
        aspect_h_over_base=n['aspect_h_over_base'] / o['aspect_h_over_base'],
    )
    res['stamp'] = stamp()
    Path(args.out_json).write_text(json.dumps(res, indent=2, default=float))
    np.savez_compressed(args.out_npz, **arrays)
    # thin fine masks for plotting: crop to the body neighbourhood, keep full res
    print(f'[geom] wrote {args.out_json} and {args.out_npz}')


def cmd_cropmask(args):
    """Save the FINE chi_obs of a run, cropped to the body + margin, for the
    approval plot. The array saved is the SOLVER'S OWN chi_obs (no rebuild)."""
    z = np.load(Path(args.run_dir) / 'DNS_FR.npz')
    chi = np.asarray(z['chi_obs'], dtype=np.float32).squeeze()
    p = read_params(args.run_dir)
    L = float(p['grid']['Lx'])
    N = chi.shape[-1]
    dx = L / N
    ny0, ny1 = 0, int(np.ceil(args.y_max / dx))
    nx0 = int(np.floor(args.x_min / dx))
    nx1 = int(np.ceil(args.x_max / dx))
    np.savez_compressed(args.out, chi=chi[ny0:ny1, nx0:nx1],
                        x0=nx0 * dx, x1=nx1 * dx, y0=ny0 * dx, y1=ny1 * dx,
                        dx=dx, L=L, N=N,
                        mask_cfg=json.dumps(p.get('mask'), default=float))
    print(f'[cropmask] {args.run_dir} -> {args.out} '
          f'shape {chi[ny0:ny1, nx0:nx1].shape}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    f = sub.add_parser('flow')
    f.add_argument('member_dir')
    f.add_argument('--n-frames', type=int, default=3)
    f.add_argument('--frame-stride', type=int, default=20)
    f.add_argument('--scan-stride', type=int, default=0,
                   help='>0: scan the WHOLE record forward with this frame '
                        'stride instead of taking the last n-frames. '
                        'Required for |U|_max of a modulated member (the '
                        'crest is not at the end) and for the NaN scan.')
    f.add_argument('--t-min', type=float, default=0.0,
                   help='scan mode: ignore frames before this time '
                        '(developed-flow floor).')
    f.add_argument('--out', required=True)
    f.set_defaults(func=cmd_flow)

    g = sub.add_parser('geom')
    g.add_argument('--old', required=True)
    g.add_argument('--new', required=True)
    g.add_argument('--out-json', required=True)
    g.add_argument('--out-npz', required=True)
    g.set_defaults(func=cmd_geom)

    c = sub.add_parser('cropmask')
    c.add_argument('run_dir')
    c.add_argument('--x-min', type=float, default=2.0)
    c.add_argument('--x-max', type=float, default=9.0)
    c.add_argument('--y-max', type=float, default=8.0)
    c.add_argument('--out', required=True)
    c.set_defaults(func=cmd_cropmask)

    args = ap.parse_args()
    print(json.dumps(stamp()))
    args.func(args)


if __name__ == '__main__':
    main()
