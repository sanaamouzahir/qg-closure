"""
ORDER F (Sanaa 2026-07-28, extends ORDER R R4) — force extraction.

F1 formula (volume penalization, Kolomenskiy & Schneider 2009 JCP 228):
    F(t) = (rho/eta) * INT_B chi (u - u_s) dA  +  rho * d/dt INT_B chi u dA
with rho = 1 (nondimensional solver), u_s = 0 (static body), eta =
pde.penalty * dt of the PRODUCING run — exactly the coefficient the solver's
Brinkman patch uses (obstacle.py: eta = op.params.penalty * op.dt; the
vorticity source is -curl(chi(u-u_s))/eta, i.e. the momentum penalty is
-(chi/eta)(u-u_s), so the force ON THE BODY is +(1/eta) INT chi(u-u_s)).
chi = the run's stored FILTERED obstacle weight chi_obs_bar (continuous),
so fDNS and rollout arms integrate against the IDENTICAL body definition —
same extraction code both sides (F4).
Term 2 is COMPUTED (centered FD in t of the stored integral), never assumed:
--term2-check reports term2/term1 on FPC-ou frames; < 1% -> reported and
dropped WITH the stated check, else kept (F1).

F2 normalization (2D):  C_D(t) = 2 F_x(t) / (rho U(t)^2 D), C_L analogous;
U(t) = INSTANTANEOUS inflow (linear interp of the manifest table, the same
convention as Pi*). Dimensional F_x, F_y ALWAYS stored alongside — arm
comparisons are done on F(t), no low-U(t) denominator pathology.

F3 sanity (mandatory before cross-arm reads, FPC-const): C_L spectrum must
peak at f_s and C_D at 2 f_s — the 2:1 ratio is the extraction's health
certificate; absence = debug the EXTRACTION, not the flow.

F4 reporting: const member -> mean C_D over >= 40 shedding cycles (window
stated IN CYCLES), C_L' rms (mean ~0 by symmetry, not reported), St from
the C_L spectrum peak; two consecutive 40-cycle windows compared (Lehmkuhl
2013 slow modulation) — if they disagree beyond a few %, LENGTHEN, don't
average away. Modulated members: time series are the primary deliverable;
every scalar carries window + normalization labels.

F5 (optional, low priority, --impulse-check): 2D impulse form
F = -rho d/dt INT (y w, -x w) dA on a short const window; the Noca-type
boundary-flux corrections for the periodic/sponged domain are NOT included
in v1 — the check is indicative, stated on output.

RECONCILIATION NOTE: the historical Cd/Cl series (scalars.npz consumed by
upstream_effect_on_forces.py) were produced by cluster-side solve-time code
not present in the local tree. On recovery: diff that code against this
module; converge to ONE implementation (this module is written to be it).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dataset_piff import RunData, _f


# --------------------------------------------------------------------- #
def body_integrals(u, v, chi, dA):
    """INT chi*u dA, INT chi*v dA for one frame (2D arrays)."""
    return float((chi * u).sum() * dA), float((chi * v).sum() * dA)


def force_series(times, Iu, Iv, eta, rho=1.0, keep_term2=True):
    """F1: term1 = (rho/eta)*I(t); term2 = rho * dI/dt (centered FD, one-
    sided ends). Returns dict of series incl. both terms separately."""
    t = np.asarray(times, float)
    Iu = np.asarray(Iu, float); Iv = np.asarray(Iv, float)
    t1x, t1y = (rho / eta) * Iu, (rho / eta) * Iv
    t2x = rho * np.gradient(Iu, t)
    t2y = rho * np.gradient(Iv, t)
    Fx = t1x + (t2x if keep_term2 else 0.0)
    Fy = t1y + (t2y if keep_term2 else 0.0)
    return {'t': t, 'Fx': Fx, 'Fy': Fy,
            'term1_x': t1x, 'term2_x': t2x,
            'term1_y': t1y, 'term2_y': t2y}


def coefficients(F, U_of_t, D, rho=1.0):
    """F2: C_D = 2 Fx / (rho U(t)^2 D); instantaneous U(t)."""
    U = np.asarray([U_of_t(tt) for tt in F['t']], float)
    den = rho * U * U * D
    return {'Cd': 2.0 * F['Fx'] / den, 'Cl': 2.0 * F['Fy'] / den, 'U': U}


def spectrum_peak(x, t):
    """Periodogram peak frequency of a (detrended) series on uniform-ish t."""
    x = np.asarray(x, float)
    x = x - x.mean()
    dt = float(np.median(np.diff(t)))
    f = np.fft.rfftfreq(x.size, d=dt)
    P = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    if f.size < 3:
        return float('nan'), f, P
    i = 1 + int(np.argmax(P[1:]))
    return float(f[i]), f, P


def f3_sanity(C, out_png=None, tol=0.15):
    """F3: f(Cd) == 2*f(Cl) within tol. Returns dict verdict."""
    fL, fLf, PL = spectrum_peak(C['Cl'], C['t'])
    fD, fDf, PD = spectrum_peak(C['Cd'], C['t'])
    ratio = fD / fL if fL > 0 else float('nan')
    ok = np.isfinite(ratio) and abs(ratio - 2.0) < 2.0 * tol
    if out_png:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.semilogy(fLf, PL / max(PL.max(), 1e-300), label=f'C_L (peak {fL:.4f})')
        ax.semilogy(fDf, PD / max(PD.max(), 1e-300), label=f'C_D (peak {fD:.4f})')
        ax.axvline(fL, ls='--', c='tab:blue', lw=0.8)
        ax.axvline(2 * fL, ls='--', c='tab:orange', lw=0.8)
        ax.set_xlabel('f'); ax.set_ylabel('normalized power')
        ax.set_title(f'F3 health certificate: f_D/f_L = {ratio:.3f} '
                     f'(must be ~2) -> {"PASS" if ok else "FAIL"}', fontsize=10)
        ax.legend(); ax.grid(alpha=0.3)
        ax.set_xlim(0, 6 * fL if fL > 0 else None)
        fig.tight_layout(); fig.savefig(out_png, dpi=140); plt.close(fig)
    return {'f_Cl_peak': fL, 'f_Cd_peak': fD, 'ratio': float(ratio),
            'pass_2to1': bool(ok)}


def f4_const_stats(C, f_s, n_cycles=40):
    """F4 const-member stats: mean Cd + Cl' rms over two consecutive
    n_cycles windows (Lehmkuhl slow-modulation check), St from the C_L
    peak. Window lengths stated IN CYCLES."""
    t = C['t']
    Tc = 1.0 / f_s
    span = n_cycles * Tc
    out = {'window_cycles': n_cycles, 'f_s': f_s}
    wins = []
    t_hi = t[-1]
    for k in (2, 1):                       # last two consecutive windows
        lo, hi = t_hi - k * span, t_hi - (k - 1) * span
        m = (t >= lo) & (t < hi)
        if m.sum() < 8:
            continue
        cd = C['Cd'][m]; cl = C['Cl'][m]
        wins.append({'t_lo': float(lo), 't_hi': float(hi),
                     'Cd_mean': float(cd.mean()),
                     'Cl_rms_fluct': float(np.sqrt(((cl - cl.mean()) ** 2).mean()))})
    out['windows'] = wins
    if len(wins) < 2:
        print(f"[F4] WARNING: record too short for two {n_cycles}-cycle "
              f"windows (need {2 * n_cycles / f_s:.1f} time units, have "
              f"{t[-1] - t[0]:.1f}) — stats below are UNQUALIFIED, lengthen "
              f"the run")
    if len(wins) == 2 and wins[0]['Cd_mean'] != 0:
        dis = abs(wins[1]['Cd_mean'] - wins[0]['Cd_mean']) \
            / abs(wins[0]['Cd_mean'])
        out['window_disagreement_frac'] = float(dis)
        out['lengthen_window'] = bool(dis > 0.03)
        if dis > 0.03:
            print(f"[F4] WARNING: two {n_cycles}-cycle windows disagree by "
                  f"{100 * dis:.1f}% (> few %) — LENGTHEN the window "
                  f"(Lehmkuhl slow modulation), do not average away")
    return out


def impulse_force(omega_frames, times, xs, ys, dA, rho=1.0):
    """F5 (indicative only, v1): F = -rho d/dt INT (y w, -x w) dA.
    Noca-type boundary-flux corrections for the periodic/sponged domain are
    NOT included — stated on every output."""
    X, Y = np.meshgrid(xs, ys)
    Ix = np.array([rho * (Y * w).sum() * dA for w in omega_frames])
    Iy = np.array([-rho * (X * w).sum() * dA for w in omega_frames])
    return {'t': np.asarray(times, float),
            'Fx': -np.gradient(Ix, times), 'Fy': -np.gradient(Iy, times),
            'caveat': 'no boundary-flux (Noca) corrections in v1 — indicative'}


# --------------------------------------------------------------------- #
def extract_fdns(r, eta, t_lo=None, t_hi=None):
    """F1 on the stored filtered-DNS frames of a RunData member."""
    fis = np.arange(r.times.size)
    if t_lo is not None:
        fis = fis[(r.times[fis] >= t_lo)]
    if t_hi is not None:
        fis = fis[(r.times[fis] <= t_hi)]
    dA = r.dx * r.dy
    Iu, Iv = [], []
    for fi in fis:
        a, b = body_integrals(r.u[fi].astype(np.float64),
                              r.v[fi].astype(np.float64), r.chi_obs, dA)
        Iu.append(a); Iv.append(b)
    return force_series(r.times[fis], Iu, Iv, eta)


def extract_rollout(outdir, eta):
    """F1 from a rollout arm's progress.csv (per-step int_chi_u/int_chi_v
    columns written by rollout_piff)."""
    ts, Iu, Iv = [], [], []
    with open(Path(outdir) / 'progress.csv') as f:
        for row in csv.DictReader(f):
            if row.get('int_chi_u', '') != '':
                ts.append(float(row['t']))
                Iu.append(float(row['int_chi_u']))
                Iv.append(float(row['int_chi_v']))
    if not ts:
        raise SystemExit(f"{outdir}/progress.csv has no int_chi_u column — "
                         f"rollout predates ORDER F; rerun the arm")
    return force_series(ts, Iu, Iv, eta)


def eta_from_config(run_dir):
    """eta = pde.penalty * time.dt of the PRODUCING run's config.yaml."""
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(Path(run_dir) / 'config.yaml')
    return float(cfg.qg.pde.penalty) * float(cfg.qg.time.dt), \
        {'penalty': float(cfg.qg.pde.penalty), 'dt': float(cfg.qg.time.dt)}


def main():
    ap = argparse.ArgumentParser(description='ORDER F force extraction')
    ap.add_argument('--run-dir', required=True, help='member sim dir')
    ap.add_argument('--ckpt', required=True, help='conf source for RunData')
    ap.add_argument('--rollout-dir', default=None,
                    help='if set: extract from this rollout arm (progress '
                         'csv); else from the stored fDNS frames')
    ap.add_argument('--rollout-config', default=None,
                    help='config.yaml dir of the rollout (for its eta); '
                         'defaults to --run-dir (same penalty, coarse dt '
                         'differences handled by eta_from_config)')
    ap.add_argument('--t-lo', type=float, default=None)
    ap.add_argument('--t-hi', type=float, default=None)
    ap.add_argument('--n-cycles', type=int, default=40)
    ap.add_argument('--term2-check', action='store_true',
                    help='F1: report term2/term1 (run on FPC-ou)')
    ap.add_argument('--impulse-check', action='store_true',
                    help='F5 cross-check (short const window; indicative)')
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    r = RunData(args.run_dir, ck['conf'])
    eta, eta_prov = eta_from_config(args.rollout_config or args.run_dir)
    if args.rollout_dir:
        # the arm's ACTUAL dt (manifest) wins over the config dt — eta must
        # match the coefficient the arm's Brinkman patch really used
        mp = Path(args.rollout_dir) / 'manifest.json'
        if mp.exists():
            man = json.loads(mp.read_text())
            eta = eta_prov['penalty'] * float(man['dt'])
            eta_prov = {'penalty': eta_prov['penalty'],
                        'dt': float(man['dt']), 'dt_source': 'arm manifest'}
    print(f"[F1] eta = penalty*dt = {eta:.3e} ({eta_prov})")

    if args.rollout_dir:
        F = extract_rollout(args.rollout_dir, eta)
        src = f'rollout:{args.rollout_dir}'
    else:
        F = extract_fdns(r, eta, args.t_lo, args.t_hi)
        src = 'fDNS-stored-frames'

    # F1 term-2 magnitude check
    t1 = np.sqrt(F['term1_x'] ** 2 + F['term1_y'] ** 2)
    t2 = np.sqrt(F['term2_x'] ** 2 + F['term2_y'] ** 2)
    t2_frac = float(np.median(t2) / max(np.median(t1), 1e-300))
    print(f"[F1] term2/term1 (median magnitude): {t2_frac:.3e} "
          + ("-> < 1%: dropping term2 would be admissible; KEPT in the "
             "series regardless (both stored)" if t2_frac < 0.01
             else "-> >= 1%: term2 is load-bearing, KEPT"))

    # F2: coefficients with INSTANTANEOUS U(t); dimensional always stored
    U_tab = r.U_snap.astype(np.float64)
    U_of_t = lambda tt: float(np.interp(tt, r.times, U_tab))
    C = coefficients(F, U_of_t, r.D)
    C['t'] = F['t']

    with open(outdir / 'forces.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'Fx', 'Fy', 'term1_x', 'term2_x', 'term1_y',
                    'term2_y', 'U', 'Cd', 'Cl'])
        for i in range(F['t'].size):
            w.writerow([F['t'][i], F['Fx'][i], F['Fy'][i],
                        F['term1_x'][i], F['term2_x'][i],
                        F['term1_y'][i], F['term2_y'][i],
                        C['U'][i], C['Cd'][i], C['Cl'][i]])

    # F3 sanity + F4 stats
    ver = f3_sanity(C, out_png=outdir / 'f3_spectra.png')
    print(f"[F3] f_Cl {ver['f_Cl_peak']:.4f}, f_Cd {ver['f_Cd_peak']:.4f}, "
          f"ratio {ver['ratio']:.3f} -> "
          f"{'PASS' if ver['pass_2to1'] else 'FAIL (debug the EXTRACTION)'}")
    stats = f4_const_stats(C, ver['f_Cl_peak'], args.n_cycles) \
        if ver['f_Cl_peak'] > 0 else {}
    if ver['f_Cl_peak'] > 0:
        stats['St'] = float(ver['f_Cl_peak'] * r.D
                            / max(np.mean(C['U']), 1e-300))

    summary = {'source': src, 'member': r.name, 'eta': eta,
               'eta_provenance': eta_prov, 'rho': 1.0,
               'chi_weight': 'chi_obs_bar (filtered, continuous)',
               'U_convention': 'instantaneous inflow, linear interp (== Pi*)',
               'term2_over_term1_median': t2_frac,
               'f3': ver, 'f4': stats,
               'normalization': 'C = 2F/(rho U(t)^2 D)  [2D: D not D^2]'}
    if args.rollout_dir:
        # sweep-2 F5: a ~20-time-unit rollout arm holds ~4 shedding cycles —
        # the F3 certificate, St and F4 windows need the LONG fDNS record;
        # on arms they are indicative at best. The F(t) series is the arm
        # deliverable; scalars carry this label.
        summary['scalar_caveat'] = ('SHORT ROLLOUT-ARM RECORD: f3/f4/St '
                                    'indicative only — certify against the '
                                    'fDNS extraction, compare arms on the '
                                    'F(t) series')
        print(f"[F] NOTE: {summary['scalar_caveat']}")

    if args.impulse_check:
        xs = (np.arange(r.Nx) + 0.5) * r.dx
        ys = (np.arange(r.Ny) + 0.5) * r.dy
        fis = np.arange(r.times.size)
        if args.t_lo is not None:
            fis = fis[r.times[fis] >= args.t_lo]
        fis = fis[:min(len(fis), 200)]
        Fi = impulse_force([r.omega[fi].astype(np.float64) for fi in fis],
                           r.times[fis], xs, ys, r.dx * r.dy)
        m = np.isin(np.round(F['t'], 8), np.round(Fi['t'], 8))
        summary['f5_impulse'] = {
            'caveat': Fi['caveat'],
            'Fx_ratio_median': float(np.median(
                Fi['Fx'][1:-1] / np.where(np.abs(F['Fx'][m][1:-1]) > 1e-300,
                                          F['Fx'][m][1:-1], np.nan)))
            if m.sum() == Fi['t'].size else 'time-grid mismatch'}

    with open(outdir / 'force_summary.json', 'w') as f:
        json.dump(summary, f, indent=1, default=float)
    print(f"[F] wrote {outdir}/forces.csv + force_summary.json")


if __name__ == '__main__':
    main()
