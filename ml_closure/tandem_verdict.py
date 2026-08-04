"""tandem_verdict.py -- post-run diagnostics + provenance for the tandem
true-closure trio (Sanaa order 2026-08-03: "once the rollouts are done,
prepare all the diagnostics as well as a yaml file" recording filters,
dealiasing, IC time, masking, augmented scheme, formulas, Re at compute
time, modulation function).

Inputs: the three arm outdirs written by tandem_true_closure.py
(progress.csv + summary.json; pi_timeseries.npz where --dump-pi ran).

Products in --out:
  verdict_corr_rel.png      corr(t), rel(t), corr_k100(t), rel_k100(t),
                            none vs raw vs ylp75  [population: rd.valid]
  pi_diagnostics.png        Pi rms(t), enstrophy transfer <om,Pi>(t),
                            energy transfer -<psi,Pi>(t), probe temporal
                            spectra per region, mean shell spectrum
  PROVENANCE.yaml           the full experiment record (see fields below)
  summary.md                terse verdict table

All Pi statistics are valid-mask population by construction (the tandem
recorded them that way -- L001).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ARMS = ('none', 'raw', 'ylp75')
CODE_VERSION = 'verdict-f902f13-convlock'
COLS = {'none': '0.4', 'raw': 'tab:blue', 'ylp75': 'tab:red',
        'pres': 'tab:green'}


def read_arm(d):
    d = Path(d)
    rows = list(csv.DictReader(open(d / 'progress.csv')))
    out = {k: np.array([float(r[k]) for r in rows])
           for k in rows[0]}
    out['summary'] = json.loads((d / 'summary.json').read_text())
    # metric-version tag (audit 2026-08-04): v3 = unified metrics.py; the
    # summary records it from v3 on. Older runs: v2 if the arm carried the
    # ad6c1b6 valid-zeroed k100 (has corr_band), else v1.
    out['metric_version'] = int(out['summary'].get(
        'metric_version', 2 if 'corr_band' in rows[0] else 1))
    p = d / 'pi_timeseries.npz'
    out['pi'] = np.load(p) if p.exists() else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--none-dir', required=True)
    ap.add_argument('--raw-dir', required=True)
    ap.add_argument('--ylp75-dir', required=True)
    ap.add_argument('--run-dir', required=True,
                    help='member dir (config.yaml, U_of_t.npz) for Re/U(t)')
    ap.add_argument('--pres-dir', default=None,
                    help='optional Pi+P_res arm outdir (full explicit-'
                         'source defect) -- ledger item (b) attribution')
    ap.add_argument('--twin-dir', default=None,
                    help='tandem_twin.py outdir -- intrinsic predictability '
                         'overlay; decorrelation times reported as fraction '
                         'of intrinsic (Ross-style)')
    ap.add_argument('--ic-npz', default=None,
                    help='fine IC frame -- enables the tau_eddy theory '
                         'estimate (omega_rms based)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--allow-mixed-metrics', action='store_true',
                    help='overlay sources with different metric_version '
                         '(k100/band columns are then NON-comparable across '
                         'sources; figure is stamped with the mix)')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stamp = (f'{CODE_VERSION} job '
             f"{os.environ.get('SLURM_JOB_ID', 'local')} "
             + time.strftime('%Y-%m-%d %H:%M'))
    arms = {'none': read_arm(args.none_dir), 'raw': read_arm(args.raw_dir),
            'ylp75': read_arm(args.ylp75_dir)}
    if args.pres_dir:
        arms['pres'] = read_arm(args.pres_dir)
    arm_names = tuple(arms.keys())
    twin = read_arm(args.twin_dir) if args.twin_dir else None

    # ---- metric-version guard (audit 2026-08-04, L009): refuse to mix
    # metric definitions silently. Full corr/rel are identical across
    # versions; k100/band columns are NOT (v2 zeroed to valid support,
    # the pre-fix twin never did).
    mv = {a: arms[a]['metric_version'] for a in arm_names}
    if twin is not None:
        mv['twin'] = twin['metric_version']
    if len(set(mv.values())) > 1:
        msg = ('metric-version MIX across sources: '
               + ', '.join(f'{k}=v{v}' for k, v in mv.items())
               + ' -- k100/band columns are not comparable between them.')
        if not args.allow_mixed_metrics:
            sys.exit('[verdict] ' + msg
                     + ' Rerun the odd sources or pass '
                       '--allow-mixed-metrics to overlay anyway.')
        print('[verdict] WARNING (overlaying anyway): ' + msg, flush=True)
        stamp += '  [MIXED METRICS: ' + ','.join(
            f'{k}=v{v}' for k, v in mv.items()) + ']'
    S = arms['raw']['summary']
    t0 = float(S['t_start'])
    dt = float(S['dt'])

    # ---- Re + modulation function at the IC time --------------------------
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(Path(args.run_dir) / 'config.yaml')
    # C3 (audit 2026-08-04): the config path is qg.pde.nu -- the old
    # grid/param lookups never resolved, printing Re(t0)=nan in every title
    nu = float(OmegaConf.select(
        cfg, 'qg.pde.nu',
        default=OmegaConf.select(
            cfg, 'qg.grid.nu',
            default=OmegaConf.select(cfg, 'qg.param.nu',
                                     default=float('nan')))))
    # D exactly as the run itself defined it: summary.json records
    # T_shed = D / (0.21 * U_mid) with U_mid = 2.0 (tandem_true_closure)
    D = 0.21 * 2.0 * float(S['T_shed'])
    ut = Path(args.run_dir) / 'U_of_t.npz'
    if ut.exists():
        uz = np.load(ut)
        keys = list(uz.files)
        tk = next((k for k in keys if k.lower() in ('t', 'times', 'time')),
                  keys[0])
        uk = next((k for k in keys if k.lower() in ('u', 'u_of_t', 'vel')),
                  keys[1 if keys[0] == tk else 0])
        tt, uu = uz[tk].reshape(-1), uz[uk].reshape(-1)
        U0 = float(np.interp(t0, tt, uu))
        modulation = (f'tabulated U(t) [{ut.name}, keys {tk}/{uk}], '
                      f'U(t0)={U0:.4f}, '
                      f'range [{uu.min():.3f},{uu.max():.3f}]')
    else:
        U0 = float(OmegaConf.select(cfg, 'qg.bc.inlet_velocity',
                                    default=2.0))
        modulation = f'constant inflow U={U0}'
    Re0 = U0 * D / nu if np.isfinite(nu) and np.isfinite(D) else float('nan')

    # ---- verdict figure ----------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    for key, ax, ttl in ((('corr'), axs[0, 0], 'corr(omega_c, omega_bar_f)'),
                         (('rel'), axs[0, 1], 'rel-L2'),
                         (('corr_k100'), axs[1, 0], 'corr, k<=100'),
                         (('rel_k100'), axs[1, 1], 'rel-L2, k<=100')):
        for a in arm_names:
            ax.plot(arms[a]['t'], arms[a][key], color=COLS[a], lw=1.3,
                    label=f"{a} (final {arms[a][key][-1]:.3f})")
            # A3 companion: anomaly (mean-centered) corr kills the
            # persistent-structure knee -- dashed, same colour
            if key == 'corr' and 'corr_anom' in arms[a]:
                ax.plot(arms[a]['t'], arms[a]['corr_anom'], color=COLS[a],
                        lw=0.9, ls='--', alpha=0.7,
                        label=f"{a} anom (final "
                              f"{arms[a]['corr_anom'][-1]:.3f})")
        ax.set_title(ttl + '   [population: valid mask]', fontsize=10)
        ax.set_xlabel('t'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        if key.startswith('rel'):
            ax.set_yscale('log')
    fig.suptitle(f"tandem true-closure  {Path(args.run_dir).name}  "
                 f"t0={t0:.3f}  dt={dt:g}  Re(t0)={Re0:.0f}  [{stamp}]", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'verdict_corr_rel.png', dpi=140)
    plt.close(fig)

    # ---- Pi diagnostics (raw arm's dump) -----------------------------------
    pz = arms['raw']['pi']
    if pz is not None:
        scal = pz['scal']       # [t, rms_valid, omPi_valid, negpsiPi_valid]
        probes = pz['probes']   # (T, 24)
        preg = pz['probe_region']
        spec = pz['spec_every10']
        fig, axs = plt.subplots(2, 3, figsize=(17, 8))
        for j, (ttl, ylab) in enumerate(
                [('Pi rms (valid px)', 'rms'),
                 ('enstrophy transfer <omega,Pi> (valid)', 'mean om*Pi'),
                 ('energy transfer -<psi,Pi> (valid)', 'mean -psi*Pi')]):
            axs[0, j].plot(scal[:, 0], scal[:, j + 1], lw=0.8)
            axs[0, j].set_title(ttl, fontsize=10)
            axs[0, j].set_xlabel('t'); axs[0, j].grid(alpha=0.3)
        # probe temporal spectra per region
        ax = axs[1, 0]
        T = probes.shape[0]
        freqs = np.fft.rfftfreq(T, d=dt)
        St_f = 0.21 * U0 / D if np.isfinite(D) else None
        for reg_id, col in ((0, 'tab:red'), (1, 'tab:blue'),
                            (2, 'tab:green')):
            sel = preg == reg_id
            P = np.abs(np.fft.rfft(
                probes[:, sel] - probes[:, sel].mean(0), axis=0)) ** 2
            ax.loglog(freqs[1:], P.mean(1)[1:], color=col, lw=1.0,
                      label=f'region {reg_id}')
        if St_f:
            ax.axvline(St_f, color='k', ls='--', lw=0.8,
                       label=f'f_shed={St_f:.2f}')
        ax.set_xlabel('f'); ax.set_title(
            'Pi probe temporal spectra (8 probes/region, valid px)',
            fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        # mean spatial shell spectrum + early/late
        ax = axs[1, 1]
        k = np.arange(spec.shape[1])
        nsp = spec.shape[0]
        ax.loglog(k[1:], spec[:nsp // 5].mean(0)[1:], 'b-', lw=1,
                  label='first 20%')
        ax.loglog(k[1:], spec[-nsp // 5:].mean(0)[1:], 'r-', lw=1,
                  label='last 20%')
        ax.set_xlabel('k shell')
        ax.set_title('Pi shell spectrum (full coarse domain FFT of the '
                     'valid-supported field)', fontsize=9)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        # cumulative transfers
        ax = axs[1, 2]
        ax.plot(scal[:, 0], np.cumsum(scal[:, 2]) * dt, label='int <om,Pi> dt')
        ax.plot(scal[:, 0], np.cumsum(scal[:, 3]) * dt,
                label='int -<psi,Pi> dt')
        ax.set_xlabel('t'); ax.set_title('cumulative transfers', fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.suptitle(f'true closure Pi diagnostics  '
                     f'{Path(args.run_dir).name}  [valid-mask population]',
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(out / 'pi_diagnostics.png', dpi=140)
        plt.close(fig)

    # ---- growth diagnostic: chaos vs band-shock vs bias (Sanaa 2026-08-03)
    # (twin already read + version-guarded at the top of main)

    def t_dec(tv, cv, thr):
        """first crossing time of corr below thr (linear interp), or nan."""
        below = np.flatnonzero(cv < thr)
        if below.size == 0:
            return float('nan')
        j = below[0]
        if j == 0:
            return float(tv[0])
        f = (cv[j - 1] - thr) / max(cv[j - 1] - cv[j], 1e-30)
        return float(tv[j - 1] + f * (tv[j] - tv[j - 1]))

    def fit_sigma(tv, rv):
        """sigma = d/dt ln(rel) least-squares over the exponential window
        (rel in (5*rel0, 0.3)). Identity: slope of ln(1-corr) = 2*sigma
        while amplitudes match (1-corr ~ rel^2/2). Returns nan when the
        window is empty -- e.g. the ARMS, whose error is continuously
        FORCED by the model residual and saturates immediately: no
        exponential window exists and no Lyapunov rate is defined for
        them (only t_dec is)."""
        rv = np.asarray(rv)
        lo = max(5.0 * max(rv[0], 1e-12), 1e-9)
        sel = (rv > lo) & (rv < 0.3)
        if sel.sum() < 4:
            return float('nan')
        p = np.polyfit(tv[sel], np.log(rv[sel]), 1)
        return float(p[0])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 4.8))
    curves = {a: (arms[a]['t'], arms[a]['corr'], arms[a]['rel'])
              for a in arm_names}
    if twin is not None:
        curves['twin'] = (twin['t'], twin['corr'], twin['rel'])
    lam = {}
    for name, (tv, cv, rv) in curves.items():
        col = COLS.get(name, 'k')
        e = np.maximum(1.0 - cv, 1e-16)
        lam[name] = fit_sigma(tv, rv)
        axA.semilogy(tv - tv[0], e, color=col, lw=1.3,
                     label=f'{name} (sigma={lam[name]:.2f}/t)'
                     if np.isfinite(lam[name]) else name)
        axB.plot(tv - tv[0], cv, color=col, lw=1.3, label=name)
    axA.set_xlabel('t - t0'); axA.set_ylabel('1 - corr')
    axA.set_title('log(1-corr): straight = chaos; early jump = band shock; '
                  'steady drift = bias', fontsize=9)
    axA.grid(alpha=0.3); axA.legend(fontsize=8)
    for thr, ls in ((0.96, ':'), (0.5, '--')):
        axB.axhline(thr, color='0.6', ls=ls, lw=0.8)
    axB.set_xlabel('t - t0'); axB.set_ylabel('corr')
    axB.set_title('decorrelation vs intrinsic twin', fontsize=10)
    axB.grid(alpha=0.3); axB.legend(fontsize=8)
    fig.suptitle(f'error growth diagnostic  {Path(args.run_dir).name}  '
                 f'[population: valid mask]  [{stamp}]', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'growth_diagnostic.png', dpi=140)
    plt.close(fig)

    dec_tbl = {}
    for name, (tv, cv, _rv) in curves.items():
        dec_tbl[name] = {thr: t_dec(tv - tv[0], cv, thr)
                         for thr in (0.96, 0.5)}
    theory = ''
    if args.ic_npz and Path(args.ic_npz).exists():
        om_ic = np.asarray(np.load(args.ic_npz)['omega'])
        om_rms = float(np.sqrt(np.mean(om_ic ** 2)))  # population: full fine
        tau_e = 1.0 / om_rms
        theory = (f'omega_rms(IC, full fine domain)={om_rms:.3f} -> '
                  f'tau_eddy=1/omega_rms={tau_e:.3f}; ')
        if twin is not None and np.isfinite(lam.get('twin', np.nan)):
            theory += (f'lambda_twin*tau_eddy='
                       f'{lam["twin"] * tau_e:.2f} (O(1) expected); ')
        theory += f'T_shed={float(S["T_shed"]):.3f}'

    # ---- PROVENANCE.yaml (every field Sanaa listed, from the run itself) ---
    prov = f"""# tandem true-closure experiment -- full provenance
# generated by tandem_verdict.py from the runs' own summary.json/config
member: {Path(args.run_dir).name}
ic:
  source: single DNS_FR full-resolution frame (fine solver restarted from it)
  t_start: {t0}
  frame_index: {S.get('frame', 'see summary.json')}
  registration: step-0 corr(omega_c, G[omega_f]) asserted == 1 (passed)
grids:
  fine: {int(S['coarse_n']) * int(S['scale'])}^2 DNS
  coarse: {int(S['coarse_n'])}^2 (scale {int(S['scale'])})
  dt_both: {dt}   # SAME dt fine and coarse, lockstep -- no interpolation
filters:
  target_side_G: >
    all-Gaussian production filter (make_all_gaussian_filter, byte-same
    operator as the training-target build): gaussian alpha={S['alpha']}
    fine-cells o gaussian delta_LES={S['delta_les']} coarse-cells
    (= {int(float(S['delta_les']) * S['scale'])} fine cells) o avg-pool
    x{int(S['scale'])}; sharp spectral cutoff DISABLED (P2 variant).
  arm_none: no injection (chaotic-divergence baseline)
  arm_raw: Pi_raw injected, valid-mask zeroed, NO further filter
  arm_ylp75: >
    valid-mask zero THEN ky-taper 0.70-0.80 k_Nyq (= shells 179-205 at
    512^2) via eval_cnn.ylp75_taper -- the training target's exact
    preprocessing, same order of operations.
dealiasing:
  fine_jacobian: dealiased ON THE FINE GRID (solver_f.derivative.dealias)
    BEFORE filtering  # the ruled order: filter(dealias_f(J_f))
  coarse_jacobian: coarse solver's OWN dealias on its own discrete
    jacobian_pq (advective-free flux form identical to the solver step)
  injection: Pi rides the coarse operator's source sum -> passes through
    the coarse solver's standard dealias inside step() (pre-dealias patch)
masking:
  population: training valid mask rd.valid (m^2 = m indicator), from the
    training pipeline's own RunData  # L001 + L004
  applied_to: [injected Pi (both arms, zeroed outside), corr/rel metrics,
    all Pi statistics (rms, transfers, probes)]
  rationale: mask excludes numerically corrupted zones (sponge/Brinkman);
    the coarse solver must not be forced there and no metric may read there
augmented_scheme: >
  AB2CN2 IMEX; Pi enters the EXPLICIT (AB2) arm as a physical source patched
  into the operator source sum, evaluated fresh EVERY step at the fine
  trajectory. Separate AB(2) caches per solver (module-singleton trap);
  first step = forward Euler via AB cache level-1 degradation.
formulas:
  closure: "Pi_raw = G[dealias_f(J_f(omega_f, psi_f))] -
    dealias_c(J_c(G[omega_f], inv_lap(G[omega_f])))"
  corr: "corr(t) = <om_c, om_bar>_valid / (||om_c||_valid ||om_bar||_valid)"
  rel: "rel(t) = ||om_c - om_bar||_valid / ||om_bar||_valid"
  k100_companions: >
    same, both fields low-passed at k<=100 first (separates large-scale
    tracking from the dealias band shock). POPULATION NOTE: the low-pass
    FFT acts on the FULL coarse domain (incl. sponge/strip content), the
    valid restriction is applied AFTER; identical treatment of both fields
    and of the twin, but this metric is "low-pass of full-domain field on
    valid px", not a valid-masked spectral quantity.
  pi_rms: "sqrt(mean(Pi^2 | valid))"
  enstrophy_transfer: "<om,Pi> = mean(om_c * Pi | valid)  per step"
  energy_transfer: "-<psi,Pi> = mean(-psi_c * Pi | valid)  per step"
regime_at_t0:
  U_t0: {U0}
  D: {D}
  nu: {nu}
  Re_t0: {Re0:.1f}   # Re = U(t0) * D / nu, evaluated AT the IC time
  T_shed: {S['T_shed']}   # D / (0.21 * U_mid)
  run_length_periods: {S['periods']}
modulation_function: {modulation}
results:
"""
    for a in arm_names:
        sa = arms[a]['summary']
        prov += (f"  {a}: {{final_corr: {sa['final_corr']:.4f}, "
                 f"final_rel: {sa['final_rel']:.4e}, "
                 f"final_corr_k100: {arms[a]['corr_k100'][-1]:.4f}}}\n")
    bc_ = S.get('band_convention')
    if bc_:
        prov += ("band_convention:  # SS0 constants, code-derived + locked "
                 "rules (Sanaa 2026-08-03)\n")
        for kk, vv in bc_.items():
            prov += f"  {kk}: {vv}\n"
        prov += ("  rule: dealias at pseudospectral product formation only; "
                 "never on assembled fields (truth, Pi at injection, "
                 "state)\n")
    prov += "decorrelation:\n"
    for name, d in dec_tbl.items():
        prov += (f"  {name}: {{t_dec_096: {d[0.96]:.3f}, "
                 f"t_dec_05: {d[0.5]:.3f}, "
                 f"growth_rate: {lam.get(name, float('nan')):.3f}}}\n")
    if twin is not None:
        ti = dec_tbl['twin']
        # A5: per-band twin sigma when the unified band columns exist
        band_keys = [k[5:] for k in twin
                     if k.startswith('corr_k') and not k.endswith('_anom')]
        if band_keys:
            prov += "twin_band_sigma:  # d/dt ln(rel_<band>) per radial band\n"
            for bk in band_keys:
                rk = f'rel_{bk}'
                if rk in twin:
                    s_b = fit_sigma(twin['t'], twin[rk])
                    prov += f"  {bk}: {s_b:.3f}\n"
        prov += ("intrinsic_normalization:  # fraction of the twin horizon "
                 "(Ross-style)\n")
        # L016: `if x:` passes NaN (truthy) -- guard with isfinite and say
        # so out loud when the twin never crossed a threshold
        for a in arm_names:
            f96 = (dec_tbl[a][0.96] / ti[0.96]
                   if np.isfinite(ti[0.96]) and ti[0.96] else float('nan'))
            f50 = (dec_tbl[a][0.5] / ti[0.5]
                   if np.isfinite(ti[0.5]) and ti[0.5] else float('nan'))
            prov += f"  {a}: {{frac_096: {f96:.2f}, frac_05: {f50:.2f}}}\n"
        if not (np.isfinite(ti[0.96]) and np.isfinite(ti[0.5])):
            prov += ("  WARNING: twin never crossed a threshold within the "
                     "run -- fractions above are nan, NOT normal values\n")
        prov += (f"twin_meta: {{eps: {twin['summary']['eps']}, "
                 f"seed: {twin['summary']['seed']}}}\n")
        # eps_eff (Sanaa 2026-08-04, recomputed under the post-M2 sigma):
        # the twin seed that would decorrelate when the arm does --
        # eps_eff = rel* x exp(-sigma_twin t_dec50), rel* = 1 at corr 0.5
        # (uncentered corr 0.5 <=> rel ~ 1 for equal-amplitude fields).
        _sig_tw = lam.get('twin', float('nan'))
        if np.isfinite(_sig_tw):
            prov += (f"eps_eff:  # rel*=1 x exp(-sigma_twin*t_dec05), "
                     f"sigma_twin={_sig_tw:.3f}\n")
            for a in arm_names:
                td = dec_tbl[a][0.5]
                ee = (float(np.exp(-_sig_tw * td)) if np.isfinite(td)
                      else float('nan'))
                prov += f"  {a}: {ee:.2e}\n"
    if theory:
        prov += f"theory_estimate: '{theory}'\n"
    (out / 'PROVENANCE.yaml').write_text(prov)

    # ---- Z-shelf absolute-level certification (Sanaa 2026-08-04) --------
    # Is the retained-band excess (shells 40-240) REAL -- orders above the
    # >k_dealias floor -- or floor-scale? Uses the arms' valid-masked s_Z
    # accumulators (L001 population = valid mask). The >240 zb ratio is
    # floor-over-floor (L005) and carries no verdict weight; THIS is the
    # certified statement about small-scale excess in the retained band.
    shelf_lines = []
    _dirs = {'none': args.none_dir, 'raw': args.raw_dir,
             'ylp75': args.ylp75_dir}
    if args.pres_dir:
        _dirs['pres'] = args.pres_dir
    _sp0 = Path(args.raw_dir) / 'stats.npz'
    if _sp0.exists():
        def _shelf(sz):
            sz = np.asarray(sz, dtype=np.float64)[:-1]   # M5 clamp shell
            lvl = sz[40:241].mean()
            flo = max(sz[241:].mean() if sz.size > 241 else 0.0, 1e-300)
            pk = sz[1:].max()
            return lvl, flo, pk
        _zt = np.load(_sp0)
        lt, ft, pt = _shelf(_zt['truth_s_Z'])
        shelf_lines.append(
            f"Z-shelf[40,240] truth: level/peak={lt/pt:.2e}, "
            f"level/floor={lt/ft:.1e}x  [population: valid mask]")
        for a in _dirs:
            spa = Path(_dirs[a]) / 'stats.npz'
            if not spa.exists():
                continue
            la, fa, pa = _shelf(np.load(spa)['arm_s_Z'])
            tag = ('REAL (>>floor)' if np.isfinite(la / fa) and la / fa > 10
                   else 'floor-scale -- NOT a real shelf')
            shelf_lines.append(
                f"Z-shelf[40,240] {a}: level/peak={la/pa:.2e}, "
                f"level/floor={la/fa:.1e}x, vs truth shelf x{la/lt:.2f} "
                f"-> {tag}")
    lines = [f"tandem verdict  {Path(args.run_dir).name}  t0={t0:.3f}  "
             f"Re(t0)={Re0:.0f}",
             f"{'arm':<8}{'corr':>8}{'rel':>10}{'corr_k100':>11}"
             f"{'rel_k100':>10}{'tdec96':>8}{'tdec50':>8}{'sigma':>8}"]
    for a in arm_names + (('twin',) if twin is not None else ()):
        src = twin if a == 'twin' else arms[a]
        lines.append(f"{a:<8}{src['corr'][-1]:>8.4f}"
                     f"{src['rel'][-1]:>10.3e}"
                     f"{src['corr_k100'][-1]:>11.4f}"
                     f"{src['rel_k100'][-1]:>10.3e}"
                     f"{dec_tbl[a][0.96]:>8.3f}{dec_tbl[a][0.5]:>8.3f}"
                     f"{lam.get(a, float('nan')):>8.2f}")
    if twin is not None and np.isfinite(dec_tbl['twin'][0.5]) \
            and dec_tbl['twin'][0.5]:
        lines.append(f"fraction-of-intrinsic (t_dec 0.5): raw "
                     f"{dec_tbl['raw'][0.5]/dec_tbl['twin'][0.5]:.2f}  "
                     f"none {dec_tbl['none'][0.5]/dec_tbl['twin'][0.5]:.2f}")
    elif twin is not None:
        lines.append('fraction-of-intrinsic: UNDEFINED -- twin never '
                     'decorrelated below 0.5 within the run')
    if twin is not None and np.isfinite(lam.get('twin', float('nan'))):
        _s = lam['twin']
        ees = []
        for a in arm_names:
            td = dec_tbl[a][0.5]
            if np.isfinite(td):
                ees.append(f'{a} {np.exp(-_s * td):.1e}')
        if ees:
            lines.append(f'eps_eff (twin-seed equivalent, sigma={_s:.2f}): '
                         + '  '.join(ees))
    lines.extend(shelf_lines)
    if shelf_lines:
        with open(out / 'PROVENANCE.yaml', 'a') as _pf:
            _pf.write('z_shelf_certification:\n')
            for sl in shelf_lines:
                _pf.write(f'  - "{sl}"\n')
    if theory:
        lines.append('theory: ' + theory)
    body = '\n'.join(lines)
    (out / 'summary.md').write_text(body + '\n')
    print(body)
    print(f'[verdict] -> {out}')


if __name__ == '__main__':
    main()
