"""nr_decorr_analysis.py -- local analysis of the NR decorrelation ladders
(Sanaa 2026-08-05). Fits slopes per rung with the ordered discipline
(instruction 2), emits THE TABLE (markdown) + all figures into
C:/Users/mouza/Downloads/rollout_diags/NR_rollout_certification/.

FIT DISCIPLINE (v2, 2026-08-05 -- supersedes the v1 window; two
DOCUMENTED DEPARTURES from the pre-registration, each with its evidence):

  window = { t - t0 >= T_TRANSIENT , E <= E_SAT }, span >= 1.5 t and
  >= 8 points, else the rung is EXCLUDED (never averaged in).
  ln E least-squares; per-rung window recorded (pre-reg requirement).

  D1. T_TRANSIENT = 2.5, not the pre-registered 0.5. Evidence, measured
      here and printed by this script: BOTH ladders DECAY before they
      grow -- min(E/E0) = 0.70 at t-t0 = 0.92 (coarse, white noise on
      the coarse grid is damped before the growing mode emerges) and
      0.95 at 0.55 (filtered, re-equilibration after the filter's 16x
      attenuation of the white IC); E does not clear E0 for good until
      t-t0 ~ 1.6 (coarse) / 0.85 (filtered), and the local slope only
      reaches its plateau by t-t0 ~ 2.

  D2. E_SAT = 0.1, not the pre-registered 0.5. Evidence: the rung-ratio
      linearity test. E(1e-2)/E(1e-4) must sit at its eps ratio 100
      while both rungs are linear; it is 100.2 at t=0 and 67.3 by
      t-t0 = 5 (coarse), where E(1e-2) ~ 0.1 -- a 33% departure, well
      outside the +-15% seed/direction scatter measured on the
      deep-linear pair E(1e-4)/E(1e-8). Nonlinearity is therefore
      already biting at E ~ 0.1; a 0.5 bound admits saturated points.

  D3 (method, not a departure). The local rate d lnE/dt is strongly
      TIME-VARYING (0.2 - 1.1 over the horizon; shedding-cycle
      modulation), so a fitted slope is a window average and slopes
      fitted on DIFFERENT windows are not comparable. The pre-registered
      cross-rung consistency test is therefore ALSO evaluated on one
      COMMON window (CW_LO..CW_HI) shared by both flows and all rungs.
      Both framings are reported; the headline claim (the ratio) is
      required to survive both.

Cross-rung consistency = the certification. The unfiltered fine channel
(relF, same twin pair) is carried as an INDEPENDENT diagnostic (L003).

Conventions: PLOT_CONVENTIONS.md (fixed palette: truth black dashed,
jac32/coarse green, baseline red, none grey; x ring-index linear for
spectra; deviations stated in captions). eps ladder drawn as a single-hue
sequential ramp (ordered magnitude). One axis per figure.
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = Path(r'C:\Users\mouza\Downloads\rollout_diags\NR_rollout_certification')
DATA = D / 'data'
EPS = [1e-8, 1e-4, 1e-2, 1e-1]
EPS_COL = ['#9ecae1', '#4292c6', '#2171b5', '#08306b']   # sequential blues
GREEN, RED, GREY, BLACK = '#2ca02c', '#d62728', '#7f7f7f', 'black'


def read_csv(p):
    with open(p) as f:
        r = list(csv.DictReader(f))
    return {k: np.array([float(row[k]) for row in r]) for k in r[0]}


T_TRANSIENT = 2.5     # D1
E_SAT = 0.1           # D2
MIN_SPAN = 1.5
MIN_PTS = 8
CW_LO, CW_HI = 2.5, 11.5   # D3 common window (both flows, all rungs)


def _first_cross(tt, E, lev):
    over = np.where(np.isfinite(E) & (E > lev))[0]
    return float(tt[over[0]]) if len(over) else float('inf')


def _lsq(tt, E, a, b):
    """log-linear least squares of E over t-t0 in [a, b]. Returns None if
    the window is too short/sparse."""
    m = (tt >= a) & (tt <= b) & (E > 0) & np.isfinite(E)
    if m.sum() < MIN_PTS or (b - a) < MIN_SPAN:
        return None
    ts, y = tt[m], np.log(E[m])
    A = np.vstack([ts, np.ones_like(ts)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    dof = max(int(m.sum()) - 2, 1)
    se = float(np.sqrt(np.sum((y - yhat) ** 2) / dof
                       / np.sum((ts - ts.mean()) ** 2)))
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum((y - yhat) ** 2) / ss) if ss > 0 else np.nan
    out = dict(slope=float(coef[0]), stderr=se, r2=r2,
               window=(float(a), float(b)), npts=int(m.sum()))
    # L016: no non-finite scalar ever leaves this function
    for k in ('slope', 'stderr'):
        if not np.isfinite(out[k]):
            return None
    return out


def fit_slope(t, E, t0):
    """Per-rung OWN maximal clean window: [T_TRANSIENT, first crossing of
    E_SAT] (horizon end if never crossed). Returns None => rung EXCLUDED."""
    tt = t - t0
    over = np.where(np.isfinite(E) & (E > E_SAT))[0]
    t_hi = float(tt[over[0]]) if len(over) else float(tt[-1])
    return _lsq(tt, E, T_TRANSIENT, t_hi)


def fit_common(t, E, t0):
    """D3: same window for every rung and both flows."""
    return _lsq(t - t0, E, CW_LO, CW_HI)


def esat_sensitivity(t, E, t0, levels=(0.02, 0.05, 0.10, 0.20, 0.30, 0.50)):
    """D2 evidence: refit over [T_TRANSIENT, t(E_SAT)] sweeping E_SAT.
    A rung that lives near the bound must be FLAT below the adopted bound
    and degrade above it."""
    tt = t - t0
    out = {}
    for lev in levels:
        b = _first_cross(tt, E, lev)
        b = float(tt[-1]) if not np.isfinite(b) else b
        f = _lsq(tt, E, T_TRANSIENT, b)
        out[f'{lev:.2f}'] = None if f is None else round(f['slope'], 3)
    return out


def ratio_evidence(t, E_small, E_big, t0, nominal):
    """Rung-ratio test, stated correctly: the ENVELOPE is direction-sampling
    scatter; the SECULAR TREND is the rate difference (the real test)."""
    r = E_big / E_small
    sa = _lsq(t - t0, E_small, CW_LO, CW_HI)
    sb = _lsq(t - t0, E_big, CW_LO, CW_HI)
    return dict(nominal=nominal,
                env_lo_pct=round(100 * (float(r.min()) / nominal - 1), 1),
                env_hi_pct=round(100 * (float(r.max()) / nominal - 1), 1),
                secular_trend_per_t=(None if (sa is None or sb is None)
                                     else round(sb['slope'] - sa['slope'], 3)))


def saturation_level(Es):
    return float(max(np.nanmax(E) for E in Es))


def transient_evidence(t, E, t0):
    """D1 evidence, printed: the pre-growth dip."""
    tt = t - t0
    r = E / E[0]
    below = np.where(r < 1.0)[0]
    return dict(min_ratio=float(r.min()), t_min=float(tt[int(np.argmin(r))]),
                t_clear=float(tt[below[-1]]) if len(below) else 0.0)


def style(ax):
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[['top', 'right']].set_visible(False)


def ladder_fig(t, Es, t0, fits, title, fname, e0s):
    """Fit windows are marked TWO ways (Sanaa instruction 5): a shaded
    span per adopted rung + the fitted exponential drawn over exactly
    that span, annotated with its slope. Excluded rungs are dashed."""
    tt = t - t0
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.axhline(E_SAT, color=RED, lw=0.9, ls=':', zorder=1)
    ax.annotate(f'E_sat = {E_SAT} (linear-regime bound, D2)',
                xy=(0.02, E_SAT), xycoords=('axes fraction', 'data'),
                fontsize=7.5, color=RED, va='bottom')
    ax.axvline(T_TRANSIENT, color=GREY, lw=0.9, ls=':', zorder=1)
    ax.annotate(f'transient cut {T_TRANSIENT} (D1)',
                xy=(T_TRANSIENT, 0.02), xycoords=('data', 'axes fraction'),
                fontsize=7.5, color=GREY, rotation=90, ha='right')
    for i, (E, c) in enumerate(zip(Es, EPS_COL)):
        f = fits[i]
        ax.semilogy(tt, E, color=c, lw=2, ls='-' if f else '--',
                    label=f'eps={EPS[i]:.0e} (E0={e0s[i]:.1e})'
                          + ('' if f else '  EXCLUDED'))
        if not f:
            continue
        a, b = f['window']
        ax.axvspan(a, b, color=c, alpha=0.10, lw=0, zorder=0)
        # anchor the fitted line on the fit itself, not on one sample
        m = (tt >= a) & (tt <= b) & (E > 0)
        icpt = np.mean(np.log(E[m]) - f['slope'] * tt[m])
        tw = np.array([a, b])
        Ew = np.exp(f['slope'] * tw + icpt)
        ax.semilogy(tw, Ew, '-', color='black', lw=1.4, zorder=5)
        ax.annotate(f"{f['slope']:.2f}/t", xy=(b, Ew[1]), fontsize=8.5,
                    color='black', xytext=(4, 0), textcoords='offset points')
    ax.set_xlabel('t - t0  [t units]')
    ax.set_ylabel('E(t) = rel-L2 over valid px')
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7.5, loc='lower right', framealpha=0.9)
    style(ax)
    fig.tight_layout()
    fig.savefig(D / fname, dpi=160)
    plt.close(fig)


def main():
    D.mkdir(parents=True, exist_ok=True)
    dec = read_csv(DATA / 'decorr.csv')                 # coarse ladder
    twin = read_csv(DATA / 'twin_progress.csv')         # fine ladder
    bat = read_csv(DATA / 'battery.csv')                # order 6 (with U)
    base = read_csv(DATA / 'base_progress.csv')         # 19735390 (no U)
    st = np.load(DATA / 'stats.npz')
    ra = np.load(DATA / 'rarm_curve.npz')

    t0c = float(dec['t'][0]); t0f = float(twin['t'][0])
    Ec = [dec[f'rel_e{i}'] for i in range(4)]          # coarse (model)
    Ef = [twin[f'relG_e{i}'] for i in range(4)]        # filtered (intrinsic)
    EF = [twin[f'relF_e{i}'] for i in range(4)]        # fine unfiltered (ctrl)
    LAD = [('filtered(fine)', Ef, twin['t'], t0f),
           ('coarse(model)', Ec, dec['t'], t0c),
           ('fine-unfiltered(ctrl)', EF, twin['t'], t0f)]

    # ---- D1 evidence (printed, and quoted in the docstring) ----
    print('[D1 transient evidence] pre-growth dip per ladder:')
    for nm, Es, tt, tz in LAD:
        ev = transient_evidence(tt, Es[0], tz)
        print(f'   {nm:22s} min(E/E0)={ev["min_ratio"]:.3f} at '
              f't-t0={ev["t_min"]:.2f}; E clears E0 for good at '
              f't-t0={ev["t_clear"]:.2f}')

    rows, fits, fits_cw = [], {}, {}
    for nm, Es, tt, tz in LAD:
        fits[nm] = [fit_slope(tt, E, tz) for E in Es]
        fits_cw[nm] = [fit_common(tt, E, tz) for E in Es]
        for i, E in enumerate(Es):
            f, fw = fits[nm][i], fits_cw[nm][i]
            E0 = float(E[0])
            cw = f'{fw["slope"]:.3f}' if fw else '-'
            if f:
                rows.append([nm, f'{EPS[i]:.0e}',
                             f"[{f['window'][0]:.2f}, {f['window'][1]:.2f}]",
                             f"{f['slope']:.3f} +- {f['stderr']:.3f}",
                             f"{f['r2']:.3f}",
                             f"{np.log(2)/f['slope']:.2f}",
                             f"{np.log(1/E0)/f['slope']:.1f}"
                             + (' (extrap.)' if float(E[-1]) < 0.5 else ''),
                             f['npts'], cw, 'no'])
            else:
                rows.append([nm, f'{EPS[i]:.0e}',
                             f'none (E>{E_SAT} by t-t0='
                             f'{_first_cross(tt - tz, E, E_SAT):.2f})',
                             '-', '-', '-', '-', 0, cw,
                             '**YES -- EXCLUDED**'])
    hdr = ['flow', 'eps', 'own fit window [t-t0]', 'sigma [1/t]', 'R2',
           't_double [t]', 'time-to-O(1) from E0 [t]', 'npts',
           f'sigma on common [{CW_LO},{CW_HI}]', 'excluded?']
    lines = ['| ' + ' | '.join(hdr) + ' |',
             '|' + '|'.join(['---'] * len(hdr)) + '|']
    for r in rows:
        lines.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    table = '\n'.join(lines)

    # ---- headline: mean over the ADOPTED (non-excluded) rungs ----
    cons = {}
    for nm, *_ in LAD:
        s = [f['slope'] for f in fits[nm] if f]
        sw = [f['slope'] for f in fits_cw[nm][:2] if f]   # linear pair only
        cons[nm] = dict(sigma=float(np.mean(s)), lo=float(min(s)),
                        hi=float(max(s)), n_adopted=len(s),
                        half_spread=float((max(s) - min(s)) / 2),
                        sigma_common_window=float(np.mean(sw)))
    ratio_own = cons['coarse(model)']['sigma'] / cons['filtered(fine)']['sigma']
    ratio_cw = (cons['coarse(model)']['sigma_common_window']
                / cons['filtered(fine)']['sigma_common_window'])
    cons['ratio_coarse_over_intrinsic'] = dict(
        own_window=float(ratio_own), common_window=float(ratio_cw),
        old_system=1.19 / 0.55)
    cons['discipline'] = dict(t_transient=T_TRANSIENT, E_sat=E_SAT,
                              common_window=[CW_LO, CW_HI],
                              excluded='eps=1e-1 both flows (no clean '
                                       'window: E>E_sat before/at t_transient)')
    # ---- reproducible evidence for D1/D2 and for the ratio claim (L014) ----
    ev = {}
    for nm, Es, tv, tz in LAD:
        ev[nm] = dict(
            D1_transient=transient_evidence(tv, Es[0], tz),
            D2_esat_sensitivity={f'eps={EPS[i]:.0e}':
                                 esat_sensitivity(tv, Es[i], tz)
                                 for i in (1, 2)},
            saturation_level=round(saturation_level(Es), 3),
            rung_ratio_1e4=ratio_evidence(tv, Es[0], Es[1], tz, 1e4))
    cons['evidence'] = ev
    print('[D2 E_SAT sensitivity + ratio evidence]', json.dumps(ev, indent=1))
    for k, v in cons.items():                       # L016 finiteness gate
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, float) and not np.isfinite(vv):
                    raise ValueError(f'non-finite reported scalar {k}.{kk}')
    table += ('\n\nADOPTED (mean over non-excluded rungs, own windows): '
              f"sigma_intrinsic = {cons['filtered(fine)']['sigma']:.3f} /t "
              f"[{cons['filtered(fine)']['lo']:.3f}, "
              f"{cons['filtered(fine)']['hi']:.3f}]; "
              f"sigma_coarse = {cons['coarse(model)']['sigma']:.3f} /t "
              f"[{cons['coarse(model)']['lo']:.3f}, "
              f"{cons['coarse(model)']['hi']:.3f}]; "
              f"control (unfiltered fine) = "
              f"{cons['fine-unfiltered(ctrl)']['sigma']:.3f} /t.\n"
              f'RATIO coarse/intrinsic = {ratio_own:.2f} (own windows), '
              f'{ratio_cw:.2f} (common window) -- old system 2.16.\n')
    (D / 'THE_TABLE.md').write_text(table + '\n')
    print(table)
    print('[consistency]', json.dumps(cons, indent=1))
    (D / 'consistency.json').write_text(json.dumps(cons, indent=1))
    fits_f, fits_c = fits['filtered(fine)'], fits['coarse(model)']

    e0c = [float(E[0]) for E in Ec]; e0f = [float(E[0]) for E in Ef]
    ladder_fig(dec['t'], Ec, t0c, fits_c,
               'COARSE (model) twins, 256^2 jac32+U: E(t) per eps rung  '
               '[valid px, no upstream cut]',
               'fig_decorr_coarse.png', e0c)
    ladder_fig(twin['t'], Ef, t0f, fits_f,
               'FILTERED (fine 2048^2) twins, specg dl=1.5: E(t) per eps '
               'rung  [coarse valid px]',
               'fig_decorr_filtered.png', e0f)

    # ---- combined comparison: the two SYSTEMS + the control ----
    # rungs 1e-8 / 1e-4 only (the two that stay linear); each rung's own
    # fit window shaded in its system colour.
    PURPLE = '#4c2c92'
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    series = [('coarse(model)', Ec, dec['t'], t0c, GREEN),
              ('filtered(fine)', Ef, twin['t'], t0f, PURPLE),
              ('fine-unfiltered(ctrl)', EF, twin['t'], t0f, GREY)]
    for nm, Es, tv, tz, col in series:
        for i in (0, 1):
            ax.semilogy(tv - tz, Es[i], color=col, lw=2,
                        alpha=1.0 - 0.5 * i,
                        ls='-' if nm != 'fine-unfiltered(ctrl)' else ':',
                        label=f'{nm} eps={EPS[i]:.0e}')
        f = fits[nm][0]
        if f:
            ax.axvspan(*f['window'], color=col, alpha=0.06, lw=0, zorder=0)
    ax.axhline(E_SAT, color=RED, lw=0.9, ls=':')
    ax.axvline(T_TRANSIENT, color=GREY, lw=0.9, ls=':')
    sc_m = cons['coarse(model)']['sigma']
    sf_m = cons['filtered(fine)']['sigma']
    ax.set_title(
        f'Twin decorrelation, MODEL vs REFERENCE system\n'
        f'sigma_coarse = {sc_m:.2f}/t   sigma_intrinsic = {sf_m:.2f}/t   '
        f'ratio {ratio_own:.2f}  (old system 1.19 / 0.55 = ratio 2.16)\n'
        f'shading = eps=1e-8 fit window; population: coarse valid px, '
        f'no upstream cut', fontsize=9.5)
    ax.set_xlabel('t - t0  [t units]')
    ax.set_ylabel('E(t) rel-L2, valid px')
    ax.legend(fontsize=7.5, loc='lower right', ncol=2, framealpha=0.9)
    style(ax)
    fig.tight_layout(); fig.savefig(D / 'fig_decorr_combined.png', dpi=160)
    plt.close(fig)

    # ---- control ladder figure (unfiltered fine, L003 independent) ----
    ladder_fig(twin['t'], EF, t0f, fits['fine-unfiltered(ctrl)'],
               'CONTROL (L003): SAME fine twin pair, UNFILTERED 2048^2 '
               'field\n[fine valid px] -- brackets the filtered rate from '
               'above', 'fig_decorr_fine_control.png',
               [float(E[0]) for E in EF])

    # none-arm vs truth: with-U vs without-U (the defect A/B) + fine-A ctrl
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(bat['t'] - bat['t'][0], bat['corr'], color=GREEN, lw=2,
            label='none arm (U restored) vs filtered truth')
    ax.plot(base['t'] - base['t'][0], base['corr'], color=RED, lw=2,
            label='none arm WITHOUT U (job 19735390, defect) vs truth')
    mA = np.isfinite(twin['corr_A_truth'])
    ax.plot(twin['t'][mA] - t0f, twin['corr_A_truth'][mA], color=GREY,
            lw=1.5, ls=':',
            label='fine restart G[A] vs stored truth (control)')
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xlabel('t - t0'); ax.set_ylabel('corr over valid px')
    ax.set_title('Order 6: coarse none-arm tracking of filtered truth '
                 '(populations: valid px; corr convention as battery)',
                 fontsize=10)
    ax.legend(fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(D / 'fig_none_vs_truth.png', dpi=160)
    plt.close(fig)

    # spectra overlay (deviation stated: log-y for positive spectra)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    k = np.arange(len(st['Zk_tru']))
    ax.plot(k, st['Zk_tru'], color=BLACK, ls='--', lw=2,
            label='filtered truth')
    ax.plot(k, st['Zk_arm'], color=GREEN, lw=2, label='none arm (U fixed)')
    try:
        bs = np.load(DATA / 'base_stats.npz')
        ax.plot(np.arange(len(bs['Zk_arm'])), bs['Zk_arm'], color=RED,
                lw=1.5, label='none arm WITHOUT U (defect)')
    except FileNotFoundError:
        pass
    ax.set_yscale('log'); ax.set_xlim(0, 128)
    ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8pi)')
    ax.set_ylabel('Z(k), valid-zeroed, time-avg')
    ax.set_title('Z(k): arm vs truth (valid-zeroed windowing; log-y '
                 'deviation for positive-definite spectra)', fontsize=10)
    ax.legend(fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(D / 'fig_Zk.png', dpi=160)
    plt.close(fig)

    # forces + penetration (order 6 + addendum)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    tb = bat['t'] - bat['t'][0]
    axes[0].plot(tb, bat['Fx_tru'], color=BLACK, ls='--', lw=1.5,
                 label='Fx truth')
    axes[0].plot(tb, bat['Fx_arm'], color=GREEN, lw=1.5, label='Fx arm')
    axes[0].plot(tb, bat['Fy_tru'], color=GREY, ls='--', lw=1.2,
                 label='Fy truth')
    axes[0].plot(tb, bat['Fy_arm'], color='#4c2c92', lw=1.2,
                 label='Fy arm')
    axes[0].set_title('Brinkman force proxies (chi-weighted, penalty*sum)',
                      fontsize=10)
    axes[0].set_xlabel('t - t0'); axes[0].legend(fontsize=8)
    style(axes[0])
    axes[1].plot(tb, bat['pen_u_arm'], color=GREEN, lw=1.5,
                 label='pen_u arm')
    axes[1].plot(tb, bat['pen_u_tru'], color=BLACK, ls='--', lw=1.5,
                 label='pen_u truth')
    axes[1].plot(tb, bat['om_ratio_arm'], color='#4c2c92', lw=1.5,
                 label='om_ratio arm')
    axes[1].plot(tb, bat['om_ratio_tru'], color=GREY, ls='--', lw=1.5,
                 label='om_ratio truth')
    axes[1].axhline(0.034, color=BLACK, lw=0.6, ls=':')
    axes[1].axhline(0.42, color=GREY, lw=0.6, ls=':')
    axes[1].set_title('Interior penetration (inside chi>0.5): mean speed/U'
                      ' and omega rms inside/wall-band; dotted = pilot '
                      'truth 0.034 / 0.42', fontsize=9)
    axes[1].set_xlabel('t - t0'); axes[1].legend(fontsize=8)
    style(axes[1])
    fig.tight_layout(); fig.savefig(D / 'fig_forces_penetration.png',
                                    dpi=160)
    plt.close(fig)

    # R-arm residual curve
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.semilogy(np.arange(len(ra['err_rel'])), ra['err_rel'], color=GREEN,
                lw=1.5)
    ax.axhline(1e-10, color=RED, lw=1, ls='--')
    ax.set_xlabel('lockstep step'); ax.set_ylabel('rel err vs G[fine]')
    ax.set_title(f"R-arm loop certification: median "
                 f"{np.median(ra['err_rel']):.1e}, max "
                 f"{ra['err_rel'].max():.1e} (gate 1e-10 dashed)",
                 fontsize=10)
    style(ax)
    fig.tight_layout(); fig.savefig(D / 'fig_rarm.png', dpi=160)
    plt.close(fig)
    print(f'[analysis] figures + THE_TABLE.md -> {D}')


if __name__ == '__main__':
    main()
