"""nr_nn_figs.py -- figures + tables for the NN-arm / none-arm a-posteriori
rollouts produced by nr_nn_run.py (Sanaa overnight program 2026-08-06).

Runs ON ORCD (mseas is data-only). One case (member) at a time; reads the
nn and none run dirs of the SAME window and renders the comparison.

CONVENTIONS (rollout_diags/PLOT_CONVENTIONS.md, locked 2026-08-05):
* population: the RIG valid mask stored in stats.npz ('valid'); all spectral
  fields valid-zeroed BEFORE the FFT (done in the runner). The none arm is
  the leakage/no-injection control (L013).
* spectra: rfft2 norm='forward', kx>0 doubled except Nyquist, ring binning on
  the rounded integer radial index; x axis = ring index, physical
  k = 2 pi k_idx / L stated in the label.
* T_Z(k) = ring-sum Re<conj(omega_hat) Pi_hat>; T_E(k) = -Re<conj(psi_hat)
  Pi_hat>; positive = injection into the ring.
* time averages are trapezoid on the ACTUAL frame times, divided by the
  window length; the window is stated on every artifact.
* palette: case1/nn = blue, none = grey, truth = black dashed.

DECORRELATION REFERENCE (docs/PAPER_NUMBERS.md, commit 65d9638): the pinned
rates are LYAPUNOV rates of the twin-perturbation rel-L2 E(t), not
correlation half-lives: sigma_coarse = 0.705/t (model system),
sigma_intrinsic = 0.575/t (reference system), t_double ~ 1.2 t. The arms are
compared to them the only honest way: the arm starts AT truth (E=0), so its
first sampled error is treated as the seed and exp(sigma (t - t_1)) envelopes
are drawn FROM that seed. An arm riding its envelope is chaos-limited; an arm
above it is still being driven by model error.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import metrics as M

# L021: numpy 2 removed np.trapz
_TRAPZ = getattr(np, 'trapezoid', None) or np.trapz

SIG_COARSE = 0.705
SIG_INTRINSIC = 0.575
COL = {'nn': '#1f5fbf', 'none': '#7f7f7f', 'true': '#117733',
       'trueneg': '#cc6677', 'clamp': '#ee7733', 'truth': 'k'}
LBL = {'nn': 'NN closure (case 1)', 'none': 'no model',
       'true': 'TRUE target injected (control)',
       'trueneg': 'TRUE target, sign inverted (control)',
       'clamp': 'NN closure, output clamped'}


def load_arm(d, fallback_meta=None):
    """A run killed by the L018 finiteness guard has progress.csv (flushed
    every frame) but NO meta.json / stats.npz (written at the end). Such an
    arm is loaded PARTIAL: its tracking curve is real data and is plotted;
    it is excluded from every figure that needs the accumulators, and it is
    labelled as terminated so no reader mistakes a truncated curve for a
    completed run."""
    d = Path(d)
    mp = d / 'meta.json'
    partial = not mp.exists()
    if partial:
        assert fallback_meta is not None, (
            f'{d} has no meta.json and no reference arm was given')
        meta = dict(fallback_meta)
        meta['arm'] = meta.get('arm')
        meta['PARTIAL'] = ('run terminated before writing meta/stats '
                           '(L018 non-finite guard); window fields copied '
                           'from the reference arm of the same window')
    else:
        meta = json.loads(mp.read_text())
    out = {'dir': d, 'meta': meta, 'partial': partial}
    import csv as _csv
    rows = list(_csv.DictReader(open(d / 'progress.csv')))
    cols = {}
    for k in rows[0]:
        try:
            cols[k] = np.array([float(r[k]) for r in rows])
        except (TypeError, ValueError):
            cols[k] = np.array([r[k] for r in rows])
    out['p'] = cols
    if partial:
        return out
    out['stats'] = np.load(d / 'stats.npz', allow_pickle=True)
    for opt in ('snapshots', 'joint_hist', 'probes'):
        f = d / f'{opt}.npz'
        if f.exists():
            out[opt] = np.load(f, allow_pickle=True)
    return out


def fit_rate(t, e, lo, hi):
    """Least-squares slope of log E over [lo, hi] (relative time)."""
    m = (t >= lo) & (t <= hi) & np.isfinite(e) & (e > 0)
    if m.sum() < 4:
        return None
    A = np.vstack([t[m], np.ones(m.sum())]).T
    sol, res, *_ = np.linalg.lstsq(A, np.log(e[m]), rcond=None)
    pred = A @ sol
    ss = 1.0 - np.sum((np.log(e[m]) - pred) ** 2) / max(
        np.sum((np.log(e[m]) - np.log(e[m]).mean()) ** 2), 1e-300)
    return dict(sigma=float(sol[0]), intercept=float(sol[1]),
                r2=float(ss), n=int(m.sum()), lo=float(lo), hi=float(hi))


def fig_tracking(arms, case, outdir, tag):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    ref = next(iter(arms.values()))
    t0 = ref['meta']['t_start']
    T = ref['meta']['T_shed']
    summary = {}
    for nm, a in arms.items():
        t = a['p']['t'] - t0
        lab = LBL[nm]
        if nm == 'clamp':
            _c = (a['meta'].get('injection') or {}).get('y_clamp')
            lab = f'NN closure, |y_std| clamped at {_c:g}' if _c else lab
        lab += ' [TERMINATED: non-finite]' if a.get('partial') else ''
        axs[0].plot(t / T, a['p']['corr'], color=COL[nm], lw=1.6, label=lab)
        axs[1].semilogy(t / T, np.maximum(a['p']['rel'], 1e-16), color=COL[nm],
                        lw=1.6, label=lab)
        e = a['p']['rel']
        # chaos envelopes seeded at the BASELINE arm's first sample: the
        # question is how fast chaos ALONE would grow an error of the size
        # the no-model rig already has after one sample
        base = arms.get('none', a)
        t1 = base['p']['t'][0] - base['meta']['t_start']
        e1 = max(base['p']['rel'][0], 1e-300)
        for sig, ls, c in ((SIG_COARSE, '--', '#cc3311'),
                           (SIG_INTRINSIC, ':', '#009988')):
            env = e1 * np.exp(sig * (t - t1))
            # STOP the envelope at the saturation level of two decorrelated
            # fields of equal norm (rel = sqrt(2)); beyond that an
            # exponential-growth reference is meaningless and a clipped
            # flat line reads as a plateau that was never measured
            env = np.where(env <= np.sqrt(2.0), env, np.nan)
            if nm == 'nn':
                axs[1].semilogy(t / T, env, ls, color=c, lw=1.2,
                                label=f'chaos envelope {sig:g}/t '
                                      f'(seed = BASELINE at t-t0={t1:.2f}, '
                                      f'drawn to saturation)')
        # growth-rate fit on the pre-saturation window
        sat = e < 0.7 * np.nanmax(e)
        hi = t[sat][-1] if sat.any() else t[-1]
        summary[nm] = dict(
            first_sample_t=float(t1), first_sample_rel=float(e1),
            fit=fit_rate(t, e, t1, min(hi, t1 + 6 * T)),
            corr_at_1T=float(np.interp(T, t, a['p']['corr'])),
            corr_at_2T=float(np.interp(2 * T, t, a['p']['corr'])),
            rel_at_1T=float(np.interp(T, t, e)),
            t_corr_below_0p5=float(
                t[np.argmax(a['p']['corr'] < 0.5)] if (a['p']['corr'] < 0.5).any()
                else np.nan),
            t_corr_below_0p2=float(
                t[np.argmax(a['p']['corr'] < 0.2)] if (a['p']['corr'] < 0.2).any()
                else np.nan),
            final_t=float(t[-1] + t0), final_corr=float(a['p']['corr'][-1]),
            final_rel=float(e[-1]))
    axs[0].axhline(0, color='k', lw=0.5)
    axs[0].axhline(0.5, color='k', lw=0.4, ls=':')
    axs[0].set_xlabel(r'$(t-t_0)/T_{\rm shed}$')
    axs[0].set_ylabel(r'$\rho(\bar\omega_{\rm arm}, \bar\omega_{\rm truth})$')
    axs[0].set_title(f'{case} {tag}: state correlation vs filtered truth')
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel(r'$(t-t_0)/T_{\rm shed}$')
    axs[1].axhline(np.sqrt(2.0), color='k', lw=0.6, ls='-.')
    axs[1].set_ylabel(r'rel-$L_2$ error $E(t)$')
    axs[1].set_title('error growth vs the pinned chaos rates\n'
                     r'(dash-dot: $\sqrt{2}$ = decorrelated at equal norm;'
                     ' above it the arm is AMPLITUDE-diverging)',
                     fontsize=10)
    axs[1].legend(fontsize=7)
    for ax in axs:
        ax.grid(alpha=0.3)
    _rs = next(a for a in arms.values() if not a.get('partial'))
    fig.suptitle(f'population: rig valid mask ({int(_rs["stats"]["valid"].sum())}'
                 f' px, chi<=0.5 & sponge<=1e-2, no upstream cut);'
                 f' t0={t0:g}, T_shed={T:.3f}', fontsize=8, y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / f'fig_tracking_{tag}.png', dpi=160,
                bbox_inches='tight')
    plt.close(fig)
    return summary


def fig_rmsratio(arms, case, outdir, tag):
    """THE runaway diagnostic: rms(Pi_model)/rms(Pi_truth) evaluated on each
    arm's OWN state, and the state amplitude itself. Population: training
    valid mask (the model's own population)."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for nm, a in arms.items():
        t0 = a['meta']['t_start']; T = a['meta']['T_shed']
        t = (a['p']['t'] - t0) / T
        if 'apriori_arm_raw_rmsratio' in a['p']:
            y = a['p']['apriori_arm_raw_rmsratio']
            if np.nanmax(y) > 0:
                axs[0].semilogy(t, np.maximum(y, 1e-6), color=COL[nm], lw=1.5,
                                label=LBL[nm])
        axs[1].semilogy(t, a['p']['om_arm_rms'], color=COL[nm], lw=1.5,
                        label=LBL[nm])
    ref = next(iter(arms.values()))
    t0 = ref['meta']['t_start']; T = ref['meta']['T_shed']
    axs[1].semilogy((ref['p']['t'] - t0) / T, ref['p']['om_truth_rms'], 'k--',
                    lw=1.6, label='filtered truth')
    axs[0].axhline(1.0, color='k', ls='--', lw=0.9)
    axs[0].set_ylabel('rms(Pi_model) / rms(Pi_truth), ARM state')
    axs[0].set_title('closure amplitude on the arm trajectory'
                     ' (1 = correct; this is the runaway)', fontsize=10)
    axs[1].set_ylabel('rms(omega_bar)')
    axs[1].set_title('state amplitude vs filtered truth', fontsize=10)
    for ax in axs:
        ax.set_xlabel('(t - t0) / T_shed')
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
    fig.suptitle(f'{case} {tag}: the amplitude story. Population = training '
                 f'valid mask for the Pi ratio, rig valid mask for the '
                 f'state rms.', fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / f'fig_rmsratio_{tag}.png', dpi=160,
                bbox_inches='tight')
    plt.close(fig)


def fig_apriori(arms, case, outdir, tag):
    if 'nn' not in arms:
        return {}
    a = arms['nn']
    t0, T = a['meta']['t_start'], a['meta']['T_shed']
    t = (a['p']['t'] - t0) / T
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    axs[0].plot(t, a['p']['apriori_truth_raw_corr'], color='#117733', lw=1.6,
                label=r'on TRUTH state (pure a priori)')
    axs[0].plot(t, a['p']['apriori_arm_raw_corr'], color=COL['nn'], lw=1.6,
                label=r'on ARM state (on-trajectory)')
    axs[0].plot(t, a['p']['apriori_arm_inj_corr'], color=COL['nn'], lw=1.0,
                ls='--', label='on ARM state, after case-1 conditioning')
    axs[0].axhline(0, color='k', lw=0.5)
    axs[0].set_ylabel(r'$\rho(\Pi_{\rm model}, \Pi_{\rm truth})$')
    axs[1].semilogy(t, a['p']['apriori_truth_raw_rmsratio'], color='#117733',
                    lw=1.6, label='on TRUTH state')
    axs[1].semilogy(t, a['p']['apriori_arm_raw_rmsratio'], color=COL['nn'],
                    lw=1.6, label='on ARM state')
    axs[1].axhline(1.0, color='k', ls='--', lw=0.8)
    axs[1].set_ylabel(r'rms$(\Pi_{\rm model})$ / rms$(\Pi_{\rm truth})$')
    for ax in axs:
        ax.set_xlabel(r'$(t-t_0)/T_{\rm shed}$')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f'{case} {tag}: a-priori skill against the STORED JONLY '
                 f'TARGET (pi_ff through RunData, L004) -- never the R-arm '
                 f'injected residual', fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / f'fig_apriori_{tag}.png', dpi=160,
                bbox_inches='tight')
    plt.close(fig)
    n1 = t <= 1.0
    return dict(
        apriori_truthstate_corr_median=float(np.median(
            a['p']['apriori_truth_raw_corr'])),
        apriori_truthstate_rmsratio_median=float(np.median(
            a['p']['apriori_truth_raw_rmsratio'])),
        apriori_armstate_corr_first_period=float(np.median(
            a['p']['apriori_arm_raw_corr'][n1])),
        apriori_armstate_corr_median=float(np.median(
            a['p']['apriori_arm_raw_corr'])))


def _norm(s, n):
    return s / max(n, 1)


def _k_axis(a, nsh):
    """(k_phys array, L_dom) for a shell axis of length `nsh`.

    CONVENTIONS section 1: a bare shell index is never plotted as "k". The
    run stores its own k_phys_shell; it is rebuilt here from the run's L and
    CHECKED against the stored array so the two can never silently diverge
    (L009: one implementation)."""
    L = float(a['meta']['geometry']['L'])
    kp = M.k_phys_shell(nsh, L)
    st = a.get('stats')
    if st is not None and 'k_phys_shell' in st.files:
        stored = np.asarray(st['k_phys_shell'], dtype=np.float64)
        n = min(len(stored), nsh)
        assert np.allclose(stored[:n], kp[:n], rtol=1e-12, atol=1e-12), (
            'stored k_phys_shell disagrees with metrics.k_phys_shell(nsh, L)')
    return kp, L


def _z_bands(kd_idx, nsh, L_dom):
    """Radial bands for the Z-ratio table, edges quoted in k_phys.

    FIXED 2026-08-07 (convention sweep). The top band was hardcoded as
    `za[128:int(kd)]` with kd ~= 120.7 on this grid -- an EMPTY slice, so
    every `*_Zratio_k128_kd` value was exactly 0.0 whatever the physics did.
    Consequence: that column in every summary_*.json written before this
    date is a shipped wrong number (a measured zero that was never
    measured), not a small band ratio.

    The band between ring 128 and the dealias cut does not exist on a grid
    whose cut sits BELOW 128, so it is kept and reported as NaN with a
    stated reason, and the band the run can actually resolve there -- above
    its OWN dealias cut, via metrics.band_edges_index('k240_nyq', k_dealias)
    -- is added beside it. Edges never come from a band NAME."""
    f = 2.0 * np.pi / float(L_dom)
    kd = float(kd_idx)
    lo_ad, hi_ad = M.band_edges_index('k240_nyq', kd, n_grid=2 * (nsh - 1))
    hi_ad = min(float(hi_ad), float(nsh))     # shells are clamped at nsh-1
    specs = [('low', 1.0, 20.0),
             ('mid', 20.0, 60.0),
             ('high', 60.0, 128.0),
             ('ring128_to_dealias', 128.0, kd),
             ('above_dealias', float(lo_ad), hi_ad)]
    out = []
    for nm, lo, hi in specs:
        lo_i, hi_i = int(np.ceil(lo)), int(np.ceil(hi))
        out.append(dict(name=nm, lo_i=lo_i, hi_i=hi_i,
                        k_index=[lo, hi], k_phys=[lo * f, hi * f],
                        empty=(hi_i <= lo_i)))
    return out


def fig_spectra(arms, case, outdir, tag):
    arms = {k: v for k, v in arms.items()
            if not v.get('partial')}
    if 'nn' not in arms and 'none' not in arms:
        return {}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    ref = next(iter(arms.values()))
    nsh = len(ref['stats']['truth_s_Zk'])
    # FIXED 2026-08-07 (convention sweep): the x axis was the bare ring INDEX
    # (CONVENTIONS section 1 forbids reporting it as "k"); it is now k_phys.
    # Same curves, tick values divided by L/2pi = 4 at L = 8*pi.
    kph, L_dom = _k_axis(ref, nsh)
    for nm, a in arms.items():
        ns = int(a['stats']['n_stats'])
        axs[0].loglog(kph[1:], _norm(a['stats']['arm_s_Zk'], ns)[1:],
                      color=COL[nm], lw=1.5, label=LBL[nm])
        axs[1].loglog(kph[1:], _norm(a['stats']['arm_E_from_Z'], ns)[1:],
                      color=COL[nm], lw=1.5, label=LBL[nm])
    ns = int(ref['stats']['n_stats'])
    axs[0].loglog(kph[1:], _norm(ref['stats']['truth_s_Zk'], ns)[1:], 'k--',
                  lw=1.6, label='filtered truth')
    axs[1].loglog(kph[1:], _norm(ref['stats']['truth_E_from_Z'], ns)[1:],
                  'k--', lw=1.6, label='filtered truth')
    kd = float(ref['stats']['k_dealias_idx'])
    kd_phys = kd * 2.0 * np.pi / L_dom
    for ax, ttl in ((axs[0], r'enstrophy $Z(k)$'),
                    (axs[1], r'energy $E(k)$ (from $Z$, metric v4)')):
        ax.axvline(kd_phys, color='r', lw=0.8, ls=':')
        ax.set_xlabel(r'$k_{\rm phys}=2\pi k_{\rm idx}/L$')
        ax.set_title(ttl)
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
    fig.suptitle(f'{case} {tag}: time-averaged spectra, valid-zeroed '
                 f'windowing; red dotted = the run\'s own dealias cut '
                 f'k_phys={kd_phys:.3f} (ring index {kd:.1f}), L={L_dom:.5f}',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / f'fig_spectra_{tag}.png', dpi=160,
                bbox_inches='tight')
    plt.close(fig)
    bands = _z_bands(kd, nsh, L_dom)
    zr = {'_band_definitions': {
        b['name']: {'k_phys': [float(b['k_phys'][0]), float(b['k_phys'][1])],
                    'k_index': [float(b['k_index'][0]),
                                float(b['k_index'][1])],
                    'empty_on_this_grid': bool(b['empty'])}
        for b in bands},
        '_band_note': (f'edges from the run\'s OWN dealias cut (ring '
                       f'{kd:.2f}, k_phys {kd_phys:.4f}) and L={L_dom:.6f}, '
                       f'never from a band name (CONVENTIONS section 1)')}
    for nm, a in arms.items():
        ns = int(a['stats']['n_stats'])
        za = _norm(a['stats']['arm_s_Zk'], ns)
        zt = _norm(a['stats']['truth_s_Zk'], ns)
        for b in bands:
            key = f"{nm}_Zratio_{b['name']}"
            if b['empty']:
                # never let an empty slice read as a measured zero
                zr[key] = float('nan')
                zr[f'{key}_note'] = (
                    f"band empty on this grid: ring index "
                    f"[{b['k_index'][0]:g}, {b['k_index'][1]:g}) contains no "
                    f"shell because the dealias cut ({kd:.2f}) lies below "
                    f"the band's lower edge")
                continue
            zr[key] = float(za[b['lo_i']:b['hi_i']].sum()
                            / max(zt[b['lo_i']:b['hi_i']].sum(), 1e-300))
    return zr


def fig_transfer(arms, case, outdir, tag):
    arms = {k: v for k, v in arms.items()
            if not v.get('partial')}
    if 'nn' not in arms and 'none' not in arms:
        return {}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    ref = next(iter(arms.values()))
    # FIXED 2026-08-07 (convention sweep): ring index -> k_phys on the x axis
    # (CONVENTIONS section 1). Curves unchanged; tick values / 4 at L = 8*pi.
    kidx, L_dom = _k_axis(ref, len(ref['stats']['truth_s_TZ']))
    ns = int(ref['stats']['n_stats'])
    tz_t = _norm(ref['stats']['truth_s_TZ'], ns)
    lt = 1e-3 * np.abs(tz_t).max()
    for nm, a in arms.items():
        if nm == 'none':
            continue
        n2 = int(a['stats']['n_stats'])
        axs[0].plot(kidx, _norm(a['stats']['arm_s_TZ'], n2), color=COL[nm],
                    lw=1.4, label=LBL[nm])
    axs[0].plot(kidx, tz_t, 'k--', lw=1.5, label='truth (stored target)')
    axs[0].set_yscale('symlog', linthresh=lt)
    axs[0].set_ylabel(r'$T_Z(k)$')
    axs[0].set_title(f'enstrophy transfer (linthresh {lt:.1e})')
    te_t = _norm(ref['stats']['truth_s_TE'], ns)
    lt2 = 1e-3 * np.abs(te_t).max()
    for nm, a in arms.items():
        if nm == 'none':
            continue
        n2 = int(a['stats']['n_stats'])
        axs[1].plot(kidx, _norm(a['stats']['arm_s_TE'], n2), color=COL[nm],
                    lw=1.4, label=LBL[nm])
    axs[1].plot(kidx, te_t, 'k--', lw=1.5, label='truth (stored target)')
    axs[1].set_yscale('symlog', linthresh=lt2)
    axs[1].set_ylabel(r'$T_E(k)$')
    axs[1].set_title(f'energy transfer (linthresh {lt2:.1e})')
    kd_phys = (float(ref['stats']['k_dealias_idx'])
               * 2.0 * np.pi / L_dom)
    for ax in axs:
        ax.axhline(0, color='k', lw=0.5)
        ax.axvline(kd_phys, color='r', lw=0.8, ls=':')
        ax.set_xlabel(r'$k_{\rm phys}=2\pi k_{\rm idx}/L$')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f'{case} {tag}: transfer spectra. NOTE both arms carry '
                 f'their OWN state (they have drifted); the none arm injects '
                 f'nothing so its T is identically 0 and is omitted.',
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / f'fig_transfer_{tag}.png', dpi=160,
                bbox_inches='tight')
    plt.close(fig)


def fig_fields(arms, case, outdir, tag):
    """Field panels at t0 + 3 T_shed, omega on the FIXED omega* scale.

    THREE FIXES 2026-08-07 (convention sweep):
      3a  the omega panels used a free per-column 99.5-percentile scale on
          DIMENSIONAL omega over the FULL frame, i.e. including the Brinkman
          penalization sheet at the body. That sheet reaches |omega*| ~ 200
          against a 99th percentile of ~1.7, so the limit was set by
          not-flow and the wake rendered as empty white. Free vorticity
          scaling is banned; these panels now use omega* = omega*D/U(t) with
          metrics.omega_star_vlim and state their saturating fraction.
      3b/8 the frame was `frames[:6]` -- whatever happened to be saved,
          which is a different physical time in every run. It is now the
          stored frame nearest t0 + 3 T_shed, selected by
          metrics.nearest_frame, and the panel states the actual time. If no
          stored frame is within 0.25 T_shed the panel is WITHHELD (never
          silently redrawn at the last stored frame).
      3b  masked pixels are drawn BLANK, not as data or zero.
    CONSEQUENCE: these panels are not the same picture as the pre-fix ones
    -- different frame, different colour scale, different population.
    """
    for nm, a in arms.items():
        where = f'{case} {tag} arm={nm} fields'
        if 'snapshots' not in a or 'stats' not in a:
            continue
        s = a['snapshots']
        frames = sorted({k.split('_')[0] for k in s.files},
                        key=lambda x: int(x.replace('frame', '')))
        if not frames:
            continue
        meta = a['meta']
        t0 = float(meta['t_start']); T = float(meta['T_shed'])
        member = Path(str(meta['member'])).name
        D = float(meta['geometry']['D'])         # from the run's own chi_obs
        st = a['stats']
        # population: the STATE panels are arm-state vs truth-state -> rig
        # mask; the injected-Pi panel is a model field -> training mask.
        _rig = np.asarray(st['valid'], dtype=bool)
        _trn = (np.asarray(st['valid_injection'], dtype=bool)
                if 'valid_injection' in st.files else None)
        m_state, lbl_state = M.select_population(
            'state', rig=_rig, training=_trn, where=where)
        m_model, lbl_model = (None, None)
        if _trn is not None:
            m_model, lbl_model = M.select_population(
                'model', rig=_rig, training=_trn, where=where)
        times = np.array([float(s[f'{fr}_t']) for fr in frames])
        try:
            j, t_act, _ = M.nearest_frame(times, t0 + 3.0 * T,
                                          tol=0.25 * T, where=where)
        except ValueError as e:
            print(f'[figs] WITHHELD fig_fields_{tag}_{nm}: {e}')
            continue
        if 'U_inf' not in a['p']:
            print(f'[figs] WITHHELD fig_fields_{tag}_{nm}: no U_inf column in '
                  f'progress.csv, so omega* cannot be formed (CONVENTIONS s3)')
            continue
        U = float(np.interp(t_act, a['p']['t'], a['p']['U_inf']))
        if not np.isfinite(U) or U == 0:
            print(f'[figs] WITHHELD fig_fields_{tag}_{nm}: U(t)={U!r}')
            continue
        fr = frames[j]

        vmin, vmax = M.omega_star_vlim('short', member)     # 3 T_shed = short
        scale_note = M.omega_star_vlim_note('short', member)
        cmap = plt.get_cmap('seismic').copy()
        cmap.set_bad('0.85')                                 # masked = blank

        def _blank(f, m):
            return np.where(m, np.asarray(f, dtype=np.float64), np.nan)

        has_pi = (f'{fr}_Pi_inj' in s.files) and (m_model is not None)
        nrow = 3 if has_pi else 2
        fig, axs = plt.subplots(nrow, 1, figsize=(4.2, 4.0 * nrow),
                                squeeze=False)
        om_a = np.asarray(s[f'{fr}_omega_arm'], dtype=np.float64) * (D / U)
        om_t = np.asarray(s[f'{fr}_omega_truth'], dtype=np.float64) * (D / U)
        for i, (fld, ttl) in enumerate(((om_t, 'truth'), (om_a, LBL[nm]))):
            sat = M.saturating_fraction(fld, (vmin, vmax), mask=m_state)
            im = axs[i][0].imshow(_blank(fld, m_state), cmap=cmap,
                                  vmin=vmin, vmax=vmax, origin='lower',
                                  aspect='equal')
            axs[i][0].set_xticks([]); axs[i][0].set_yticks([])
            axs[i][0].set_ylabel(r'$\omega^*$ ' + ttl, fontsize=9)
            axs[i][0].set_title(f'saturating {100 * sat:.2f}% of the '
                                f'population', fontsize=7)
            fig.colorbar(im, ax=axs[i][0], fraction=0.046, pad=0.03)
        if has_pi:
            pt = np.asarray(s[f'{fr}_Pi_truth'], dtype=np.float64)
            pa = np.asarray(s[f'{fr}_Pi_inj'], dtype=np.float64)
            # Pi is not vorticity: section 3a fixes no scale for it, so the
            # robust symmetric limit stays -- but it is taken on the STATED
            # population, not the full frame.
            vp = float(np.percentile(np.abs(pt[m_model]), 99.5))
            im = axs[2][0].imshow(_blank(pa, m_model), cmap=cmap,
                                  vmin=-vp, vmax=vp, origin='lower',
                                  aspect='equal')
            axs[2][0].set_xticks([]); axs[2][0].set_yticks([])
            axs[2][0].set_ylabel(r'$\Pi$ injected', fontsize=9)
            axs[2][0].set_title(f'clim +-{vp:.3g} (99.5 pct of |Pi_truth|)',
                                fontsize=7)
            fig.colorbar(im, ax=axs[2][0], fraction=0.046, pad=0.03)
        _pi_pop = (lbl_model if has_pi else
                   'n/a -- Pi row withheld (no valid_injection mask stored, '
                   'or no Pi_inj in the snapshot)')
        fig.suptitle(
            f'{case} {tag} arm={nm}: {fr} at t={t_act:.3f} '
            f'= t0 + {(t_act - t0) / T:.2f} T_shed (target 3.00, '
            f'CONVENTIONS s3b/8)\n{scale_note}; D={D:.5f} U(t)={U:.5f}\n'
            f'state population: {lbl_state}\n'
            f'Pi population: {_pi_pop}',
            fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / f'fig_fields_{tag}_{nm}.png', dpi=150,
                    bbox_inches='tight')
        plt.close(fig)


def fig_joint(arms, case, outdir, tag):
    a = arms.get('nn')
    if a is None or 'joint_hist' not in a:
        return
    jh = a['joint_hist']
    JH, edges = jh['JH'], jh['edges']
    names = ['all valid', 'body |x-xc|<=1.5D', 'formation 1.5-6D', 'rest']
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2))
    for i in range(4):
        H = JH[i].T
        with np.errstate(divide='ignore'):
            axs[i].pcolormesh(edges, edges, np.log10(H + 1.0),
                              cmap='magma', shading='auto')
        lim = [edges[0], edges[-1]]
        axs[i].plot(lim, lim, 'w--', lw=0.8)
        axs[i].set_xscale('symlog', linthresh=1e-6)
        axs[i].set_yscale('symlog', linthresh=1e-6)
        axs[i].set_xlabel(r'$\Pi_{\rm truth}$ (stored jonly target)')
        if i == 0:
            axs[i].set_ylabel(r'$\Pi_{\rm injected}$')
        ov = float(jh['JH_overflow'][i]) / max(float(jh['JH_total'][i]), 1)
        axs[i].set_title(f'{names[i]}  (|Pi|>10 dropped: {ov:.2e})',
                         fontsize=9)
    fig.suptitle(f'{case} {tag}: joint PDF, log10(count+1); white dashed = '
                 f'perfect agreement', fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / f'fig_joint_{tag}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def fig_forces(arms, case, outdir, tag):
    fig, ax = plt.subplots(figsize=(8, 4))
    for nm, a in arms.items():
        f = a['dir'] / 'forces.csv'
        if not f.exists():
            continue
        import csv as _csv
        rows = list(_csv.DictReader(open(f)))
        if not rows:
            continue
        t = np.array([float(r['t']) for r in rows])
        ya = np.array([float(r['UNPHYSICAL_I_v_coarse_chi_arm'])
                       for r in rows])
        yt = np.array([float(r['UNPHYSICAL_I_v_coarse_chi_truth'])
                       for r in rows])
        ax.plot(t, ya, color=COL[nm], lw=1.2, label=LBL[nm])
        if nm == list(arms)[0]:
            ax.plot(t, yt, 'k--', lw=1.2, label='truth')
    ax.set_xlabel('t'); ax.set_ylabel(r'$I_v=\int \chi v\,dA$ (coarse chi)')
    ax.set_title(f'{case} {tag}: transverse Brinkman force integral '
                 f'(RAW integral, coarse chi -- multiply by penalty for the '
                 f'proxy; UNPHYSICAL_ per L010)', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / f'fig_forces_{tag}.png', dpi=150,
                bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', required=True)
    ap.add_argument('--nn', required=True)
    ap.add_argument('--none', dest='none_dir', required=True)
    ap.add_argument('--true', dest='true_dir', default=None,
                    help='optional true-closure control arm')
    ap.add_argument('--trueneg', dest='trueneg_dir', default=None,
                    help='optional sign-inverted control arm')
    ap.add_argument('--clamp', dest='clamp_dir', default=None,
                    help='optional clamped-output NN arm')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    _none = load_arm(args.none_dir)
    arms = {'nn': load_arm(args.nn, fallback_meta=_none['meta']),
            'none': _none}
    if args.true_dir:
        arms['true'] = load_arm(args.true_dir, fallback_meta=_none['meta'])
    if args.trueneg_dir:
        arms['trueneg'] = load_arm(args.trueneg_dir,
                                   fallback_meta=_none['meta'])
    if args.clamp_dir:
        arms['clamp'] = load_arm(args.clamp_dir, fallback_meta=_none['meta'])
    expect = {'nn': 'nn', 'none': 'none', 'true': 'true', 'trueneg': 'true',
              'clamp': 'nn'}
    for nm, a in arms.items():
        if a.get('partial'):
            continue
        assert a['meta']['arm'] == expect[nm], (
            f'{nm} dir carries arm={a["meta"]["arm"]}')
    if 'trueneg' in arms:
        assert arms['trueneg']['meta']['injection']['pi_sign'] == -1.0,             'trueneg dir is not the sign-inverted run'
    if 'true' in arms:
        assert arms['true']['meta']['injection']['pi_sign'] == 1.0
    m0, m1 = arms['nn']['meta'], arms['none']['meta']
    if not arms['nn'].get('partial'):
        for k in ('t_start', 'T_shed', 'dt', 'n_steps', 'product'):
            assert m0[k] == m1[k], f'arms disagree on {k}: {m0[k]} vs {m1[k]}'
    summ = {'case': args.case, 'tag': args.tag,
            'window': [m0['t_start'], m0['t_end']],
            'periods': m0['periods_done'], 'T_shed': m0['T_shed'],
            'metric_version': int(
                (arms['nn'].get('stats') or arms['none']['stats']).get(
                    'metric_version', m0.get('metric_version', -1))),
            'sigma_reference': {'coarse_model_system': SIG_COARSE,
                                'intrinsic_reference_system': SIG_INTRINSIC,
                                'source': 'docs/PAPER_NUMBERS.md 65d9638'},
            'partial_arms': {nm: a['meta'].get('PARTIAL')
                             for nm, a in arms.items() if a.get('partial')},
            'provenance': {nm: {'code_sha': a['meta']['code_sha'],
                                'hashes': a['meta']['hashes'],
                                'ckpt_sha256': a['meta']['ckpt_sha256'],
                                'product_sha256': a['meta']['product_sha256'],
                                'dir': str(a['dir'])}
                           for nm, a in arms.items()},
            'injection': m0['injection'],
            'population': m0['population']}
    summ['tracking'] = fig_tracking(arms, args.case, outdir, args.tag)
    fig_rmsratio(arms, args.case, outdir, args.tag)
    summ['apriori'] = fig_apriori(arms, args.case, outdir, args.tag)
    summ['spectra_band_ratios'] = fig_spectra(arms, args.case, outdir,
                                              args.tag)
    fig_transfer(arms, args.case, outdir, args.tag)
    fig_fields(arms, args.case, outdir, args.tag)
    fig_joint(arms, args.case, outdir, args.tag)
    fig_forces(arms, args.case, outdir, args.tag)

    # decorrelation table (the question Sanaa asked)
    rows = []
    _b = arms.get('none', arms['nn'])
    rows_seed = (float(_b['p']['rel'][0]),
                 float(_b['p']['t'][0] - _b['meta']['t_start']))
    for nm, a in arms.items():
        tr = summ['tracking'][nm]
        fit = tr['fit'] or {}
        rows.append(dict(
            arm=nm,
            fitted_sigma_IS_NOT_A_LYAPUNOV_RATE=(
                'the arms start already NEAR saturation (rel ~0.76 at the '
                'first sample), so this slope measures model/discretization '
                'error growth, NOT an infinitesimal perturbation. It is NOT '
                'comparable to the pinned sigma_coarse/sigma_intrinsic, '
                'which were fitted on twin pairs seeded at eps 1e-8..1e-2. '
                'The valid chaos statement is the one below.'),
            not_chaos_limited=(
                'the baseline reaches rel %.3f at t-t0=%.2f, which no '
                '%.3f/t exponential can produce from zero seed -- every arm '
                'here is limited by the coarse system error, not by chaos'
                % (rows_seed[0], rows_seed[1], SIG_INTRINSIC)),
            first_sample_dt=tr['first_sample_t'],
            first_sample_rel=tr['first_sample_rel'],
            fitted_sigma=fit.get('sigma'), fit_r2=fit.get('r2'),
            fit_window=f"[{fit.get('lo')}, {fit.get('hi')}]",
            frac_of_sigma_coarse=(fit.get('sigma') / SIG_COARSE
                                  if fit.get('sigma') is not None else None),
            frac_of_sigma_intrinsic=(fit.get('sigma') / SIG_INTRINSIC
                                     if fit.get('sigma') is not None else None),
            corr_at_1T=tr['corr_at_1T'], corr_at_2T=tr['corr_at_2T'],
            rel_at_1T=tr['rel_at_1T'],
            t_corr_below_0p5=tr['t_corr_below_0p5'],
            t_corr_below_0p2=tr['t_corr_below_0p2'],
            final_corr=tr['final_corr'], final_rel=tr['final_rel'],
            final_t=tr['final_t']))
    import csv as _csv
    with open(outdir / f'table_decorrelation_{args.tag}.csv', 'w',
              newline='') as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # L016: no NaN verdicts sneaking through as normal numbers
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and not np.isfinite(v):
                r[k] = f'NaN({k})'
    (outdir / f'summary_{args.tag}.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ['tracking'], indent=1))
    print(f'[figs] wrote {args.tag} -> {outdir}')


if __name__ == '__main__':
    main()
