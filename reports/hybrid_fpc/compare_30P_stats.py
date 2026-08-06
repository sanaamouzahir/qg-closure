"""Long-horizon STATISTICAL comparison for the 30-period FPC arms.

Question this answers (Sanaa): over 30 shedding periods,
  1. does the CNN-supplied SGS term introduce any STATISTICAL BIAS
     (NR_E_PERF_NN_SGS_30P, everything else exact), and
  2. does the TRUE SGS term ALONE preserve accurate statistics
     (NR_E_SGS_ONLY_30P)?

Tracking correlation is chaos-limited and is NOT the test here -- the
sgsonly arm decorrelates by design. Statistics need not decorrelate, and
that is the point.

Usage:  python compare_30P_stats.py <stats.npz> [<stats.npz> ...]

CONVENTIONS / LESSONS honoured
  L001  every number states its population. The recorder accumulates on
        the rig valid mask, and the spectra are computed on the
        valid-zeroed, tapered field -- `taper` and `taper_w2` are stored
        in the file and echoed here rather than assumed.
  L019  shell wavenumbers are read from `k_phys_shell` (PHYSICAL k from
        the solver grid), never a bare mode index.
  L005  Pi and the enstrophy dissipation are SIGNED and cross zero, so
        no ratio of signed band sums is formed. The recorder stores the
        positive and negative lobes separately (s_Pi_pos/s_Pi_neg,
        s_epsZ_pos/s_epsZ_neg) and each lobe is compared on its own.
  L016b nothing here is labelled "final"; every number is the 29-period
        time average the recorder actually accumulated.
"""
import os
import sys

import numpy as np


def rel(a, b):
    """Relative difference of arm vs truth, scaled by the truth level."""
    den = max(float(np.sqrt(np.mean(np.asarray(b, float) ** 2))), 1e-300)
    return float(np.sqrt(np.mean((np.asarray(a, float)
                                  - np.asarray(b, float)) ** 2))) / den


def report(path):
    z = np.load(path, allow_pickle=True)
    name = os.path.basename(os.path.dirname(path)) or path
    print('=' * 72)
    print(name)
    print('=' * 72)

    n = int(z['n_stats']) if 'n_stats' in z.files else -1
    t = z['stat_times'] if 'stat_times' in z.files else None
    if t is not None and t.size:
        print('  window: %d accumulated frames, t %.2f .. %.2f (%.1f T_shed '
              'at T=2.9724)' % (n, t.min(), t.max(),
                                (t.max() - t.min()) / 2.9724))
    if 'err_rel' in z.files:
        e = np.asarray(z['err_rel'], float)
        e = e[np.isfinite(e)]                      # L016a: explicit
        if e.size:
            print('  pointwise err_rel: median %.3e  max %.3e  (tracking, '
                  'not the statistical test)' % (np.median(e), e.max()))
    if 'taper_w2' in z.files:
        print('  population: rig valid mask, spectra valid-zeroed and '
              'tapered (taper_w2=%.4f)' % float(z['taper_w2']))

    # ---- time-mean fields and second moments -------------------------
    print('\n  TIME-MEAN FIELDS  (rel. difference of the 29-period mean)')
    for k in ('om', 'u', 'v'):
        a, b = 'arm_s_%s' % k, 'truth_s_%s' % k
        if a in z.files and b in z.files:
            print('    <%-3s>            %.4e' % (k, rel(z[a], z[b])))
    print('  SECOND MOMENTS')
    for k in ('om2', 'u2', 'v2', 'uv'):
        a, b = 'arm_s_%s' % k, 'truth_s_%s' % k
        if a in z.files and b in z.files:
            print('    <%-3s>            %.4e' % (k, rel(z[a], z[b])))

    # ---- shell spectra ------------------------------------------------
    if 'k_phys_shell' in z.files:
        kk = np.asarray(z['k_phys_shell'], float)
        print('\n  SHELL SPECTRA  (physical k, L019)  arm/truth ratio by band')
        edges = [(0, 2), (2, 8), (8, 20), (20, 40), (40, 1e9)]
        for tag in ('Ek', 'Zk'):
            a, b = 'arm_s_%s' % tag, 'truth_s_%s' % tag
            if a not in z.files or b not in z.files:
                continue
            A, B = np.asarray(z[a], float), np.asarray(z[b], float)
            row = '    %-4s ' % tag
            for lo, hi in edges:
                m = (kk >= lo) & (kk < hi) & np.isfinite(A) & np.isfinite(B)
                sb = B[m].sum()
                # E and Z are positive-definite; a band ratio is safe here
                row += ' %5.1f-%-5.0f %7.4f' % (
                    lo, min(hi, kk.max()),
                    (A[m].sum() / sb) if sb > 0 else np.nan)
            print(row)

        # transfers are SIGNED -> compare lobes, never a signed ratio (L005)
        for tag in ('TZ', 'TE'):
            a, b = 'arm_s_%s' % tag, 'truth_s_%s' % tag
            if a not in z.files or b not in z.files:
                continue
            A, B = np.asarray(z[a], float), np.asarray(z[b], float)
            m = np.isfinite(A) & np.isfinite(B)
            print('    %-4s  signed, compared as lobes (L005): '
                  '+lobe arm/truth %.4f | -lobe arm/truth %.4f | '
                  'shape corr %.6f'
                  % (tag,
                     A[m & (B > 0)].sum() / max(B[m & (B > 0)].sum(), 1e-300),
                     A[m & (B < 0)].sum() / min(B[m & (B < 0)].sum(), -1e-300),
                     float(np.corrcoef(A[m], B[m])[0, 1])))

    # ---- Pi statistics, signed -> lobes -------------------------------
    # PAIRING GUARD. `arm_s_Pi` accumulates whatever this run INJECTED;
    # `truth_s_Pi` is always the a-priori jonly commutator. Those are the
    # SAME object only when the injected source IS the jonly commutator,
    # i.e. NR_SGS=sgsonly. For every other mode the injected source is
    # dominated by p_n (|p_n| ~ 200 vs |Pi_jac| ~ 0.5, a ~400x norm gap),
    # so the ratio measures the convention gap, NOT model skill. Verified
    # on NR_perfect_long, where it reads ~299 with transfer lobe ratios
    # going negative -- the documented convention split, not a defect.
    comparable = 'SGS_ONLY' in name.upper() and 'DLZ' not in name.upper()
    print('\n  SGS FLUX STATISTICS  (signed fields, lobes kept separate)')
    if comparable:
        print('    [pairing OK] injected source == jonly commutator, so '
              'arm vs truth is like-for-like here.')
    else:
        print('    [NOT COMPARABLE] this run injects the full residual '
              '(p_n-dominated), while truth_s_Pi is the jonly commutator.')
        print('    The numbers below are a CONVENTION GAP, not model '
              'skill. Do not quote them. Same for the TZ/TE lobes above.')
    for k in ('Pi_pos', 'Pi_neg', 'epsZ_pos', 'epsZ_neg', 'Pi2'):
        a, b = 'arm_s_%s' % k, 'truth_s_%s' % k
        if a in z.files and b in z.files:
            A, B = np.asarray(z[a], float), np.asarray(z[b], float)
            sb = float(np.abs(B).sum())
            print('    %-9s  rel %.4e   integral ratio %.6f'
                  % (k, rel(A, B),
                     (float(np.abs(A).sum()) / sb) if sb > 0 else np.nan))
    print()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        if os.path.exists(p):
            report(p)
        else:
            print('MISSING:', p)
