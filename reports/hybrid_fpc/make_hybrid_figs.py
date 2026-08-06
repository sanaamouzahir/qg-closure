"""Hybrid SGS-attribution figures (FPC-const, 3 shedding periods).

Companion to make_figs.py (which covers the rig before/after the aliasing
fix). This one covers Sanaa's four-arm experiment on the CERTIFIED R-arm.

Design. 'perfect' is the pipeline-validation run injecting the exact
per-step residual p_n (measured 2.4e-16, corr 1.000000). Each arm is a
corruption of it, with every term rebuilt LIVE at time t from the
fine-truth and coarse-arm states -- nothing read from storage:

    Pi_jac(t_n) = G[dealias_f(J(omega_fine,n))] - j32(omega_arm,n)
    inject      = (p_n - Pi_jac) + <SGS>

Population (L001): rig valid mask, m = 1{chi_obs <= 0.5 & chi_sponge <=
1e-2}, applied to state fields and injected closure alike. Reference is
the LIVE fine twin integrated from fine_ic_t45p09.npz -- NOT the stored
DNS frames, which is why no arm here may be compared against runs from
the nr_nn_run rig (the two fine trajectories diverge chaotically).
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'FPC',
                    'hybrid')


def load(name):
    p = os.path.join(HERE, name + '.csv')
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    if not rows:
        return None
    out = {k: np.array([float(r[k]) for r in rows])
           for k in ('t', 'corr', 'rel', 'bandfrac_k240_nyq')}
    return out


def at(d, tq):
    """Value at the sample nearest tq -- never called 'final' (L016b)."""
    i = int(np.argmin(np.abs(d['t'] - tq)))
    return d['t'][i], d['corr'][i], d['rel'][i], d['bandfrac_k240_nyq'][i]


BRACKET = [
    (r'$\Pi$ exact  (perfect)', 'NR_hyb_CERT', '#1a9850'),
    (r'$\Pi_{\rm NN}$  (CNN supplies SGS)', 'NR_E_PERF_NN_SGS', '#d6604d'),
    (r'$\Pi=0$  (SGS omitted)', 'NR_E_PERF_MINUS_SGS', '#4575b4'),
]
TRACK = [
    (r'$\Pi_{\rm jac}$ only  (true SGS alone)', 'NR_E_SGS_ONLY', '#1a9850'),
    (r'no closure, $J$ dealiased', 'NR_E_NOSOURCE_dlz', '#4575b4'),
    (r'no closure, $J$ un-dealiased', 'NR_E_NOSOURCE', '#b2182b'),
]

fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.3))

for lab, key, c in BRACKET:
    d = load(key)
    if d is None:
        continue
    ax[0].semilogy(d['t'], np.maximum(d['rel'], 1e-17), color=c, lw=1.6,
                   label=lab)
ax[0].set_ylabel(r'$\|\bar\omega_{\rm arm}-\bar\omega_{\rm ref}\|\,/\,'
                 r'\|\bar\omega_{\rm ref}\|$')
ax[0].set_xlabel(r'$t$')
ax[0].set_title(r'Everything else exact — only the SGS term varies',
                fontsize=10)
ax[0].legend(fontsize=8, loc='center right')

for lab, key, c in TRACK:
    d = load(key)
    if d is None:
        continue
    ax[1].plot(d['t'], d['corr'], color=c, lw=1.6, label=lab)
ax[1].axhline(0.0, color='0.7', lw=0.7)
ax[1].set_ylabel(r'$\rho(\bar\omega_{\rm arm},\ \bar\omega_{\rm ref})$')
ax[1].set_xlabel(r'$t$')
ax[1].set_ylim(-0.15, 1.05)
ax[1].set_title(r'SGS term alone, against its matched baselines',
                fontsize=10)
ax[1].legend(fontsize=8)

for a in ax:
    a.grid(alpha=0.25, lw=0.5)
fig.suptitle(r'Flow past cylinder — SGS attribution on the certified '
             r'$p_n$ rig, $t_0=45.09$, $3\,T_{\rm shed}$', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = os.path.join(HERE, 'fig_FPC_hybrid_sgs_attribution.png')
fig.savefig(out, dpi=170)
plt.close(fig)
print('wrote', out)

# ---- the numbers, at matched times -------------------------------------
print('\nBRACKET (median over the run, rel):')
med = {}
for lab, key, _ in BRACKET:
    d = load(key)
    if d is None:
        continue
    med[key] = float(np.median(d['rel']))
    print('  %-38s %.4e' % (lab, med[key]))
if all(k in med for k in ('NR_hyb_CERT', 'NR_E_PERF_NN_SGS',
                          'NR_E_PERF_MINUS_SGS')):
    frac = med['NR_E_PERF_NN_SGS'] / med['NR_E_PERF_MINUS_SGS']
    print('  => |Pi_NN - Pi_jac| / |Pi_jac| = %.3f  '
          '(NN captures %.0f%% of the SGS term)' % (frac, 100 * (1 - frac)))

print('\nTRACKING, corr at matched times:')
hdr = '  %6s' % 't'
for lab, key, _ in TRACK:
    hdr += ' %26s' % lab.split('(')[0].strip().replace('$', '')
print(hdr)
for tq in (47.0, 48.5, 50.0, 52.6, 54.0):
    line = '  %6.1f' % tq
    for lab, key, _ in TRACK:
        d = load(key)
        line += ' %26s' % ('%.3f' % at(d, tq)[1] if d is not None else 'na')
    print(line)
