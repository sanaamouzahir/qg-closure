"""Rollout deliverable figures — a-posteriori stability and skill.

Populations (L001): every quantity is computed by the rollout rig on the
rig valid mask  m = 1{chi_obs <= 0.5 and chi_sponge <= 1e-2}  (no upstream
cut; production noreflection ruling).  m is applied to the state fields
and to the injected closure alike.  The band fractions are spectral and
therefore full-frame by construction — stated, not hidden.

Conventions
  rho(t)      = corr(omega_arm, omega_truth)          [column `corr`]
  eps(t)      = ||omega_arm - omega_truth|| / ||omega_truth||  [`rel`]
  Z_hi/Z (t)  = enstrophy fraction in k > 240 of 256  [`bandfrac_k240_nyq`]
  A(t)        = ||omega_arm||_rms / ||omega_truth||_rms
  envelopes   rho_env = exp(-sigma (t - t0)), sigma_c = 0.705, sigma_i = 0.575
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIG_C, SIG_I = 0.705, 0.575          # coarse / intrinsic decorrelation rates


def load(name):
    p = os.path.join(HERE, name + '.csv')
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    if not rows:
        return None
    out = {}
    for k in ('t', 'corr', 'rel', 'bandfrac_k240_nyq', 'rel_k240_nyq',
              'om_arm_rms', 'om_truth_rms'):
        out[k] = np.array([float(r[k]) for r in rows])
    out['A'] = out['om_arm_rms'] / np.maximum(out['om_truth_rms'], 1e-300)
    return out


def envelopes(ax, t0, t1):
    t = np.linspace(t0, t1, 400)
    ax.plot(t, np.exp(-SIG_C * (t - t0)), color='0.35', ls='--', lw=1.1,
            label=r'$e^{-\sigma_c (t-t_0)},\ \sigma_c=0.705$')
    ax.plot(t, np.exp(-SIG_I * (t - t0)), color='0.35', ls=':', lw=1.1,
            label=r'$e^{-\sigma_i (t-t_0)},\ \sigma_i=0.575$')


def panel(case, runs, fname, title):
    """runs: list of (label, key, colour, linestyle)."""
    data = [(lab, load(key), c, ls) for lab, key, c, ls in runs]
    data = [d for d in data if d[1] is not None]
    if not data:
        print('  (no data for %s)' % fname)
        return
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.4))
    t0 = min(d[1]['t'][0] for d in data)
    t1 = max(d[1]['t'][-1] for d in data)

    for lab, d, c, ls in data:
        ax[0, 0].plot(d['t'], d['corr'], color=c, ls=ls, lw=1.5, label=lab)
    envelopes(ax[0, 0], t0, t1)
    ax[0, 0].set_ylabel(r'$\rho(\bar\omega_{\rm arm},\ \bar\omega_{\rm ref})$')
    ax[0, 0].set_ylim(-0.25, 1.05)
    ax[0, 0].axhline(0.0, color='0.7', lw=0.7)

    for lab, d, c, ls in data:
        ax[0, 1].semilogy(d['t'], d['rel'], color=c, ls=ls, lw=1.5, label=lab)
    ax[0, 1].axhline(np.sqrt(2.0), color='0.35', ls='--', lw=1.1,
                     label=r'$\sqrt{2}$  (decorrelated)')
    ax[0, 1].set_ylabel(
        r'$\|\bar\omega_{\rm arm}-\bar\omega_{\rm ref}\|\,/\,'
        r'\|\bar\omega_{\rm ref}\|$')

    for lab, d, c, ls in data:
        ax[1, 0].semilogy(d['t'], np.maximum(d['bandfrac_k240_nyq'], 1e-12),
                          color=c, ls=ls, lw=1.5, label=lab)
    ax[1, 0].set_ylabel(r'$Z_{k>240}\,/\,Z$')
    ax[1, 0].set_xlabel(r'$t$')

    for lab, d, c, ls in data:
        ax[1, 1].semilogy(d['t'], d['A'], color=c, ls=ls, lw=1.5, label=lab)
    ax[1, 1].axhline(1.0, color='0.35', ls='--', lw=1.1)
    ax[1, 1].set_ylabel(
        r'$\|\bar\omega_{\rm arm}\|_{\rm rms}/\|\bar\omega_{\rm ref}\|'
        r'_{\rm rms}$')
    ax[1, 1].set_xlabel(r'$t$')

    for a in ax.ravel():
        a.grid(alpha=0.25, lw=0.5)
        a.legend(fontsize=7.2, framealpha=0.9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = os.path.join(HERE, case, fname)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print('  wrote', os.path.relpath(out, HERE))


print('FPC (20 shedding periods):')
panel('FPC/long',
      [(r'no closure, $J$ un-dealiased', 'FPC-const_NONE_LONG',
        '#b2182b', '-'),
       (r'exact $\Pi$, $J$ un-dealiased', 'FPC-const_TRUE_LONG',
        '#ef8a62', '-'),
       (r'CNN $+$ clamp $C{=}2$, $J$ un-dealiased',
        'FPC-const_NN_clamp2_LONG', '#fddbc7', '-'),
       (r'no closure, $J$ dealiased', 'FPC-const_NONE_LONG_jacdlz',
        '#2166ac', '-'),
       (r'CNN, $J$ dealiased', 'FPC-const_IXJD_NN_LONG', '#67a9cf', '-')],
      'fig_FPC_long_dealias_before_after.png',
      r'Flow past cylinder — coarse $256^2$ arms, '
      r'$t_0=45.09$, $20\,T_{\rm shed}$')

def zoom(case, runs, fname, title, tmax):
    """Short-time zoom: the only window where an open-loop closure can help."""
    data = [(lab, load(key), c, ls) for lab, key, c, ls in runs]
    data = [d for d in data if d[1] is not None]
    if not data:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.9))
    t0 = min(d[1]['t'][0] for d in data)
    for lab, d, c, ls in data:
        m = d['t'] <= tmax
        ax[0].plot(d['t'][m], d['corr'][m], color=c, ls=ls, lw=1.7,
                   marker='o', ms=2.5, label=lab)
        ax[1].plot(d['t'][m], d['rel'][m], color=c, ls=ls, lw=1.7,
                   marker='o', ms=2.5, label=lab)
    envelopes(ax[0], t0, tmax)
    ax[0].set_ylabel(r'$\rho(\bar\omega_{\rm arm},\ \bar\omega_{\rm ref})$')
    ax[1].axhline(np.sqrt(2.0), color='0.35', ls='--', lw=1.1,
                  label=r'$\sqrt{2}$')
    ax[1].set_ylabel(r'$\|\bar\omega_{\rm arm}-\bar\omega_{\rm ref}\|\,/\,'
                     r'\|\bar\omega_{\rm ref}\|$')
    for a in ax:
        a.set_xlabel(r'$t$')
        a.grid(alpha=0.25, lw=0.5)
        a.legend(fontsize=7.4)
    fig.suptitle(title, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(HERE, case, fname)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print('  wrote', os.path.relpath(out, HERE))


FPC_FIXED = [
    (r'no closure', 'FPC-const_NONE_LONG_jacdlz', '#2166ac', '-'),
    (r'exact $\Pi$ (stored target)', 'FPC-const_IXJD_TRUE_LONG',
     '#1a9850', '-'),
    (r'CNN, unclamped', 'FPC-const_IXJD_NN_LONG', '#d6604d', '-'),
]
print('FPC, dealiased rig only:')
panel('FPC/long', FPC_FIXED, 'fig_FPC_long_fixed_rig_arms.png',
      r'Flow past cylinder — DEALIASED rig, arm comparison, '
      r'$t_0=45.09$')
zoom('FPC/long', FPC_FIXED, 'fig_FPC_shorttime_fixed_rig.png',
     r'Flow past cylinder — short time, dealiased rig '
     r'(the only window where an open-loop $\Pi$ can help)', 54.0)

print('FPcape (3 shedding periods):')
panel('FPcape/3P',
      [(r'no closure, $J$ un-dealiased', 'FPCape-const_NONE_3P_dt2',
        '#b2182b', '-'),
       (r'no closure, $J$ dealiased', 'FPCape-const_NONE_3P_jacdlz',
        '#2166ac', '-'),
       (r'CNN, $J$ dealiased', 'FPCape-const_IXJD_NN_3P',
        '#67a9cf', '-')],
      'fig_FPcape_3P_dealias_before_after.png',
      r'Flow past cape — coarse $256^2$ arms, $t_0=30.15$, $3\,T_{\rm shed}$')

CAPE_FIXED = [
    (r'no closure', 'FPCape-const_NONE_3P_jacdlz', '#2166ac', '-'),
    (r'exact $\Pi$ (stored target)', 'FPCape-const_IXJD_TRUE_3P',
     '#1a9850', '-'),
    (r'CNN, unclamped', 'FPCape-const_IXJD_NN_3P', '#d6604d', '-'),
]
print('FPcape, dealiased rig only:')
panel('FPcape/3P', CAPE_FIXED, 'fig_FPcape_3P_fixed_rig_arms.png',
      r'Flow past cape — DEALIASED rig, arm comparison, $t_0=30.15$')
zoom('FPcape/3P', CAPE_FIXED, 'fig_FPcape_shorttime_fixed_rig.png',
     r'Flow past cape — short time, dealiased rig', 36.0)
