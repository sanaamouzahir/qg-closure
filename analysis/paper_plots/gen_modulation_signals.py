#!/usr/bin/env python3
r"""gen_modulation_signals.py -- Generate the composite modulation_signals.png figure.

Composites six modulation signal plots (const, sine, ramp, OU, telegraph, chirp)
into one figure with shared x-axis (t - t_0)/T_shed and multiple y-axes showing U(t).

Run from paper_plots/ directory:
    cd analysis/paper_plots && python gen_modulation_signals.py
"""
import sys
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add training directory to path so we can import modulation
TRAINING_DIR = Path(__file__).resolve().parents[2] / 'training'
sys.path.insert(0, str(TRAINING_DIR))

from modulation import (
    signal_re, D, ST_REF, U_MID, RE_MID, U_PER_RE, T_SHED_MID,
    RE_MIN, RE_MAX, DEFAULT_SEED
)

HERE = Path(__file__).resolve().parent
FIGS = HERE / '..' / '..' / 'paper' / 'sgs_ieee' / 'figs'
FIGS.mkdir(parents=True, exist_ok=True)


def gen_signal_plot(signal_name, t, re, u, t_wait):
    """Generate plot data for one signal without saving."""
    tau = (t - 0.0) / T_SHED_MID
    return tau, u, re, t_wait


def main():
    # Parameters from figure_record.json
    dt = 5.0e-3
    T = 120.0
    t_wait = 30.0
    seed = DEFAULT_SEED

    # Time array
    n_total = int(round(T / dt))
    t = np.arange(n_total + 1, dtype=np.float64) * dt

    # tau array
    tau = (t - 0.0) / T_SHED_MID
    tau_wait = (t_wait - 0.0) / T_SHED_MID

    # Generate all signals
    signals_list = [
        ('const', {'re_const': RE_MID}),
        ('sine', {}),
        ('ramp', {}),
        ('ou', {'seed': seed}),
        ('telegraph', {'seed': seed}),
        ('chirp', {}),
    ]

    signal_data = {}
    for signal_name, kwargs in signals_list:
        re = signal_re(signal_name, t, int(round(t_wait / dt)), dt,
                      kwargs.get('seed', seed), kwargs.get('re_const', RE_MID))
        u = U_PER_RE * re
        signal_data[signal_name] = (re, u)

    # Create composite figure with 6 rows
    fig, axes = plt.subplots(6, 1, figsize=(9, 12), sharex=True)

    signal_labels = [
        ('constant',),  # Plot shows U(t), not Re, so label is signal shape only
        (r'sine($P_1$)',),
        ('ramp',),
        ('OU',),
        ('telegraph',),
        (r'sine($P_1 \to P_2$)',),  # OOD frequency sweep
    ]

    colors = ['black', 'tab:blue', 'tab:green', 'tab:orange', 'tab:pink', 'tab:orange']

    for ax, (signal_name, kwargs), label, color in zip(
            axes, signals_list, signal_labels, colors):
        re, u = signal_data[signal_name]

        # Plot U(t) on tau axis
        ax.plot(tau, u, color=color, lw=1.2, label=label[0])

        # Format y-axis (no per-panel ylabel; figure-level label on the left)
        ax.set_ylim([0.8, 3.2])
        ax.set_yticks([1, 2, 3])

        # Add Re range shading (2200-5600)
        u_min = RE_MIN * U_PER_RE
        u_max = RE_MAX * U_PER_RE
        ax.axhspan(u_min, u_max, alpha=0.15, color='gray', zorder=0)

        # Mark T_wait
        ax.axvline(tau_wait, color='k', ls='--', lw=0.8)
        if ax == axes[0]:  # Only label on first axis
            ax.text(tau_wait, ax.get_ylim()[1] * 0.95, ' $T_w$', va='top', fontsize=8)

        # Add legend
        ax.legend(loc='upper left', fontsize=8, frameon=False)

        # Grid
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.set_axisbelow(True)

    # Set x-axis label on bottom
    axes[-1].set_xlabel(r'$(t - t_0) \, / \, T_{\mathrm{shed}}$', fontsize=10)

    # Set y-label on the left
    fig.text(0.03, 0.5, '$U(t)$', ha='right', va='center', fontsize=10, rotation=90)

    fig.tight_layout(rect=[0.05, 0, 1, 1.0])

    out_path = FIGS / 'modulation_signals.png'
    fig.savefig(out_path, dpi=150, facecolor='white')
    plt.close(fig)

    print(f'Generated {out_path}')


if __name__ == '__main__':
    main()
