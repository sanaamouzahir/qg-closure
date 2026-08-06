"""pp_practicality.py -- protocol section 3.4, cost and generalisation.

D1  cost table: wall-time per t-unit, NN inference share, node-hours,
    plus the [KPC24] punchline row (NN on a coarse grid vs a baseline on a
    finer grid at MATCHED accuracy).
D2  generalisation protocol matrix: what is trained on, what is held out.

The normalisation/transfer statement lives in D1's caption because that is
the citation pair the paper needs for every Re/geometry-transfer claim:
[KPC24] for U, D normalisation and its Re-transfer evidence, [PC21] for why
wall units are the channel-only alternative.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import pp_style as S

NORM_STATEMENT = (
    'NORMALISATION / TRANSFER STATEMENT: inputs and outputs are normalised '
    'by U(t) and D, NOT wall units. [KPC24] make that choice for the '
    'cylinder and demonstrate its Re transfer (trained 3900, deployed 5000 '
    'and 10000); [PC21] show wall-unit normalisation gives free Re transfer '
    'in a channel at matched grid+ but state explicitly that it will not '
    'scale to a cylinder. That pair is the citation for every Re and '
    'geometry transfer claim we make.')


def _prov(case):
    # G6: the canvas strip is paper form; the run label and metric version
    # are recorded in the manifest by pp_style.save (full_provenance).
    return S.provenance_line(case)


def fig_D1(case, outdir):
    name = 'D1_cost_table'
    if not case.cost:
        fig = S.gap_card(
            'D1  cost table',
            'wall-time and node-hours per unit physical time for the '
            'fine DNS, for the coarse run with no model, with Smagorinsky '
            'and with the network, and the share the network itself takes. '
            'This run records no timing at all.',
            'a timing instrument in the rollout: cumulative wall-clock per '
            'unit physical time, plus a separate one around the closure '
            'evaluation. [KPC24] app E splits per-evaluation and per-step '
            'rows; [KSVM24] pair cost per unit physical time with '
            'accuracy.',
            'protocol 3.4, bullet 1')
        return S.save(fig, outdir, name, case,
                      caption_text=NORM_STATEMENT, provenance=_prov(case))

    rows = []
    base = None
    for model, grid, wall, nn, nodeh in case.cost['rows']:
        if base is None:
            base = wall
        rows.append([model, grid, S.fmt(wall, '.1f'),
                     S.fmt(nn, '.1f'),
                     S.fmt(100 * nn / wall if wall else np.nan, '.1f'),
                     S.fmt(nodeh, '.4f'),
                     S.fmt(base / wall if wall else np.nan, '.3f')])
    fig = S.table_figure(
        ['model', 'grid', 'wall-time per $t$-unit [s]',
         'closure share [s]', 'closure share [%]', 'node-hours per $t$-unit',
         r'speed-up vs fine DNS'],
        rows, 'D1  cost and practicality',
        subtitle='[KPC24] app E convention (per-SGS-evaluation AND '
                 'per-timestep rows); [KSVM24] pair cost with accuracy.',
        fontsize=8.6)
    cap = (case.cost.get('punchline', '') + ' ' + NORM_STATEMENT +
           ' Cost rows must be measured on the SAME hardware and the same '
           'thread/GPU count or the comparison is meaningless; state the '
           'machine in the paper caption.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # cost/protocol table


def fig_D2(case, outdir):
    """Generalisation protocol: a matrix figure of train / held-out
    deployments.  This is a DESIGN artifact -- it states the protocol, so it
    is the same on mock and real data by intent.

    AWAITING INSTRUCTION (2026-08-06). Sanaa's plot review ends with the
    line "D2 protocol matrix:" and nothing after it -- the instruction was
    truncated in transmission. This figure is therefore LEFT AS IT WAS,
    apart from the global rules that bind every figure (H1/H4: the member
    travels with the case, the explanatory line is recorded rather than
    drawn). Guessing what she wanted would produce a protocol statement
    nobody authored, and a protocol statement is a claim about what the
    paper will hold out (L014). Ask, then edit."""
    name = 'D2_generalisation_protocol_matrix'
    rows = ['FPC-const (cylinder, constant U)',
            'FPC-ramp / FPC-ou / FPC-tel (modulated U)',
            'FPCape-* (cape geometry)',
            'FPSub (submerged body)',
            'higher Re (same geometry)',
            'finer coarse grid (scale 2)']
    cols = ['trained on', 'held-out\ngeometry', 'held-out\nmodulation',
            'held-out\nRe', 'held-out\ngrid']
    M = np.array([
        [1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ], float)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.imshow(M, cmap='Blues', vmin=0, vmax=1.6, aspect='auto')
    ax.set_xticks(range(len(cols)), cols, fontsize=8.6)
    ax.set_yticks(range(len(rows)), rows, fontsize=8.6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, 'X' if M[i, j] else '.', ha='center', va='center',
                    fontsize=11, color='k' if M[i, j] else '0.6')
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    ax.grid(which='minor', color='w', lw=1.5)
    ax.tick_params(which='minor', length=0)
    ax.set_title('D2  generalisation protocol: train on a subset, deploy on '
                 'held-out members', fontsize=10.5, pad=12)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    cap = ('Design artifact, identical on mock and real data by intent: it '
           'states the protocol, it does not report a measurement. '
           'Precedents: [SM23] hold out aspect ratio, Re and geometry '
           '(triangle, cylinder, and a different solver in the JFM version); '
           '[KSVM24] leave a geometry out (ramp, wall-mounted cube); '
           '[KPC24] hold out Re (3900 -> 5000, 10000) and grid resolution. '
           'A held-out cell is only evidence if NOTHING from that member '
           'entered training, including normalisation constants fitted on '
           'it. ' + NORM_STATEMENT)
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # cost/protocol table


ALL = [fig_D1, fig_D2]
