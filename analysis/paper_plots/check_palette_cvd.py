"""check_palette_cvd.py -- MEASURE the arm palette's colour-blind separation.

Sanaa 2026-08-07: "you can pick colours that are easy to see and inclusive."
This script is the VERIFICATION half of that instruction: it does not assert
the palette is safe, it measures it and prints the numbers that back the
claim in docs/FINAL_ROLLOUT_PROVENANCE.md (H4).

TWO CHECKS, because they fail differently:

  1. PAIRWISE SEPARATION of the five arm inks under normal vision and under
     deuteranopia / protanopia / tritanopia, as CAM02-UCS deltaE.  This
     catches "these two hues collapse onto each other".

  2. The SHARED-CANVAS restriction.  `DNS` never appears beside the three
     model arms (it is drawn only next to `fDNS`, in set 03 and on the
     DNS-side force panels), so a pair that never co-occurs cannot be a
     legibility defect.  The script reports both the unrestricted worst
     pair and the worst pair that can actually be seen together, and
     labels which is which -- quoting the unrestricted number as if it
     bound the figures would overstate the problem, and quoting only the
     restricted one without saying so would hide it.

L011: the CVD simulation (Machado/Oliveira/Fernandes 2009) and the CAM02-UCS
metric both come from `colorspacious`, a library.  Neither step is
re-implemented here -- a hand-rolled simulator would make this script test
itself.

L009: the hexes are IMPORTED from arm_palette, never restated, so this
cannot certify a palette the figures do not use.
"""
from __future__ import annotations

import itertools

import numpy as np
from colorspacious import cspace_convert, deltaE

import arm_palette as AP

# The three dichromacies, at severity 100 = full dichromacy (the hardest
# case; anomalous trichromacy is strictly easier to separate).
CVD = {
    'deuteranopia': {'name': 'sRGB1+CVD', 'cvd_type': 'deuteranomaly',
                     'severity': 100},
    'protanopia':   {'name': 'sRGB1+CVD', 'cvd_type': 'protanomaly',
                     'severity': 100},
    'tritanopia':   {'name': 'sRGB1+CVD', 'cvd_type': 'tritanomaly',
                     'severity': 100},
}

# Pairs that can actually appear on one canvas.  `DNS` is drawn only beside
# `fDNS`; the three model arms never share a canvas with it.
MODEL_ARMS = ('fDNS', 'SMAG', 'LES', 'LES-CNN')


def _rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def shares_canvas(a, b):
    if 'DNS' in (a, b) and (a != 'DNS' or b in MODEL_ARMS) \
            and (b != 'DNS' or a in MODEL_ARMS):
        # one of them IS the plain 'DNS' token
        other = b if a == 'DNS' else a
        return other == 'fDNS'
    return a in MODEL_ARMS and b in MODEL_ARMS


def main():
    tokens = list(AP._SPEC)
    rgb = {t: _rgb(AP._SPEC[t][0]) for t in tokens}

    print('PALETTE (imported from arm_palette._SPEC -- L009)')
    for t in tokens:
        c, ls, lw = AP._SPEC[t]
        print('  %-8s %s  ls=%-3s lw=%.1f  marker=%s'
              % (t, c, ls, lw, AP.MARKER))
    print()

    rows = {}
    for vision, space in [('normal', None)] + [(k, v) for k, v in CVD.items()]:
        sim = {t: (rgb[t] if space is None
                   else cspace_convert(rgb[t], space, 'sRGB1'))
               for t in tokens}
        ucs = {t: cspace_convert(np.clip(sim[t], 0, 1), 'sRGB1', 'CAM02-UCS')
               for t in tokens}
        out = []
        for a, b in itertools.combinations(tokens, 2):
            dE = float(deltaE(np.clip(sim[a], 0, 1), np.clip(sim[b], 0, 1),
                              input_space='sRGB1', uniform_space='CAM02-UCS'))
            dJ = float(abs(ucs[a][0] - ucs[b][0]))
            out.append((dE, dJ, a, b))
        rows[vision] = sorted(out)

    print('%-14s %-26s %8s %8s  %s' % ('vision', 'worst pair (ANY)', 'deltaE',
                                       "dJ'(light)", 'shares a canvas?'))
    for vision, out in rows.items():
        dE, dJ, a, b = out[0]
        print('%-14s %-26s %8.1f %8.1f  %s'
              % (vision, '%s / %s' % (a, b), dE, dJ,
                 'YES' if shares_canvas(a, b) else 'no -- never co-drawn'))
    print()

    print('RESTRICTED to pairs that SHARE A CANVAS  (this is the binding set)')
    print('%-14s %-26s %8s %8s' % ('vision', 'worst pair', 'deltaE', "dJ'"))
    worst_overall = None
    for vision, out in rows.items():
        sc = [r for r in out if shares_canvas(r[2], r[3])]
        dE, dJ, a, b = sc[0]
        print('%-14s %-26s %8.1f %8.1f'
              % (vision, '%s / %s' % (a, b), dE, dJ))
        if worst_overall is None or dE < worst_overall[0]:
            worst_overall = (dE, dJ, a, b, vision)
    print()

    dE, dJ, a, b, vision = worst_overall
    print('BINDING WORST PAIR: %s vs %s under %s -- deltaE %.1f (dJ\' %.1f)'
          % (a, b, vision, dE, dJ))

    print()
    print('SECONDARY (non-colour) CUE PER ARM -- so no pair rests on hue alone:')
    for t in tokens:
        c, ls, lw = AP._SPEC[t]
        cue = {'-': 'solid', '--': 'DASHED', '-.': 'DASH-DOT'}[ls]
        print('  %-8s %-9s lw %.1f%s' % (t, cue, lw,
                                         '   <- the only heavy line'
                                         if lw >= 3.0 else ''))
    # Every SHARED-CANVAS pair must differ in dash or in weight, so that the
    # figure survives greyscale and full dichromacy even where dE is lowest.
    print()
    print('SHARED-CANVAS PAIRS -- does each carry a cue besides hue?')
    ok = True
    for a, b in itertools.combinations(tokens, 2):
        if not shares_canvas(a, b):
            continue
        la, lb = AP._SPEC[a][1], AP._SPEC[b][1]
        wa, wb = AP._SPEC[a][2], AP._SPEC[b][2]
        cue = (la != lb) or (abs(wa - wb) > 0.5)
        ok &= cue
        print('  %-20s %s' % ('%s / %s' % (a, b),
                              'yes (%s vs %s, lw %.1f vs %.1f)'
                              % (la, lb, wa, wb) if cue
                              else 'NO -- HUE ONLY'))
    print()
    print('VERDICT: every shared-canvas pair carries a non-colour cue: %s'
          % ('YES' if ok else 'NO'))


if __name__ == '__main__':
    main()
