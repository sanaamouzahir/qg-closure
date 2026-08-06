"""Band-resolved blowup scan: is the divergence a high-k (aliasing) pile-up?

L003 reconciliation: rel ~ 300 with om_arm_rms ~ 300x truth is NOT
decorrelation (that saturates at rel ~ sqrt(2)); it is growth. This
localises the growth in k to name the mechanism.
"""
import csv
import glob
import os
import sys

COLS = [('t', 't'), ('rel', 'rel'), ('corr', 'corr'),
        ('bandfrac_nyq', 'bandfrac_k240_nyq'),
        ('rel_k240nyq', 'rel_k240_nyq'),
        ('rel_k25', 'rel_k25'),
        ('om_arm', 'om_arm_rms'), ('om_tru', 'om_truth_rms')]

for pat in sys.argv[1:]:
    for f in sorted(glob.glob(pat)):
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        print('===== %s  (%d rows)' % (os.path.basename(os.path.dirname(f)),
                                       len(rows)))
        print(' '.join('%12s' % c[0] for c in COLS))
        step = max(1, len(rows) // 8)
        for r in rows[::step] + [rows[-1]]:
            out = []
            for _, k in COLS:
                try:
                    out.append('%12.4g' % float(r[k]))
                except (KeyError, TypeError, ValueError):
                    out.append('%12s' % 'na')
            print(' '.join(out))
        print()
