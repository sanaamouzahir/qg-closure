"""How much of Pi actually survives the injection conditioning?

The exact-Pi arm overlays the no-closure arm almost exactly, which should
be impossible for a source of rms comparable to omega. Pi is a SUB-FILTER
quantity, so its energy sits at HIGH k -- and condition_pi applies the
coarse dealias mask (kills k > ~2/3 Nyquist) before injecting. If the
dealias removes most of Pi, the 'exact closure' arm injects only a
fraction of the closure and is NOT the ceiling it is quoted as.

stdlib only -- the ORCD login node python3 has no numpy.
"""
import csv
import os
import sys


def med(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


for f in sys.argv[1:]:
    rows = list(csv.DictReader(open(f)))
    if not rows:
        continue
    ti = [float(r['t']) for r in rows]
    inj = [float(r['pi_inj_rms']) for r in rows]
    tru = [float(r['pi_truth_rms']) for r in rows]
    frac = [i / t for i, t in zip(inj, tru) if t > 0]
    print('===== %s' % os.path.basename(os.path.dirname(f)))
    print('  frames %d   t %.2f..%.2f' % (len(ti), ti[0], ti[-1]))
    if frac:
        print('  ||Pi_inj|| / ||Pi_truth||   median %.4f   min %.4f  '
              'max %.4f' % (med(frac), min(frac), max(frac)))
        print('  first 5 frames: ' + '  '.join('%.3f' % v for v in frac[:5]))
    print('  pi_truth_rms med %.4g    pi_inj_rms med %.4g'
          % (med(tru), med(inj)))
