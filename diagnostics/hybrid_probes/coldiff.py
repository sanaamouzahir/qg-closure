"""Which columns differ between two progress.csv runs?

L003: the TRUE arm's STATE trajectory came out identical to the NONE
arm's while the files differ -- that is impossible if the closure is
actually being injected into the time stepping. This localises the
difference to name the failure.
"""
import csv
import sys

a = list(csv.DictReader(open(sys.argv[1])))
b = list(csv.DictReader(open(sys.argv[2])))
n = min(len(a), len(b))
print('rows: %d vs %d, comparing %d' % (len(a), len(b), n))
same, diff = [], []
for k in a[0]:
    if k not in b[0]:
        print('MISSING in B:', k)
        continue
    mx = 0.0
    for i in range(n):
        try:
            x, y = float(a[i][k]), float(b[i][k])
        except (TypeError, ValueError):
            continue
        d = abs(x - y) / max(abs(x), abs(y), 1e-30)
        mx = max(mx, d)
    (same if mx == 0.0 else diff).append((k, mx))
print('\nIDENTICAL columns (%d):' % len(same))
print('  ' + ', '.join(k for k, _ in same))
print('\nDIFFERING columns (%d):' % len(diff))
for k, mx in sorted(diff, key=lambda t: -t[1]):
    print('  %-42s max rel diff %.3e' % (k, mx))
