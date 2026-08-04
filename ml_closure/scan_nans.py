"""scan_nans.py -- L018 post-sim gate: scalars-only NaN scan (seconds).
Exit 0 = clean, 2 = NaN found (gates rerender/build in the chain).
Population: full stored arrays -- the scan hunts what a mask would hide."""
import sys
import numpy as np
bad = []
for p in sys.argv[1:]:
    try:
        z = np.load(p, allow_pickle=True)
        for k in z.files:
            a = np.asarray(z[k])
            if a.dtype.kind == 'f' and np.isnan(a).any():
                first = int(np.flatnonzero(np.isnan(a.reshape(a.shape[0], -1)
                            ).any(axis=1))[0]) if a.ndim > 1 else -1
                bad.append(f'{p}:{k} first-bad-record {first}')
    except Exception as e:
        bad.append(f'{p}: unreadable ({e})')
if bad:
    print('[scan-nans] FAIL:\n  ' + '\n  '.join(bad))
    sys.exit(2)
print('[scan-nans] clean: ' + ' '.join(sys.argv[1:]))
