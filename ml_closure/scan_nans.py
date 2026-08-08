"""scan_nans.py -- L018 post-sim gate: scalars-only NaN scan (seconds).
Exit 0 = clean, 2 = NaN found (gates rerender/build in the chain).
Population: full stored arrays -- the scan hunts what a mask would hide.

DEFAULT MODE is unchanged: ANY NaN in ANY float key fails.  Every existing
caller keeps its exact semantics.

--run-gate adds the distinction a blow-up gate actually needs, because the
default mode has a false positive that would wedge a whole family:

    FPSub-sail_3900 -- an accepted, clean production member with a full
    120 t record -- FAILS the default scan on U_cyl / Re_cyl, from
    RECORD 0.  Those are the cylinder-diagnostic scalars (U_cyl, Re_cyl
    from +qg.diag.length); for a suboff/sail body they are NaN by
    construction and have been since the first step.  The cape and
    cylinder members are clean.  A chain that gates the refilter on the
    default scan therefore builds every cape product and NO submarine
    product, forever, for a reason that has nothing to do with the
    solution.

The discriminator is ONSET, and it is the physically meaningful one:

    onset at record 0   -> STRUCTURAL.  The quantity was never finite; it
                           is a diagnostic that does not apply to this
                           geometry.  Reported, not fatal.
    onset after 0       -> BLOW-UP.  Something that WAS finite stopped
                           being finite mid-run.  Fatal.  (FPC-ramp,
                           FPCape-ramp both onset mid-record.)

STATE keys (--state-keys, default E Z) are fatal on ANY NaN including
record 0: those are the state invariants the L018 guard exists to watch,
and a run that is already non-finite at step 0 is a config error, not a
geometry quirk.  So the gate cannot be defeated by an instant blow-up.

Usage:
    scan_nans.py <npz>...                     # default, unchanged
    scan_nans.py --run-gate <npz>...          # blow-up gate
    scan_nans.py --run-gate --state-keys E Z Fx <npz>...
"""
import argparse
import sys

import numpy as np


def first_nan_record(a):
    """Index of the first RECORD (leading axis) containing a NaN, or None.

    The leading axis is the time/record axis for every scalars.npz array.
    1-D arrays are handled properly here; the previous version returned a
    sentinel -1 for them, which made an onset test impossible to write.
    """
    m = np.isnan(a)
    if not m.any():
        return None
    if a.ndim > 1:
        m = m.reshape(a.shape[0], -1).any(axis=1)
    return int(np.flatnonzero(m)[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--run-gate', action='store_true',
                    help='fail only on NaN that ONSETS after record 0 '
                         '(plus any NaN in --state-keys); NaN present from '
                         'record 0 in other keys is structural, reported '
                         'but not fatal. See module docstring.')
    ap.add_argument('--state-keys', nargs='*', default=['E', 'Z'],
                    help='keys whose NaN is fatal at ANY record (default E Z)')
    args = ap.parse_args()

    fatal, structural = [], []
    for p in args.paths:
        try:
            z = np.load(p, allow_pickle=True)
        except Exception as e:
            fatal.append(f'{p}: unreadable ({e})')
            continue
        for k in z.files:
            a = np.asarray(z[k])
            if a.dtype.kind != 'f':
                continue
            onset = first_nan_record(a)
            if onset is None:
                continue
            tag = f'{p}:{k} first-bad-record {onset}'
            if not args.run_gate:
                fatal.append(tag)
            elif k in args.state_keys:
                fatal.append(tag + '  [STATE key -- fatal at any record]')
            elif onset == 0:
                structural.append(tag + '  [structural: never finite]')
            else:
                fatal.append(tag + '  [ONSET after record 0 -- blow-up]')

    if structural:
        print('[scan-nans] structural (not fatal):\n  '
              + '\n  '.join(structural))
    if fatal:
        print('[scan-nans] FAIL:\n  ' + '\n  '.join(fatal))
        sys.exit(2)
    print('[scan-nans] clean: ' + ' '.join(args.paths))


if __name__ == '__main__':
    main()
