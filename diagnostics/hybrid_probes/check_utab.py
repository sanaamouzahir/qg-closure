"""Does the inlet table cover a 30-period run, and is U constant?

nr_common interpolates U with np.interp, which CLAMPS outside the table
rather than erroring. If the table ended before the run does, the run
would silently use the last value. For a *-const member U should be
constant, making the clamp exact -- but that is a fact to verify, not
assume (L014).
"""
import numpy as np

M = '/home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPC-const'
z = np.load(M + '/U_of_t.npz')
print('keys:', list(z.keys()))
t = np.asarray(z['t'], float).ravel()
uk = 'U' if 'U' in z else ('U_inf' if 'U_inf' in z else list(z.keys())[1])
U = np.asarray(z[uk], float).ravel()
print('U key: %s' % uk)
print('t span %.4f .. %.4f  (n=%d)' % (t.min(), t.max(), t.size))
print('U min %.8f  max %.8f  constant=%s'
      % (U.min(), U.max(), bool(np.allclose(U, U[0]))))
T_SHED = 2.9724
for per in (21, 25, 30):
    print('  %2d periods from 45.09 -> t = %.2f %s'
          % (per, 45.09 + per * T_SHED,
             'WITHIN table' if 45.09 + per * T_SHED <= t.max()
             else 'PAST table end (interp clamps)'))
