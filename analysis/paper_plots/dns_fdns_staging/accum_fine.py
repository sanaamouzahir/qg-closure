"""Accumulate DNS (fine 2048^2) velocity moments on station columns.

Read-only: memmaps DNS.npy (1,445,4,2048,2048) float64, channels
(omega, psi, u, v) -- channel identity verified against the spectral
inversion of channel 0 (max|u_spec - ch2| = 2.0e-8 on frame 0).
Writes NOTHING on the cluster; the chunk accumulator goes to stdout as
base64 and is combined on the local station.

argv: i0 i1   (frame range, half-open, indices into times[])
"""
import sys
import base64
import numpy as np

BASE = ('/gdata/projects/ml_scope/Closure_modeling/QG-closure/'
        'qg-simple-package-stable/src/qg/outputs/'
        'SGS_closure_ensemble_noreflection/FPC-const/')

i0, i1 = int(sys.argv[1]), int(sys.argv[2])

L = 25.132741228718345
D = 1.256637061435918
x_c = 12.566370614359172
N = 2048
dx = L / N
ST = [-5.0, 1.06, 1.54, 2.02, 3.0, 5.0, 8.0]
cols = np.array([int(round((x_c + s * D) / dx - 0.5)) % N for s in ST])

mm = np.lib.format.open_memmap(BASE + 'DNS.npy', mode='r')
acc = np.zeros((5, len(cols), N), dtype=np.float64)
for i in range(i0, i1):
    u = np.asarray(mm[0, i, 2], dtype=np.float64)[:, cols]
    v = np.asarray(mm[0, i, 3], dtype=np.float64)[:, cols]
    acc[0] += u.T
    acc[1] += (u * u).T
    acc[2] += v.T
    acc[3] += (v * v).T
    acc[4] += (u * v).T
sys.stdout.write('NFRAMES %d\n' % (i1 - i0))
sys.stdout.write('COLS ' + ','.join(str(c) for c in cols) + '\n')
sys.stdout.write('DATA ' + base64.b64encode(acc.tobytes()).decode() + '\n')
