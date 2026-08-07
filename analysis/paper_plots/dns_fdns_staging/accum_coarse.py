"""Accumulate fDNS (filtered 256^2) velocity moments over the stationary
window, plus the masks / times / U(t) the local figures need.

Uses the STORED ubar, vbar from DNS_LES_s8_specg_jac32_dl15.npz -- the
shipped filtered product (L004), never recomputed here.

argv: i0 i1
"""
import sys
import base64
import numpy as np

BASE = ('/gdata/projects/ml_scope/Closure_modeling/QG-closure/'
        'qg-simple-package-stable/src/qg/outputs/'
        'SGS_closure_ensemble_noreflection/FPC-const/')
i0, i1 = int(sys.argv[1]), int(sys.argv[2])

z = np.load(BASE + 'DNS_LES_s8_specg_jac32_dl15.npz', allow_pickle=True)
u = np.asarray(z['ubar'][0][i0:i1], dtype=np.float64)
v = np.asarray(z['vbar'][0][i0:i1], dtype=np.float64)
t = np.asarray(z['times'], dtype=np.float64)
U = np.asarray(z['U_snap'], dtype=np.float64)
co = np.asarray(z['chi_obs_bar'][0], dtype=np.float64)
cs = np.asarray(z['chi_sponge_bar'][0], dtype=np.float64)

n = u.shape[0]
acc = np.stack([u.sum(0), (u * u).sum(0), v.sum(0), (v * v).sum(0),
                (u * v).sum(0)]).astype(np.float64)


def emit(tag, a):
    sys.stdout.write('%s %s %s %s\n' % (
        tag, a.dtype.str, ','.join(str(s) for s in a.shape),
        base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()))


sys.stdout.write('NFRAMES %d\n' % n)
sys.stdout.write('WINDOW %.6f %.6f\n' % (t[i0], t[i1 - 1]))
sys.stdout.write('UMEAN %.10f %.10f %.10f\n' % (U[i0:i1].mean(), U.min(), U.max()))
sys.stdout.write('UROT_MEAN %.6e %.6e\n' % (u.mean(), v.mean()))
emit('ACC', acc)
emit('CHI_OBS', co)
emit('CHI_SPG', cs)
emit('TIMES', t)
