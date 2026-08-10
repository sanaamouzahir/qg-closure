"""Accumulate fDNS (filtered 256^2) velocity moments over the stationary
window, plus the masks / times / U(t) the local figures need.

Uses the STORED ubar, vbar from DNS_LES_s8_specg_jac32_dl15.npz -- the
shipped filtered product (L004), never recomputed here.

argv: i0 i1 [--member NAME]
      (frame range half-open; --member defaults to FPC-const so the
      original two-argument call is bit-identical to every prior FPC run.)

MEMBER-GENERALISED 2026-08-07 (L009: one implementation, not a copy per
geometry), to match accum_fine.py.  The member travels with the
accumulator so a cape chunk cannot be combined with an FPC one.

FRAME REGISTRATION, MEASURED (L008).  The two legs are indexed
independently -- accum_fine by frame number into DNS.npy, this file by
frame number into the filtered product -- and DNS.npy carries ONE MORE
frame than the filtered product on every member (445 vs 444 on FPC, 267
vs 266 on cape and the submarine).  Whether that extra frame is leading
or trailing decides whether frame i of one leg is frame i of the other,
and only the frame COUNT was ever asserted, so a one-frame offset would
pair a fine frame with a coarse frame at a different physical time and
nothing would catch it.  This file therefore MEASURES the registration:
it box-averages the fine omega of frame i0 onto the coarse mesh and
correlates it against the stored omega_bar at offsets -1, 0, +1, on the
raw field and on its Laplacian (which weights the small scales, where
adjacent frames differ most).  The two arrays come from genuinely
different producers -- DNS.npy against the shipped filtered product --
so this is an independent check, not f(x) == f(x).  The box average is
NOT the specg filter and is not meant to be: it only has to rank three
offsets, and combine.py asserts the argmax is 0.

INSTANTANEOUS U(t) -- THE `ACC_STAR` ACCUMULATOR (added 2026-08-08 for
the modulated-inflow members), matching accum_fine.py's `DATA_STAR`.
CONVENTIONS 3 non-dimensionalises with U(t); the stored ubar is the
filtered TOTAL velocity, so the starred coarse leg is ubar_j/U_snap[j]
and reaches 1 in the free stream frame by frame.  `ACC` (dimensional) is
unchanged.  `UMEAN` now also reports the min/max over THE WINDOW, not
only over the whole record: the whole-record spread is what combine.py
used to gate on, and on a member whose inflow only varies outside the
averaging window that would refuse a perfectly valid scalar-U leg.
"""
import sys
import base64
import numpy as np

_ENS = ('/gdata/projects/ml_scope/Closure_modeling/QG-closure/'
        'qg-simple-package-stable/src/qg/outputs/'
        'SGS_closure_ensemble_noreflection/')

_a = sys.argv[1:]
i0, i1 = int(_a[0]), int(_a[1])
_member = 'FPC-const'
_i = 2
while _i < len(_a):
    if _a[_i] == '--member':
        _member = _a[_i + 1]; _i += 2
    else:
        raise SystemExit('unknown argument %r' % (_a[_i],))
BASE = _ENS + _member + '/'

z = np.load(BASE + 'DNS_LES_s8_specg_jac32_dl15.npz', allow_pickle=True)
u = np.asarray(z['ubar'][0][i0:i1], dtype=np.float64)
v = np.asarray(z['vbar'][0][i0:i1], dtype=np.float64)
t = np.asarray(z['times'], dtype=np.float64)
U = np.asarray(z['U_snap'], dtype=np.float64)
co = np.asarray(z['chi_obs_bar'][0], dtype=np.float64)
cs = np.asarray(z['chi_sponge_bar'][0], dtype=np.float64)

n = u.shape[0]
assert n == i1 - i0, (
    '%s: asked for frames [%d, %d) but the filtered product only yielded '
    '%d -- the window runs past the end of the record' % (_member, i0, i1, n))
assert np.isfinite(u).all() and np.isfinite(v).all(), (
    '%s: the filtered product carries non-finite ubar/vbar in frames '
    '[%d, %d) (L018)' % (_member, i0, i1))
acc = np.stack([u.sum(0), (u * u).sum(0), v.sum(0), (v * v).sum(0),
                (u * v).sum(0)]).astype(np.float64)
# ---- the same moments on the per-frame non-dimensional field ------------
_Uw = U[i0:i1]
assert np.isfinite(_Uw).all() and (_Uw > 0).all(), (
    '%s: non-finite or non-positive U_snap in [%d, %d)' % (_member, i0, i1))
_us = u / _Uw[:, None, None]
_vs = v / _Uw[:, None, None]
acc_star = np.stack([_us.sum(0), (_us * _us).sum(0), _vs.sum(0),
                     (_vs * _vs).sum(0), (_us * _vs).sum(0)]).astype(
    np.float64)
del _us, _vs

# ---- frame registration against the fine record (see the docstring) -------
_ob = np.asarray(z['omega_bar'][0], dtype=np.float64)
_Nc = _ob.shape[-1]
_mm = np.lib.format.open_memmap(BASE + 'DNS.npy', mode='r')
_s = _mm.shape[-1] // _Nc
_fine = np.asarray(_mm[0, i0, 0], dtype=np.float64)
_box = _fine.reshape(_Nc, _s, _Nc, _s).mean(axis=(1, 3))


def _lap(a):
    return (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1)
            + np.roll(a, -1, 1) - 4.0 * a)


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float('nan')


_offs, _c_raw, _c_lap = [], [], []
for _o in (-1, 0, 1):
    j = i0 + _o
    if not (0 <= j < _ob.shape[0]):
        continue
    _offs.append(_o)
    _c_raw.append(_corr(_box, _ob[j]))
    _c_lap.append(_corr(_lap(_box), _lap(_ob[j])))


def emit(tag, a):
    sys.stdout.write('%s %s %s %s\n' % (
        tag, a.dtype.str, ','.join(str(s) for s in a.shape),
        base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()))


sys.stdout.write('NFRAMES %d\n' % n)
sys.stdout.write('MEMBER %s\n' % _member)
sys.stdout.write('FRAME_RANGE %d %d\n' % (i0, i1))
sys.stdout.write('NTOTAL %d %d\n' % (t.shape[0], _mm.shape[1]))
sys.stdout.write('ALIGN_OFFSETS ' + ','.join(str(o) for o in _offs) + '\n')
sys.stdout.write('ALIGN_CORR ' + ','.join('%.9f' % c for c in _c_raw) + '\n')
sys.stdout.write('ALIGN_CORR_LAP ' + ','.join('%.9f' % c for c in _c_lap)
                 + '\n')
sys.stdout.write('WINDOW %.6f %.6f\n' % (t[i0], t[i1 - 1]))
sys.stdout.write('UMEAN %.10f %.10f %.10f\n' % (U[i0:i1].mean(), U.min(), U.max()))
sys.stdout.write('UWINDOW %.10f %.10f %.10f\n'
                 % (U[i0:i1].mean(), U[i0:i1].min(), U[i0:i1].max()))
sys.stdout.write('UROT_MEAN %.6e %.6e\n' % (u.mean(), v.mean()))
emit('ACC', acc)
emit('ACC_STAR', acc_star)
emit('USNAP_WINDOW', U[i0:i1])
emit('CHI_OBS', co)
emit('CHI_SPG', cs)
emit('TIMES', t)
