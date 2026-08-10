"""Accumulate DNS (fine 2048^2) velocity moments on station columns.

Read-only: memmaps DNS.npy (1,445,4,2048,2048) float64, channels
(omega, psi, u, v) -- channel identity verified against the spectral
inversion of channel 0, RECOMPUTED per chunk and emitted as
CHAN_RESIDUAL rather than asserted here as a number someone once ran
(L014). Measured 2.7e-15 on frame 166, 2026-08-07; this docstring
previously claimed 2.0e-8, which was wrong by seven orders (in the safe
direction, but it was still a typed-in number nobody could check).
Writes NOTHING on the cluster; the chunk accumulator goes to stdout as
base64 and is combined on the local station.

argv: i0 i1 [--member NAME] [--stations a,b,c] [--assert-d VALUE]
      (frame range half-open, indices into times[]; --member defaults to
      FPC-const and --stations to the FPC set, so the original two-argument
      call is bit-identical to every prior FPC run.)

MEMBER-GENERALISED 2026-08-07 (L009: one implementation, not a copy per
geometry).  STATIONS ARE PER-MEMBER AND MUST BE: they are given in x/D and
converted with that member's OWN (x_c, D), but the FPC set runs to x/D = 8
and -5, and neither fits the other two geometries --

    member            x_c      D        valid x/D extent
    FPC-const        12.5501  1.2484    -9.15 ..  9.65
    FPCape-const      5.0250  2.6471    -1.47 ..  6.84
    FPSub-sail_3900   7.4361  3.9197    -1.61 ..  4.00

so on cape x/D = 8 lies outside the domain entirely (x = 26.2 > L = 25.13,
it would WRAP through the periodic seam and silently sample the inlet), and
on the submarine even x/D = 5 is past the outlet sponge.  Reusing FPC's
absolute column indices (514, 1130, 1179, 1228, 1327, 1531, 1836) would be
worse still: they encode FPC's x_c and D and mean nothing on a body of a
different size in a different place.

--assert-d exists because the cape manifest carries D = 1.0 and 1.256637
while the coarse chi_obs gives 2.6471; anything quadratic in D read from
that manifest is wrong by up to 7.01x.  The assert makes a manifest read
impossible to do by accident.

INSTANTANEOUS U(t) -- THE `DATA_STAR` ACCUMULATOR (added 2026-08-08 for
the modulated-inflow members).  CONVENTIONS 3 non-dimensionalises with
U(t), not with a mean.  On a constant-inflow member the two are the same
arithmetic; on FPC-telS-A the telegraph inflow runs U = 1.1282..2.8718
and a mean-U rescale of a DIMENSIONAL time average is a different
quantity, which is why combine.py refuses one.  This file therefore emits
a SECOND accumulator built from u_j/U_j and v_j/U_j, with U_j the stored
product's own `U_snap[j]` at the same frame index (registration measured
at offset 0 by accum_coarse.py).  DATA (dimensional) is unchanged, so
every existing consumer and every delivered figure is untouched.

FINITENESS GATE (L018).  PATHS.md defect D2: the raw DNS.npy of the
failed members carries NaN frames past the last clean one while the
refiltered product is truncated, and anything globbing raw frames ingests
them silently.  Every frame's read columns are checked here and the job
ABORTS naming the frame index rather than accumulating a NaN.
"""
import sys
import base64
import numpy as np

_ENS = ('/gdata/projects/ml_scope/Closure_modeling/QG-closure/'
        'qg-simple-package-stable/src/qg/outputs/'
        'SGS_closure_ensemble_noreflection/')

_a = sys.argv[1:]
i0, i1 = int(_a[0]), int(_a[1])
_member, _st_arg, _assert_d = 'FPC-const', None, None
_i = 2
while _i < len(_a):
    if _a[_i] == '--member':
        _member = _a[_i + 1]; _i += 2
    elif _a[_i] == '--stations':
        _st_arg = _a[_i + 1]; _i += 2
    elif _a[_i] == '--assert-d':
        _assert_d = float(_a[_i + 1]); _i += 2
    else:
        raise SystemExit(f'unknown argument {_a[_i]!r}')
BASE = _ENS + _member + '/'

L = 25.132741228718345
# GEOMETRY FROM THE COARSE chi_obs, NOT THE NOMINAL L/20 (CONVENTIONS
# section 3; fixed 2026-08-07 in the convention sweep). This used to be
#     D = 1.256637061435918 ; x_c = 12.566370614359172
# i.e. the nominal diameter, 0.66% above the coarse-chi value 1.2484 that
# every other product in this campaign uses. It sets `cols`, so the error
# was a STATION MISREGISTRATION: 5.4 fine cells (0.67 coarse cells) at
# x/D = 8. Same formula as ml_closure/nr_common.valid_mask_from_chi.
# chi_obs_bar comes from the SHIPPED filtered product -- the SAME array
# accum_coarse.py reads, so the two legs derive D from one source and
# cannot drift apart. (There is no fine_chi_obs.npz in this member dir;
# PATHS.md lists one, which is stale -- verified 2026-08-07.)
_chi = np.load(BASE + 'DNS_LES_s8_specg_jac32_dl15.npz', allow_pickle=True)
_co = np.asarray(_chi['chi_obs_bar'][0], dtype=np.float64)
_Nc = _co.shape[-1]
_dxc = L / _Nc
_ob = _co > 0.5
_yy, _xx = np.mgrid[0:_co.shape[0], 0:_Nc]
x_c = float(_xx[_ob].mean()) * _dxc
y_c = float(_yy[_ob].mean()) * _dxc
D = 2.0 * np.sqrt(_ob.sum() * _dxc * _dxc / np.pi)
N = 2048
dx = L / N

# D ASSERT (cape manifest landmine): refuse to run if the geometry derived
# from chi_obs is not the geometry the caller expects.
if _assert_d is not None:
    assert abs(D - _assert_d) < 1e-3, (
        f'{_member}: D from coarse chi_obs is {D:.6f}, caller asserted '
        f'{_assert_d:.6f}. Refusing -- a D read from the DATASET_MANIFEST '
        f'(cape carries 1.0 and 1.256637) is a factor '
        f'{(D / _assert_d) ** 2:.2f} error on anything quadratic in D.')

ST = ([-5.0, 1.06, 1.54, 2.02, 3.0, 5.0, 8.0] if _st_arg is None
      else [float(s) for s in _st_arg.split(',')])

# Stations must lie inside THIS member's own valid-mask x-extent, with a
# margin, or the column silently samples the sponge -- or, past the domain
# edge, wraps through the periodic seam into the inlet.
_cs = np.squeeze(np.asarray(_chi['chi_sponge_bar'], dtype=np.float64))
_valid_c = (_co <= 0.5) & (_cs <= 1e-2)
_vc = np.where(_valid_c.any(axis=0))[0]
_xlo = ((_vc.min() + 0.5) * _dxc - x_c) / D
_xhi = ((_vc.max() + 0.5) * _dxc - x_c) / D
_MARGIN = 0.30                      # in D
for s in ST:
    assert _xlo + _MARGIN <= s <= _xhi - _MARGIN, (
        f'{_member}: station x/D = {s:g} is outside the member\'s valid '
        f'extent [{_xlo:.2f}, {_xhi:.2f}] with a {_MARGIN:g} D margin. '
        f'Pick stations from THIS geometry -- FPC\'s set runs to +8/-5 and '
        f'does not fit here.')

cols = np.array([int(round((x_c + s * D) / dx - 0.5)) % N for s in ST])
assert len(set(cols.tolist())) == len(cols), (
    f'{_member}: stations {ST} collapse onto duplicate fine columns '
    f'{cols.tolist()} -- they are closer together than one fine cell')

mm = np.lib.format.open_memmap(BASE + 'DNS.npy', mode='r')
# CHANNEL IDENTITY, MEASURED HERE (L011/L014): the claim that channels
# 2,3 are (u, v) used to live only in this docstring as a number someone
# had run once. It is now recomputed on the first frame of THIS chunk and
# emitted, so the assertion travels with the data it describes.
_om0 = np.asarray(mm[0, i0, 0], dtype=np.float64)
_k1 = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
_KX, _KY = np.meshgrid(_k1, _k1, indexing='xy')
_K2 = _KX ** 2 + _KY ** 2
_K2i = np.where(_K2 == 0, 1.0, _K2)
_ph = -np.fft.fft2(_om0) / _K2i
_ph[0, 0] = 0.0
_u_spec = np.real(np.fft.ifft2(-1j * _KY * _ph))
_chan_res = float(np.max(np.abs(_u_spec - np.asarray(mm[0, i0, 2],
                                                     dtype=np.float64))))

# MEASURED, not typed in: the domain mean of the fine u, which is the
# sole stated evidence for the whole rotational-vs-total conversion
# (combine.py used to record it as the LITERAL -2.5e-18; L011 says a
# check must be measured by the pipeline that reports it).
# Taken on the FIRST frame only, which is already resident for the
# channel check above: the claim is about the CONVENTION, not a time
# series, and reading every frame's full 2048^2 slice would multiply this
# job's I/O by ~290x against a 59.7 GB memmap for no extra information.
_urot_mean = float(np.asarray(mm[0, i0, 2], dtype=np.float64).mean())

# U(t) per frame, from the STORED product's own U_snap -- the same array
# accum_coarse.py reads, so the two legs cannot drift onto two inlet
# tables.  Frame i of DNS.npy is frame i of the product (registration
# measured at offset 0, accum_coarse ALIGN_CORR).
_Usnap = np.asarray(_chi['U_snap'], dtype=np.float64).ravel()
assert _Usnap.size >= i1, (
    f'{_member}: U_snap has {_Usnap.size} entries but frames run to {i1}')
assert np.isfinite(_Usnap[i0:i1]).all() and (_Usnap[i0:i1] > 0).all(), \
    f'{_member}: non-finite or non-positive U_snap in [{i0}, {i1})'

acc = np.zeros((5, len(cols), N), dtype=np.float64)
acc_s = np.zeros((5, len(cols), N), dtype=np.float64)
for i in range(i0, i1):
    u = np.asarray(mm[0, i, 2], dtype=np.float64)[:, cols]
    v = np.asarray(mm[0, i, 3], dtype=np.float64)[:, cols]
    # L018 / PATHS.md D2: never accumulate a NaN frame silently.
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise SystemExit(
            f'{_member}: DNS.npy frame {i} carries non-finite u/v on the '
            f'station columns. Refusing to accumulate (PATHS.md defect D2 -- '
            f'the raw record is NOT truncated at the last clean frame).')
    acc[0] += u.T
    acc[1] += (u * u).T
    acc[2] += v.T
    acc[3] += (v * v).T
    acc[4] += (u * v).T
    us, vs = u / _Usnap[i], v / _Usnap[i]
    acc_s[0] += us.T
    acc_s[1] += (us * us).T
    acc_s[2] += vs.T
    acc_s[3] += (vs * vs).T
    acc_s[4] += (us * vs).T
sys.stdout.write('NFRAMES %d\n' % (i1 - i0))
sys.stdout.write('USNAP %.17g %.17g %.17g\n'
                 % (_Usnap[i0:i1].min(), _Usnap[i0:i1].max(),
                    _Usnap[i0:i1].mean()))
# MEMBER and STATIONS travel with the accumulator: the column indices alone
# are ambiguous across geometries, and a chunk that does not say which body
# it came from is one member-mixing bug away from a wrong figure (L020 --
# provenance derives from the data, not from the filename it lands in).
sys.stdout.write('MEMBER %s\n' % _member)
sys.stdout.write('STATIONS_XD ' + ','.join('%g' % s for s in ST) + '\n')
sys.stdout.write('VALID_XD_EXTENT %.6f %.6f\n' % (_xlo, _xhi))
sys.stdout.write('COLS ' + ','.join(str(c) for c in cols) + '\n')
sys.stdout.write('GEOM %.17g %.17g %.17g\n' % (x_c, y_c, D))
sys.stdout.write('UROT_DOMAIN_MEAN %.17g\n' % _urot_mean)
sys.stdout.write('CHAN_RESIDUAL %.17g\n' % _chan_res)
sys.stdout.write('FRAME_RANGE %d %d\n' % (i0, i1))
sys.stdout.write('DATA ' + base64.b64encode(acc.tobytes()).decode() + '\n')
sys.stdout.write('DATA_STAR '
                 + base64.b64encode(acc_s.tobytes()).decode() + '\n')
