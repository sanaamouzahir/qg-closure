"""Combine the chunked cluster accumulators into one staged npz.

DNS  (fine 2048^2)  : station-column moments of the ROTATIONAL u,v stored in
                      DNS.npy channels 2,3 (identity verified against the
                      spectral inversion of channel 0, recomputed per chunk
                      and emitted as CHAN_RESIDUAL).
fDNS (coarse 256^2) : full-field moments of the shipped ubar, vbar.

THE FREE-STREAM TRAP.  The two products do NOT share a velocity convention:
DNS.npy's u has domain mean ~1e-16 (ROTATIONAL, mean-free) while the fDNS
product's ubar has domain mean exactly 2.000000 = U (TOTAL).  Everything is
converted HERE to the TOTAL convention that the shipped fDNS product already
uses, exactly:
    <u_tot>   = <u_rot> + U
    <u_tot^2> = <u_rot^2> + 2 U <u_rot> + U^2
    <u_tot v> = <u_rot v> + U <v>
so the two legs are on one convention before any figure sees them, and
u* = u/U reaches 1 in the free stream on both.

MEMBER-GENERALISED 2026-08-07 (L009).  Usage:

    python combine.py --member FPC-const \\
        --fine fine_a.txt fine_b.txt fine_c.txt --coarse coarse.txt
    python combine.py --member FPCape-const \\
        --fine fine_cape.txt --coarse coarse_cape.txt

STATIONS ARE PER-MEMBER and are READ FROM THE CHUNKS, never assumed: FPC's
set runs to x/D = +8 / -5, and x/D = 8 on cape is x = 26.2 against
L = 25.13, i.e. it would wrap through the periodic seam and sample the
INLET.  Every chunk carries MEMBER / STATIONS_XD / VALID_XD_EXTENT and they
are asserted here, so chunks of two geometries can never be summed.

LEGACY FPC CHUNKS.  The three FPC fine chunks and the FPC coarse chunk were
staged before accum_*.py emitted MEMBER / STATIONS_XD / ALIGN_*.  Their
absence is tolerated ONLY for FPC-const, is recorded verbatim in `checks`
as a gap rather than papered over, and is never assumed to be equivalent to
a check that ran (L014: a check the pipeline did not perform is not a
check).

MODULATED INFLOW -- THE STAR PATH (2026-08-08).  The scalar-U conversion
above is only valid where U(t) is a constant, and this file used to REFUSE
anything else.  FPC-telS-A's telegraph inflow runs U = 1.1282..2.8718
inside the averaging window, so the accumulators now arrive in two
versions and the choice is MEASURED, not configured:

  * U spread over the window < 1e-3 -> the DIMENSIONAL accumulators, the
    legacy arithmetic above, `U` = the member's mean inlet speed.  This
    reproduces every delivered FPC / cape / submarine figure byte for
    byte, which is why it is kept.
  * otherwise -> the STAR accumulators (accum_fine `DATA_STAR`,
    accum_coarse `ACC_STAR`), which are the same moments taken frame by
    frame on u_j/U_j.  `U` is then written as EXACTLY 1.0 because the
    stored moments are already non-dimensional, so the one division
    downstream (`fr_dns`) must not divide a second time (L002).

The two are not alternatives to choose between: where a constant U makes
them equivalent that equivalence is ASSERTED here to machine precision,
so the legacy path is a proven special case of the general one rather
than a second implementation.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

SP = Path(__file__).resolve().parent
OUT = Path(r'C:\Users\mouza\Downloads\Plots_mean_statistics')

L = 25.132741228718345
# Solver dt per member, from PATHS.md's timing table (which derives it from
# each member's own DATASET_MANIFEST).  Carried into the npz as provenance
# only -- nothing downstream divides by it -- so unlike D it is not a
# figure-bearing constant.
DT = {'FPC-const': 2.5e-4, 'FPCape-const': 1.25e-4,
      'FPSub-sail_3900': 1.25e-4, 'FPC-telS-A': 1.25e-4}
# Relative spread of U(t) over the averaging window above which a scalar-U
# rotational->total conversion is not a valid operation and the star path
# is taken instead.  It is a NUMERICAL-EQUALITY threshold, not a physical
# one: below it the two paths agree to float noise (asserted), above it
# they are different quantities.
U_SPREAD_TOL = 1e-3
# Where each member's staged product lands.  FPC-const keeps the original
# unsuffixed name because that file is already shipped and its figures are
# already delivered; every later member is suffixed.  fr_dns.SOURCE mirrors
# this table exactly.
STEM = {'FPC-const': 'mean_statistics_source.npz'}


def _fields(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        p = line.split(' ')
        out[p[0]] = p[1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', default='FPC-const')
    ap.add_argument('--fine', nargs='+',
                    default=['fine_a.txt', 'fine_b.txt', 'fine_c.txt'])
    ap.add_argument('--coarse', default='coarse.txt')
    a = ap.parse_args()
    member = a.member
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- fine (DNS) ------------------------------------------------------
    acc_f, acc_fs, n_f, cols, ST = None, None, 0, None, None
    _f_last = None
    _frame_lo = _frame_hi = None
    _xd_extent = None
    for tag in a.fine:
        f = _fields(SP / tag)
        # MEMBER first: a chunk that does not say which body it came from is
        # one member-mixing bug away from a wrong figure (L020).
        if 'MEMBER' in f:
            assert f['MEMBER'][0] == member, (
                'fine chunk %r carries MEMBER %s but this run is combining '
                '%s' % (tag, f['MEMBER'][0], member))
        else:
            assert member == 'FPC-const', (
                'fine chunk %r carries no MEMBER line, so it predates the '
                '2026-08-07 generalisation and can only be an FPC-const '
                'chunk; refusing to combine it as %s' % (tag, member))
        _st_this = ([float(s) for s in f['STATIONS_XD'][0].split(',')]
                    if 'STATIONS_XD' in f else None)
        if ST is not None and _st_this is not None and _st_this != ST:
            raise AssertionError(
                'fine chunk %r sampled stations x/D %s but earlier chunks '
                'sampled %s' % (tag, _st_this, ST))
        if _st_this is not None:
            ST = _st_this
        if 'VALID_XD_EXTENT' in f:
            e = [float(v) for v in f['VALID_XD_EXTENT']]
            assert _xd_extent is None or e == _xd_extent, (
                'fine chunk %r reports valid x/D extent %s against %s'
                % (tag, e, _xd_extent))
            _xd_extent = e
        n_f += int(f['NFRAMES'][0])
        _cols_this = np.array([int(c) for c in f['COLS'][0].split(',')])
        # Every chunk must have sampled the SAME station columns: they are
        # derived per chunk from the member geometry, so a chunk staged
        # before the 2026-08-07 D fix and one staged after would silently be
        # SUMMED TOGETHER into one accumulator at different x.
        if cols is not None and not np.array_equal(cols, _cols_this):
            raise AssertionError(
                'fine chunk %r sampled columns %s but earlier chunks sampled '
                '%s: these were staged with different geometry and must not '
                'be summed. Re-run accum_fine.py for every chunk.'
                % (tag, _cols_this, cols))
        cols = _cols_this
        arr = np.frombuffer(base64.b64decode(f['DATA'][0]), dtype='<f8')
        assert arr.size % (5 * 2048) == 0, 'fine chunk %r is truncated' % tag
        a_ = arr.reshape(5, len(cols), 2048)
        acc_f = a_.copy() if acc_f is None else acc_f + a_
        if 'DATA_STAR' in f:
            s_ = np.frombuffer(base64.b64decode(f['DATA_STAR'][0]),
                               dtype='<f8').reshape(5, len(cols), 2048)
            acc_fs = s_.copy() if acc_fs is None else acc_fs + s_
        elif acc_fs is not None:
            raise AssertionError(
                'fine chunk %r carries no DATA_STAR while an earlier chunk '
                'did: the chunks were staged by two different versions of '
                'accum_fine.py and must not be summed' % tag)
        _f_last = f
        if 'FRAME_RANGE' in f:
            lo, hi = (int(v) for v in f['FRAME_RANGE'])
            _frame_lo = lo if _frame_lo is None else min(_frame_lo, lo)
            _frame_hi = hi if _frame_hi is None else max(_frame_hi, hi)
    if ST is None:
        # legacy FPC chunk: the stations are recoverable from the columns
        # only with the geometry, which the GEOM line carries
        assert member == 'FPC-const'
        ST = [-5.0, 1.06, 1.54, 2.02, 3.0, 5.0, 8.0]
    assert len(ST) == len(cols), (ST, cols)
    acc_f /= n_f                               # (5, nstation, 2048) rotational
    if acc_fs is not None:
        acc_fs /= n_f

    # ---- coarse (fDNS) ---------------------------------------------------
    fc = _fields(SP / a.coarse)
    if 'MEMBER' in fc:
        assert fc['MEMBER'][0] == member, (
            'coarse chunk carries MEMBER %s but this run is combining %s'
            % (fc['MEMBER'][0], member))
    else:
        assert member == 'FPC-const', (
            'coarse chunk %r carries no MEMBER line, so it predates the '
            '2026-08-07 generalisation and can only be FPC-const'
            % (a.coarse,))
    n_c = int(fc['NFRAMES'][0])
    window = [float(v) for v in fc['WINDOW']]
    u_mean_tab = float(fc['UMEAN'][0])
    rot_mean = [float(v) for v in fc['UROT_MEAN']]

    def _arr(tag):
        dt, shp, b = fc[tag]
        return np.frombuffer(base64.b64decode(b),
                             dtype=np.dtype(dt)).reshape(
            [int(s) for s in shp.split(',')]).copy()

    acc_c = _arr('ACC') / n_c                 # (5, 256, 256) TOTAL
    acc_cs = _arr('ACC_STAR') / n_c if 'ACC_STAR' in fc else None
    chi_obs = _arr('CHI_OBS')
    chi_spg = _arr('CHI_SPG')
    times = _arr('TIMES')
    assert n_f == n_c, (
        'the fine leg averaged %d frames and the coarse leg %d: the two legs '
        'are not the same window' % (n_f, n_c))

    # ---- GEOMETRY AND U, FROM THE RUN (CONVENTIONS section 3, L011) ------
    # Same formulas as ml_closure/nr_common.valid_mask_from_chi, so this
    # product and the a-priori bundle land on ONE D instead of two.  D is
    # NEVER read from DATASET_MANIFEST.md: cape's says 1.0 and 1.256637
    # against the coarse-chi 2.6471, a 7.01x error on anything quadratic.
    _Nc = chi_obs.shape[-1]
    _dxc = L / _Nc
    _ob = chi_obs > 0.5
    _yy, _xx = np.mgrid[0:chi_obs.shape[0], 0:_Nc]
    X_C = float(_xx[_ob].mean()) * _dxc
    Y_C = float(_yy[_ob].mean()) * _dxc
    D = 2.0 * np.sqrt(_ob.sum() * _dxc * _dxc / np.pi)
    U_inlet = u_mean_tab               # the member's own mean inlet speed
    # The spread that decides the path is the one over THE AVERAGING
    # WINDOW.  UMEAN's min/max are over the WHOLE record and would refuse a
    # member whose inflow only moves outside the window; UWINDOW is the
    # window's own and is preferred where the staging emitted it.
    if 'UWINDOW' in fc:
        _U_lo, _U_hi = float(fc['UWINDOW'][1]), float(fc['UWINDOW'][2])
        _spread_src = 'window'
    else:
        _U_lo, _U_hi = float(fc['UMEAN'][1]), float(fc['UMEAN'][2])
        _spread_src = 'whole record (UWINDOW absent from this staging run)'
    _U_spread = (_U_hi - _U_lo) / max(abs(U_inlet), 1e-30)
    star = _U_spread >= U_SPREAD_TOL
    if star:
        assert acc_fs is not None and acc_cs is not None, (
            'inlet speed varies by %.2f%% over the %s (U in [%.6g, %.6g]) so '
            'a scalar-U rotational->total conversion is not valid, but the '
            'chunks carry no DATA_STAR / ACC_STAR. Re-stage with the '
            'U(t)-aware accum_fine.py / accum_coarse.py.'
            % (100 * _U_spread, _spread_src, _U_lo, _U_hi))
    print('[combine] %s GEOMETRY from chi_obs: D = %.6f (nominal L/20 = '
          '%.6f), x_c = %.6f, y_c = %.6f; inlet U mean %.6f, %s U in '
          '[%.6f, %.6f] (spread %.3g) -> %s path'
          % (member, D, L / 20, X_C, Y_C, U_inlet, _spread_src, _U_lo, _U_hi,
             _U_spread, 'STAR (instantaneous U(t))' if star else 'scalar-U'))

    # WHERE U IS CONSTANT THE TWO PATHS ARE THE SAME NUMBER, and that is
    # asserted rather than assumed: two genuinely different arithmetic
    # routes (divide each frame, versus divide the sum) to one quantity
    # (L008).  It is the evidence that the star path is general and the
    # legacy path its special case, not a second implementation.
    star_check = 'chunks carry no star accumulator'
    if acc_fs is not None and acc_cs is not None and not star:
        _sc = np.array([1.0 / U_inlet, 1.0 / U_inlet ** 2, 1.0 / U_inlet,
                        1.0 / U_inlet ** 2, 1.0 / U_inlet ** 2])[:, None, None]
        _w = 0.0
        for _a, _b in ((acc_fs, acc_f * _sc), (acc_cs, acc_c * _sc)):
            _w = max(_w, float(np.abs(_a - _b).max()
                               / max(float(np.abs(_b).max()), 1e-300)))
        star_check = ('U constant %.6f -- star vs rescaled dimensional: '
                      'max rel %.2e' % (U_inlet, _w))
        assert _w < 1e-12, star_check
    elif star:
        star_check = ('U varies %.6f..%.6f over the %s -- the two are '
                      'different quantities by construction; the STAR path '
                      'is used' % (_U_lo, _U_hi, _spread_src))
    print('[combine] ' + star_check)

    # ---- rotational -> total, on the fine leg only -----------------------
    # On the star path the accumulated fine leg is already u_rot/U(t), so
    # the free stream to add is exactly 1 -- the SAME formula with U -> 1.
    if star:
        acc_f, acc_c, U = acc_fs, acc_cs, 1.0
    else:
        U = U_inlet
    su, su2, sv, sv2, suv = acc_f
    su2 = su2 + 2.0 * U * su + U ** 2
    suv = suv + U * sv
    su = su + U
    acc_f = np.stack([su, su2, sv, sv2, suv])

    # consistency: both legs must now sit at the same free stream
    cs = {'member': member,
          'fine_u_mean_after': float(acc_f[0].mean()),
          'coarse_u_mean': float(acc_c[0].mean()),
          'coarse_ubar_domain_mean': rot_mean[0],
          'coarse_vbar_domain_mean': rot_mean[1],
          'D_from_chi_obs': float(D),
          'D_nominal_L_over_20': float(L / 20.0),
          'U_from_inlet_table': float(U_inlet),
          'U_divisor_used_downstream': float(U),
          'nondim_path': 'star (instantaneous U(t))' if star else 'scalar U',
          'U_window_min': float(_U_lo), 'U_window_max': float(_U_hi),
          'U_window_spread_rel': float(_U_spread),
          'U_spread_source': _spread_src,
          'star_vs_scalar_check': star_check,
          'stations_xD': list(ST)}

    # The fine leg's domain-mean u is the evidence for the ROTATIONAL claim
    # this whole file rests on; accum_fine MEASURES it rather than the
    # literal combine.py used to carry (L011/L014).
    for key, tag in (('UROT_DOMAIN_MEAN', 'fine_u_rot_domain_mean'),
                     ('CHAN_RESIDUAL', 'fine_channel2_vs_spectral_u')):
        cs[tag] = (float(_f_last[key][0]) if key in _f_last
                   else 'NOT MEASURED BY THIS STAGING RUN')

    # STATION REGISTRATION.  `cols` was computed by accum_fine from ITS D.
    # If that D was the nominal L/20 the fine station columns are
    # misregistered against the coarse ones and no amount of work here
    # recovers it: the moments were accumulated on the wrong columns.
    if 'GEOM' in _f_last:
        _xf, _yf, _Df = (float(v) for v in _f_last['GEOM'])
        cs['fine_staging_D'] = _Df
        assert abs(_Df - D) < 1e-9 * max(D, 1.0), (
            'the fine leg was accumulated with D = %.9f but this run\'s '
            'chi_obs gives D = %.9f; the station columns are misregistered '
            'by up to %.1f fine cells. Re-run accum_fine.py.'
            % (_Df, D, abs(_Df / D - 1) * 8.0 * D / (L / 2048)))
        assert abs(_xf - X_C) < 1e-9 * max(X_C, 1.0), (_xf, X_C)
    else:
        cs['fine_staging_D'] = ('NOT RECORDED -- this chunk predates the '
                                '2026-08-07 D fix and was almost certainly '
                                'accumulated on the NOMINAL L/20; its station '
                                'columns do not register against the coarse '
                                'leg')
        print('[combine] WARNING: ' + cs['fine_staging_D'])

    # STATION VALIDITY.  Each station must sit inside this member's own
    # valid x/D extent -- accum_fine asserts it at accumulation time and
    # ships the extent; it is re-checked here against the extent recomputed
    # from the coarse masks that travelled with the coarse leg, which is an
    # independent producer (L008).
    valid = (chi_obs <= 0.5) & (chi_spg <= 1e-2)
    _vc = np.where(valid.any(axis=0))[0]
    _xlo = ((_vc.min() + 0.5) * _dxc - X_C) / D
    _xhi = ((_vc.max() + 0.5) * _dxc - X_C) / D
    cs['valid_xD_extent_from_coarse_masks'] = [float(_xlo), float(_xhi)]
    if _xd_extent is not None:
        cs['valid_xD_extent_from_fine_staging'] = _xd_extent
        assert (abs(_xd_extent[0] - _xlo) < 1e-6
                and abs(_xd_extent[1] - _xhi) < 1e-6), (
            'the fine staging measured a valid x/D extent of %s while the '
            'coarse masks give [%.6f, %.6f]: the two legs are not looking at '
            'the same geometry' % (_xd_extent, _xlo, _xhi))
    else:
        cs['valid_xD_extent_from_fine_staging'] = 'NOT RECORDED'
    for s in ST:
        assert _xlo <= s <= _xhi, (
            'station x/D = %g is outside %s\'s valid extent [%.2f, %.2f]'
            % (s, member, _xlo, _xhi))

    # TIME BASE.  The two legs are indexed independently and only the COUNT
    # was ever asserted; a frame offset would pair a fine frame with a
    # coarse frame at a different physical time.
    if _frame_lo is not None:
        cs['fine_frame_range'] = [_frame_lo, _frame_hi]
        if 'FRAME_RANGE' in fc:
            c0, c1 = (int(v) for v in fc['FRAME_RANGE'])
            cs['coarse_frame_range'] = [c0, c1]
            assert (_frame_lo, _frame_hi) == (c0, c1), (
                'fine leg covers frames [%d, %d) but the coarse leg covers '
                '[%d, %d): every profile would pair different physical times'
                % (_frame_lo, _frame_hi, c0, c1))
        else:
            cs['coarse_frame_range'] = 'NOT RECORDED BY THIS STAGING RUN'
    else:
        cs['fine_frame_range'] = 'NOT RECORDED BY THIS STAGING RUN'

    # FRAME REGISTRATION.  DNS.npy carries one more frame than the filtered
    # product on every member, so "frame i is frame i" is a claim, not an
    # identity.  accum_coarse measures it by correlating the box-averaged
    # fine omega against the stored omega_bar at offsets -1/0/+1.
    if 'ALIGN_CORR' in fc:
        offs = [int(o) for o in fc['ALIGN_OFFSETS'][0].split(',')]
        cr = [float(c) for c in fc['ALIGN_CORR'][0].split(',')]
        cl = [float(c) for c in fc['ALIGN_CORR_LAP'][0].split(',')]
        cs['frame_align_offsets'] = offs
        cs['frame_align_corr'] = cr
        cs['frame_align_corr_lap'] = cl
        for nm, c in (('raw', cr), ('laplacian', cl)):
            assert offs[int(np.argmax(c))] == 0, (
                'the %s correlation between the fine record and the stored '
                'filtered product peaks at frame offset %d, not 0: the two '
                'legs are one frame apart (offsets %s, corr %s)'
                % (nm, offs[int(np.argmax(c))], offs, c))
        cs['n_frames_total'] = ([int(v) for v in fc['NTOTAL']]
                                if 'NTOTAL' in fc else 'NOT RECORDED')
    else:
        cs['frame_align_corr'] = 'NOT MEASURED BY THIS STAGING RUN'

    out_name = STEM.get(member, 'mean_statistics_source_%s.npz' % member)
    np.savez_compressed(
        OUT / out_name,
        fine=acc_f, fine_cols=cols, coarse=acc_c, stations=np.array(ST),
        chi_obs=chi_obs, chi_sponge=chi_spg, valid=valid, times=times,
        window=np.array(window), n_frames=np.array([n_f]),
        geom=np.array([X_C, Y_C, L / 256.0, L / 256.0, D]),
        dx_fine=np.array([L / 2048.0]), U=np.array([U]),
        U_inlet_mean=np.array([U_inlet]),
        U_window_minmax=np.array([_U_lo, _U_hi]),
        nondim_star=np.array([bool(star)]), L_dom=np.array([L]),
        dt_solver=np.array([DT[member]]),
        member=np.array([member]),
        valid_xd_extent=np.array([_xlo, _xhi]),
        checks=np.array([json.dumps(cs)]))
    print(json.dumps(cs, indent=1))
    print('wrote', OUT / out_name)
    print('frames', n_f, 'window t =', window, 'U =', u_mean_tab)

    # ---- free-stream trap check, reported explicitly ---------------------
    yf = (np.arange(2048) + 0.5) * (L / 2048.0)
    yoDf = (yf - Y_C) / D
    yc_ = (np.arange(256) + 0.5) * (L / 256.0)
    yoDc = (yc_ - Y_C) / D
    # the free-stream band is |y - y_c|/D in [5, 8] on FPC, which is off the
    # grid for cape (its body sits at y_c = 1.40, so the domain only reaches
    # y/D = 8.9 on one side).  Take the widest band the member's own valid
    # columns actually support instead of a literal that silently empties.
    lo_b = min(5.0, 0.6 * float(np.abs(yoDc).max()))
    hi_b = float(np.abs(yoDc).max())
    for j, s in enumerate(ST):
        band = (np.abs(yoDf) >= lo_b) & (np.abs(yoDf) <= hi_b)
        ixc = int(round((X_C + s * D) / (L / 256.0) - 0.5)) % 256
        bandc = ((np.abs(yoDc) >= lo_b) & (np.abs(yoDc) <= hi_b)
                 & valid[:, ixc])
        if not band.any() or not bandc.any():
            continue
        print('x/D=%5.2f  <u>/U free stream (|y-y_c|/D in [%.2f,%.2f]): '
              'DNS %.4f   fDNS %.4f'
              % (s, lo_b, hi_b, acc_f[0][j][band].mean() / U,
                 acc_c[0][:, ixc][bandc].mean() / U))


if __name__ == '__main__':
    main()
