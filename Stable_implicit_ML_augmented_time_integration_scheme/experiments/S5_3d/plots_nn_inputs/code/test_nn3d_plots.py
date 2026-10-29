"""test_nn3d_plots.py -- laptop tests of the NN2 consistency checks of nn3d_plots.py (job 27206407 crash: the slab points
have rho v_y = rho v_z = 0 exactly, so the old check max|sd - stored| / sd was 0/0 = NaN).

  NN3D_SI_ROOT=<tree with ml3d/> python -B -m pytest -q test_nn3d_plots.py

The synthetic cases use the pipeline's own ml3d.g7.features (pass_channels, target), as plot_nn2 does; the last test
renders the fetched TGV sample record (sample_data/) end to end."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn3d_plots as P  # noqa: E402

SI = os.environ.get('NN3D_SI_ROOT', r'C:\Users\mouza\AppData\Local\Temp\g7p')
if not os.path.isdir(os.path.join(SI, 'ml3d', 'g7')):
    pytest.skip('no ml3d tree at NN3D_SI_ROOT=%s' % SI, allow_module_level=True)
P._si(SI)
from ml3d.g7 import features as F  # noqa: E402

N, GAM, H, DX = 8, 5.0 / 3.0, 1e-3, (1.0 / 8, 1.0 / 8, 1.0 / 8)


def _state(rng, zero_fields=()):
    u = np.zeros((5, N, N, N))
    u[0] = 1.0 + 0.1 * rng.random((N, N, N))
    u[1:4] = 0.05 * rng.standard_normal((3, N, N, N))
    u[4] = 0.6 / (GAM - 1.0) + 0.5 * np.sum(u[1:4] ** 2, axis=0) / u[0]
    for i in zero_fields:
        u[i] = 0.0
    u[4] = 0.6 / (GAM - 1.0) + 0.5 * np.sum(u[1:4] ** 2, axis=0) / u[0]
    return u


def _record(zero_fields=(), zero_cell=None, all_zero=False, seed=0):
    """a synthetic k = 1 NN2 record; zero_fields: fields identically 0 in d_k, u_k - u_n, u* - u_k (the slab's rho v_y,
    rho v_z); zero_cell: (field, i, j, l) set to 0 in d_k only; all_zero: d_k = 0 in every field"""
    rng = np.random.default_rng(seed)
    un = _state(rng, zero_fields)
    u = un + 1e-3 * rng.standard_normal(un.shape)
    dup = 1e-6 * rng.standard_normal(un.shape)
    dprev = 1e-6 * rng.standard_normal(un.shape)
    ustar = u + dup + 1e-8 * rng.standard_normal(un.shape)
    xN = dup + 1e-8 * rng.standard_normal(un.shape)
    for i in zero_fields:
        u[i], dup[i], dprev[i], ustar[i], xN[i] = un[i], 0.0, 0.0, un[i], 0.0
    if zero_cell is not None:
        dup[zero_cell] = 0.0
    if all_zero:
        dup[:] = 0.0
    r = dict(u=u, un=un, dup=dup, dup_prev=dprev, ustar=ustar, xN=xN, kappa=1e-3 * (1.0 + rng.random((N, N, N))))
    ax = (1, 2, 3)
    sc = dict(k=1, h=H, dx=list(DX), gamma=GAM, q_in=0.5, t_step=0.1,      # stored exactly as data.py:1022-1023
              sd_field=np.max(np.abs(dup), axis=ax).tolist(), su_field=np.max(np.abs(u - un), axis=ax).tolist())
    return r, sc


def _pieces(r, sc):
    ch, s = F.pass_channels(r['dup'], r['dup_prev'], r['u'], r['un'], r['kappa'], GAM, H, DX, None, rate=sc['q_in'],
                            xp=np)
    s = np.asarray(s)
    S = s[:, None, None, None]
    yP = F.target(r['ustar'], r['u'], r['dup'], s, xp=np)
    sd = np.max(np.abs(r['dup']), axis=(1, 2, 3))
    su = np.max(np.abs(r['u'] - r['un']), axis=(1, 2, 3))
    return sd, su, ch, yP, S


# ------------------------------------------------------------------------------------------------ rel_err_floor
def test_rel_err_floor_zero_and_nan():
    assert P.rel_err_floor([0.0, 2.0], [0.0, 2.0]) == 0.0
    assert P.rel_err_floor(np.zeros(3), np.zeros(3), per_field=False) == 0.0
    assert P.rel_err_floor([1e-300, 2.0], [0.0, 2.0]) > 1e7            # a stored 0 is NOT matched by a nonzero value
    assert P.rel_err_floor([1.0, 2.0 + 4e-16], [1.0, 2.0]) < 1e-12
    for a, b in (([np.nan, 1.0], [0.0, 1.0]), ([0.0, 1.0], [np.nan, 1.0]), ([np.inf], [1.0])):
        with pytest.raises(RuntimeError, match='non-finite'):
            P.rel_err_floor(a, b)
    with pytest.raises(RuntimeError, match='shape'):
        P.rel_err_floor([1.0, 2.0], [1.0])


def test_per_field_is_not_looser_than_norm_relative():
    # a 1e-9 relative error on the small field: per field it is seen; against the vector max it would hide at 1e-12
    a, b = np.array([1e-3 * (1 + 1e-9), 1e6]), np.array([1e-3, 1e6])
    assert P.rel_err_floor(a, b) > 1e-12
    assert P.rel_err_floor(a, b, per_field=False) < 1e-12


# ------------------------------------------------------------------------------------------------ nn2_checks
def test_zero_field_slab_like_passes_and_old_check_was_nan():
    r, sc = _record(zero_fields=(2, 3))
    sd, su, ch, yP, S = _pieces(r, sc)
    assert sd[2] == sd[3] == 0.0 and su[2] == su[3] == 0.0
    with np.errstate(invalid='ignore', divide='ignore'):                 # the job-27206407 formula: 0/0
        assert np.isnan(np.max(np.abs(sd - np.asarray(sc['sd_field'])) / sd))
    chk = P.nn2_checks(sd, su, sc, ch, r, yP, S)
    assert all(np.isfinite(v) for v in chk.values()), chk
    assert chk['sd_vs_stored'] == 0.0 and chk['su_vs_stored'] == 0.0


def test_single_zero_cell_passes():
    r, sc = _record(zero_cell=(1, 3, 4, 5))
    sd, su, ch, yP, S = _pieces(r, sc)
    assert np.all(sd > 0)
    chk = P.nn2_checks(sd, su, sc, ch, r, yP, S)
    assert chk['sd_vs_stored'] == 0.0 and chk['channel0_4_times_sd'] < 1e-12


def test_stored_mismatch_still_raises():
    r, sc = _record(zero_fields=(2, 3))
    sd, su, ch, yP, S = _pieces(r, sc)
    bad = dict(sc, sd_field=list(sc['sd_field']))
    bad['sd_field'][0] *= 1.0 + 1e-9                                     # a non-zero field off by 1e-9
    with pytest.raises(RuntimeError, match='sd_vs_stored'):
        P.nn2_checks(sd, su, bad, ch, r, yP, S)
    bad = dict(sc, su_field=list(sc['su_field']))
    bad['su_field'][2] = 1e-20                                            # stored nonzero where the field is 0
    with pytest.raises(RuntimeError, match='su_vs_stored'):
        P.nn2_checks(sd, su, bad, ch, r, yP, S)
    bad = dict(sc, sd_field=list(sc['sd_field']))
    bad['sd_field'][3] = float('nan')                                     # a NaN in the stored artifact
    with pytest.raises(RuntimeError, match='non-finite'):
        P.nn2_checks(sd, su, bad, ch, r, yP, S)


def _write(tmp_path, r, sc):
    p = os.path.join(str(tmp_path), 'r_0.npz')
    np.savez(p, _scalars=np.array(json.dumps(sc)), **r)
    m = os.path.join(str(tmp_path), 'meta.json')
    with open(m, 'w') as fh:
        json.dump(dict(dt=H, Nt=10), fh)
    return p, m


def test_all_zero_record_is_skipped(tmp_path):
    r, sc = _record(all_zero=True)
    p, m = _write(tmp_path, r, sc)
    with pytest.raises(P.SkipRecord, match='identically zero'):
        P.plot_nn2(SI, p, m, 'SLABp_unused', 'train', os.path.join(str(tmp_path), 'png'))
    assert not os.path.exists(os.path.join(str(tmp_path), 'png'))     # nothing drawn


def test_all_zero_fields_but_stored_nonzero_raises(tmp_path):
    """recomputed d_k all-zero while the stored scale is not (corrupted fields): no skip, the check fails loudly"""
    r, sc = _record(all_zero=True)
    sc = dict(sc, sd_field=[1e-6] * 5)
    p, m = _write(tmp_path, r, sc)
    with pytest.raises(RuntimeError, match='sd_vs_stored'):
        P.plot_nn2(SI, p, m, 'SLABp_unused', 'train', os.path.join(str(tmp_path), 'png'))


def test_plot_nn2_zero_field_reaches_the_plot_stage(tmp_path):
    """the slab-like record passes every check inside plot_nn2 itself; the unknown point id then stops it at the
    family lookup (after the checks), which proves the check line is no longer the failure"""
    r, sc = _record(zero_fields=(2, 3))
    p, m = _write(tmp_path, r, sc)
    with pytest.raises(KeyError, match='NOT_A_POINT'):
        P.plot_nn2(SI, p, m, 'NOT_A_POINT', 'train', os.path.join(str(tmp_path), 'png'))


# ------------------------------------------------------------------------------------------------ the fetched sample
SAMPLE = os.path.join(os.path.dirname(HERE), 'sample_data')


@pytest.mark.skipif(not os.path.isfile(os.path.join(SAMPLE, 'selection.json')), reason='no sample_data')
def test_sample_record_end_to_end(tmp_path):
    sel = json.load(open(os.path.join(SAMPLE, 'selection.json')))['nn2']
    loc = lambda q: os.path.join(SAMPLE, q.lstrip('/'))                  # noqa: E731
    c = P.plot_nn2(SI, loc(sel['record']), loc(sel['meta']), sel['point'], sel['split'], str(tmp_path))
    assert len(c['names']) == 3 and all(os.path.isfile(os.path.join(str(tmp_path), n)) for n in c['names'])
    assert c['checks']['sd_vs_stored'] < 1e-12 and c['checks']['picard_raw'] < 1e-10
