"""test_nn3d_plots.py -- laptop tests of the NN2 consistency checks of nn3d_plots.py (job 27206407 crash: the slab points
have rho v_y = rho v_z = 0 exactly, so the old check max|sd - stored| / sd was 0/0 = NaN).

  NN3D_SI_ROOT=<tree with ml3d/> python -B -m pytest -q test_nn3d_plots.py

The synthetic cases use the pipeline's own ml3d.g7.features (pass_channels, target), as plot_nn2 does; the last test
renders the fetched TGV sample record (sample_data/) end to end.  29 Oct (v3): the gaussian face interpolation
(against matplotlib's own GAUSSIAN resampler), the end-of-run record selection and the one-case-per-family rule."""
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


# ------------------------------------------------------------------------------------------------ gaussian faces (29 Oct)
def test_gaussian_matches_matplotlib_resampler():
    """gauss_upsample == the resampler behind imshow(interpolation='gaussian') (Agg, data space), to its LUT precision"""
    import matplotlib._image as MI
    import matplotlib.image as mimg
    from matplotlib.transforms import Affine2D
    assert P.FIELD_INTERPOLATION == 'gaussian'
    rng = np.random.default_rng(1)
    for shape in ((16, 16), (12, 20), (64, 64)):
        A = rng.standard_normal(shape)
        for U in (2, 4, 8):                                                # dyadic, as UPS (Agg: 1.4e-3 at U = 3)
            ref = np.zeros((shape[0] * U, shape[1] * U))
            mimg.resample(A, ref, Affine2D().scale(U), interpolation=MI.GAUSSIAN, resample=True, norm=False)
            got = P.gauss_upsample(A, U)
            assert got.shape == ref.shape
            assert np.max(np.abs(got - ref)) < 2e-4 * np.ptp(A), (shape, U, np.max(np.abs(got - ref)))
    assert P.UPS in (2, 4, 8)


def test_gaussian_is_convex_and_exact_on_constants():
    rng = np.random.default_rng(2)
    A = rng.random((64, 64)) * 3.0 - 1.0
    B = P.gauss_upsample(A)
    assert B.shape == (64 * P.UPS, 64 * P.UPS)
    assert B.min() >= A.min() - 1e-12 and B.max() <= A.max() + 1e-12      # the colour limits are never exceeded
    assert np.allclose(P.gauss_upsample(np.full((8, 8), 2.5)), 2.5, rtol=0, atol=1e-14)
    assert np.array_equal(P.gauss_upsample(A, 1), A)
    W = P._gauss_matrix(10, 3)
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-14) and np.all(W >= 0.0)


def test_draw_box_faces_are_upsampled():
    import matplotlib.pyplot as plt
    from matplotlib import colors
    F = np.random.default_rng(3).standard_normal((64, 64, 64))
    for U in (1, 2):
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        P.draw_box(ax, F, 'seismic', colors.Normalize(-5, 5), ups=U)
        n_quads = sum(len(c.get_facecolor()) for c in ax.collections)
        assert n_quads == 12 * 32 * 32 * U * U, (U, n_quads)              # 9 outer + 3 cut blocks of 32^2 cells
        plt.close(fig)


# ------------------------------------------------------------------------------------------------ selection (29 Oct)
import make_all as MA  # noqa: E402


def _tiny_record(path, **sc):
    base = dict(kind='three', has_target=1, newton_ok=1.0, placeholder=0, k=1, q_in=0.5, t_step=0.0)
    base.update(sc)
    np.savez(path, _scalars=np.array(json.dumps(base)), ustar=np.zeros(1), xN=np.zeros(1))


def test_nn2_latest_takes_the_newest_eligible_and_logs_the_rest(tmp_path):
    d = str(tmp_path)
    _tiny_record(os.path.join(d, 'r_0.npz'), t_step=1.0, k=1)
    _tiny_record(os.path.join(d, 'r_1.npz'), t_step=4.0, k=1)
    _tiny_record(os.path.join(d, 'r_2.npz'), t_step=4.0, k=2)                # newest eligible (same t, later pass)
    _tiny_record(os.path.join(d, 'r_3.npz'), t_step=4.8, k=1, placeholder=1)  # newer, placeholder
    _tiny_record(os.path.join(d, 'r_4.npz'), t_step=4.8, k=2, has_target=0)   # newer, no target
    _tiny_record(os.path.join(d, 'r_5.npz'), t_step=4.9, k=0)                 # newer, pass 0
    ok, passed, n = MA.nn2_latest(d)
    assert n == 6 and os.path.basename(ok[0][0]) == 'r_2.npz'
    assert [os.path.basename(p) for p, _ in ok] == ['r_2.npz', 'r_1.npz', 'r_0.npz']
    assert [q['record'] for q in passed] == ['r_5.npz', 'r_4.npz', 'r_3.npz']
    assert passed[1]['reasons'] == ['no target'] and passed[2]['reasons'] == ['placeholder']


def _tiny_anchor(path, c0, M=4, complete=True):
    kw = dict(x=np.zeros(1), craw=np.zeros(4), s=np.ones(5), meta=np.array(json.dumps(dict(c0=c0, M=M))))
    if complete:
        kw['y'] = np.zeros(1)
    np.savez(path, **kw)


def test_nn1_latest_anchor_middle_dt(tmp_path):
    cd = os.path.join(str(tmp_path), 'val', 'TGVL_64')
    for dt in ('dt0p001', 'dt0p002', 'dt0p004'):
        os.makedirs(os.path.join(cd, dt))
    mid = os.path.join(cd, 'dt0p002')
    _tiny_anchor(os.path.join(mid, 's_000100.npz'), 100)
    _tiny_anchor(os.path.join(mid, 's_000900.npz'), 900)
    _tiny_anchor(os.path.join(mid, 's_000950.npz'), 950, complete=False)      # newest but no target: listed, skipped
    d, rows, dts, incomplete = MA.nn1_latest(cd)
    assert os.path.basename(d) == 'dt0p002' and dts == ['dt0p001', 'dt0p002', 'dt0p004']
    assert [r[1]['c0'] for r in rows] == [900, 100] and incomplete == ['s_000950.npz']


def test_nn2_family_rule_is_the_first_val_point():
    from ml3d.g7 import families as FA
    for fam in MA.NN2_FAMILIES:
        order = MA.nn2_point_order(FA, fam)
        assert len(order) == 2
        val_ids = [q for q, f, _ in FA.points('val') if f == fam]
        assert sorted(order) == sorted(val_ids)
        p0 = FA.design(fam)['val'][0][0]
        assert order[0] == FA.point_id(fam, p0)


EST_LOCAL = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'warm_start_and_learned_estimate', 'run_20261025')


def test_make_all_dry_run_one_per_family(tmp_path):
    """dry run on a fake NN2 root (tiny records), the fetched NN1 sample root and the local NN3 estimate data"""
    from ml3d.g7 import families as FA
    root = os.path.join(str(tmp_path), 'nn2')
    for fam in MA.NN2_FAMILIES:
        pid = MA.nn2_point_order(FA, fam)[0]
        d = os.path.join(root, 'val', pid, 'r1')
        os.makedirs(d)
        with open(os.path.join(d, 'meta.json'), 'w') as fh:
            fh.write('{}')
        _tiny_record(os.path.join(d, 'r_0.npz'), t_step=1.0)
        _tiny_record(os.path.join(d, 'r_1.npz'), t_step=2.0, has_target=0)
    nn1 = os.path.join(SAMPLE, 'orcd', 'pool', '005', 'sanaamz', 'S5_3d', 'nn12_job', 'run_20261026', 'nn1')
    js = os.path.join(str(tmp_path), 'json')
    argv = sys.argv
    sys.argv = ['make_all.py', '--si-root', SI, '--out', os.path.join(str(tmp_path), 'png'), '--json', js,
                '--nn2-root', root, '--nn1-root', nn1, '--est', EST_LOCAL, '--dry-run', '--ignore-gate']
    try:
        MA.main()
    finally:
        sys.argv = argv
    plan = json.load(open(os.path.join(js, 'plan_dry.json')))['plan']
    assert sorted(s['family'] for s in plan['nn2']) == sorted(MA.NN2_FAMILIES)
    assert all(os.path.basename(s['record']) == 'r_0.npz' and s['passed_over'][0]['reasons'] == ['no target']
               for s in plan['nn2'])
    if os.path.isdir(nn1):
        assert [s['case'] for s in plan['nn1']] == ['TGVm_64']                # the sample holds one TGV case only
    if os.path.isdir(EST_LOCAL):
        fams = sorted(s['family'] for s in plan['nn3'])
        assert fams == ['HEATER', 'KH', 'SLABp', 'TGV'], fams                  # HOT: no verified equations (skipped)
        assert any(s.get('family') == 'HOT' for s in plan['skipped'] if s['net'] == 'nn3')


def test_make_all_refuses_a_non_empty_out(tmp_path):
    out = os.path.join(str(tmp_path), 'png')
    os.makedirs(out)
    with open(os.path.join(out, 'old.png'), 'w') as fh:
        fh.write('x')
    with pytest.raises(SystemExit, match='REFUSED'):
        MA._guard_out(out)
    MA._guard_out(os.path.join(str(tmp_path), 'new'))                        # a new folder is fine


@pytest.mark.skipif(not os.path.isdir(EST_LOCAL), reason='no local NN3 estimate data')
def test_nn3_shows_the_latest_step_and_captions(tmp_path):
    f = os.path.join(EST_LOCAL, 'json', 'estimate_data', 'KHr_64_M5.json')
    c = P.plot_nn3(f, os.path.join(EST_LOCAL, 'json', 'learned_estimate', 'a_priori.json'),
                   os.path.join(EST_LOCAL, 'models', 'learned_estimate', 'manifest.json'), 'KHr_64', str(tmp_path))
    d = json.load(open(f))
    t_ok = [r['t'] for r in d['rows'] if r.get('y') is not None and np.isfinite(r['y'])]
    assert c['shown_t'] == max(t_ok)
    c['selection'] = dict(family='KH', rule=MA.RULE_E31 % 'x', other_cases=[])
    P.write_captions(str(tmp_path), [c])
    txt = open(os.path.join(str(tmp_path), 'CAPTIONS.md'), encoding='utf-8').read()
    assert 'Selection (KH family)' in txt and 'gaussian' in txt and 'No interpolation' not in txt


def test_make_all_skiprecord_falls_back_to_the_next_older_record(tmp_path, monkeypatch):
    """real (non-dry) path with plot_nn2 stubbed: the newest eligible record raises SkipRecord -> the next older is
    plotted and the skipped one is logged in passed_over"""
    from ml3d.g7 import families as FA
    root = os.path.join(str(tmp_path), 'nn2')
    for fam in MA.NN2_FAMILIES:
        d = os.path.join(root, 'val', MA.nn2_point_order(FA, fam)[0], 'r1')
        os.makedirs(d)
        with open(os.path.join(d, 'meta.json'), 'w') as fh:
            fh.write('{}')
        _tiny_record(os.path.join(d, 'r_0.npz'), t_step=1.0)
        _tiny_record(os.path.join(d, 'r_1.npz'), t_step=2.0)

    def fake(si, rec, meta, pid, split, out):
        if rec.endswith('r_1.npz'):
            raise P.SkipRecord('all-zero d_k')
        return dict(names=[pid + '.png'], record=rec)
    caps = []
    monkeypatch.setattr(P, 'plot_nn2', fake)
    monkeypatch.setattr(P, 'write_captions', lambda out, c: caps.extend(c))
    js = os.path.join(str(tmp_path), 'json')
    monkeypatch.setattr(sys, 'argv', ['make_all.py', '--si-root', SI, '--out', os.path.join(str(tmp_path), 'png'),
                                      '--json', js, '--nn2-root', root, '--nn', 'nn2', '--gate', __file__])
    MA.main()
    plan = json.load(open(os.path.join(js, 'plan.json')))['plan']
    assert len(plan['nn2']) == 4 and len(caps) == 4
    for s in plan['nn2']:
        assert os.path.basename(s['record']) == 'r_0.npz'
        assert s['passed_over'] == [dict(record='r_1.npz', t_step=2.0, k=1, reasons=['unplottable: all-zero d_k'])]


def _caption_dicts():
    sel2 = dict(family='TGV', rule=MA.RULE_NN2 % 'r1', rung='r1', n_records=18,
                passed_over=[dict(record='r_17.npz', reasons=['no target'])], points_tried=[])
    c2 = dict(kind='nn2', names=['a_rho.png'], point='TGV_V00.305_k0.0286', split='val', family='TGV',
              params=dict(V0=0.305, kappa0=0.0286), numbers=dict(Pe=0.3), record='/x/r_16.npz', k=2, h=0.0113,
              t_step=4.7, third=2, q_in=0.6, accepted=1, reason='ok', attempt='main', step_fallback=0, divergent=0,
              q_exact=0.7, newton_rel=1e-12, s_d=[1.0] * 5, s_u=[1.0] * 5, s=[1.0] * 5, chi_max=0.01, a_max=[1.0] * 3,
              consts_raw=[0.0] * 4, consts_fixed_div=[0.0] * 4, checks=dict(sd_vs_stored=0.0, su_vs_stored=0.0,
              channel0_4_times_sd=0.0, picard_raw=0.0), run_T_end=4.85, rung_cfl=1.0005, rung='r1', selection=sel2)
    sel1 = dict(family='HEATER', rule=MA.RULE_E31 % 'x', dt_folder='dt0p00252', dt_folders=['dt0p001', 'dt0p00252'],
                c0=2034, n_anchors=7, passed_over=[], other_cases=[dict(case='Q1a_64', t_n=0.67)])
    c1 = dict(kind='nn1', names=['b_rho.png'], case='H1_64', record='/x/s_002034.npz',
              meta=dict(split='test', h=0.00252, cfl=0.14, c0=2034), t_n=1.128, s=[1.0] * 5, craw=[0.0] * 4,
              consts=None, craw_std=None, selection=sel1)
    return c2, c1


def test_nn1_nn2_captions_write(tmp_path):
    c2, c1 = _caption_dicts()
    P.write_captions(str(tmp_path), [c2, c1])
    txt = open(os.path.join(str(tmp_path), 'CAPTIONS.md'), encoding='utf-8').read()
    assert 'Selection (TGV family)' in txt and 'rung r1 (acoustic CFL 1 at t = 0)' in txt
    assert 'pass k = 2, t = 4.7; the run ends at T_end = 4.85; record r_16.npz' in txt
    assert 'r_17.npz (no target)' in txt
    assert 'Selection (HEATER family)' in txt and 'anchor c0 = 2034' in txt and 'Q1a_64 (t_n = 0.67)' in txt
    assert 'Heater: q_h' in txt
