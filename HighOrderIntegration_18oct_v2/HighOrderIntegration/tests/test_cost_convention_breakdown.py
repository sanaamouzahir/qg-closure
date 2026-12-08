"""benchmark/cost_convention_breakdown.py on toy rows: the five conventions rebuilt from the row columns, ratios arm/base, exits."""
import csv, math, os
import pytest
from HighOrderIntegration.benchmark import cost_convention_breakdown as CB, group as BG

COLS = ('arm', 'label', 'family', 'M', 'stable', 'Cmeas', 'C_feat_excluded', 'C_bookkeeping_excluded', 'C_nn_timed', 'C_nn_arith',
        'cost_convention', 'C_bk_est', 'C_bk_secant', 'C_bk_guess', 'C_bk_tests')

def _row(arm, lab, final, F, B, T, A, conv=BG.COST_CONVENTION, stable='True'):
    return dict(arm=arm, label=lab, family='F1', M='512', stable=stable, Cmeas=repr(final), C_feat_excluded=repr(F), C_bookkeeping_excluded=repr(B),
                C_nn_timed=repr(T), C_nn_arith=repr(A), cost_convention=conv, C_bk_est=repr(0.5 * B), C_bk_secant=repr(0.2 * B),
                C_bk_guess='0.0', C_bk_tests=repr(0.3 * B))

def _write(d, rows):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'rows_T1hiM_M512.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)

def test_breakdown_toy(tmp_path, capsys):
    rows = [_row('base', 'a', 100.0, 0.0, 20.0, 0.0, 0.0), _row('N2', 'a', 106.0, 50.0, 25.0, 30.0, 10.0),
            _row('base', 'b', 200.0, 0.0, 40.0, 0.0, 0.0), _row('N2', 'b', 212.0, 100.0, 50.0, 60.0, 20.0),
            _row('base', 'c', 1.0, 0.0, 0.0, 0.0, 0.0, stable='False'), _row('N2', 'c', 9.0, 0.0, 0.0, 0.0, 0.0)]   # unstable base: dropped
    d = str(tmp_path / 'csv'); _write(d, rows)
    out = str(tmp_path / 'b.csv'); assert CB.main(['--rows', d, '--out', out]) == 0
    res = CB.breakdown(CB.load(d)); assert len(res) == 1
    d0 = res[0]; rt = {k: d0[f'ratio_{k}_median'] for k in CB.CONVS}; sh = {p: d0[f'bk_{p}_share_of_old_median'] for p in CB.PARTS}
    assert (d0['arm'], d0['family'], d0['M'], d0['n_cells']) == ('N2', 'F1', 512, 2)
    # cell a: base old = 120, N2 old = 106 + 50 + 25 + 20 = 201 (cell b: x2, same ratios)
    assert math.isclose(rt['old'], 201 / 120) and math.isclose(rt['nofeat'], 151 / 120) and math.isclose(rt['nobk'], 176 / 100)
    assert math.isclose(rt['arith'], 181 / 120) and math.isclose(rt['final'], 106 / 100)
    assert math.isclose(sh['est'], 12.5 / 201) and math.isclose(sh['guess'], 0.0)
    assert 'ratio_final_median' in open(out).readline() and os.path.isfile(str(tmp_path / 'b.md'))

def test_breakdown_fails_loudly(tmp_path):
    d = str(tmp_path / 'x'); _write(d, [_row('base', 'a', 100.0, 0, 20, 0, 0, conv='nofeat_v1'), _row('N2', 'a', 106.0, 50, 25, 30, 10)])
    assert CB.main(['--rows', d]) == 3
    assert CB.main(['--rows', str(tmp_path / 'empty')]) == 2
    d2 = str(tmp_path / 'y'); _write(d2, [_row('N2', 'a', 106.0, 50, 25, 30, 10)])
    assert CB.main(['--rows', d2]) == 2


# ---- independent review tests (agent "breakdown", 22 Oct): frozen contract
#   old = Cmeas + F + B + (T - A); nofeat = old - F; nobk = old - B; arith = old - (T - A); final = Cmeas; sum C_bk_* = B
def _write_named(d, name, rows):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), 'w', newline='') as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)

def test_identity_old_minus_excluded_is_final():
    # dyadic values: every sum / difference is exact in binary, so the identity must hold bit for bit
    for final, F, B, T, A in ((106.0, 50.0, 25.0, 30.0, 10.0), (0.75, 0.125, 0.0625, 2.5, 0.5), (3.0, 0.0, 0.0, 0.0, 0.0)):
        c = CB.costs(_row('N2', 'a', final, F, B, T, A))
        assert c['old'] - F - B - (T - A) == c['final'] == final
        assert c['nofeat'] == c['old'] - F and c['nobk'] == c['old'] - B and c['arith'] == c['old'] - (T - A)
        # the three single exclusions add up: old - (old - nofeat) - (old - nobk) - (old - arith) == final
        assert c['old'] - (c['old'] - c['nofeat']) - (c['old'] - c['nobk']) - (c['old'] - c['arith']) == c['final']
    # generic floats: identity to rounding
    import random
    rnd = random.Random(0)
    for _ in range(200):
        final, F, B, T = (rnd.uniform(1, 1e3) for _ in range(4)); A = rnd.uniform(0, T)
        c = CB.costs(_row('N2', 'a', final, F, B, T, A))
        assert math.isclose(c['old'] - F - B - (T - A), c['final'], rel_tol=1e-12)

def test_per_arm_family_M_and_nan_safety(tmp_path):
    rows_a = [_row('base', 'x', 100.0, 0.0, 10.0, 0.0, 0.0), _row('N2', 'x', 50.0, 20.0, 10.0, 40.0, 10.0),
              _row('NE', 'x', 80.0, 0.0, 20.0, 0.0, 0.0),
              _row('base', 'y', 100.0, 0.0, 10.0, 0.0, 0.0), _row('N2', 'y', 50.0, 20.0, 10.0, float('nan'), 10.0)]   # NaN: dropped
    rows_b = [dict(_row('base', 'x', 10.0, 0.0, 0.0, 0.0, 0.0), family='F5', M='2048'),
              dict(_row('N2', 'x', 20.0, 4.0, 0.0, 6.0, 2.0), family='F5', M='2048')]
    rows_b[1]['C_bk_est'] = 'nan'                                                    # NaN bk part: share NaN, no crash
    d = str(tmp_path / 'csv'); _write_named(d, 'rows_a.csv', rows_a); _write_named(d, 'rows_b.csv', rows_b)
    res = {(x['arm'], x['family'], x['M']): (x['n_cells'], {k: x[f'ratio_{k}_median'] for k in CB.CONVS},
            {p: x[f'bk_{p}_share_of_old_median'] for p in CB.PARTS}) for x in CB.breakdown(CB.load(d))}
    assert set(res) == {('N2', 'F1', 512), ('NE', 'F1', 512), ('N2', 'F5', 2048)}
    n, rt, sh = res[('N2', 'F1', 512)]
    assert n == 1                                                                    # the NaN cell y is not counted
    assert math.isclose(rt['old'], 110 / 110) and math.isclose(rt['final'], 50 / 100) and math.isclose(rt['nofeat'], 90 / 110)
    assert math.isclose(rt['nobk'], 100 / 100) and math.isclose(rt['arith'], 80 / 110)
    n, rt, sh = res[('NE', 'F1', 512)]
    assert n == 1 and math.isclose(rt['final'], 0.8) and math.isclose(rt['nobk'], 80 / 100)
    n, rt, sh = res[('N2', 'F5', 2048)]
    assert n == 1 and math.isclose(rt['old'], 28 / 10) and math.isclose(rt['final'], 2.0) and math.isnan(sh['est'])

def test_cross_file_labels_not_paired(tmp_path):
    # the same label in two rows files (two settings) must pair only within its own file
    d = str(tmp_path / 'csv')
    _write_named(d, 'rows_a.csv', [_row('base', 'x', 100.0, 0, 0, 0, 0)])
    _write_named(d, 'rows_b.csv', [_row('N2', 'x', 50.0, 0, 0, 0, 0)])
    assert CB.main(['--rows', d]) == 2

def test_exit_codes(tmp_path):
    d = str(tmp_path / 'ok'); _write_named(d, 'rows_a.csv', [_row('base', 'x', 100.0, 0, 10, 0, 0), _row('N2', 'x', 50.0, 20, 10, 40, 10)])
    assert CB.main(['--rows', d, '--out', str(tmp_path / 'o' / 'b.csv')]) == 0
    r = _row('N2', 'x', 50.0, 20, 10, 40, 10); r['C_nn_arith'] = ''                   # missing value -> 3
    d = str(tmp_path / 'miss'); _write_named(d, 'rows_a.csv', [_row('base', 'x', 100.0, 0, 10, 0, 0), r])
    assert CB.main(['--rows', d]) == 3
    d = str(tmp_path / 'hdr'); os.makedirs(d)                                        # column absent from the header -> 3
    cols = [c for c in COLS if c != 'C_feat_excluded']
    with open(os.path.join(d, 'rows_a.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore'); w.writeheader()
        w.writerows([_row('base', 'x', 100.0, 0, 10, 0, 0), _row('N2', 'x', 50.0, 20, 10, 40, 10)])
    assert CB.main(['--rows', d]) == 3
    d = str(tmp_path / 'allnan'); nanrows = [_row('base', 'x', 100.0, 0, 10, 0, 0), _row('N2', 'x', 50.0, 20, 10, 40, 10)]
    for x in nanrows: x['Cmeas'] = 'nan'                                             # all-NaN required column -> failure
    _write_named(d, 'rows_a.csv', nanrows)
    assert CB.main(['--rows', d]) == 3

# ---- contract clauses added in the fix (were strict xfails)
def test_bk_parts_must_sum_to_bookkeeping(tmp_path):
    r = _row('N2', 'x', 50.0, 20, 10, 40, 10); r['C_bk_est'] = '99.0'
    d = str(tmp_path / 'bk'); _write_named(d, 'rows_a.csv', [_row('base', 'x', 100.0, 0, 10, 0, 0), r])
    assert CB.main(['--rows', d]) == 3

def test_missing_bk_part_column_fails(tmp_path):
    d = str(tmp_path / 'nobk'); os.makedirs(d); cols = [c for c in COLS if c != 'C_bk_tests']
    with open(os.path.join(d, 'rows_a.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore'); w.writeheader()
        w.writerows([_row('base', 'x', 100.0, 0, 10, 0, 0), _row('N2', 'x', 50.0, 20, 10, 40, 10)])
    assert CB.main(['--rows', d]) == 3

def test_all_nan_column_named(tmp_path, capsys):
    rows = [_row('base', 'x', 100.0, 0, 10, 0, 0), _row('N2', 'x', 50.0, 20, 10, 40, 10)]
    for r in rows: r['C_nn_timed'] = 'nan'
    d = str(tmp_path / 'an'); _write_named(d, 'rows_a.csv', rows)
    assert CB.main(['--rows', d]) == 3 and 'C_nn_timed' in capsys.readouterr().out

def test_duplicate_row_fails(tmp_path):
    d = str(tmp_path / 'dup'); r = _row('N2', 'x', 50.0, 20, 10, 40, 10)
    _write_named(d, 'rows_a.csv', [_row('base', 'x', 100.0, 0, 10, 0, 0), r, dict(r)])
    assert CB.main(['--rows', d]) == 3

def test_rejected_regime_excluded(tmp_path):
    cols = COLS + ('rejected_regime',)
    rows = [dict(_row('base', 'x', 100.0, 0, 10, 0, 0), rejected_regime='False'), dict(_row('N2', 'x', 50.0, 20, 10, 40, 10), rejected_regime='False'),
            dict(_row('base', 'y', 100.0, 0, 10, 0, 0), rejected_regime='False'), dict(_row('N2', 'y', 500.0, 20, 10, 40, 10), rejected_regime='True')]
    d = str(tmp_path / 'rj'); os.makedirs(d)
    with open(os.path.join(d, 'rows_a.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
    (x,) = CB.breakdown(CB.load(d))
    assert x['n_cells'] == 1 and math.isclose(x['ratio_final_median'], 0.5)
    assert CB.eligible({'stable': 'True'}) and not CB.eligible({'stable': 'False'}) and not CB.eligible({'stable': ''})
    assert not CB.eligible({'stable': 'True', 'rejected_regime': 'True'}) and CB.eligible({'stable': 'True', 'rejected_regime': ''})

def test_pooled_and_bk_columns(tmp_path):
    # two cells with different sizes: median of ratios != pooled ratio
    rows = [_row('base', 'a', 100.0, 0, 10, 0, 0), _row('N2', 'a', 50.0, 0, 20, 0, 0),      # final 0.5, bk 2
            _row('base', 'b', 10.0, 0, 10, 0, 0), _row('N2', 'b', 30.0, 0, 30, 0, 0),         # final 3, bk 3
            _row('base', 'c', 10.0, 0, 10, 0, 0), _row('N2', 'c', 40.0, 0, 40, 0, 0)]         # final 4, bk 4
    d = str(tmp_path / 'po'); _write_named(d, 'rows_a.csv', rows)
    out = str(tmp_path / 'o' / 'br.csv'); assert CB.main(['--rows', d, '--out', out]) == 0
    (x,) = CB.breakdown(CB.load(d))
    assert math.isclose(x['ratio_final_median'], 3.0) and math.isclose(x['ratio_final_pooled'], 120 / 120)
    assert math.isclose(x['ratio_old_pooled'], 210 / 150)
    # bk_est = 0.5 B: arm f medians 15, base 5; pooled ratio 45/15; share of arm old = 0.5 B / (Cmeas + B)
    assert math.isclose(x['bk_est_arm_f_median'], 15.0) and math.isclose(x['bk_est_base_f_median'], 5.0)
    assert math.isclose(x['bk_est_ratio_pooled'], 3.0) and math.isclose(x['bk_est_share_of_old_median'], 0.25)
    assert math.isnan(x['bk_guess_ratio_pooled'])                                          # base sum 0 -> NaN
    with open(out) as fh: assert next(csv.reader(fh)) == CB.header()
    md = open(str(tmp_path / 'o' / 'br.md'), encoding='utf-8').read()
    assert 'ratio_final_pooled' in md and 'bk_est_share_of_old_median' in md
