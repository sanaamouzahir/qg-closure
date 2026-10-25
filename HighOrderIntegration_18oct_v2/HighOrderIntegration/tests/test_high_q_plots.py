"""benchmark/high_q_plots.py (25 Oct 2026, scope v2): selection of the high-q cells where the gated arm is cheaper than base, the
table restriction, the vs-q canvases, the run-folder guard. Synthetic rows + (when present on this laptop) the real g6 tables."""
import csv, json, math, os
import pytest
from HighOrderIntegration.benchmark import high_q_plots as H, arm_tree as AT, arm_plots as AP

ARM = H.ARM
MAIN = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Temp', 'g6res', 'csv', AT.MODEL, AT.MAIN_CAMPAIGN, 'all_arms_stop_trace_and_raw_runs',
                    'run_2026-10-24_rules_g6_20261023', 'full_T_runs_raw', 'csv')


def row(arm, Nt, err, C, q=0.5, rej=False, stable=True, pps=5.0, fb=0, st='{"M": 256}'):
    return dict(arm=arm, family='F8', setting=st, M='256', Nt=str(Nt), dt=str(1.0 / Nt), err=str(err), Cmeas=str(C), q_map=str(q),
                rejected_regime=str(rej), stable=str(stable), passes_per_step=str(pps), nsubfb=str(fb), scheme_rules=H.RULES)


def src_of(rows):
    return {('GBL', 256): {'rows': ('rows_GBL_M256.csv', list(rows[0]), rows), 'cells': None, 'order': None, 'stability': None, 'equal_error': None}}


def ladder():
    # base ladder err 1e-3 .. 1e-6 at cost 100 .. 800 (Nt 4 .. 32); q >= 0.4 at Nt 8 / 16 / 32
    B = [row('base', 4, 1e-3, 100, q=0.3), row('base', 8, 1e-4, 200, q=0.9), row('base', 16, 1e-5, 400, q=0.6), row('base', 32, 1e-6, 800, q=0.45)]
    A = [row(ARM, 8, 1e-4, 100),                     # equal error: base cost at 1e-4 = 200 -> 0.5 (selected)
         row(ARM, 16, 1e-5, 500),                    # 1.25 -> left out (not cheaper)
         row(ARM, 32, 2e-7, 400, rej=True)]           # rejected -> left out
    return B + A


def test_selection_rules():
    v = {x['Nt']: x for x in H.cell_values(src_of(ladder()), 'src')}
    assert sorted(v) == [8, 16, 32]                                    # q 0.3 at Nt 4: not high-q
    assert v[8]['selected'] and v[8]['cost_ratio_used_is'] == 'equal error' and abs(v[8]['cost_ratio_used'] - 0.5) < 1e-12
    assert not v[16]['selected'] and 'not cheaper' in v[16]['reason']
    assert not v[32]['selected'] and 'rejected regime' in v[32]['reason']


def test_same_nt_fallback_when_outside_ladder():
    rows = ladder()[:4] + [row(ARM, 32, 5e-7, 300)]                 # 5e-7 < the finest base error 1e-6: outside, never extrapolated
    v = [x for x in H.cell_values(src_of(rows), 'src') if x['Nt'] == 32][0]
    assert v['equal_error_status'] == 'outside base ladder' and v['cost_ratio_used_is'] == 'same Nt'
    assert abs(v['cost_ratio_used'] - 300 / 800) < 1e-12 and v['selected']


def test_ladder_drops_rejected_and_unstable_base_rungs():
    rows = ladder()
    rows[2] = row('base', 16, 1e-5, 400, q=0.6, rej=True)            # rung 16 out of the ladder: interpolation 8 -> 32 only
    a = row(ARM, 8, 1e-5, 100)
    lad = [r for r in rows if r['arm'] == 'base' and AP._ok(r)]
    r, s = H.equal_error_ratio(lad, a)
    want = 100 / math.exp(math.log(200) + (math.log(800) - math.log(200)) * (math.log(1e-5) - math.log(1e-4)) / (math.log(1e-6) - math.log(1e-4)))
    assert s == 'ok' and abs(r - want) < 1e-12


def test_restrict_keeps_base_and_arm_of_selected_cells(tmp_path):
    rows = ladder() + [row('N2', 8, 1e-4, 50)]
    s = src_of(rows); kept = H.restrict(s, {('GBL', 256): {('F8', '{"M": 256}', 256, 8)}}, str(tmp_path))
    with open(tmp_path / 'rows_GBL_M256.csv', newline='') as fh: R = list(csv.DictReader(fh))
    assert sorted((r['arm'], r['Nt']) for r in R) == [(ARM, '8'), ('base', '8')] and kept[('GBL', 256)] == {'rows': 2}


def test_q_canvases_points_only(tmp_path):
    vals = H.cell_values(src_of(ladder()), 'src')
    seen = []
    def hook(fig, path):
        ax = fig.axes[0]
        seen.append((os.path.basename(os.path.dirname(path)), [l.get_linestyle() for l in ax.get_lines() if not l.get_label().startswith('_')],
                     ax.texts, fig._suptitle.get_text(), [t.get_text() for lg in fig.legends for t in lg.get_texts()]))
    AP._SAVE_HOOKS.append(hook)
    try: png, om = H.q_plots(vals, str(tmp_path), 'run_x')
    finally: AP._SAVE_HOOKS.remove(hook)
    assert {k: len(v) for k, v in png.items()} == {k: 1 for k in H.Q_KINDS}
    for kind, ls, texts, title, leg in seen:
        assert set(ls) == {'None'} and not texts                       # points only, no text on the axes
        assert title.startswith(AT.ARMS[ARM]['title'])
        assert H.LEGEND in leg and (kind == 'cost_at_equal_error_vs_q') == (AP.label('base') not in leg)
        assert '|D_k|' in title and '|D_k|' in H.LEGEND and 'hat' not in ''.join(leg)     # legend notation = title notation


@pytest.mark.skipif(not os.path.isdir(MAIN), reason='real g6 main tables not on this machine')
def test_real_main_selection_and_guard(tmp_path):
    log = []
    assert H.run(MAIN, None, str(tmp_path), 'T', '2026-10-25', '0000', dry_run=True, echo=log.append, expected={'main': 16}) == 0
    left = [l for l in log if l.strip().startswith('left out')]
    assert len(left) == 4 and all('F5' in l and 'Nt32' in l for l in left)
    os.makedirs(AP.lp(H.out_dir(str(tmp_path), 'json', H.run_name('2026-10-25', '0000'))))
    with pytest.raises(H.InputError, match='exists already'):
        H.run(MAIN, None, str(tmp_path), 'T', '2026-10-25', '0000', dry_run=True, echo=log.append, expected={'main': 16})
    with pytest.raises(H.InputError, match='expected 15'):
        H.run(MAIN, None, str(tmp_path), 'T', '2026-10-25', '0001', dry_run=True, echo=log.append, expected={'main': 15})
