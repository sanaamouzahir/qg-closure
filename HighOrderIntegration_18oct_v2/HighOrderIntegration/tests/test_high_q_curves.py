"""benchmark/high_q_curves.py (26 Oct 2026): the high-q CASES drawn over all rungs -- case restriction (all Nt rungs of a selected
cell's ladder, base + arm only), the every-M restriction of cost vs M, the run-folder guard, and (when the real g6 tables are on
this laptop) a full run: every kind >= 1 PNG, no base on the vs-comparators canvases, the arm README untouched."""
import os, json
import pytest
from HighOrderIntegration.benchmark import high_q_curves as Q, high_q_plots as H, arm_tree as AT, arm_plots as AP

ARM = H.ARM
MAIN = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Temp', 'g6res', 'csv', AT.MODEL, AT.MAIN_CAMPAIGN, 'all_arms_stop_trace_and_raw_runs',
                    'run_2026-10-24_rules_g6_20261023', 'full_T_runs_raw', 'csv')
GEN = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Temp', 'claude', 'C--Users-mouza-Downloads-qg-closure-HighOrderIntegration-18oct-v2',
                   'ef504f8c-40f7-472b-93eb-f90be56f28a3', 'scratchpad', 'hq', 'genwork')
REAL = os.path.isdir(MAIN) and os.path.isdir(GEN)


def row(arm, Nt, st='{"M": 256}', fam='F8'):
    return dict(arm=arm, family=fam, setting=st, M='256', Nt=str(Nt), err='1e-5', Cmeas='100', stable='True', rejected_regime='False')


def test_restrict_cases_keeps_every_rung_of_base_and_arm_only(tmp_path):
    rows = [row(a, n) for a in ('base', ARM, 'N2loop_Drate') for n in (4, 8, 16, 32)] + [row('base', 8, st='{"M": 256, "x": 1}')]
    src = {('GBL', 256): {'rows': ('rows_GBL_M256.csv', list(rows[0]), rows), 'cells': None, 'order': None, 'stability': None, 'equal_error': None}}
    kept = Q.restrict_cases(src, {('GBL', 256): {('F8', '{"M": 256}')}}, str(tmp_path))
    assert kept == {('GBL', 256): {'rows': 8}}                 # 4 rungs x (base, arm); other arm and other setting dropped
    got = AP.read_csv(os.path.join(str(tmp_path), 'rows_GBL_M256.csv'))
    assert sorted({r['arm'] for r in got}) == sorted({'base', ARM}) and sorted(int(r['Nt']) for r in got if r['arm'] == ARM) == [4, 8, 16, 32]


def test_run_suffix_and_kinds():
    assert Q.RUN_SUFFIX == 'high_q_cases_all_rungs_curves'
    assert Q.run_name('2026-10-26', '1200') == 'run_2026-10-26_1200_rules_g6_20261023_high_q_cases_all_rungs_curves'
    assert set(Q.NO_BASE) <= set(AT.kinds_for(ARM))


@pytest.mark.skipif(not REAL, reason='real g6 tables not on this machine')
def test_real_dry_run_and_guard(tmp_path):
    log = []
    assert Q.run(MAIN, GEN, str(tmp_path), 'T', '2026-10-26', '0000', dry_run=True, echo=log.append) == 0
    assert any('selected cells: main 16, unseen equations 14' in l for l in log)
    assert any(l.startswith('cases (all rungs drawn): 23') for l in log)
    assert not os.path.exists(os.path.join(str(tmp_path), 'png'))
    os.makedirs(AP.lp(Q.out_dir(str(tmp_path), 'png', Q.run_name('2026-10-26', '0000'))))
    with pytest.raises(H.InputError, match='exists already'):
        Q.run(MAIN, GEN, str(tmp_path), 'T', '2026-10-26', '0000', dry_run=True, echo=log.append)


@pytest.mark.skipif(not REAL or not os.environ.get('HOI_SLOW_TESTS'), reason='real tables absent or HOI_SLOW_TESTS unset (~4 min)')
def test_real_full_run(tmp_path):
    root = str(tmp_path); seen = []
    readme = os.path.join(AT.arm_dir(root, 'png', Q.campaign(), ARM), 'README.txt')
    AP._write_text(readme, 'old readme\n')
    def hook(fig, path):
        if any(k in path for k in Q.NO_BASE): seen.append((path, AP.canvas_labels(fig)))
    AP._SAVE_HOOKS.append(hook)
    try:
        log = []
        assert Q.run(MAIN, GEN, root, 'T', '2026-10-26', '0000', echo=log.append) == 0
    finally:
        AP._SAVE_HOOKS.remove(hook)
    assert open(AP.lp(readme)).read() == 'old readme\n'
    assert seen and all(AT.BASE not in labs and ARM in labs for _, labs in seen)
    doc = json.load(open(AP.lp(AT.manifest_path(root, Q.campaign(), ARM, 'T', Q.run_name('2026-10-26', '0000'))), encoding='utf-8'))
    assert all(doc['png_by_kind'].get(k, 0) > 0 for k in list(AT.kinds_for(ARM)) + list(Q.X_KINDS))
    assert log[-1] == 'ALL HIGH-Q CURVES OK'
