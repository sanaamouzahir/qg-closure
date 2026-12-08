"""benchmark/high_q_throughout_curves.py (26 Oct 2026): every rung of the 7 high-q-throughout cases as curves + pooled vs-q canvases.
Synthetic rung values; when the real job-1904083 tables are on this laptop (fetched read-only into %TEMP%/hqthr) a dry run, the
run-folder guard and a full run (every kind >= 1 PNG, rejected rung listed, stamp written, comparator kinds listed as skipped)."""
import os, json
import pytest
from HighOrderIntegration.benchmark import high_q_throughout_curves as Q, arm_tree as AT, arm_plots as AP, high_q_throughout as HQT

RAW = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Temp', 'hqthr')
REAL = all(os.path.isdir(os.path.join(RAW, c, 'csv')) for c in HQT.case_folders())


def row(arm, Nt, q, err, C, rej=False):
    return dict(arm=arm, family='F8', setting='{"M": 256}', M='256', Nt=str(Nt), dt=str(1 / Nt), err=str(err), Cmeas=str(C), q_map=str(q),
                stable='True', rejected_regime=str(rej), passes_per_step='5', nsubfb='0')


def test_rung_values_every_rung_and_rejected():
    rows = [row('base', 8, 0.9, 1e-4, 400), row('base', 16, 0.6, 1e-5, 500), row('base', 32, 0.3, 1e-6, 700, rej=True),
            row(Q.ARM, 8, 0.5, 1e-4, 200), row(Q.ARM, 16, 0.4, 1e-5, 300), row(Q.ARM, 32, 0.2, 1e-6, 600)]
    D = {'stems': {('QBLA', 256): {'rows': rows}}}
    v = Q.rung_values('c', D)
    assert [x['Nt'] for x in v] == [8, 16, 32] and [x['selected'] for x in v] == [True, True, False]
    assert v[2]['reason'] == 'base rung in the rejected regime'
    assert v[0]['equal_error_status'] == 'ok' and abs(v[0]['base_cost_at_arm_error'] - 400) < 1e-9     # base ladder = rungs 8, 16
    assert Q.rejected_rungs('c', D)[0]['Nt'] == 32


def test_names():
    assert Q.RUN_SUFFIX == 'all_rungs_curves'
    assert Q.run_name('2026-10-26', '2100') == 'run_2026-10-26_2100_rules_g6_20261023_all_rungs_curves'


@pytest.mark.skipif(not REAL, reason='job 1904083 tables not on this machine')
def test_real_dry_run_full_run_and_guard(tmp_path):
    root = str(tmp_path); log = []
    assert Q.run(RAW, root, 'T', '2026-10-26', '0000', dry_run=True, echo=log.append) == 0
    assert not os.path.exists(os.path.join(root, 'png'))
    assert Q.run(RAW, root, 'T', '2026-10-26', '0000', echo=log.append) == 0 and log[-1] == 'ALL HIGH-Q THROUGHOUT CURVES OK'
    rn = Q.run_name('2026-10-26', '0000'); jd = Q.cross_dir(root, 'json', rn)
    doc = json.load(open(AP.lp(os.path.join(jd, 'outputs_T.json')), encoding='utf-8'))
    assert all(doc['cross_case'][k] == 1 for k in ('passes_per_step_vs_q', 'cost_at_equal_error_vs_q', 'fallbacks_vs_q', 'cost_vs_error_vs_base'))
    assert len(doc['per_case']) == 14 and all(sum(v.values()) > 0 for v in doc['per_case'].values())
    rej = json.load(open(AP.lp(os.path.join(jd, 'rejected_regime_rungs.json')), encoding='utf-8'))['rungs']
    assert rej and all(r['case'] in HQT.case_folders() for r in rej)
    sk = json.load(open(AP.lp(os.path.join(jd, 'skipped_comparators.json')), encoding='utf-8'))
    assert sk['n'] == 7 * len(Q.COMPARATOR_KINDS)
    c = HQT.case_folders()[0]
    st = os.path.join(AT.arm_dir(root, 'csv', HQT.campaign_path(c), AT.ALL_ARMS, rn), HQT.STAMP)
    assert open(AP.lp(st), encoding='utf-8').read().split()[0] == 'T'
    with pytest.raises(Q.InputError, match='exists already'):
        Q.run(RAW, root, 'T', '2026-10-26', '0000', dry_run=True, echo=log.append)
