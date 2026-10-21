"""cost lane v1: benchmark/recost_v2_fullT.py -- decomposition arithmetic on fake ledgers, summary columns, plan / dry-run
without data, and the combined submit script's dry run (exactly one qsub line)."""
import os, sys, math, subprocess, shutil
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from HighOrderIntegration.benchmark import recost_v2_fullT as R
from HighOrderIntegration.benchmark import ledger as LG

PRICES = {'f': 2.0, 'jv': 3.0, 'L_apply': 1.0, 'gbtrs[bw=1,r]': 0.5, 'axpy[n=8]': 0.1, 'nn[Net:x]': 4.0, 'feat[est_features]': 1.0, 'fft[n=8]': 0.2}

def fake_run(passes, est_solves, nn, feat):
    """a PathLedger run: start f, passes x (f + jv + solve) under main/pass, the estimate under main/est, ML pieces"""
    led = R.make_path_ledger()
    with led.component('start'): led.charge('f', 3)
    for _ in range(passes):
        with led.component('pass'):
            led.charge('f'); led.charge('jv')
            with led.component('einv'): led.charge('gbtrs[bw=1,r]'); led.charge('axpy[n=8]')
    with led.component('est'):
        led.charge('L_apply', 2)
        with led.component('einv'): led.charge('gbtrs[bw=1,r]', est_solves)
        for _ in range(nn): led.charge('nn[Net:x]')
        with led.component('feat'):
            for _ in range(feat): led.charge('feat[est_features]'); led.charge('fft[n=8]', 2)
    with led.component('pred'):
        led.charge('f', 1 if nn == 0 else 0)
        if nn:
            led.charge('nn[Net:x]')
            with led.component('feat'): led.charge('feat[est_features]')
    c = dict(led.counts); inn = R.innermost(c); p = LG.price_run(inn, PRICES)
    row = dict(Cmeas=p['Cmeas'], passes=passes); row.update(R.path_costs(c, PRICES))
    return row, c, inn

def test_innermost_equals_plain_ledger():
    _, c, inn = fake_run(4, 1, 2, 2)
    L = LG.Ledger()
    with L.component('start'): L.charge('f', 3)
    assert sum(inn.values()) == sum(c.values())
    assert inn[('start', 'f')] == 3 and inn[('einv', 'gbtrs[bw=1,r]')] == 4 + 1 and ('main/pass/einv', 'gbtrs[bw=1,r]') in c

def test_decomposition_sums_exactly():
    ml, _, _ = fake_run(passes=7, est_solves=0, nn=3, feat=2)
    ex, _, _ = fake_run(passes=4, est_solves=1, nn=0, feat=0)
    d = R.decompose(ml, ex)
    assert d['gap'] == pytest.approx(ml['Cmeas'] - ex['Cmeas'])
    # per pass: f 2 + jv 3 + solve 0.5 + axpy 0.1 = 5.6 s = 2.8 f-equivalents, same in both arms -> residual_abcd = 0
    assert d['cbar_pass'] == pytest.approx(2.8)
    assert d['a_extra_passes'] == pytest.approx(3 * 2.8)
    assert d['b_skipped_exact_est'] == pytest.approx(-0.5 / 2.0)
    assert d['c_nn_feat'] == pytest.approx((4 * 4.0 + 3 * 1.0 + 2 * 2 * 0.2) / 2.0)
    assert d['d_predictor'] == pytest.approx(-2.0 / 2.0)
    assert d['a_extra_passes'] + d['b_skipped_exact_est'] + d['c_nn_feat'] + d['residual_abc'] == pytest.approx(d['gap'], abs=1e-12)
    assert d['residual_abcd'] == pytest.approx(0.0, abs=1e-12)
    assert ml['comp_missing'] == '' and ex['comp_missing'] == ''

def test_unpriced_key_fails_loudly():
    led = R.make_path_ledger(); led.charge('mystery')
    with pytest.raises(ValueError, match='mystery'): R.path_costs(dict(led.counts), PRICES)

def _cell(F, M, Nt, arm, pr, C, w, P):
    return dict(family=F, M=M, Nt=Nt, picard_rate=pr, arm=arm, Cmeas=C, wall=w, passes=P, passes_per_step=P / 10, coverage=0.9,
                C_nn=(5.0 if arm == 'ML' else 0.0), C_feat=(1.0 if arm == 'ML' else 0.0), C_path_est=(1.0 if arm == 'ML' else 4.0),
                C_path_pass=2.0 * P, C_path_pred=0.0, comp_missing='', status='ok', node='n1', err_vs_radau=1e-8)

def test_summary_columns_and_old_ratios():
    rows = [_cell('F3', 512, 24, 'ML', 0.5, 150.0, 0.2, 60), _cell('F3', 512, 24, 'exact', 0.5, 100.0, 0.15, 40)]
    S = R.summary_rows(rows, R.read_old())
    assert len(S) == 1; s = S[0]
    assert set(R.SUMMARY_COLS) <= set(s)
    assert s['Cmeas_ratio'] == pytest.approx(1.5) and s['wall_ratio'] == pytest.approx(0.2 / 0.15)
    assert s['old_Cmeas_ratio'] == pytest.approx(1.415) and s['old_wall_ratio'] == pytest.approx(1.410)
    assert 'OLD definition' in s['old_currency']
    assert s['a_extra_passes'] + s['b_skipped_exact_est'] + s['c_nn_feat'] + s['residual_abc'] == pytest.approx(s['gap'])
    assert not any(k in R.DECLARED for k in s)

def test_old_ratio_table_complete():
    old = R.read_old()
    for M in (512, 1024):
        for F in R.FAMILIES:
            for pr in R.PICARD_RATES: assert (F, M, R.NT[F], pr) in old

def test_plan_and_guard():
    cs = R.cells([512, 1024])
    assert len(cs) == 5 * 2 * 2 * 2 and {c[2] for c in cs if c[0] == 'F4'} == {48}
    with pytest.raises(SystemExit): R.check_M([256])
    assert R.main(['plan']) == 0

def test_driver_dry_run_without_data(tmp_path, capsys):
    out = str(tmp_path / 'out'); pdir = str(tmp_path / 'prices')
    assert R.main(['runs', '--out', out, '--price-dir', pdir, '--dry-run']) == 0
    assert R.main(['prices', '--out', out, '--price-dir', pdir, '--dry-run']) == 0
    txt = capsys.readouterr().out
    assert 'cell__F4__N1024__Nt48__ML__pr0.9' in txt and 'shared F5 M=1024: to measure' in txt and '--gmres-m-max 1000' in txt
    assert not os.path.exists(out)

def _bash():
    for b in (shutil.which('bash'), r'C:\Program Files\Git\bin\bash.exe'):
        if b and os.path.exists(b) and 'System32' not in b: return b
    return None

@pytest.mark.skipif(_bash() is None, reason='no bash')
def test_submit_script_dry_run_one_qsub():
    sh = os.path.join(ROOT, 'scripts', 'submit_cost_v1_comparators_and_v2.sh')
    assert subprocess.run([_bash(), '-n', sh]).returncode == 0
    env = dict(os.environ, VENV='/nonexistent', HOI_BUNDLE=ROOT.replace('\\', '/'), HOI_CRLF_CHECK='0')   # laptop checkout is CRLF (autocrlf)
    r = subprocess.run([_bash(), sh, '--nslots', '8', '--dry-run'], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    q = [l for l in r.stdout.splitlines() if l.startswith('qsub ')]
    assert len(q) == 1 and '-pe smp 8' in q[0] and '-q ib.q' in q[0] and 'h_vmem' not in q[0] and ' -t ' not in q[0]
    r2 = subprocess.run([_bash(), sh, '--dry-run'], capture_output=True, text=True, env=env)
    assert r2.returncode != 0 and '--nslots' in r2.stderr
    r3 = subprocess.run([_bash(), sh, '--nslots', '8', '--M', '256', '--dry-run'], capture_output=True, text=True, env=env)
    assert r3.returncode != 0 and '>= 512' in r3.stderr
