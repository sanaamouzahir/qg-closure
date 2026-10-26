"""tests/test_job_script_lint.py -- machine checks on the mseas job scripts (scripts/*.sh), from job 1904010 (26 Oct 2026).

  compare256  every command line that runs `evaluate compare` passes the M = 256 permission the same way its ladder does
              ("${x[@]}" / "${xf[@]}" / --allow-resolution-check-256): job 1903872 (g6) and job 1904010 (g7 + g8) ran the
              unseen-equation compare at M = 256 without it, evaluate refused ("group GFKPP is evaluated at M = 256 only, with
              --allow-resolution-check-256"), and every verify / breakdown / plot stage of those equations was skipped (0 PNG)
  prices      every `evaluate prices` call of a script that is not the CREATOR of a campaign's shared tables passes
              --no-new-tables (the price dir is a copy of the shared tables; only missing keys may be appended): job 1904010
              measured new unseen-equation tables and its Cmeas moved x0.72-1.65 against g6 for identical work
  the guard   evaluate prices --no-new-tables refuses (SystemExit) when a needed (family, M) table is missing
Scripts marked SUPERSEDED (they refuse to run) are exempt."""
import os, re, glob
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = sorted(glob.glob(os.path.join(HERE, 'scripts', '*.sh')))
CREATORS = {'submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh',      # the main campaign's shared tables
            'submit_nn2_generalisation_high_q.sh',                            # the unseen-equation campaign's shared tables (job 1903872)
            'submit_cost_v1_comparators_and_v2.sh', 'submit_comparators_missing_prices.sh'}
CMD = re.compile(r'evaluate"?\s+(compare|prices)\b')


def _commands(path):
    """(lineno, logical command line) of every non-comment shell line, continuation lines joined"""
    out, buf, start = [], '', None
    with open(path, encoding='utf-8', errors='replace') as fh:
        for i, ln in enumerate(fh, 1):
            s = ln.rstrip('\n')
            if not buf and s.lstrip().startswith('#'): continue
            if start is None: start = i
            if s.endswith('\\'): buf += s[:-1] + ' '; continue
            out.append((start, buf + s)); buf, start = '', None
    return [(i, c) for i, c in out if not c.lstrip().startswith(('echo ', 'printf '))]     # messages, not commands


def _live(path):
    with open(path, encoding='utf-8', errors='replace') as fh: return 'SUPERSEDED' not in fh.read(4000)


def test_scripts_found():
    assert any(os.path.basename(p) == 'submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh' for p in SCRIPTS)


@pytest.mark.parametrize('path', SCRIPTS, ids=[os.path.basename(p) for p in SCRIPTS])
def test_compare_at_256_carries_the_permission(path):
    if not _live(path): pytest.skip('superseded script (refuses to run)')
    with open(path, encoding='utf-8', errors='replace') as fh: uses256 = 'allow-resolution-check-256' in fh.read()
    bad = [(n, c.strip()[:160]) for n, c in _commands(path) if CMD.search(c) and CMD.search(c).group(1) == 'compare' and uses256
           and not any(t in c for t in ('"${x[@]}"', '"${xf[@]}"', '--allow-resolution-check-256'))]
    assert not bad, f'{os.path.basename(path)}: evaluate compare without the M = 256 permission: {bad}'


@pytest.mark.parametrize('path', SCRIPTS, ids=[os.path.basename(p) for p in SCRIPTS])
def test_prices_never_measure_new_tables_outside_the_creators(path):
    if not _live(path) or os.path.basename(path) in CREATORS: pytest.skip('creator of shared tables / superseded')
    bad = [(n, c.strip()[:160]) for n, c in _commands(path) if CMD.search(c) and CMD.search(c).group(1) == 'prices' and '--no-new-tables' not in c]
    assert not bad, f'{os.path.basename(path)}: evaluate prices without --no-new-tables (would measure new tables): {bad}'


def test_no_new_tables_guard_refuses_a_missing_table(tmp_path, monkeypatch):
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    (tmp_path / 'csv').mkdir()
    monkeypatch.setattr(E, 'group_settings', lambda group, Mx, families=None, mode='ladder': [('F3', dict(M=int(Mx)), (8,))])
    monkeypatch.setattr(E, 'check_group_M', lambda group, Mx, allow256=False, what='evaluate': int(Mx))
    old = os.environ.get('HOI_PRICE_DIR')
    try:
        with pytest.raises(SystemExit, match='no-new-tables'):
            E.main(['prices', '--groups', 'T1hiM', '--M', '24', '--price-dir', str(tmp_path), '--arms', 'base=rHEM3-base', '--no-new-tables'])
    finally:
        if old is None: os.environ.pop('HOI_PRICE_DIR', None)
        else: os.environ['HOI_PRICE_DIR'] = old
