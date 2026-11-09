"""test_hermes_1d_missing_M.py -- laptop checks (seconds, NO simulation) of the missing-resolution lane. NOT run by the job.
  python -m pytest -q test_hermes_1d_missing_M.py      (the package HighOrderIntegration importable; ../hermes_1d_rerun beside)"""
import os, sys, json, importlib

HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun')
if HERE not in sys.path: sys.path.insert(0, HERE)
import hermes_cases as MC
import missing_job as MJ

R = MC.R
# the (key, M) cells job 1904765 ran (its 52 JSON files), as listed on mseas 9 Nov 2026
RAN = {('F1_n0p7', M) for M in MC.FULL_M} | {('F1_n1', M) for M in MC.FULL_M} | {('F1_n3', M) for M in MC.FULL_M} | \
      {('F2_n1', M) for M in MC.FULL_M} | {('F3_sindecay_n0', M) for M in MC.FULL_M} | {('F5_S10_k0p02_n1', M) for M in MC.FULL_M} | \
      {('F5_S10_k0p02_n0p7', M) for M in MC.FULL_M} | {('F6_n0p7', M) for M in MC.FULL_M} | {('F6_n3', M) for M in MC.FULL_M} | \
      {('F8_buckley_leverett', 256), ('F8_buckley_leverett', 1024), ('F8_buckley_leverett_T0p5', 1024), ('F8_buckley_leverett_sharp', 1024),
       ('F11_cubic_flux', 256), ('F11_cubic_flux', 1024), ('F9_zeldovich', 256), ('F9_zeldovich', 1024), ('F9_zeldovich_stiff_r40', 256),
       ('F7_fisher_kpp', 256), ('F7_fisher_kpp', 1024), ('F3_steep_shock', 512), ('F3_steep_shock', 1024), ('F4_two_front', 256),
       ('F4_two_front', 1024), ('F4_two_front_diffusive', 1024)}


def cells(tier):
    return [(c['key'], c['M']) for c in MC.all_cases(which=tier)]


def test_rerun_registry_is_the_deployed_one():
    import hashlib
    sha = hashlib.sha256(open(os.path.join(RERUN, 'hermes_cases.py'), 'rb').read()).hexdigest()
    assert sha == '0caeb4b1d4f35479d004944d6dde28f1172cf8d1bd958dfdcbf0541949b17373', sha     # job 1904765's manifest entry
    assert len(RAN) == 52 and {(c['key'], c['M']) for c in R.all_cases()} == RAN


def test_missing_cells_complete_every_case_and_never_repeat_one():
    lo, hi = cells('lowq'), cells('highq')
    assert len(lo) == 8 and len(hi) == 16 and not set(lo) & set(hi)
    assert not (set(lo) | set(hi)) & RAN
    keys = {k for tab in (R.PART1, R.PART2) for k, *_ in tab}
    assert len(keys) == 19
    for k in keys:
        assert {M for kk, M in RAN | set(lo) | set(hi) if kk == k} == set(MC.FULL_M), k
    assert set(MC.TIERS['lowq']) | set(MC.TIERS['highq']) == {k for k, v in MC.missing_grids().items() if v}
    assert sorted(lo) == sorted([('F7_fisher_kpp', 512), ('F7_fisher_kpp', 2048), ('F11_cubic_flux', 512), ('F11_cubic_flux', 2048),
                                 ('F9_zeldovich', 512), ('F9_zeldovich', 2048), ('F3_steep_shock', 256), ('F3_steep_shock', 2048)])


def test_cells_are_the_rerun_settings_at_the_new_M():
    """same kwargs, ladder, family, group words, part and comparators as job 1904765's cells of that setting; only M differs"""
    tabs = {k: (p, g, f, kw, lad) for p, tab in ((1, R.PART1), (2, R.PART2)) for k, g, f, kw, _Ms, lad in tab}
    old = {c['key']: c for c in R.all_cases()}
    before = (R.PART1, R.PART2)
    for t in MC.TIERS:
        for c in MC.all_cases(which=t):
            p, g, f, kw, lad = tabs[c['key']]
            assert c['kw'] == dict(kw, M=c['M']) and c['ladder'] == tuple(lad) and c['family'] == f and c['group_words'] == g
            assert c['part'] == p and c['case_id'] == f"{c['key']}__M{c['M']}"
            assert c['setting'] == json.dumps(dict(kw, M=c['M']), sort_keys=True)
            assert MC.comparators_for(c) == R.comparators_for(old[c['key']]) == R.COMPARATORS
    assert (R.PART1, R.PART2) == before                    # the rerun's tables are restored
    assert MC.all_cases(only={'F7_fisher_kpp__M2048'}, which='lowq')[0]['M'] == 2048


def test_stems_match_job_1904765_files():
    """the new JSON of a cell carries the stem of its setting's existing files (one stem across M), and every setting builds"""
    old = {c['key']: c for c in R.all_cases()}
    for t in MC.TIERS:
        cs = MC.all_cases(which=t)
        assert MC.check_cases(cs) == []
        for c in cs: assert MC.case_stem(c) == R.case_stem(old[c['key']])


def test_launcher_binds_the_rerun_driver_to_this_case_list(monkeypatch):
    monkeypatch.setenv('HERMES_MISSING_TIER', 'lowq')
    for m in ('hermes_job', 'hermes_core', 'hermes_scheme'): sys.modules.pop(m, None)
    HC, JB = MJ.load()
    assert HC is MC and JB.HC is MC
    assert os.path.dirname(os.path.abspath(JB.__file__)) == os.path.abspath(RERUN)
    import hermes_core as CO
    assert os.path.dirname(os.path.abspath(CO.__file__)) == os.path.abspath(RERUN)
    assert JB.RULES == 'g7_20261024' and CO.SCHEMA == 'hermes_1d_rerun_v1'
    assert [c['case_id'] for c in JB.HC.all_cases()] == [c['case_id'] for c in MC.all_cases(which='lowq')]
