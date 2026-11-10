"""test_herm_plots_allcases.py -- (9 Nov 2026) every case is plotted: the campaign folder merge (job 1904765 + the missing-resolution
run folders), the coverage file, and no silent skip. SYNTHETIC per-case JSONs in a temporary folder that is deleted; no simulation.
Optional real-data check: set HERM_REAL_JSON to the campaign json folder (or a run folder) of job 1904765; it renders --exact-only
(a few minutes) and asserts every low-q (case, M) is in the manifest.  python test_herm_plots_allcases.py  (or pytest)"""
import os, sys, json, csv, shutil, tempfile, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import herm_plots_v2 as V
from test_herm_plots_v2_exact import with_searches
from test_hermes_plots import synth_case

RUN_OLD = 'run_2026-11-03_2217_rules_g7_20261024_halves'
RUN_LOW = 'run_2026-11-12_0900_rules_g7_20261024_halves_missingM_lowq'
RUN_HIGH = 'run_2026-11-12_0901_rules_g7_20261024_halves_missingM_highq'
LOW, HIGH, SINGLE = 'fisher_kpp__fisherkpp', 'buckley_leverett__buckleyleverett', 'zeldovich_stiff_reaction_control__zeldovich__r_40'


def put(folder, stem, M, q):
    """one synthetic per-case file; every HERM run gets measured q = q (low / high class)"""
    d = with_searches(synth_case(stem, M))
    for r in d['rows']:
        if r['scheme'] == V.JSON_HERM: r['q_map'] = q
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, f'{stem}__M{M}.json')
    with open(p, 'w') as fh: json.dump(d, fh)
    return p


def campaign(tmp):
    """the campaign folder as it will be on mseas after the missing-resolution jobs: the old run folder (two M per setting, one
    single-M setting), a low-q and a high-q missing-M run folder, and folders that must NOT be read"""
    C = os.path.join(tmp, 'plain_picard_halves_g7_vs_comparators')
    for M in (256, 1024): put(os.path.join(C, RUN_OLD), LOW, M, 0.2); put(os.path.join(C, RUN_OLD), HIGH, M, 0.7)
    put(os.path.join(C, RUN_OLD), SINGLE, 256, 0.3)
    for M in (512, 2048): put(os.path.join(C, RUN_LOW), LOW, M, 0.2)
    put(os.path.join(C, RUN_HIGH), HIGH, 512, 0.7)
    put(os.path.join(C, 'run_2026-11-06_1200_rules_g10_1d'), LOW, 4096, 0.2)        # another rule set: never merged
    put(os.path.join(C, 'notes'), LOW, 8192, 0.2)
    return C


def test_merge_campaign_folder(tmp=None):
    tmp = tmp or tempfile.mkdtemp(prefix='herm_allcases_test_')
    try:
        C = campaign(tmp)
        assert [os.path.basename(d) for d in V.run_dirs(C)] == [RUN_OLD, RUN_LOW, RUN_HIGH]
        cases = V.load([C])
        got = collections.defaultdict(list)
        for c in cases: got[c['case_stem']].append(c['M'])
        assert sorted(got[LOW]) == [256, 512, 1024, 2048] and sorted(got[HIGH]) == [256, 512, 1024] and got[SINGLE] == [256]
        assert len(cases) == 8
        # an explicit run folder still reads only itself
        assert len(V.load([os.path.join(C, RUN_OLD)])) == 5
        # a (case, M) in two run folders is refused, never silently picked
        put(os.path.join(C, RUN_HIGH), LOW, 256, 0.2)
        try: V.load([C]); raise AssertionError('duplicate (case, M) accepted')
        except V.InputError as e: assert 'appears twice' in str(e) and RUN_OLD in str(e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def coverage_rows(out):
    return list(csv.DictReader(open(os.path.join(out, 'coverage_herm_plots_v2.csv'), encoding='utf-8')))


def test_every_case_in_manifest(tmp=None):
    """every (case, M), low q first of all, is drawn by every core kind or carries a stated reason; the coverage file has one row
    per (case, M) with the right q class; the manifest names every case's file"""
    tmp = tmp or tempfile.mkdtemp(prefix='herm_allcases_test_')
    try:
        C = campaign(tmp)
        for mode, extra in (('exact_only', dict(exact_only=True)), ('full', dict(exact=True))):
            out = os.path.join(tmp, 'plots_' + mode)
            rc, o = V.run([C], out, regimes=[LOW, HIGH], flat=True, echo=lambda s: None, **extra)
            assert rc == 0, (mode, o.bad)
            rows = coverage_rows(out)
            assert len(rows) == 8 and len({(r['case_stem'], r['M']) for r in rows}) == 8
            cls = {(r['case_stem'], int(r['M'])): r['q_class'] for r in rows}
            assert all(v == 'low q' for (s, _), v in cls.items() if s in (LOW, SINGLE))
            assert all(v == 'high q' for (s, _), v in cls.items() if s == HIGH)
            assert {r['run_folder'] for r in rows} == {RUN_OLD, RUN_LOW, RUN_HIGH}
            man = list(csv.DictReader(open(os.path.join(out, 'manifest_herm_plots_v2.csv'), encoding='utf-8')))
            by = collections.defaultdict(set)
            for m in man:
                for b in m['data_files'].split(';'): by[b].add(m['kind'])
            core = V.CORE_KINDS['exact'] + (() if mode == 'exact_only' else V.CORE_KINDS['plain'])
            for r in rows:
                for k in core:
                    if k == 'exact_ratio_at_equal_error_vs_M' and r['case_stem'] == SINGLE:
                        assert k not in by[r['json_file']] and 'only one resolution' in r['kinds_not_drawn_and_why']; continue
                    assert k in by[r['json_file']], (mode, r['json_file'], k)
            # the low-q setting now spans four M from two run folders: its ratio-vs-M curves have four points
            low_vsM = [m for m in man if m['kind'] == 'exact_ratio_at_equal_error_vs_M' and f'{LOW}__M2048.json' in m['data_files']]
            assert low_vsM and all(f'{LOW}__M256.json' in m['data_files'] for m in low_vsM)
            assert 'all_cases_all_runs' in ' '.join(m['png'] for m in man if m['kind'] == 'exact_ratio_at_equal_error_vs_q')
            names = os.listdir(out)
            assert all(n.endswith('.png') or n in ('captions.txt', 'manifest_herm_plots_v2.csv', 'coverage_herm_plots_v2.csv', 'startfree_cost_rows.csv',
                                                 'startfree_pairs.csv')
                       for n in names)
        # a silent skip is an error: a core kind that drew nothing for a case with HERM runs and recorded no reason
        real = V.k_exact_vs_dt
        V.k_exact_vs_dt = lambda o, c, norm, b: None if c['case_stem'] == LOW else real(o, c, norm, b)
        try:
            rc, o = V.run([C], os.path.join(tmp, 'silent'), regimes=[LOW, HIGH], flat=True, exact_only=True, echo=lambda s: None)
            assert rc == 3
        finally:
            V.k_exact_vs_dt = real
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_real_data_every_low_q_case(tmp=None):
    """runs only when HERM_REAL_JSON is set (laptop check on the fetched job-1904765 JSONs)"""
    src = os.environ.get('HERM_REAL_JSON')
    if not src: return
    tmp = tmp or tempfile.mkdtemp(prefix='herm_allcases_real_')
    try:
        out = os.path.join(tmp, 'real')
        rc, o = V.run([src], out, flat=True, exact_only=True, echo=lambda s: None)
        assert rc == 0, o.bad
        rows = coverage_rows(out)
        man = list(csv.DictReader(open(os.path.join(out, 'manifest_herm_plots_v2.csv'), encoding='utf-8')))
        by = collections.defaultdict(set)
        for m in man:
            for b in m['data_files'].split(';'): by[b].add(m['kind'])
        nM = collections.Counter(r['case_stem'] for r in rows)
        low = [r for r in rows if int(r['low_q_runs']) > 0]
        assert low
        for r in low:
            assert {'exact_work_at_equal_error_vs_dt', 'exact_ratio_at_equal_error_vs_dt_full'} <= by[r['json_file']], r['json_file']
            if nM[r['case_stem']] >= 2: assert 'exact_ratio_at_equal_error_vs_M' in by[r['json_file']], r['json_file']
            assert 'exact_ratio_at_equal_error_vs_q' in by[r['json_file']], r['json_file']
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    test_merge_campaign_folder(); test_every_case_in_manifest(); test_real_data_every_low_q_case()
    print('test_herm_plots_allcases: OK')
