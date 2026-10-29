"""ml3d/g7/tests/test_fdgate.py -- the FD gate rule v2 (29 Oct; LOG.md section 32): data.fd_verdict (per record),
data.fd_split (per split, family rule), the read-only re-evaluation (fdcheck --reeval, root and json paths) on Job 1's
REAL numbers (Slurm 27092384, final/json/fdcheck_val.json, sha256 5d18113c...).  Pure numpy, no solves, laptop seconds.
  python -B -m pytest -q ml3d/g7/tests/test_fdgate.py        (from the SI root)"""
import copy
import hashlib
import json
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if SI not in sys.path:
    sys.path.insert(0, SI)
from ml3d.g7 import data as D  # noqa: E402

K = ('e_L', 'e_L_frozen', 'full_vs_fd_rich', 'frozen_vs_fd_rich', 'L_size', 'noise_L')
# Job 1's 24 val records, copied from the fetched json: (case, rung, stored ok under rule v1, *K)
JOB1 = [
    ('HOT_A4.8_s0.086_k0.001106', 'r0', True, 3.2315319150423135e-05, 1.0, 0.0005025421985638363, 0.0005070369088722808, 8.493778902841249e-05, 2.4227607993979925e-06),
    ('HOT_A4.8_s0.086_k0.001106', 'r1', True, 2.0640124225044922e-07, 1.0, 0.0009566568152383692, 0.0065382687439827485, 0.006124684447415195, 2.0587372170751873e-08),
    ('HOT_A4.8_s0.086_k0.001106', 'r2', True, 1.6679360892441312e-05, 1.0, 0.001007217378544219, 0.0010055448460224241, 6.265189905483159e-05, 1.5419579863692304e-06),
    ('HOT_A6.8_s0.074_k0.0009512', 'r0', True, 3.300204453655609e-05, 1.0, 0.00011376955459059234, 0.00011534502191509725, 1.1482552357813223e-05, 1.8024351040630177e-05),
    ('HOT_A6.8_s0.074_k0.0009512', 'r1', True, 3.386948224867705e-07, 1.0, 0.0004743200196942754, 0.013202580198481364, 0.01297529933870296, 1.5897265937107147e-08),
    ('HOT_A6.8_s0.074_k0.0009512', 'r2', True, 4.7603754412814365e-07, 1.0, 0.0006668245368331775, 0.01488851054382844, 0.014572113221081477, 1.413077735507055e-08),
    ('KH_dU0.88_a0.032_k0.002143', 'r0', True, 0.00015103516761659565, 1.0, 0.0001088373866315473, 0.00010901904270464767, 5.827026746147499e-07, 0.0010984931937126048),
    ('KH_dU0.88_a0.032_k0.002143', 'r1', True, 5.802721117292056e-06, 1.0, 0.00010627115363965887, 0.00010012006018221697, 3.0911824509469884e-05, 1.0675077497660262e-05),
    ('KH_dU0.88_a0.032_k0.002143', 'r2', True, 1.8791418908576126e-07, 1.0, 9.219748394150677e-05, 0.0006399606049648956, 0.0006339705670931058, 3.637768641474273e-07),
    ('KH_dU1.08_a0.028_k0.001381', 'r0', True, 2.206102121791809e-05, 1.0, 7.845532705130063e-05, 7.887657234606351e-05, 1.0126495774057757e-05, 8.895174796403016e-05),
    ('KH_dU1.08_a0.028_k0.001381', 'r1', True, 1.258554879540934e-06, 1.0, 6.840349570853917e-05, 0.00033199217532293816, 0.0003287539592547491, 3.188998823897696e-06),
    ('KH_dU1.08_a0.028_k0.001381', 'r2', True, 5.908976605837549e-07, 1.0, 8.239075277762157e-05, 0.0003037689172479196, 0.00030323744945089657, 8.623354448898135e-07),
    ('SLABp_Ts0.945_w0.056_k0.6752', 'r0', True, 3.935753878922735e-06, 1.0, 0.004509667993952874, 0.004509667993952874, 2.9165248659088152e-05, 0.0001541559751341747),
    ('SLABp_Ts0.945_w0.056_k0.6752', 'r1', True, 1.1254598924432619e-08, 1.0, 0.004701351172381848, 0.007478503191913664, 0.007478227315190647, 3.5335124526387267e-07),
    ('SLABp_Ts0.945_w0.056_k0.6752', 'r2', True, 1.139628626802051e-08, 1.0, 0.004697923575679277, 0.006125965246046039, 0.006125822481930717, 2.6460038429421487e-07),
    ('SLABp_Ts1.12_w0.049_k0.6947', 'r0', True, 5.166635908863358e-09, 1.0, 0.004858576530978104, 0.009793513804408646, 0.009792828400814755, 3.322505375448405e-07),
    ('SLABp_Ts1.12_w0.049_k0.6947', 'r1', True, 3.507289669692998e-08, 1.0, 0.005970241511508566, 0.5101147116473435, 0.5101150382653845, 4.236425601505419e-09),
    ('SLABp_Ts1.12_w0.049_k0.6947', 'r2', True, 2.4893355958059952e-08, 1.0, 0.004870316416205598, 0.01911916468916277, 0.019118836844606982, 9.340076811264474e-08),
    ('TGV_V00.305_k0.0286', 'r0', False, 0.07660467814845363, 1.0, 0.00011329493152590992, 0.00011329493152590992, 4.808899137144877e-09, 0.08716522465385658),
    ('TGV_V00.305_k0.0286', 'r1', True, 0.0006364874579725199, 1.0, 0.00025958939518275426, 0.00025975549492445046, 5.441094448445759e-07, 0.00044945951629931876),
    ('TGV_V00.305_k0.0286', 'r2', True, 3.059680764629868e-05, 1.0, 0.00022082509600650162, 0.00022082509600650162, 2.812541960874142e-06, 8.101842734491557e-05),
    ('TGV_V00.38_k0.06488', 'r0', True, 0.00025734925530307483, 1.0, 0.00033206556889141394, 0.00033163280877301536, 1.0676594223411069e-06, 0.00023125563722215117),
    ('TGV_V00.38_k0.06488', 'r1', True, 4.026883620885271e-05, 1.0, 0.00031119385799420035, 0.00031119385799420035, 1.894552895314094e-06, 0.000126769601177361),
    ('TGV_V00.38_k0.06488', 'r2', True, 3.890118468448229e-06, 1.0, 0.00029305578768755414, 0.0002893942999922568, 1.2291292919842754e-05, 1.1049125358057148e-05),
]


def job1_records():
    """the records as Job 1's code wrote them (rule v1: no fd_rule / status / inconclusive / eL_x_Lsize fields)"""
    out = []
    for c, lab, ok, *v in JOB1:
        x = dict(zip(K, v), case=c, rung=lab, ok=ok, skipped=False, tol_L=0.01, n_shrink=0, rows=[])
        if not ok:
            x['reason'] = ('noise-limited: the solver-noise floor 8.7e-02 of the L-part FD is not below the tolerance '
                           '0.01')
        out.append(x)
    return out


def rec(e_L=1e-4, L_size=1e-4, noise_L=1e-5, **kw):
    x = dict(e_L=e_L, e_L_frozen=1.0, full_vs_fd_rich=1e-4, frozen_vs_fd_rich=1e-3, L_size=L_size, noise_L=noise_L,
             tol_L=D.FD_L_TOL, skipped=False, case='FAM_a', rung='r0', family='FAM')
    x.update(kw)
    return x


def judged(x):
    """a record as the rule-v2 fd_one writes it (verdict fields included)"""
    return dict(x, **D.fd_verdict(x))


# ------------------------------------------------------------------------------------------------ per record
def test_pass():
    v = D.fd_verdict(rec())
    assert v['status'] == 'pass' and v['ok'] and not v['inconclusive'] and v['fd_rule'] == D.FD_RULE, v
    assert v['eL_x_Lsize'] == pytest.approx(1e-8) and v['reason'].startswith('pass:'), v


def test_inconclusive_by_noise():
    # 3 x 0.004 = 0.012 >= tol 0.01; e_L 0.005 alone would pass, e_L 0.009 too: both inconclusive, not judged
    for e in (0.005, 0.009):
        v = D.fd_verdict(rec(e_L=e, L_size=1e-5, noise_L=0.004))
        assert v['status'] == 'inconclusive' and v['inconclusive'] and not v['ok'], v
        assert 'noise' in v['reason'] and 'L_size' not in v['reason'], v
    tol = D.FD_L_TOL                                     # the boundary: 3 x noise_L == tol is inconclusive
    v = D.fd_verdict(rec(e_L=0.005, L_size=1e-5, noise_L=tol / D.FD_NOISE_FACTOR))
    assert D.FD_NOISE_FACTOR * (tol / D.FD_NOISE_FACTOR) >= tol and v['status'] == 'inconclusive', v
    # a conclusive mismatch that would FAIL is excused only by the noise test, never by e_L itself
    v = D.fd_verdict(rec(e_L=0.009, L_size=1e-5, noise_L=0.003))         # 3 x 0.003 = 0.009 < tol: conclusive
    assert v['status'] == 'pass', v
    v = D.fd_verdict(rec(e_L=0.02, L_size=1e-6, noise_L=0.003))
    assert v['status'] == 'fail' and v['reason'].startswith('the dL/du part does not match its FD'), v


def test_inconclusive_by_L_size():
    v = D.fd_verdict(rec(e_L=0.5, L_size=5e-8, noise_L=1e-4))             # e_L * L_size = 2.5e-8 <= 1e-7
    assert v['status'] == 'inconclusive' and 'L_size' in v['reason'] and 'noise' not in v['reason'], v
    v = D.fd_verdict(rec(e_L=1e-4, L_size=D.FD_L_RESOLVE, noise_L=1e-6))  # at the threshold: conclusive
    assert v['status'] == 'pass', v


def test_option_b_failure():
    # conclusive and e_L within tol, but the absolute error e_L * L_size = 5e-4 > 1e-7: FAIL
    v = D.fd_verdict(rec(e_L=1e-3, L_size=0.5, noise_L=1e-6))
    assert v['status'] == 'fail' and not v['ok'] and 'e_L * L_size' in v['reason'], v
    # option B holds for EVERY finite record: an inconclusive one fails it too
    v = D.fd_verdict(rec(e_L=0.5, L_size=5e-7, noise_L=0.02))             # 2.5e-7 > 1e-7
    assert v['status'] == 'fail' and 'e_L * L_size' in v['reason'] and 'also inconclusive' in v['reason'], v


def test_nonfinite_fails_never_inconclusive():
    for k in D.FD_FINITE_KEYS:
        for bad in (float('nan'), float('inf'), None):
            x = rec(e_L=0.5, L_size=1e-9, noise_L=0.5)                     # would be inconclusive when finite
            x[k] = bad
            v = D.fd_verdict(x)
            assert v['status'] == 'fail' and not v['inconclusive'] and not v['ok'] and k in v['reason'], (k, bad, v)
    x = rec()
    del x['noise_L']
    assert D.fd_verdict(x)['status'] == 'fail'
    s = D.fd_split([judged(rec()), judged(rec(e_L=float('nan'), case='FAM_b'))], {'FAM'})
    assert not s['ok'] and s['n_failed'] == 1 and s['failed'] == ['FAM_b/r0'], s


def test_skipped_and_tol_contract():
    v = D.fd_verdict(D._fd_skipped('no admissible FD step'))
    assert v['status'] == 'skipped' and not v['ok'] and not v['inconclusive'], v
    with pytest.raises(ValueError):
        D.fd_verdict(rec(tol_L=0.05))


# ------------------------------------------------------------------------------------------------ per split
def test_family_without_conclusive_pass_fails():
    A = [judged(rec(case='A_1', family='A')), judged(rec(case='A_2', family='A', e_L=0.5, L_size=5e-8))]
    B = [judged(rec(case='B_1', family='B', e_L=0.5, L_size=5e-8, noise_L=0.5))]       # inconclusive only
    s = D.fd_split(A + B, {'A', 'B'})
    assert not s['ok'] and s['families_without_conclusive_pass'] == ['B'] and s['n_failed'] == 0, s
    assert s['n_passed'] == 1 and s['n_inconclusive'] == 2 and s['by_family']['B']['inconclusive'] == 1, s
    assert D.fd_split(A, {'A'})['ok']
    s = D.fd_split(A, {'A', 'C'})                         # a family with a finished run but no record: no vacuous pass
    assert not s['ok'] and s['families_without_conclusive_pass'] == ['C'], s
    s = D.fd_split([judged(D._fd_skipped('x'))], set())  # nothing completed
    assert not s['ok'] and s['n'] == 0 and 'no completed FD check' in s['problems'], s


def test_split_refuses_old_rule_and_inconsistent_verdicts():
    with pytest.raises(ValueError, match='--reeval'):
        D.fd_split(job1_records(), None)
    x = judged(rec(e_L=0.5, L_size=5e-8))                # inconclusive ...
    x['ok'] = True                                       # ... but stored as a pass
    with pytest.raises(ValueError, match='differ'):
        D.fd_split([x], None)


# ------------------------------------------------------------------------------------------------ Job 1's real numbers
def _check_job1(s):
    assert s['ok'] and s['reeval'] and s['fd_rule'] == D.FD_RULE, s['problems']
    assert (s['n'], s['n_passed'], s['n_failed'], s['n_inconclusive'], s['n_skipped']) == (24, 23, 0, 1, 0), s
    assert s['inconclusive'] == ['TGV_V00.305_k0.0286/r0'], s['inconclusive']
    assert s['by_family'] == {'HOT': dict(passed=6, failed=0, inconclusive=0, skipped=0),
                              'KH': dict(passed=6, failed=0, inconclusive=0, skipped=0),
                              'SLABp': dict(passed=6, failed=0, inconclusive=0, skipped=0),
                              'TGV': dict(passed=5, failed=0, inconclusive=1, skipped=0)}, s['by_family']
    r0 = [y for y in s['records'] if (y['case'], y['rung']) == ('TGV_V00.305_k0.0286', 'r0')][0]
    assert r0['ok_stored'] is False and r0['fd_rule_stored'] == 'v1' and r0['reason_stored'].startswith('noise-limited')
    assert 'noise' in r0['reason'] and 'L_size' in r0['reason'], r0['reason']   # both causes hold
    assert r0['eL_x_Lsize'] == pytest.approx(3.684e-10, rel=1e-3)
    ea = [y['eL_x_Lsize'] for y in s['records'] if math.isfinite(y['eL_x_Lsize'])]
    assert len(ea) == 24 and max(ea) == pytest.approx(1.789e-8, rel=1e-3)   # SLABp Ts1.12 r1 (finite-only, L016)
    # every other record keeps its rule-v1 pass
    assert all(y['ok'] == y['ok_stored'] for y in s['records'] if y is not r0)


def test_reeval_job1_numbers_in_memory():
    inp = job1_records()
    keep = copy.deepcopy(inp)
    _check_job1(D.fd_split(inp, None, reeval=True))
    assert inp == keep                                   # pure: the stored records are not modified
    # re-evaluating a re-evaluated set is idempotent (the first stored verdict is kept)
    s1 = D.fd_split(inp, None, reeval=True)
    s2 = D.fd_split(s1['records'], None, reeval=True)
    assert [y['ok_stored'] for y in s2['records']] == [y['ok_stored'] for y in s1['records']]
    assert [y['status'] for y in s2['records']] == [y['status'] for y in s1['records']]
    # and the re-evaluated set passes the plain (non-reeval) consistency path
    assert D.fd_split(s1['records'], None)['ok']


def _sha(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _tree_state(d):
    st = {}
    for a, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(a, f)
            st[p] = (_sha(p), os.stat(p).st_mtime_ns)
    return st


def test_reeval_cli_json_keeps_the_old_file(tmp_path):
    d = str(tmp_path)
    p = os.path.join(d, 'fdcheck_val.json')
    with open(p, 'w') as fh:
        json.dump(dict(records=job1_records(), n=24, n_skipped=0, tol_L=0.01, ok=False), fh)
    h0 = _sha(p)
    assert D._cli(['fdcheck', '--split', 'val', '--reeval', '--from-json', p, '--out', p]) == 0
    kept = os.path.join(d, 'fdcheck_val.rule_v1.json')
    assert _sha(kept) == h0                              # the old version, byte for byte, under a new name
    new = json.load(open(p))
    _check_job1(new)
    assert new['previous_kept_as'] == kept and new['source'] == os.path.abspath(kept)   # the input, not the new file
    h1 = _sha(p)
    assert D._cli(['fdcheck', '--split', 'val', '--reeval', '--from-json', p, '--out', p]) == 0   # a second time
    kept2 = os.path.join(d, 'fdcheck_val.rule_%s.json' % D.FD_RULE)  # named by the rule of the file it keeps
    assert _sha(kept) == h0 and _sha(kept2) == h1, os.listdir(d)
    _check_job1(json.load(open(p)))
    assert sorted(os.listdir(d)) == sorted(['fdcheck_val.json', os.path.basename(kept), os.path.basename(kept2)])
    with open(p, 'w') as fh:                              # the same rule again -> .1 (never overwritten)
        json.dump(dict(fd_rule=D.FD_RULE, records=[]), fh)
    assert D._keep_old(p) == os.path.join(d, 'fdcheck_val.rule_%s.1.json' % D.FD_RULE) and _sha(kept2) == h1
    for bad in (['fdcheck', '--split', 'val', '--from-json', kept, '--out', p],          # --from-json only with --reeval
                ['fdcheck', '--split', 'val', '--reeval', '--from-json', kept, '--root', d]):   # one record source
        with pytest.raises(SystemExit):
            D._cli(bad)


def _fake_root(root, extra_family=None):
    """Job 1's numbers as run metas (meta 'fdcheck'), the layout fdcheck reads: <root>/n2_v3_3d_base/val/<case>/<rung>"""
    root = str(root)
    for x in job1_records():
        dd = os.path.join(root, 'n2_v3_3d_base', 'val', x['case'], x['rung'])
        os.makedirs(dd)
        y = {k: v for k, v in x.items() if k not in ('case', 'rung')}
        D._wjson(os.path.join(dd, 'meta.json'), dict(finished=True, family=D._family_of(x['case']), fdcheck=[y]))
    if extra_family:                                     # a finished run of another family with no FD record
        dd = os.path.join(root, 'n2_v3_3d_base', 'val', extra_family + '_x', 'r0')
        os.makedirs(dd)
        D._wjson(os.path.join(dd, 'meta.json'), dict(finished=True, family=extra_family, fdcheck=[]))
    return root


def test_reeval_root_is_read_only_and_passes_job1(tmp_path):
    root = _fake_root(tmp_path / 'root')
    st0 = _tree_state(root)
    with pytest.raises(ValueError, match='--reeval'):    # the plain path refuses rule-v1 records
        D.fdcheck(root, 'val')
    out = str(tmp_path / 'fdcheck_val.json')
    assert D._cli(['fdcheck', '--split', 'val', '--reeval', '--root', root, '--out', out]) == 0
    _check_job1(json.load(open(out)))
    assert _tree_state(root) == st0                      # read only on the records: bytes and mtimes unchanged
    root2 = _fake_root(tmp_path / 'root2', extra_family='HOT2')              # a family with a finished run and no conclusive pass
    s = D.fdcheck(root2, 'val', reeval=True)
    assert not s['ok'] and s['families_without_conclusive_pass'] == ['HOT2'], s['problems']
    assert D._cli(['fdcheck', '--split', 'val', '--reeval', '--root', root2]) == 2

