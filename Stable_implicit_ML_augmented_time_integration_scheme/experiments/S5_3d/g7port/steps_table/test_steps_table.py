"""Laptop tests of steps_table.py (tiny, CPU, numpy only).

Fixtures are written with the REAL writers of ml3d/g7/data.py (Recorder for the candidates, _strip + _wjson for
steps.json.gz / candidates.json.gz / meta.json, L011).  The scheme itself (rhem3, jax) cannot run on this laptop, so the
step records and pass-log dicts are built field for field as integrators/scheme/rhem3.py builds them (_passes_g7 ent
dicts, the 'three_step' rec with rec['g7']['attempts'], the 'three_step_substep_fallback' rec of _step_1d), and the
verbatim heads of a real Job 1 steps.json.gz / candidates.json.gz / r_0 _scalars from ORCD (fixture_orcd_heads.txt =
lines of job1_results/orcd_check_raw_records.txt) are parsed too.
Run:  python -m pytest -q test_steps_table.py   (from this folder; SI = the worktree root, found from this file)
"""
import gzip
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
for p in (HERE, SI):
    if p not in sys.path:
        sys.path.insert(0, p)
from ml3d.g7 import data as D  # noqa: E402
import steps_table as ST  # noqa: E402


# ------------------------------------------------------------------------------------------------ fixture builders
def g7_attempt(attempt, dnorms, reject_at=None, reject='rate_gt1', crate_p=1.0, theta=0.1, e_prev=1e-6):
    """one formula attempt as rhem3 _passes_g7 logs it with NO net (Job 1): per pass ent = {"k": it}, then d, q_phi,
    q_phi_uncapped, net_on; k > 0: rate_tested (test BEFORE the update, net off); a reject stops before c / D; else c = 0,
    D = d, q_D = |D_k| / |D_{k-1}| (k = 0: min(1, p)), bound, slow; the last pass of an accepted attempt carries stop"""
    log = []
    att = {"attempt": attempt, "passes": log, "reason": None, "crate_p_start": float(crate_p), "e_prev": float(e_prev),
           "thr": float(theta * e_prev)}
    ndD_prev = 0.0
    for it, nd_d in enumerate(dnorms):
        ent = {"k": it}
        log.append(ent)
        qphi_u = 1e-3 if it == 0 else (nd_d / ndD_prev if ndD_prev > 0 else 1.0)
        qphi = min(1.0, qphi_u)                          # Job 1 (48ad6384): builtin min(1.0, nan) = 1.0
        ent.update(d=float(nd_d), q_phi=float(qphi), q_phi_uncapped=float(qphi_u), net_on=False)
        if it > 0:
            ent["rate_tested"] = float(nd_d / ndD_prev)
        if reject_at is not None and it == reject_at and reject != 'diverged':
            ent["reject"] = reject                       # rate test: before c / D
            att["reason"] = reject
            return att
        ent.update(c=0.0, D=float(nd_d))
        srate = min(1.0, crate_p) if it == 0 else nd_d / ndD_prev
        ent.update(q_D=float(srate), bound=float(srate / (1 - srate) * nd_d) if srate < 1 else float('nan'), slow=0)
        if reject_at is not None and it == reject_at:    # Job 1: a NaN passed the rate test; the update made u
            ent["reject"] = reject                       # non-finite -> 'diverged' after q_D / bound, no stop
            att["reason"] = reject
            return att
        ndD_prev = nd_d
    if reject_at is None:
        log[-1]["stop"] = "theta"
    return att


def rec_three(t_from, dt, atts):
    """a 'three_step' record (rhem3 _step_body, rules g7) with a few arrays: _strip must drop the > 16-element one"""
    return {"t": t_from + dt, "dt": dt, "status": "accepted", "kind": "three_step", "t_from": t_from, "tight": False,
            "npass": len(atts[-1]["passes"]), "stop": "theta", "modes": ["picard"], "rho": [None],
            "rates": [0.1], "pass_bounds": [1e-7], "big_array": np.zeros(40), "small_array": np.zeros(3),
            "g7": {"attempts": atts, "retry": None, "start_kind": "rational", "q_meas_end": 0.1},
            "n_retry": int(len(atts) > 1), "n_predfb": 0, "n_subfb": 0, "n_rampsteps": 0}


def rec_fallback(t_from, dt, first, n_retry, rates, reason):
    """a 'three_step_substep_fallback' record (rhem3 _step_1d): the LAST attempt's completed passes only"""
    return {"t": t_from + dt, "dt": dt, "status": "accepted", "kind": "three_step_substep_fallback", "t_from": t_from,
            "substep_fallback": True, "fallback_reason": reason, "e_est": None, "npass": 0, "stop": "substeps",
            "modes": [], "rho": [], "rates": [], "attempt_npass": len(rates), "attempt_rates": list(rates),
            "attempt_du": [1e-6] * len(rates), "attempt_modes": ["picard"] * len(rates), "attempt_Lrefresh_at": [],
            "attempt_reason": reason, "attempt_first": first, "attempt_e_prev_used": 1e-6, "n_retry": n_retry,
            "n_predfb": 0, "n_subfb": 1, "n_rampsteps": 5, "n_starthalve": 0}


def rows_of(att, z):
    """the Recorder rows of an attempt (rhem3 drec.row, Job 1 format: q_unc = qphi_u at every k, rho NaN at k = 0), with
    ent = the SAME dict the pass log holds (the Recorder reads its later updates at confirm time)"""
    out = []
    nd_prev = 0.0
    for e in att["passes"]:
        k = e["k"]
        out.append(dict(k=k, u=z, dup=z, dup_prev=None if k == 0 else z, kappa=z[0], rate=e["q_phi_uncapped"],
                        q_in=e["q_phi_uncapped"], q_unc=e["q_phi_uncapped"],
                        rho=(e["d"] / nd_prev if (k > 0 and nd_prev > 0) else float('nan')), Lfresh=1,
                        placeholder=int(k == 0), net_on=0, dx=[0.1] * 3, ent=e))
        nd_prev = e.get("D", e["d"])
    return out


def feed(R, att, z):
    R.begin(att["attempt"], z)
    for r in rows_of(att, z):
        R.row(r)
    R.end(att["reason"] is None, att["reason"] or "theta")


def sub(R, kind, t0, h, z, n=3):
    R.sub_begin(kind, z, t0, h, z)
    for k in range(n):
        R.sub_row(dict(k=k, u=z, dup=z, dup_prev=None if k == 0 else z, kappa=z[0], rate=1.0 if k == 0 else 0.05,
                       q_unc=float('nan') if k == 0 else 0.05, rho=float('nan') if k == 0 else 0.05, Lfresh=0,
                       placeholder=int(k == 0), net_on=0, dx=[0.1] * 3, refreshed=0))
    R.sub_end(True, '', z)


def build_run(dd, nan_pass=False):
    """one synthetic run: ramp, 4 formula steps (n_dt 2: steps 0 and 2 stored), dt 0.1, Nt 7"""
    os.makedirs(dd)
    dt, t0 = 0.1, 0.0
    z = np.zeros((5, 2, 2, 2))
    R = D.Recorder(os.path.join(dd, 'spool'), 5.0 / 3.0, 'g7', parent_dt=dt)
    S = {kk: z for kk in D.HIST_KEYS}
    recs = [{"start": "ramp1d", "kind": "start_ramp1d", "status": "accepted", "t": 3 * dt, "n_rampsteps": 9}]
    sub(R, 'ramp', 0.0, dt / 16, z)
    S['t'] = 3 * dt
    R.confirm_start(S)
    # step 0 (stored): main rejected at pass 2 (rate > 1), retry accepted after 9 passes (k = 0..8)
    if nan_pass:                                         # the real Job 1 NaN shape: the NaN pass is the LAST of its attempt
        a_main = g7_attempt('main', [1e-5, 5e-6, 2.5e-6, float('nan')], reject_at=3, reject='diverged')
    else:
        a_main = g7_attempt('main', [1e-5, 5e-6, 6e-6], reject_at=2)
    a_retry = g7_attempt('retry', [1e-5 * 0.5 ** k for k in range(9)])
    feed(R, a_main, z)
    feed(R, a_retry, z)
    recs.append(rec_three(S['t'], dt, [a_main, a_retry]))
    R.confirm(S, {'u': z}, True, True, dt)
    S = dict(S, t=S['t'] + dt)
    # step 1 (not stored): one accepted attempt, 3 passes, q = 0.05
    a1 = g7_attempt('main', [1e-5, 5e-7, 2.5e-8])
    feed(R, a1, z)
    recs.append(rec_three(S['t'], dt, [a1]))
    R.confirm(S, {'u': z}, True, False, dt)
    S = dict(S, t=S['t'] + dt)
    # step 2 (stored): redone by sub-steps; main + retry rejected
    a2m = g7_attempt('main', [1e-5, 2e-5], reject_at=1)
    a2r = g7_attempt('retry', [1e-5, 1.5e-5], reject_at=1)
    feed(R, a2m, z)
    feed(R, a2r, z)
    sub(R, 'fallback', S['t'], dt / 16, z)
    # the rejecting pass never enters attempt_rates (rhem3 hist): rates of the completed passes only, all <= 1
    recs.append(rec_fallback(S['t'], dt, False, 1, [1.0, 0.6],
                             'StepFail: g7: the retry from uQ was rejected too (rate_gt1 at pass 2 (rate 1.5))'))
    R.confirm(S, {'u': z}, False, True, dt)
    S = dict(S, t=S['t'] + dt)
    # step 3 (not stored): sub-step fallback with 9 completed passes on the last attempt
    recs.append(rec_fallback(S['t'], dt, False, 1, [1.0] + [0.5] * 8,
                             'StepFail: g7: the retry from uH was rejected too (slow_cap at pass 9 (rate 0.99))'))
    R.confirm(S, {'u': z}, False, False, dt)
    T = 7 * dt
    three = [i for i, x in enumerate(R.cand) if x['kind'] == 'three']
    sel = [three[0], three[8], three[9]]                 # retry k0; main k1 (0.5), main k2 (1.2) (acc rows come first)
    meta = dict(dt=dt, Nt=7, n_dt=2, t0=t0, T=T, T_end=T, kmax=D.KMAX, selected_rows=sel, finished=True,
                n_stored_steps=R.n_stored, n_skipped_steps=R.n_skipped, counters={'n_subfb': 2})
    D._wjson(os.path.join(dd, 'candidates.json.gz'), R.cand, gz=True)
    D._wjson(os.path.join(dd, 'steps.json.gz'), D._strip(recs), gz=True)
    D._wjson(os.path.join(dd, 'meta.json'), meta)
    shutil.rmtree(R.d, ignore_errors=True)               # the writer's own spool (generate_run removes it the same way)
    return dict(a_main=a_main, a_retry=a_retry, a1=a1, R=R, sel=sel)


@pytest.fixture
def tree():
    d = tempfile.mkdtemp(prefix='st_')
    root = os.path.join(d, 'records', 'n2_v3_3d_base')
    info = build_run(os.path.join(root, 'train', 'CASEA', 'r0'))
    build_run(os.path.join(root, 'train', 'CASEA', 'r1'))
    os.remove(os.path.join(root, 'train', 'CASEA', 'r1', 'steps.json.gz'))      # a run with a missing file
    build_run(os.path.join(root, 'val', 'CASEB', 'r0'), nan_pass=True)
    vb = os.path.join(root, 'val', 'CASEB', 'r1')
    os.makedirs(vb)
    with open(os.path.join(vb, 'steps.json.gz'), 'wb') as fh:              # a corrupt gzip
        fh.write(b'not gzip')
    with open(os.path.join(root, 'train', '_chain.json'), 'w') as fh:
        fh.write('{}')
    yield d, root, info
    shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ tests
def test_third_of_is_data_third_of():
    for t in np.linspace(-0.2, 1.3, 151):
        for (a, b) in ((0.0, 1.0), (0.3, 0.7), (0.0, 1e-9)):
            assert ST.third_of(t, a, b) == D.third_of(t, a, b)
    assert ST.KMAX_DEFAULT == D.KMAX
    assert set(D.ENT_KEYS) >= {'d', 'D', 'q_D', 'q_phi_uncapped', 'reject', 'stop'}


def test_fstats_nan_safe():
    with pytest.raises(ST.NoFinite):
        ST.fstats([float('nan'), None, float('inf')])
    s = ST.fstats([float('nan'), 0.2, 2.0, 0.05])
    assert s['n'] == 3 and s['n_nonfinite'] == 1 and s['min'] == 0.05 and s['max'] == 2.0
    assert s['frac_ge1'] == pytest.approx(1 / 3) and s['frac_ge01'] == pytest.approx(2 / 3)
    e = ST.stats_or_empty([float('nan')])
    assert e['n'] == 0 and e['median'] is None and 'no finite' in e['empty']
    assert ST.band_of(float('nan'), 3) == 'no_value' and ST.band_of(0.5, 0) == 'k0'
    assert [ST.band_of(q, 1) for q in (0.0, 0.01, 0.099, 0.1, 0.4, 0.999, 1.0, 7.0)] == [
        '<0.01', '0.01-0.1', '0.01-0.1', '0.1-0.4', '0.4-1', '0.4-1', '>=1', '>=1']


def test_full_table(tree, capsys):
    d, root, info = tree
    out = os.path.join(d, 'job1_steps_table', 'run_test')
    assert ST.main(['--root', root, '--out', out]) == 0
    txt = capsys.readouterr().out
    for f in ('steps_table.csv', 'steps_table.json', 'STEPS_TABLE.md'):
        assert os.path.isfile(os.path.join(out, f)) and ('== wrote %s' % os.path.join(out, f)) in txt
    J = json.load(open(os.path.join(out, 'steps_table.json')))
    runs = {(r['split'], r['case'], r['rung']): r for r in J['runs']}
    assert set(runs) == {('train', 'CASEA', 'r0'), ('train', 'CASEA', 'r1'), ('val', 'CASEB', 'r0'),
                         ('val', 'CASEB', 'r1')}
    r = runs[('train', 'CASEA', 'r0')]
    assert r['status'] == 'ok', (r['status'], r['errors'], r.get('check_mismatch'))
    S, C = r['steps'], r['cands']
    assert S['kinds'] == {'start_ramp1d': 1, 'three_step': 2, 'three_step_substep_fallback': 2}
    A = S['attempts']
    assert (A['total'], A['accepted'], A['rejected']) == (7, 2, 5)
    assert A['per_step_hist'] == {'1': 1, '2': 3} and A['fallback_attempts_not_logged'] == 2
    assert A['divergent_three_step'] == 1                                   # main of step 0: qphi = 1.2
    assert S['reject_reasons'] == {'rate_gt1': 1}
    assert S['fallback_reasons'] == {'rate_gt1': 1, 'slow_cap': 1}
    assert S['passes_accepted']['max'] == 9 and S['passes_accepted']['min'] == 3
    assert S['passes_rejected']['n'] == 1 and S['passes_rejected']['max'] == 3
    assert S['passes_k_gt_kmax'] == 2 and S['k_max_seen'] == 8 and S['attempts_over_kmax_plus1_passes'] == 1
    assert S['fallback_last_attempt_over_kmax_plus1_passes'] == 1
    assert S['fallback_last_attempt_q']['n'] == 9 and S['fallback_last_attempt_q']['max'] == 0.6
    # reviewer B1: the rejecting pass is never in attempt_rates, so a rate_gt1 fallback is divergent by its REASON
    assert A['fallback_last_attempt_divergent'] == 1 and A['fallback_attempts'] == 4
    assert ST.fallback_divergent('StepFail: run failed: the sub-step result is non-finite or blown up', [])
    assert not ST.fallback_divergent('StepFail: g7: ... (slow_cap at pass 9 (rate 0.99))', [0.5, 0.99])
    # strict secants: retry passes are q = 0.5 exactly; main pass 1 is 0.5, pass 2 is 1.2 (no D: q not formed); step 1 0.05
    assert S['q_not_formed'] == 1
    qa = S['q_all']
    assert qa['qphi']['n'] == 2 + 8 + 2 and qa['q']['n'] == 1 + 8 + 2
    assert qa['qphi']['max'] == pytest.approx(1.2) and qa['q']['max'] == pytest.approx(0.5)
    assert qa['qphi']['frac_ge1'] == pytest.approx(1 / 12)
    assert qa['q']['n_nonfinite'] == 0                   # a never-formed q_k is counted apart, not a NaN in the population
    # thirds: T_end 0.7, steps start at 0.3 (third 1) and 0.4 (third 1): third 0 and 2 empty, reported as n = 0
    assert S['q_per_third']['qphi'][0]['n'] == 0 and S['q_per_third']['qphi'][1]['n'] == 12
    assert S['q_per_third']['qphi'][2]['n'] == 0 and S['q_per_third']['qphi'][2]['median'] is None
    assert S['consistency']['max_rel_qphi_strict_vs_stored'] == 0.0
    assert S['consistency']['max_rel_q_strict_vs_stored'] == 0.0
    # candidates: kmax cut, stored steps only, trace == candidates on the stored three-step step
    assert C['k_max'] == D.KMAX and C['anomalies'] == {}
    assert r['checks']['trace_eq_candidates_on_stored_steps'] is True
    assert r['checks']['stored_three_step_passes_k_le_kmax_trace'] == 3 + 7
    assert r['checks']['formula_steps_plus_3_ramp_levels_eq_Nt'] is True
    assert r['checks']['stored_plus_skipped_eq_formula_plus_start'] is True
    assert r['checks']['fallback_steps_eq_counter_n_subfb'] is True
    # reviewer NB3: stored by the writer's rule i % n_dt == 0 (not from the candidates themselves)
    assert r['checks']['candidate_steps_subset_of_rule_stored'] is True
    assert r['checks']['rule_stored_steps_without_candidate_rows'] == 0 and S['n_formula_rule_stored'] == 2
    # reviewer B2: candidates by third, split by step_fallback (step 0 at t 0.3 -> third 1; step 2 at t 0.5 -> third 2)
    qc = C['q_per_third']
    assert qc['formula_steps']['qphi'][1]['n'] == 8 and qc['formula_steps']['q'][1]['n'] == 7
    assert qc['fallback_steps']['qphi'][2]['n'] == 2 and qc['fallback_steps']['qphi'][2]['max'] == 2.0
    assert qc['fallback_steps']['q'][2]['n'] == 0                           # both attempts rate-rejected at pass 1
    assert C['consistency']['max_rel_qphi_strict_vs_q_unc'] == 0.0 and C['consistency']['max_rel_q_strict_vs_q_D'] == 0.0
    bc, bd, bl = C['bands_candidates'], C['bands_drawn'], C['bands_left_out']
    # three-step candidates: step 0 main (k0, 0.5, 1.2) + retry k0..6 (0.5 x 6) + step 2 main/retry (k0, 2.0 / 1.5)
    assert bc['qphi'] == {'<0.01': 0, '0.01-0.1': 0, '0.1-0.4': 0, '0.4-1': 7, '>=1': 3, 'k0': 4, 'no_value': 0}
    assert bc['q'] == {'<0.01': 0, '0.01-0.1': 0, '0.1-0.4': 0, '0.4-1': 7, '>=1': 0, 'k0': 4, 'no_value': 3}
    sel = info['sel']
    cand = D._rjson(os.path.join(root, 'train', 'CASEA', 'r0', 'candidates.json.gz'))
    assert [int(cand[i]['k']) for i in sel] == [0, 1, 2]
    assert bd['qphi']['k0'] == 1 and bd['qphi']['0.4-1'] == 1 and bd['qphi']['>=1'] == 1
    assert all(bl['qphi'][b] == bc['qphi'][b] - bd['qphi'][b] for b in ST.BAND_KEYS)
    assert S['bands_k_gt_kmax_stored']['qphi']['0.4-1'] == 2 and S['bands_k_gt_kmax_all']['q']['0.4-1'] == 2
    assert C['bands_one_step_qphi']['0.01-0.1'] == 4 and C['bands_one_step_qphi']['k0'] == 2
    # missing file / missing dir / corrupt file: counted, never a crash
    r1 = runs[('train', 'CASEA', 'r1')]
    assert r1['status'] == 'partial' and 'missing steps.json.gz' in r1['errors'] and r1['steps'] is None
    rb = runs[('val', 'CASEB', 'r1')]
    assert rb['status'] == 'unread' and any('unreadable steps.json.gz' in e for e in rb['errors'])
    miss = {(x.get('split'), x.get('case'), x.get('rung')) for x in J['missing']}
    assert ('train', 'CASEA', 'r2') in miss and ('val', 'CASEB', 'r2') in miss
    # NaN pass, the real Job 1 shape (d = D = q_D = NaN, q_phi = 1.0, rejected 'diverged' after the update, no stop):
    # divergent, no_value band, stats over finite entries only
    rn = runs[('val', 'CASEB', 'r0')]
    assert rn['status'] == 'ok', (rn['status'], rn.get('check_mismatch'))
    assert rn['steps']['attempts']['divergent_three_step'] == 1
    assert rn['steps']['reject_reasons'] == {'diverged': 1}
    assert rn['steps']['q_all']['qphi']['n_nonfinite'] == 1 and rn['steps']['q_all']['qphi']['n'] == 12
    assert rn['steps']['q_all']['q']['n_nonfinite'] == 1 and rn['steps']['q_all']['q']['n'] == 12
    assert rn['cands']['bands_candidates']['qphi']['no_value'] == 1
    assert all(math.isfinite(v) for v in (rn['steps']['q_all']['qphi']['median'], rn['steps']['q_all']['q']['p90']))
    # CSV: one row per run (no pooled row), MD has the tables and the footnote
    import csv
    rows = list(csv.DictReader(open(os.path.join(out, 'steps_table.csv'), encoding='utf-8')))
    assert len(rows) == 4 and rows[0]['passes_k_gt_kmax'] == '2'
    assert float(rows[0]['qphi_all_max']) == pytest.approx(1.2)
    md = open(os.path.join(out, 'STEPS_TABLE.md'), encoding='utf-8').read()
    for s in ('Are passes beyond 6 logged?', 'Table 1.', 'Table 3b.', 'Table 4.', 'Table 5.', 'Footnote',
              'largest pass index seen there is k = 8', 'Format proof: the keys of the first three-step pass record '
              'read: D, bound, c, d, k, net_on'):
        assert s in md, s
    assert 'nan' not in open(os.path.join(out, 'steps_table.json')).read().lower().replace('nonfinite', '')
    # never overwritten
    assert ST.main(['--root', root, '--out', out]) == 2


def test_dry_run_writes_nothing_and_refuses_inside(tree, capsys):
    d, root, _ = tree
    out = os.path.join(d, 'job1_steps_table', 'run_dry')
    assert ST.main(['--root', root, '--out', out, '--dry-run']) == 0
    txt = capsys.readouterr().out
    assert not os.path.exists(out)
    assert txt.count('== would read ') == 4 and 'steps.json.gz MISSING' in txt and 'nothing written' in txt
    assert ST.main(['--root', root, '--out', os.path.join(root, 'train', 'x')]) == 2
    assert ST.main(['--root', root, '--out', os.path.join(d, 'records', 'y')]) == 2
    assert not os.path.exists(os.path.join(d, 'records', 'y'))


def _heads():
    with open(os.path.join(HERE, 'fixture_orcd_heads.txt'), encoding='utf-8') as fh:
        L = fh.read().splitlines()
    sc = json.loads(L[0][len('scalars keys '):])
    steps_txt = L[L.index('### steps head') + 1]
    cand_txt = L[L.index('### cand head') + 1]
    return sc, steps_txt, cand_txt


def test_real_orcd_heads():
    """the real Job 1 formats: the ramp record and the first sub-step fallback record of a steps.json.gz (verbatim; the
    2500-character head ends inside the fallback record's counters, closed here), the first candidates (one-step ramp
    rows, verbatim) and a real three-step row (r_0 _scalars minus the draw-time keys)"""
    sc, steps_txt, cand_txt = _heads()
    cut = steps_txt.rindex(', "n_gate_off":')
    steps = json.loads(steps_txt[:cut] + '}]')
    assert [s['kind'] for s in steps] == ['start_ramp1d', 'three_step_substep_fallback']
    S = ST.read_steps(steps, 0.0, 1.0, 6, 1)
    assert S['k_max_seen'] is None and S['stored_trace_k_le_kmax'] == 0           # no three-step step in this head
    assert S['attempts']['fallback_last_attempt_divergent'] == 0                  # _PredFallback: not a divergence
    assert S['n_ramp'] == 1 and S['n_fallback'] == 1 and S['steps_three'] == 0
    assert S['attempts']['total'] == 1 and S['attempts']['rejected'] == 1       # first step: one attempt only
    assert S['fallback_reasons'] == {'first step: _PredFallback': 1}
    assert S['fallback_last_attempt_q']['n'] == 2
    assert S['fallback_last_attempt_q']['max'] == pytest.approx(0.7364772992951384)
    assert S['passes_accepted']['n'] == 0 and S['q_all']['qphi']['n'] == 0      # no pass log on a fallback step
    cand = json.loads(cand_txt[:cand_txt.rindex(', {"k"')] + ']')
    assert len(cand) == 3 and all(c['kind'] == 'one' for c in cand)
    draw_keys = ('sd_field', 'su_field', 'third', 'ustar_start', 'nk_res', 'nk_its', 'nk_vs_accepted', 'has_target',
                 'e_k', 'q_exact', 'newton_rel', 'newton_its', 'newton_ok', 'newton_L_not_at_iterate',
                 'd_recompute_rel', 'newton_jacobian')
    row0 = {k: v for k, v in sc.items() if k not in draw_keys}
    row1 = dict(row0, k=1.0, d=row0['d'] * 0.3, D=row0['D'] * 0.3, q_unc=0.3, q_phi_uncapped=0.3, q_D=0.3,
                pos=row0['pos'] + 1)
    C = ST.read_cands(cand + [row0, row1], {'selected_rows': [3]}, 6)
    assert C['n_three'] == 2 and C['n_one'] == 3 and C['anomalies'] == {'selected_row_pos_mismatch': 1}
    assert C['bands_candidates']['qphi']['k0'] == 1 and C['bands_candidates']['qphi']['0.1-0.4'] == 1
    assert C['consistency']['max_rel_qphi_strict_vs_q_unc'] == pytest.approx(0.0, abs=1e-15)
    assert C['bands_one_step_qphi']['k0'] == 3


def test_sha_file_matches():
    """SHA256.txt (the slurm gate) pins the current bytes of the job's own files"""
    import hashlib
    want = {}
    with open(os.path.join(HERE, 'SHA256.txt')) as fh:
        for line in fh:
            h, f = line.split()
            want[f.lstrip('*')] = h
    assert set(want) == {'steps_table.py', 'steps_table.slurm'}
    for f, h in want.items():
        with open(os.path.join(HERE, f), 'rb') as fh:
            assert hashlib.sha256(fh.read()).hexdigest() == h, f
