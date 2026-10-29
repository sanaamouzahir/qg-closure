"""test_fdcheck_tgv_r0.py -- laptop tests of the FD-check confirmation driver, run against the REAL 48ad6384 modules (the
driver refuses any other bytes, so these tests must run in a tree holding them: a `git archive 48ad6384` extraction with
this folder copied in).  CPU, seconds to minutes.
  (1) the pre-registered rule on synthetic inputs (every branch, the boundaries, non-finite and missing values);
  (2) end to end on the 4^3 toy (ml3d.toy3d): data.generate writes a real Job-1-style record (meta fdcheck, r_0.npz),
      the driver rebuilds its history, reproduces un / dup and data.fd_one, sweeps tol x eps x direction, writes the json;
  (3) end to end on the real family point TGV_V00.305_k0.0286 at 8^3 (JAX-Fluids context, MG-GMRES shifted solves, the
      jaxfluids_heat.SOLVE_TOL path the GPU job sweeps), smoke-capped run;
  (4) the dry run (no jax) on the toy record, and the gate refusal on one changed byte.
  JAX_PLATFORMS=cpu INTEGRATORS_EXPERIMENTS=<SI>/experiments python -B -m pytest -q -s <this file>     (from the SI root)"""
import importlib
import json
import math
import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if SI not in sys.path:
    sys.path.insert(0, SI)
sys.path.insert(0, HERE)
import fdcheck_tgv_r0 as F  # noqa: E402

TOLS = ['1e-11', '1e-12', '1e-13']


# ------------------------------------------------------------------------------------------------ (1) the rule
def test_rule_synthetic():
    r = F.rule({1e-11: 0.77, 1e-12: 0.077, 1e-13: 0.0077})
    assert r['verdict'] == 'NOISE' and abs(r['drops'][0] - 10) < 1e-9, r
    assert F.rule({1e-11: 0.06, 1e-12: 0.02, 1e-13: 0.02 / 3})['verdict'] == 'NOISE'          # boundaries: 3x, 3x
    assert F.rule({1e-11: 0.18, 1e-12: 0.06, 1e-13: 0.02})['verdict'] == 'NOISE'              # e_L(1e-13) == 0.02
    assert F.rule({1e-11: 0.0766, 1e-12: 0.0766, 1e-13: 0.0766})['verdict'] == 'REAL ERROR'  # flat at the Job 1 value
    assert F.rule({1e-11: 0.5, 1e-12: 0.2, 1e-13: 0.05})['verdict'] == 'REAL ERROR'          # e_L(1e-13) == 0.05
    assert F.rule({1e-11: 0.03, 1e-12: 0.03, 1e-13: 0.03})['verdict'] == 'INCONCLUSIVE'      # between, flat
    assert F.rule({1e-11: 0.1, 1e-12: 0.05, 1e-13: 0.01})['verdict'] == 'INCONCLUSIVE'       # small, but drop 2x < 3x
    assert F.rule({1e-11: 0.09, 1e-12: 0.009, 1e-13: 0.008})['verdict'] == 'INCONCLUSIVE'    # levels off
    assert F.rule({1e-11: 0.1, 1e-12: 0.01, 1e-13: 0.0})['verdict'] == 'NOISE'               # exact zero: inf drop
    assert F.rule({1e-11: float('nan'), 1e-12: 0.01, 1e-13: 0.001})['verdict'] == 'INCONCLUSIVE'
    assert F.rule({1e-11: 0.1, 1e-12: 0.01})['verdict'] == 'INCONCLUSIVE'                     # 1e-13 missing
    assert F.rule({1e-11: 0.1, 1e-12: float('inf'), 1e-13: 0.001})['verdict'] == 'INCONCLUSIVE'
    print('(1) rule: every branch and boundary as pre-registered')


# ------------------------------------------------------------------------------------------------ helpers
def _reload(env):
    for k, v in env.items():
        os.environ[k] = v
    from ml3d.g7 import families as Fm, data as D
    importlib.reload(Fm)
    importlib.reload(D)
    return D


def _clear(keys):
    for k in keys:
        os.environ.pop(k, None)
    from ml3d.g7 import families as Fm, data as D
    importlib.reload(Fm)
    importlib.reload(D)


def _args(root, case, out, work, eps, seeds, extra=()):
    return ['--root', root, '--split', 'val', '--case', case, '--rung', '0', '--record', 'r_0', '--tols'] + TOLS + \
        ['--eps'] + [str(e) for e in eps] + ['--seeds'] + [str(s) for s in seeds] + \
        ['--smooth-dir', 'energy', '--out', out, '--work', work] + list(extra)


def _common_checks(o, meta, eps, seeds):
    assert o['status'] == 'done', o.get('status')
    rb = o['rebuild']
    assert rb['un_rel_max'] <= F.UN_TOL and rb['d_recompute_rel'] <= F.D_TOL, rb
    j1 = o['job1_fd_one_rerun']
    assert j1['rel_diff_vs_stored'] <= 1e-9, (j1['e_L'], j1['stored_e_L'])      # same machine: Job 1's number again
    assert o['copy_check']['ok'] is True, o['copy_check']                        # the copy == data.fd_one
    assert o['verdict']['identities_ok'] is True
    assert o['verdict']['verdict'] in ('NOISE', 'REAL ERROR', 'INCONCLUSIVE')
    assert o['verdict_line'].startswith('VERDICT: ')
    names = ['white%d' % s for s in seeds] + ['energy']
    assert len(o['cells']) == len(TOLS) * len(eps) * len(names)
    for t in TOLS:
        for n in names:
            for e in eps:
                v = o['table']['%.0e' % float(t)][n]['%g' % e]
                assert v is not None and math.isfinite(v), (t, n, e, v)
    ref = [c for c in o['cells'] if c['tol'] == 1e-13]
    assert all(c.get('reference') for c in ref)
    oth = [c for c in o['cells'] if c['tol'] != 1e-13]
    assert all('floor_RL' in c and 'floor_dA' in c and c['identity_ok'] for c in oth)
    # the verdict cell is Job 1's: white1, eps_rel 1e-3, its e_L at 1e-12 == the data.fd_one rerun
    vc = [c for c in o['cells'] if c['tol'] == 1e-12 and c['direction'] == 'white1' and c['eps_rel_base'] == 1e-3][0]
    assert abs(vc['e_L'] - o['verdict']['e_L'][1]) == 0.0
    assert o['provenance']['gate_recheck_end'] == [] and o['provenance']['n_gated'] == len(F.GATE)
    assert o['provenance']['import_mismatch_end'] == []
    assert o['provenance']['code_hash'] == meta['code_hash']
    assert all(c['solves']['n'] > 0 for c in o['cells'])                         # the solve log is live


# ------------------------------------------------------------------------------------------------ (2) toy, end to end
WIR = {'splits': {'train': {}, 'val': {'toyB': ['r0']}}, 'toy': {'N': 4, 'cend_h': 8, 'M': [1.0], 'n_dt': 1}}


def test_toy_end_to_end():
    keys = ('G7_WIRING',)
    D = _reload({'G7_WIRING': json.dumps(WIR)})
    root = tempfile.mkdtemp(dir=os.environ.get('FDCHK_TEST_TMP'))   # kept (no deletion)
    try:
        D.generate(root, 'val', 'toyB', 'picard')
        meta = json.load(open(os.path.join(root, 'n2_v3_3d_base', 'val', 'toyB', 'r0', 'meta.json')))
        assert meta['finished'] and meta['fdcheck'] and meta['fdcheck'][0]['record'] == 0, meta.get('fdcheck')
        out, work = os.path.join(root, 'o', 'x.json'), os.path.join(root, 'w')
        eps, seeds = [1e-3, 3e-4], [1, 2]
        assert F.main(_args(root, 'toyB', out, work, eps, seeds, ['--dry-run'])) == 0
        assert not os.path.exists(out)                                            # the dry run computes nothing
        rc = F.main(_args(root, 'toyB', out, work, eps, seeds))
        o = json.load(open(out))
        assert rc == 0, o.get('status')
        _common_checks(o, meta, eps, seeds)
        assert o['rebuild']['un_rel_max'] == 0.0                                  # same machine, same code: bit-identical
        print('(2) toy 4^3: %d steps rebuilt, un %.1e, d %.1e; %s' % (o['rebuild']['steps'], o['rebuild']['un_rel_max'],
                                                                      o['rebuild']['d_recompute_rel'], o['verdict_line']))
        print('    unanchored imports: %s' % o['provenance']['unanchored'])
    finally:
        _clear(keys)


# ------------------------------------------------------------------------------------------------ (3) the real case at 8^3
def test_real_tgv_8cubed():
    keys = ('G7_N_GRID', 'G7_SMOKE', 'G7_WIRING')
    pid = 'TGV_V00.305_k0.0286'
    D = _reload({'G7_N_GRID': '8', 'G7_SMOKE': json.dumps({'max_steps': 2}),
                 'G7_WIRING': json.dumps({'splits': {'train': {}, 'val': {pid: ['r0']}}})})
    root = tempfile.mkdtemp(dir=os.environ.get('FDCHK_TEST_TMP'))   # kept (no deletion)
    try:
        D.generate(root, 'val', pid, 'picard')
        meta = json.load(open(os.path.join(root, 'n2_v3_3d_base', 'val', pid, 'r0', 'meta.json')))
        assert meta['finished'], meta['fail']
        done = [x for x in meta['fdcheck'] if not x.get('skipped')]
        assert done and done[0]['record'] == 0, meta['fdcheck']
        out, work = os.path.join(root, 'o', 'x.json'), os.path.join(root, 'w')
        eps, seeds = [1e-3], [1]
        rc = F.main(_args(root, pid, out, work, eps, seeds))
        o = json.load(open(out))
        assert rc == 0, o.get('status')
        _common_checks(o, meta, eps, seeds)
        # the sweep really changes the shifted-solve tolerance of the real solver (jaxfluids_heat.SOLVE_TOL)
        worst = {c['tol']: c['solves']['rel_max'] for c in o['cells'] if c['direction'] == 'white1'}
        assert all(worst[t] <= t for t in worst), worst
        assert worst[1e-11] > worst[1e-13], worst
        assert 'max_grad_T' in o['physics'], o['physics']
        print('(3) real TGV 8^3: %d steps, un %.1e, d %.1e; worst solve rel per tol %s; physics %s' % (
            o['rebuild']['steps'], o['rebuild']['un_rel_max'], o['rebuild']['d_recompute_rel'], worst, o['physics']))
        print('    %s' % o['verdict_line'])
        print('    unanchored imports: %s' % o['provenance']['unanchored'])
    finally:
        _clear(keys)


# ------------------------------------------------------------------------------------------------ (5) stamps current
def test_stamps_current():
    """the slurm's chk line pins the driver's current bytes and GATE is the 48ad6384 table (needs the git worktree)"""
    import subprocess
    if subprocess.run(['git', '-C', SI, 'cat-file', '-e', F.BASE_COMMIT], capture_output=True).returncode != 0:
        pytest.skip('not a git checkout holding %s (run in the worktree)' % F.BASE_COMMIT)
    import stamp_fdcheck as ST
    assert ST.main(check=True) == 0
    print('(5) stamps current: GATE = 48ad6384 bytes, slurm pins the driver')


# ------------------------------------------------------------------------------------------------ (4) the gate refuses
def test_gate_refuses_changed_byte(monkeypatch):
    p = sorted(F.GATE)[0]
    monkeypatch.setitem(F.GATE, p, '0' * 64)                       # equivalent to one changed byte in that file
    bad = F.gate_check()
    assert [b[0] for b in bad] == [p]
    assert F.main(['--root', '.', '--case', 'x', '--out', 'x.json', '--work', '.', '--dry-run']) == 4
    print('(4) gate: a changed file -> exit 4 before anything else')
