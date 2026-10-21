"""z2c (Sanaa rulings, 21 Oct, binding) on the v3 fullT evaluation (evaluate.py):
  1. M = 256 resolution check: the reference is BUILT in-job only at M == 256 with --allow-resolution-check-256, through
     refcache.build_ref_m256 (-> refcache.compute, the old M = 256 comparator rows' path; Radau stubbed here) and cached;
     every M >= 512 cell still refuses to build.
  2. val: compared with the rHEM3 base arm (err_vs_base), never Radau (no builder, no refcache install, no error_ref).
  3. a no_ref cell stops at the comparator Nt cap of its setting (never the campaign ladder to 2^15), logged + stop_reason.
Run from T: python -m pytest tests/test_fullT_z2c.py -q"""
import os, types
import numpy as np
import pytest
from HighOrderIntegration.benchmark import refcache as RC
from HighOrderIntegration.benchmark import protocols as PR
from HighOrderIntegration.equations.base import Equation
from HighOrderIntegration.io.naming import run_label
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E

KW = dict(case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0)


def _eq(M): return splits.make_equation('F3', dict(KW, M=M))


def _boom(*a, **k):
    raise AssertionError('a reference builder / reader was called where the ruling forbids it')


class _Sol:
    def __init__(self, n, v): self.n, self.v = n, v
    def __call__(self, t): return np.full(self.n, self.v)


@pytest.fixture
def base_env(monkeypatch, tmp_path):
    monkeypatch.setattr(E, 'REF_BUILD', False); monkeypatch.setattr(E, 'PRICES_REQUIRED', False)
    monkeypatch.setattr(E, 'WALL_REPEATS', 1); monkeypatch.setattr(E, 'WALL_WARMUP', 0)
    monkeypatch.setenv('HOI_REF_NOBUILD', '1'); monkeypatch.setenv('HOI_REF_DIR', str(tmp_path / 'refs'))
    monkeypatch.setenv('HOI_LEDGER_DIR', str(tmp_path / 'ledger')); monkeypatch.delenv(E.REF256_ENV, raising=False)
    for k in (E.NOREF_CAP_ENV, 'HOI_PRICE_DIR'): monkeypatch.delenv(k, raising=False)     # main() / cost_setup write these: restored after
    monkeypatch.setattr(Equation, 'reference', _boom)                 # the in-process Radau is never reached
    return monkeypatch


@pytest.fixture
def cheap_radau(base_env):
    """refcache.radau stubbed (the compute() path is real: build -> compute -> radau x2 -> pickle)"""
    calls = []
    def radau(eq, rtol=RC.REF_RTOL, atol=RC.ATOL):
        calls.append((int(eq.n), rtol, atol))
        return types.SimpleNamespace(sol=_Sol(eq.n, 1.0), nfev=1, njev=1, nlu=1, t=np.array([0.0, eq.T]), wall_s=0.0), 'stub'
    base_env.setattr(RC, 'radau', radau)
    return calls


# ------------------------------------------------------------------------------------------------ ruling 1
def test_256_builds_ref_via_build_ref_m256_and_caches(cheap_radau, monkeypatch):
    seen = []; orig = RC.build_ref_m256
    monkeypatch.setattr(RC, 'build_ref_m256', lambda eq, **k: (seen.append(int(eq.n)), orig(eq, **k))[1])
    monkeypatch.setenv(E.REF256_ENV, '1')
    eq = _eq(256); row = E.timed_run(eq, 'rHEM3-base', {}, 'ladder', 8, arm='base')
    assert seen == [256] and cheap_radau == [(256, RC.REF_RTOL, RC.ATOL), (256, RC.FLOOR_RTOL, RC.FLOOR_ATOL)]   # compute()'s pair
    assert row['ref_source'] == 'built256' and row['ref_status'] == 'ok' and row['status'] != 'no_ref' and np.isfinite(row['err'])
    assert os.path.exists(RC.cache_path(eq))                        # cached in the refcache
    n = len(cheap_radau)
    assert E._ref_guard(_eq(256)) == 'refcache' and len(cheap_radau) == n    # later stages / workers: read, no solve


def test_256_without_flag_and_M512_still_refuse(cheap_radau, monkeypatch):
    monkeypatch.setattr(RC, 'build_ref_m256', _boom); monkeypatch.setattr(RC, 'compute', _boom); monkeypatch.setattr(RC, 'build', _boom)
    assert E._ref_guard(_eq(256)) == 'missing'                     # flag off: M = 256 is read-only too
    monkeypatch.setenv(E.REF256_ENV, '1')
    eq = _eq(512); assert E._ref_guard(eq) == 'missing'           # flag on, M >= 512: never built
    with pytest.raises(E.NoReference): eq.reference()
    with pytest.raises(RuntimeError, match='refused'): E.ensure_ref256(_eq(512))
    assert cheap_radau == []


def test_cli_sets_build256_only_for_T1_T5_at_256(base_env, tmp_path):
    out = str(tmp_path / 'csv' / 'rows.csv')
    E.main(['ladder', out, '--M', '256', '--group', 'T1', '--allow-resolution-check-256', '--families', 'FX'])
    assert os.environ[E.REF256_ENV] == '1'
    E.main(['ladder', out, '--M', '512', '--group', 'T1hiM', '--allow-resolution-check-256', '--families', 'FX'])
    assert os.environ[E.REF256_ENV] == '0'


def test_256_prepass_failure_aborts(base_env, monkeypatch, tmp_path):
    def fail(eq, **k): raise PermissionError('read-only refs')
    monkeypatch.setattr(RC, 'build_ref_m256', fail); monkeypatch.setenv(E.REF256_ENV, '1')
    monkeypatch.setattr(E, 'group_settings', lambda g, M, fam=None, mode='ladder': [('F3', dict(KW, M=256), splits.LADDER_ALL)])
    with pytest.raises(SystemExit, match='reference build FAILED'):
        E.ladder(str(tmp_path / 'csv' / 'rows.csv'), 'base=rHEM3-base', 256, group='T1', verbose=False)
    assert not os.path.exists(tmp_path / 'csv' / 'rows.csv')


# ------------------------------------------------------------------------------------------------ ruling 2
def test_val_uses_base_arm_never_radau(base_env, monkeypatch, tmp_path):
    for mod, name in ((RC, 'compute'), (RC, 'radau'), (RC, 'build'), (RC, 'build_ref_m256'), (RC, 'install'), (PR, 'error_ref')):
        monkeypatch.setattr(mod, name, _boom)
    monkeypatch.setattr(E, 'group_settings', lambda g, M, fam=None, mode='ladder': [('F3', dict(KW, M=32), (4, 8))])
    out = str(tmp_path / 'csv' / 'rows_val_M32.csv')
    rows = E.ladder(out, 'base=rHEM3-base;b2=rHEM3-base;ark=ARK3', 32, group='val', verbose=False)
    assert len(rows) == 6
    for r in rows:
        assert r['ref_source'] == 'rHEM3_base' and r['ref_status'] == 'vs_base' and r['status'] != 'no_ref' and r['err'] is None
    ev = {(r['arm'], r['Nt']): r['err_vs_base'] for r in rows}
    assert ev[('base', 4)] == 0.0 and ev[('base', 8)] == 0.0
    assert ev[('b2', 4)] == 0.0 and ev[('b2', 8)] == 0.0           # identical scheme: bit-identical u(T)
    assert ev[('ark', 4)] > 0 and np.isfinite(ev[('ark', 8)])
    eq = splits.make_equation('F3', dict(KW, M=32)); ub = np.load(tmp_path / 'state' / 'base_uT' / f'{run_label(eq, Nt=8)}.npy')
    assert ub.size == eq.n
    t = E.summarize(out, print_=False, csv_prefix=str(tmp_path / 'csv' / 'summary_val_M32'))
    (key, tab), = t['attribution'].items()                          # one per (family, setting, M), err_vs_base + stability kept
    assert all('err_vs_base' in r and 'nn_converges_base_fails' in r and 'passes_per_step' in r for r in tab)


# ------------------------------------------------------------------------------------------------ ruling 3
def _rows_dir(tmp_path, eq, spec):
    d = tmp_path / 'cmp'; d.mkdir(exist_ok=True)
    for sch, nts in spec.items():
        for n in nts: (d / f'{run_label(eq, Nt=n)}__{sch}.csv').write_text('x\n')
    return str(d)


def test_noref_cap_policies(tmp_path):
    eq = _eq(512); lad = splits.CAMPAIGN_LADDER
    d = _rows_dir(tmp_path, eq, {'rHEM3': [4, 8, 16, 32, 64], 'ARK3': [4, 256], 'SSPRK3': [4, 32768]})
    assert E.noref_nt_cap('T1hiM', eq, lad, 'rhem3', d)[0] == 64
    assert E.noref_nt_cap('T1hiM', eq, lad, 'comparators', d)[0] == 256           # SSPRK3 excluded
    assert E.noref_nt_cap('T1hiM', eq, lad, 'ladder', d)[0] == max(splits.LADDER_ALL)
    empty = tmp_path / 'none'; empty.mkdir()
    assert E.noref_nt_cap('T1hiM', eq, lad, 'rhem3', str(empty))[0] == 96           # campaign ladder is no range -> LADDER_ALL
    (tmp_path / 'x').mkdir(); d2 = _rows_dir(tmp_path / 'x', eq, {'ARK3': [32768]})
    c, src = E.noref_nt_cap('T1hiM', eq, lad, 'comparators', d2)
    assert c == E.NOREF_NT_HARD_MAX < splits.CAMPAIGN_LADDER[1] and 'hard max' in src
    assert E.noref_nt_cap('val', eq, splits.LADDER_ALL)[0] == 96


def test_noref_ladder_capped_not_runaway(monkeypatch, tmp_path, capsys):
    from HighOrderIntegration import paths
    eq = _eq(512); d = _rows_dir(tmp_path, eq, {'rHEM3': [4, 8, 16, 32, 64], 'SSPRK3': [32768]})
    monkeypatch.setattr(paths, 'rows_dir', lambda g, root=None: d); monkeypatch.setenv(E.NOREF_CAP_ENV, 'rhem3')
    ran = []
    def fake(eq_, scheme, opts, mode, it, arm=None, vs_base=None):
        ran.append(it); return dict(label=run_label(eq_, Nt=it), err=None, stable=True, rejected_regime=False, ref_status='no_ref', status='no_ref')
    monkeypatch.setattr(E, 'timed_run', fake)
    from HighOrderIntegration.benchmark.group import campaign_ladder
    items = tuple(campaign_ladder()); assert max(items) == 2 ** 15
    rows = E._unit('ladder', 'NE', 'rHEM3-base', {}, 'F3', dict(KW, M=512), items, 512, {}, True, None, PR.FLOOR, 'T1hiM', splits.CAMPAIGN_LADDER, None)
    assert ran == [4, 8, 16, 32, 64] and 'NOREF CAP' in rows[-1]['stop_reason'] and 'NOREF CAP' in capsys.readouterr().out
    # resume: the same rungs already done (no_ref) -> nothing new runs, never past the cap
    done = {('NE', r['label']): dict(err=None, stable=True, rejected_regime=False, ref_status='no_ref') for r in rows}
    ran.clear(); E._unit('ladder', 'NE', 'rHEM3-base', {}, 'F3', dict(KW, M=512), items, 512, done, False, None, PR.FLOOR, 'T1hiM', splits.CAMPAIGN_LADDER, None)
    assert ran == []
