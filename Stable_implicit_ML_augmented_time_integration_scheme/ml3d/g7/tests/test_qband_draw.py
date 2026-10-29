"""ml3d/g7/tests/test_qband_draw.py -- the in-loop q-quota draw (spec experiments/S5_3d/spec/NN2_3d_inloop_highq_draw_spec.md
v2 + v3, Sanaa's rulings of 29 Oct) and validate --regate, laptop CPU.
  (1) the default draw is today's draw, bit for bit: draw_run(bands=None) == the pre-change draw_run (a verbatim copy
      below, REF_*) over 300 chained random runs; a RECORDED toy run (candidates.json.gz + chain_state_before) redrawn by
      REF_* gives exactly the meta's selected_rows and chain_state_after (generator chaining unchanged);
  (2) the q-quota rule on synthetic lists, against an independent count model (the per-band counts of the rule are
      deterministic): plenty of every band -> 2 / 6 / 10 per run (1/2/3, 1/2/3, 0/2/4 per third); a short q >= 1 band ->
      0.4-1 first, then q < 0.4; all q >= 1; all q < 0.4; a short third; small runs;
  (3) q_band = max(qphi_unc, q_D) (spec v3): finite / divergent / missing; known at draw time, never q_exact;
  (4) end to end on the toy: a qquota '_loop' split (meta / chain / check / refusals / report band counts);
  (5) validate --regate: a passed report of exactly this model is accepted, anything else refused;
  python -m pytest -q ml3d/g7/tests/test_qband_draw.py        (from the SI root, the jax venv)"""
import gzip
import importlib
import json
import os
import shutil
import sys
import tempfile
import zlib

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if SI not in sys.path:
    sys.path.insert(0, SI)
import jax  # noqa: E402

jax.config.update('jax_enable_x64', True)
from ml3d.g7 import data as D  # noqa: E402


# ------------------------------------------------------------------------------------------------ the pre-change draw
# VERBATIM copies of ml3d/g7/data.py draw_thirds / draw_run at b4cdb5e3 (the code Job 2 27206406 runs, sha 865f10d3...);
# only the module constants are prefixed with D.
def REF_draw_thirds(rng, k_all, t_all, t0, T, per_run=D.PER_RUN, kmax=D.KMAX):
    k_all, t_all = np.asarray(k_all), np.asarray(t_all)
    idx = np.nonzero(k_all <= kmax)[0]
    if len(idx) <= per_run:
        return idx
    th = np.array([D.third_of(t, t0, T) for t in t_all[idx]])
    quota = per_run // D.N_THIRDS
    sel = []
    for j in range(D.N_THIRDS):
        cj = idx[th == j]
        sel += list(cj if len(cj) <= quota else rng.choice(cj, quota, replace=False))
    left = np.setdiff1d(idx, np.asarray(sel, dtype=int))
    need = per_run - len(sel)
    if need > 0 and len(left):
        sel += list(left if len(left) <= need else rng.choice(left, need, replace=False))
    return np.sort(np.asarray(sel, dtype=int))


def REF_draw_run(rng, kinds, k_all, t_all, t0, T, key, per_run=D.PER_RUN, sub_per_run=D.SUB_PER_RUN, kmax=D.KMAX):
    kinds = list(kinds)
    k_all, t_all = np.asarray(k_all, dtype=int), np.asarray(t_all, dtype=float)
    pos3 = np.array([i for i, kd in enumerate(kinds) if kd == 'three'], dtype=int)
    pos1 = np.array([i for i, kd in enumerate(kinds) if kd != 'three'], dtype=int)
    idx = pos3[REF_draw_thirds(rng, k_all[pos3], t_all[pos3], t0, T, per_run=per_run, kmax=kmax)] if len(pos3) else pos3
    if len(pos1) and sub_per_run > 0:
        rs = np.random.default_rng([D.SEED, zlib.crc32(key.encode())])
        idx_sub = pos1[REF_draw_thirds(rs, k_all[pos1], t_all[pos1], t0, T, per_run=sub_per_run, kmax=kmax)]
    else:
        idx_sub = pos1[:0]
    return idx, idx_sub


def _lists(seed, n):
    """random candidate lists: (kinds, k, t), with sub-steps, thin thirds, short runs"""
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m = int(g.integers(0, 400))
        t = np.sort(g.random(m) ** float(g.choice([0.3, 1.0, 3.0])))       # thin / crowded thirds
        k = g.integers(0, 10, m)
        kinds = list(np.where(g.random(m) < float(g.choice([0.0, 0.3, 0.8])), 'one', 'three'))
        out.append((kinds, k, t))
    return out


def _state(r):
    return json.dumps(r.bit_generator.state, sort_keys=True, default=str)


# ------------------------------------------------------------------------------------------------ (1) default = today
def test_1_default_draw_is_todays_draw():
    """draw_run without bands == the pre-change draw_run: picks, sub-step picks and the chained generator state, over
    300 random runs walked with ONE generator (the chain)"""
    rA, rB = np.random.default_rng(11), np.random.default_rng(11)
    for i, (kinds, k, t) in enumerate(_lists(0, 300)):
        a, sa = D.draw_run(rA, kinds, k, t, 0.0, 1.0, 'P/r%d' % i)
        b, sb = REF_draw_run(rB, kinds, k, t, 0.0, 1.0, 'P/r%d' % i)
        assert np.array_equal(a, b) and np.array_equal(sa, sb), i
        assert _state(rA) == _state(rB), i
    # the q-quota draw: the same sub-step draw, the same candidates (three-step, k <= kmax), the same count
    g = np.random.default_rng(3)
    for i, (kinds, k, t) in enumerate(_lists(1, 100)):
        b_ = g.integers(0, 3, len(k))
        a, sa = D.draw_run(np.random.default_rng(i), kinds, k, t, 0.0, 1.0, 'P/r%d' % i, bands=b_)
        b, sb = REF_draw_run(np.random.default_rng(i), kinds, k, t, 0.0, 1.0, 'P/r%d' % i)
        assert np.array_equal(sa, sb) and len(a) == len(b) and len(set(a.tolist())) == len(a)
        assert all(kinds[j] == 'three' and k[j] <= D.KMAX for j in a)
    print('(1) default draw == the pre-change draw on 300 chained runs; q-quota: same sub-step draw and count')


# ------------------------------------------------------------------------------------------------ (2) the q-quota rule
def _model_counts(n, target, route):
    """independent model of the per-band counts of ONE pool (n = rows per band, target per band): the first takes, then
    each band's shortfall through its route -- written from the spec text, not from the code"""
    n = list(n)
    if sum(n) <= sum(target):
        return n
    got = [min(target[x], n[x]) for x in range(3)]
    for x in (2, 1, 0):
        need = max(0, target[x] - n[x])
        for y in route[x]:
            add = min(need, n[y] - got[y])
            got[y] += add
            need -= add
    return got


def test_2_qquota_rule_on_synthetic_lists():
    assert [sum(t[x] for t in D.QQ_PER_THIRD) for x in range(3)] == [2, 6, 10]         # Sanaa's ruling: 2 / 6 / 10
    assert all(sum(t) == D.PER_RUN // 3 for t in D.QQ_PER_THIRD)
    assert 2 / 18 <= 0.15 and 6 / 18 <= 0.35 and 10 / 18 >= 0.5                       # both upper limits hold
    assert all(max(t[x] for t in D.QQ_PER_THIRD) - min(t[x] for t in D.QQ_PER_THIRD) <= 1 for x in range(3))   # even
    t = np.linspace(0.0, 1.0, 300, endpoint=False)
    k = np.tile(np.arange(10), 30)                       # 70 rows per third with k <= 6
    cand = np.nonzero(k <= D.KMAX)[0]
    th = np.array([D.third_of(x, 0.0, 1.0) for x in t])
    g = np.random.default_rng(5)
    # (a) random band compositions per third (incl. empty bands): the drawn band counts per third == the model, exactly
    for trial in range(300):
        b = np.zeros(300, int)
        for j in range(3):
            w = g.dirichlet([0.4, 0.4, 0.4])
            b[th == j] = g.choice(3, size=int(np.sum(th == j)), p=w)
        if trial % 5 == 0:
            b[th == trial % 3] = trial % 3               # a third with one band only
        idx = D.draw_thirds_qquota(np.random.default_rng(trial), k, t, b, 0.0, 1.0)
        assert len(idx) == D.PER_RUN and len(set(idx.tolist())) == D.PER_RUN and np.all(k[idx] <= D.KMAX)
        for j in range(3):
            cj = cand[th[cand] == j]
            nb = [int(np.sum(b[cj] == x)) for x in range(3)]
            got = [int(np.sum(b[idx[th[idx] == j]] == x)) for x in range(3)]
            assert got == _model_counts(nb, D.QQ_PER_THIRD[j], D.QQ_ROUTE), (trial, j, nb, got)
    # (b) plenty of every band: exactly 2 / 6 / 10, per third (1,2,3) (1,2,3) (0,2,4)
    b = np.tile([0, 1, 2], 100)
    idx = D.draw_thirds_qquota(np.random.default_rng(1), k, t, b, 0.0, 1.0)
    assert [[int(np.sum(b[idx[th[idx] == j]] == x)) for x in range(3)] for j in range(3)] == \
        [list(x) for x in D.QQ_PER_THIRD]
    # (c) a third with 1 row q >= 1, plenty of the others: 1 x q >= 1, the 2 missing go to 0.4-1 (4), q < 0.4 as asked (1)
    b2 = b.copy()
    c0 = cand[th[cand] == 0]
    b2[c0[b[c0] == 2][1:]] = 0
    idx = D.draw_thirds_qquota(np.random.default_rng(2), k, t, b2, 0.0, 1.0)
    assert [int(np.sum(b2[idx[th[idx] == 0]] == x)) for x in range(3)] == [1, 4, 1]
    # (d) a third with no q >= 0.4 at all: all 6 from q < 0.4; all q >= 1: 6 per third from q >= 1
    b3 = b.copy()
    b3[th == 1] = 0
    idx = D.draw_thirds_qquota(np.random.default_rng(3), k, t, b3, 0.0, 1.0)
    assert [int(np.sum(b3[idx[th[idx] == 1]] == x)) for x in range(3)] == [6, 0, 0]
    idx = D.draw_thirds_qquota(np.random.default_rng(4), k, t, np.full(300, 2), 0.0, 1.0)
    assert [int(np.sum(th[idx] == j)) for j in range(3)] == [6, 6, 6]
    # (e) a short third (2 candidates, both q < 0.4): thirds 1 and 2 draw (1,2,3) and (0,2,4); the run still owes
    # band 0: 2 - 2 - 1 = -1 -> 0, band 1: 6 - 4 = 2, band 2: 10 - 7 = 3, need 4 -> trimmed from the low bands first:
    # band 1 gives 1, band 2 gives 3.  Total 2+1 / 4+1 / 7+3 = 3 / 5 / 10
    t2 = np.r_[np.full(2, 0.1), np.linspace(0.34, 0.99, 120)]
    k2 = np.zeros(122, int)
    b4 = np.r_[0, 0, np.tile([0, 1, 2], 40)]
    idx = D.draw_thirds_qquota(np.random.default_rng(0), k2, t2, b4, 0.0, 1.0)
    assert len(idx) == D.PER_RUN and {0, 1} <= set(idx.tolist())
    assert [int(np.sum(b4[idx] == x)) for x in range(3)] == [3, 5, 10], [int(np.sum(b4[idx] == x)) for x in range(3)]
    # (f) at most per_run candidates: all of them, no generator call
    r1, r2 = np.random.default_rng(9), np.random.default_rng(9)
    small = D.draw_thirds_qquota(r1, np.zeros(12, int), np.linspace(0, 1, 12, endpoint=False), np.full(12, 2), 0.0, 1.0)
    assert np.array_equal(small, np.arange(12)) and _state(r1) == _state(r2)
    with pytest.raises(ValueError):
        D.draw_thirds_qquota(np.random.default_rng(0), k, t, b, 0.0, 1.0, per_run=12)
    print('(2) q-quota rule: per-third band counts == the independent model (300 runs); 2/6/10 with plenty; short q >= 1 '
          '-> 0.4-1 first; one-band thirds; short third by the run targets; small runs')


# ------------------------------------------------------------------------------------------------ (3) the draw's q
def test_3_q_band_is_max_of_the_two_secants():
    """spec v3 (Sanaa): q_band = max(qphi_unc, q_D), finite values only; a non-finite one = divergent (q >= 1 band); one
    missing -> the other; both missing -> the lowest band, counted; q_exact never read"""
    qb = D.q_band
    assert qb(dict(k=3, q_unc=0.5, q_D=0.3, placeholder=0)) == (0.5, 'finite')
    assert qb(dict(k=3, q_unc=0.3, q_D=1.2, placeholder=0)) == (1.2, 'finite')        # the net made it diverge: q >= 1
    assert qb(dict(k=2, q_unc=1.7, q_D=0.2, q_in=1.0, placeholder=0)) == (1.7, 'finite')
    assert qb(dict(k=2, q_unc=float('nan'), q_D=0.2, placeholder=0)) == (float('inf'), 'divergent')
    assert qb(dict(k=2, q_unc=0.2, q_D=float('inf'), placeholder=0)) == (float('inf'), 'divergent')
    assert qb(dict(k=2, q_unc=0.6, placeholder=0)) == (0.6, 'finite')                  # neither q_D nor rate_tested
    # a rate-test reject (rhem3 _g7_rate raises before ent q_D is written): the tested |D_k| / |D_{k-1}| is rate_tested
    assert qb(dict(k=2, q_unc=0.3, rate_tested=1.3, net_on=1, reject='rate_gt1', placeholder=0)) == (1.3, 'finite')
    assert D.cand_band(dict(k=2, q_unc=0.3, rate_tested=1.3, placeholder=0)) == 2
    assert qb(dict(k=2, q_unc=0.3, q_D=0.5, rate_tested=0.5, placeholder=0)) == (0.5, 'finite')   # q_D first
    assert qb(dict(k=2, q_unc=0.3, rate_tested=float('nan'), placeholder=0)) == (float('inf'), 'divergent')
    assert qb(dict(k=2, q_unc=0.3, D=float('inf'), placeholder=0)) == (float('inf'), 'divergent')   # |D_k| non-finite
    assert qb(dict(k=0, d=float('nan'), placeholder=0, q_D=0.3)) == (float('inf'), 'divergent')    # |d_0| non-finite
    assert qb(dict(k=2, q_D=0.6, placeholder=0)) == (0.6, 'finite')                    # qphi missing
    assert qb(dict(k=0, q_D=0.45, q_unc=None, placeholder=0)) == (0.45, 'finite')      # pass 0: the carried min(1, p)
    assert qb(dict(k=0, q_D=1.0, placeholder=1)) == (None, 'missing')                  # placeholder: the seed is made up
    assert qb(dict(k=0, q_D=0.3)) == (None, 'missing')                                 # no flag: not trusted
    assert qb(dict(k=1, placeholder=0)) == (None, 'missing')
    assert qb(dict(k=2, q_unc=0.5, q_D=0.5, q_exact=5.0, placeholder=0)) == (0.5, 'finite')   # q_exact never read
    assert [D.qband_of(x) for x in (None, 0.0, 0.3999, 0.4, 0.99, 1.0, 7.0, float('inf'))] == [0, 0, 0, 1, 1, 2, 2, 2]
    assert D.cand_band(dict(k=2, q_unc=float('nan'), placeholder=0)) == 2
    assert D.cand_band(dict(k=1, placeholder=0)) == 0
    cand = [dict(kind='three', k=1, t_step=0.1, q_unc=0.5, q_D=0.5, placeholder=0),
            dict(kind='three', k=1, t_step=0.5, q_unc=float('nan'), placeholder=0),
            dict(kind='three', k=0, t_step=0.9, placeholder=1), dict(kind='one', k=1, t_step=0.9, placeholder=0),
            dict(kind='three', k=9, t_step=0.9, q_unc=2.0, placeholder=0)]
    assert D.q_band_kinds(cand) == dict(finite=1, divergent=1, missing=1)
    assert D.qband_counts(cand, 0.0, 1.0) == [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    edges = set()
    from ml3d.g7 import train as T
    for lo, hi in T.BANDS_ALL:
        edges |= {lo, hi}
    assert set(D.QQ_EDGES) <= edges                      # the draw's edges are trainer band-table edges
    print('(3) q_band = max(qphi_unc, q_D): finite / divergent / missing cases, edges, counts')


def test_3b_rhem3_field_contract():
    """the stored fields q_band reads, against the scheme's code (integrators/scheme/rhem3.py _passes_g7): every rate test
    (_g7_rate, which raises on rate > 1 / a non-finite rate BEFORE ent q_D is written) is preceded by ent['rate_tested'] =
    the tested secant -- rho = |d_k| / |D_{k-1}| on a plain pass, rhoD = |D_k| / |D_{k-1}| on a net pass -- and q_D is written
    only after it; so q_D, else rate_tested, is |D_k| / |D_{k-1}| on every k >= 1 pass that reached a rate test.
    A source-text check: a failure after a harmless rhem3 reformat means RE-VERIFY the contract, not necessarily a bug.
    Limit: the net-on reject path is covered by this contract + the synthetic cases of test 3 (the toy has no net)."""
    import inspect
    from integrators.scheme import rhem3 as R3
    src = inspect.getsource(R3.RHEM3._passes_g7) if hasattr(R3.RHEM3, '_passes_g7') else inspect.getsource(R3)
    lines = [ln.strip() for ln in src.splitlines()]
    calls = [i for i, ln in enumerate(lines) if '= self._g7_rate(' in ln]
    assert len(calls) == 2, calls                        # the plain pass (before the net) and the net pass (after it)
    for i in calls:
        var = lines[i].split('self._g7_rate(')[1].split(',')[0]
        assert lines[i - 1] == 'ent["rate_tested"] = float(%s)' % var, (lines[i - 1], var)
    defs = {ln.split('=', 1)[0].strip(): ln for ln in lines if ln.startswith(('rho = ', 'rhoD = '))}
    assert defs['rho'].startswith('rho = nd_d / ndD_prev') and defs['rhoD'].startswith('rhoD = nd_D / ndD_prev'), defs
    qd = [i for i, ln in enumerate(lines) if 'q_D=float(srate)' in ln]
    assert len(qd) == 1 and qd[0] > max(calls)          # q_D (srate) written after both rate tests
    assert [ln for ln in lines if ln.startswith('srate = ')][0].endswith(
        '(nd_D / ndD_prev if ndD_prev > 0 else 1.0)'), 'srate is |D_k| / |D_{k-1}| at k > 0'
    print('(3b) rhem3 contract: rate_tested set before each of the 2 rate tests; q_D = srate = |D_k| / |D_{k-1}| after')


# ------------------------------------------------------------------------------------------------ (4) end to end (toy)
WIR = {'splits': {'train': {'toyA': ['r0', 'r1']}},
       'toy': {'N': 4, 'cend_h': 12, 'M': [1.0, 1.5], 'n_dt': 1}}


def _redraw(dd, m, bands, per_third=None):
    with gzip.open(os.path.join(dd, 'candidates.json.gz'), 'rt') as fh:
        cand = json.load(fh)
    r = np.random.default_rng()
    r.bit_generator.state = m['chain_state_before']
    kinds = [x['kind'] for x in cand]
    k = [int(x['k']) for x in cand]
    t = [float(x['t_step']) for x in cand]
    if bands:
        idx, sub = D.draw_run(r, kinds, k, t, m['t0'], m['T_end'], m['key'], m['per_run'], m['sub_per_run'],
                              bands=[D.cand_band(x) for x in cand])
    else:
        idx, sub = REF_draw_run(r, kinds, k, t, m['t0'], m['T_end'], m['key'], m['per_run'], m['sub_per_run'])
    return cand, idx, sub, r.bit_generator.state


def test_4_toy_end_to_end():
    os.environ['G7_WIRING'] = json.dumps(WIR)
    os.environ['G7_SMOKE'] = json.dumps({'per_run': 6, 'sub_per_run': 3})      # a real draw on the toy's few candidates
    DD = importlib.reload(D)
    root = tempfile.mkdtemp()
    try:
        DD.generate(root, 'train', 'toyA', 'picard')                              # the base split, default draw
        with pytest.raises(SystemExit):
            DD.generate(root, 'train', 'toyA', 'picard', train_draw='qquota')    # never on a base split
        base = os.path.join(root, 'n2_v3_3d_base', 'train', 'toyA')
        prev = None
        for lab in ('r0', 'r1'):                         # (1') the RECORDED runs: today's draw reproduced, chain intact
            dd = os.path.join(base, lab)
            m = json.load(open(os.path.join(dd, 'meta.json')))
            assert m['train_draw'] == 'thirds' and m['finished'] and m['n_candidates'] > m['per_run'], m['n_candidates']
            cand, idx, sub, st = _redraw(dd, m, False)
            assert [int(i) for i in idx] == m['selected_rows'] and [int(i) for i in sub] == m['selected_rows_sub']
            assert st == m['chain_state_after']
            if prev is not None:
                assert m['chain_state_before'] == prev
            prev = m['chain_state_after']
            assert m['stats']['q_band_drawn_per_third'] == DD.qband_counts(cand, m['t0'], m['T_end'], pos=idx)
        assert 'train_draw' not in DD.chain_load(root, 'train')
        # the loop split under qquota (no net on the toy: the draw is what is tested); per_run 6 = 2 per third
        DD.QQ_PER_THIRD = ((0, 1, 1), (1, 0, 1), (0, 1, 1))
        D.QQ_PER_THIRD = DD.QQ_PER_THIRD
        ctx = DD.make_case('toyA', root)
        for lab, n in (('r0', 0), ('r1', 1)):
            DD.generate_run(root, 'train_loop', 'toyA', lab, n, 'picard', ctx=ctx, train_draw='qquota')
        loop = os.path.join(root, 'n2_v3_3d_picard_loop1', 'train', 'toyA')
        ch = DD.chain_load(root, 'train_loop')
        assert ch['train_draw'] == 'qquota' and ch['done'] == ['toyA/r0', 'toyA/r1']
        m0 = json.load(open(os.path.join(loop, 'r0', 'meta.json')))
        assert m0['chain_state_before'] == prev          # the loop chain continues from the base split's final state
        for lab in ('r0', 'r1'):
            dd = os.path.join(loop, lab)
            m = json.load(open(os.path.join(dd, 'meta.json')))
            assert m['train_draw'] == 'qquota' and m['draw_rule'] == DD.DRAW_RULE
            cand, idx, sub, st = _redraw(dd, m, True)
            assert [int(i) for i in idx] == m['selected_rows'] and st == m['chain_state_after']
            assert [int(i) for i in sub] == m['selected_rows_sub']           # the sub-step draw is unchanged
            dr = m['stats']['q_band_drawn_per_third']
            assert dr == DD.qband_counts(cand, m['t0'], m['T_end'], pos=idx) and sum(map(sum, dr)) == m['n_selected']
            print('(4) toy loop %s: candidates %s drawn %s' % (lab, m['stats']['q_band_candidates_per_third'], dr))
            both = [x for x in cand if int(x['k']) >= 1 and x.get('q_D') is not None and x.get('rate_tested') is not None]
            assert all(abs(x['q_D'] - x['rate_tested']) <= 1e-12 * max(1.0, abs(x['q_D'])) for x in both)   # rule 3
            assert all(abs(x['q_D'] - x['q_unc']) <= 1e-12 * max(1.0, abs(x['q_D'])) for x in both)   # no net: equal
        # refusals: another draw on a drawn run / a begun chain; check with the job's draw
        with pytest.raises(RuntimeError):
            DD.generate_run(root, 'train_loop', 'toyA', 'r0', 0, 'picard', ctx=ctx, train_draw='thirds')
        ok, rep = DD.check(root, 'train_loop', 'picard', 'g7', train_draw='thirds')
        assert any('train draw' in p for p in rep['problems']), rep['problems']
        ok, rep = DD.check(root, 'train_loop', 'picard', 'g7', train_draw='qquota')
        assert not any('train draw' in p for p in rep['problems']), rep['problems']
        ok, rep = DD.check(root, 'train', 'picard', 'g7')                   # the base split: as before
        assert ok, rep['problems']
        with pytest.raises(SystemExit):
            DD.check(root, 'train', 'picard', 'g7', train_draw='qquota')
        # the report: per (split, family, rung) band counts (= the runs' own stats), the q named, trainable by q_in band
        rows = DD.report(root, 'train_loop', 'picard')
        tab = DD.qband_table(rows)
        assert set(tab) == {'train_loop/toy/r0', 'train_loop/toy/r1'}
        for r in rows:
            m = json.load(open(os.path.join(loop, r['rung'], 'meta.json')))
            assert r['q_band_drawn_per_third'] == m['stats']['q_band_drawn_per_third']
            assert r['train_draw'] == 'qquota' and 'max(qphi_unc, q_D)' in r['q_band_def'] and 'never q_exact' in r['q_band_def']
            o = tab['train_loop/toy/%s' % r['rung']]
            assert o['drawn'] == [sum(v[b] for v in r['q_band_drawn_per_third']) for b in range(3)]
            assert sum(o['trainable_per_q_in_band']) == r['drawn_vs_trainable']['trainable']
        rows_b = DD.report(root, 'train', 'picard')                         # the base runs: today's draw, counted too
        assert all(r['train_draw'] == 'thirds' and r['q_band_drawn_per_third'] is not None for r in rows_b)
        print('(4) toy: base default draw reproduced from its recorded candidates; qquota loop split drawn, chained, '
              'checked, refused under another draw, reported per band')
    finally:
        for kk in ('G7_WIRING', 'G7_SMOKE'):
            os.environ.pop(kk, None)
        importlib.reload(D)
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (5) validate --regate
def test_5_validate_regate():
    from ml3d.g7 import validate as Va
    d = tempfile.mkdtemp()
    try:
        md = os.path.join(d, 'models', 'n2_v3_3d_picard')
        os.makedirs(md)
        man = dict(complete=True, best_val=0.0076, weights_sha256='a' * 64, variant='picard')
        json.dump(man, open(os.path.join(md, 'manifest.json'), 'w'))
        out = os.path.join(d, 'val_oof_picard.json')
        assert not Va.regate(md, ['val'], out, ['train'])[0]               # no report
        rep = dict(model=md, splits=['val'], also=['train'], ok=True, best_val=0.0076, n_records=425)
        json.dump(rep, open(out, 'w'))                                      # a report of before 29 Oct (no weights sha)
        assert Va.regate(md, ['val'], out, ['train'])[0]
        for bad in (dict(ok=False), dict(best_val=0.0077), dict(splits=['val', 'val_loop']), dict(also=[]),
                    dict(model=md + '_loop1'), dict(n_records=0), dict(weights_sha256='b' * 64)):
            json.dump(dict(rep, **bad), open(out, 'w'))
            assert not Va.regate(md, ['val'], out, ['train'])[0], bad
        json.dump(dict(rep, weights_sha256='a' * 64), open(out, 'w'))
        assert Va.regate(md, ['val'], out, ['train'])[0]
        json.dump(dict(man, complete=False), open(os.path.join(md, 'manifest.json'), 'w'))
        assert not Va.regate(md, ['val'], out, ['train'])[0]
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print('(5) validate --regate: accepts a passed report of exactly this model only')


# ------------------------------------------------------------------------------------------------ (7) slim loop records
WIR7 = {'splits': {'train': {'toyA': ['r0', 'r1']}, 'val': {'toyB': ['r0']}},
        'toy': {'N': 4, 'cend_h': 8, 'M': [1.0, 1.5], 'n_dt': 2}}


def test_7_slim_loop_records_end_to_end():
    """Sanaa 29 Oct (slim in-loop records, ON with --loop-draw qquota): no sub-step records in '_loop' runs (their
    candidates still counted); picard loop records drop the xN array (Newton scalars kept), newton loop records keep
    ustar AND xN (train.keep_record and data.check need ustar).  The base split is unchanged (xN + s_<j>.npz present).
    End to end on the 4^3 toy with a REAL net in the loop: out-of-loop train (both variants) -> loop data qquota ->
    data check (--loop-draw qquota) -> in-loop training (train_n2 --loop, warm from the oof net) -> validate, per variant"""
    from ml3d.g7 import train as T, validate as Va
    os.environ['G7_WIRING'] = json.dumps(WIR7)
    DD = importlib.reload(D)
    root = tempfile.mkdtemp()
    models = os.path.join(root, 'models')
    dn = open(os.devnull, 'w')
    try:
        for sp, c in (('train', 'toyA'), ('val', 'toyB')):
            DD.generate(root, sp, c, 'picard')                                     # the base split: default
        base = [(dd, m) for sp in ('train', 'val') for _, _, dd, m in DD.runs(root, sp)]
        assert all(m.get('slim') is None and m['train_draw'] == 'thirds' for _, m in base)
        assert sum(int(m['n_selected_sub']) for _, m in base) > 0                 # base: sub-step records as before
        R0 = DD.load_passes('train', root)
        assert any('xN' in r for r in R0) and all(('ustar' in r) == bool(r['has_target']) for r in R0)
        for V in ('picard', 'newton'):
            T.train_n2('n2_%s' % V, root, models, epochs=1, rate_weight=True, variant=V, log=dn)
            net = os.path.join(models, 'n2_%s' % V)
            DD.generate(root, 'train_loop', 'toyA', V, net, train_draw='qquota')
            DD.generate(root, 'val_loop', 'toyB', V, net, train_draw='qquota')
            for sp in ('train_loop', 'val_loop'):
                ok, rep = DD.check(root, sp, V, 'g7', train_draw='qquota')
                assert ok, rep['problems']
                for _, _, dd, m in DD.runs(root, sp):
                    assert m['slim'] == dict(substeps=False, dropped_arrays=list(DD.SLIM_DROP[V]), variant=V), m['slim']
                    assert m['n_selected_sub'] == 0 and m['sub_per_run'] == 0
                    assert not [f for f in os.listdir(dd) if f.startswith('s_')]
                    assert m['stats']['sub_candidates'] == m['candidates_by_kind']['one_ramp'] + \
                        m['candidates_by_kind']['one_fallback'] and m['stats']['sub_candidates'] > 0
                    assert m['loop_net']['variant'] == V
            RL = DD.load_passes('train_loop,val_loop', root)
            assert RL and all(r['kind'] == 'three' for r in RL)
            tgt = [r for r in RL if r['has_target']]
            assert tgt and all('ustar' in r for r in tgt)                          # both variants keep ustar
            if V == 'picard':
                assert not any('xN' in r for r in RL) and all('newton_ok' in r for r in tgt)
                assert any(float(r['newton_ok']) == 1.0 for r in tgt)        # x_N WAS computed: the drop acted
                # the slim check is not vacuous: a dropped array back in a record, or a sub-step count, is reported
                dd0, m0 = [(dd, m) for _, _, dd, m in DD.runs(root, 'train_loop') if m['n_selected']][0]
                f0 = os.path.join(dd0, 'r_0.npz')
                keep0 = dict(np.load(f0, allow_pickle=False))
                np.savez(f0, **dict(keep0, xN=keep0['u']))
                ok_, rep_ = DD.check(root, 'train_loop', V, 'g7', train_draw='qquota')
                assert not ok_ and any('dropped array' in p for p in rep_['problems']), rep_['problems']
                np.savez(f0, **keep0)
                mp0 = os.path.join(dd0, 'meta.json')
                mj = json.load(open(mp0))
                json.dump(dict(mj, n_selected_sub=1), open(mp0, 'w'))
                ok_, rep_ = DD.check(root, 'train_loop', V, 'g7', train_draw='qquota')
                assert not ok_ and any('slim record set' in p for p in rep_['problems']), rep_['problems']
                json.dump(mj, open(mp0, 'w'))
                assert DD.check(root, 'train_loop', V, 'g7', train_draw='qquota')[0]
                assert all(r['drawn_vs_trainable']['trainable_newton'] is None for r in DD.report(root, 'train_loop', V))
            else:
                assert any('xN' in r for r in tgt)
                assert all(('xN' in r) == (float(r.get('newton_ok', 0)) == 1.0) for r in tgt)
            # the trainer and validate accept the slim records
            n_keep = sum(T.n2_record(r, None, 6, V)[0] == 'keep' for r in RL)
            assert n_keep > 0, V
            net2, m2 = T.train_n2('n2_%s_loop1' % V, root, models, loop=True, epochs=1, variant=V, after=net, log=dn)
            assert m2['data']['loop'] and m2['data']['n_train'] > 0 and m2['data']['n_val'] > 0
            out = os.path.join(root, 'val_loop_%s.json' % V)
            okv, repv = Va.run(root, os.path.join(models, 'n2_%s_loop1' % V), ['val', 'val_loop'], out, ['train', 'train_loop'])
            assert repv['cells'] and repv['finite'] and repv['n_records'] > 0, V
            rows = DD.report(root, 'train_loop', V)
            assert all(r['drawn_vs_trainable']['trainable'] > 0 or r['drawn'] == 0 for r in rows)
        print('(7) slim loop records: no s_*.npz (sub-step candidates counted), picard drops xN, newton keeps ustar + xN; '
              'check / train --loop / validate accept them, both variants; base unchanged')
    finally:
        dn.close()
        os.environ.pop('G7_WIRING', None)
        importlib.reload(D)
        shutil.rmtree(root, ignore_errors=True)
