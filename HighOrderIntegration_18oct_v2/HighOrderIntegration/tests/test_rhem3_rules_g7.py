"""The rHEM3 rule set g7_20261024 (Sanaa, 24 Oct; the DEFAULT since then; integrators/sanaa/rhem3.py module top) and the 24 Oct
metric / trace fixes. Laptop toy cells only (synthetic v3 nets of tests/test_nn2only_trace.py; F3 / F4 / F6 at M = 24), real modules.
  pin   g6_20261023 BIT-IDENTICAL to rhem3.py at ea95704a (the g6 commit) on every job arm (final state, counters, e_prev log,
        ledger counts, per-pass trace); legacy_1903709 is pinned against a6e9ef8c in tests/test_rhem3_stop_options.py
  7a    an attempt that reaches the 60-pass cap is REJECTED (-> rule-5 retry -> sub-step fallback), counted m_reject_pass_cap and
        in the trace column reject; never accepted (g6 accepts it: m_stop_other)
  7b    no floor test before the net; the floor is tested on the full applied update |D_k| (net correction included) and accepts
        u_k + D_k; non-net arms (D_k = d_k) are unchanged (base g7 == base g6 bit for bit when no cap is hit)
  trace stop_by 'floor' is written only on a pass the floor actually accepts (the D_k-arm label defect of job 1903873)
  rates base arms record q_D = q_Phi = |d_k| / |d_{k-1}| (m_q_*_median finite)
  refr  m_refreshes_main = the in-pass refreshes of the main steps' rHEM3 attempts
  cells the trace and the full-T rows share the join key 'cell' = <group>__<label>; trace_cells(rows_cells=...) refuses a trace
        cell with no full-T row (the 117 of the 175 cells of trace_cells_20261023.json: not among fullT_cells_20261022.json)"""
import json, math, os, subprocess, sys, importlib.util
import numpy as np, pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_nn2only_trace import models          # noqa: F401  (the synthetic-nets module fixture)
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators import registry as REG
from HighOrderIntegration.integrators.sanaa import rhem3 as R3
from HighOrderIntegration.benchmark import protocols as PR, run_metrics as RM, step_profile as SP
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.validation import fullT as FT
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E

G6, G7, LEG = R3.RULES_G6, R3.RULES_G7, R3.RULES_LEGACY
PIN_G6 = 'ea95704a'           # the commit of the g6 rules (rhem3.py unchanged from it until the g7 commit)
CELLS = {'F3': (24, 32), 'F4': (24, 64), 'F6': (24, 16)}
BASE = ('rHEM3-base', {})
N2 = ('rHEM3-base', dict(pass_net='n2_v3'))
CR = ('rHEM3-base', dict(pass_net='n2_v3', pass_stop='corrected_rate'))
# the 8 arms of job 1903873 (scripts/submit_nn2_fullT_v2.sh JOB_KEYS / benchmark/arm_tree.py ARMS specs)
JOB_ARMS = E.parse_arms('base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3;N2loop=rHEM3-base:pass_net=n2_v3_loop1;'
                        'N2_Drate=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate;N2loop_Drate=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate;'
                        'N2loop_trust_charge=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=trust_charge;N2loop_drate_dc=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drate_dc;'
                        'N2loop_Drate_gate20=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_gate=0.2')

def _eq(fam):
    M, _ = CELLS[fam]
    for g in ('T1hiM', 'T5hiM'):
        for f, kw, _n in splits.settings(g):
            if f == fam: return splits.make_equation(f, dict({k: v for k, v in kw.items() if k != 'M'}, M=M))
    return splits.make_equation(fam, dict(M=M))

def _b(arm, fam='F3', **kw):
    sc, o = arm; return REGISTRY[sc](_eq(fam), backend=PR.BACKEND, **dict(o, **kw))

def _adv(s, fam='F3', Nt=None):
    eq = s.p; return s.advance(eq.u0(), eq.T / (Nt or CELLS[fam][1]), eq.T, start=PR.START)

def _traced(s, fam='F3', Nt=None):
    rec, on, off = FT.attach_v3_trace(s); on()
    try: u = _adv(s, fam, Nt)
    finally: off()
    return u, rec

def _full(scheme, opts, fam):
    """final state, error, every counter, the e_prev log, the ledger counts, the per-pass trace (as test_rhem3_stop_options._full)"""
    eq = _eq(fam); s = REGISTRY[scheme](eq, backend=PR.BACKEND, **dict(opts)); s.opts['pass_trace'] = []
    try: u = s.advance(eq.u0(), eq.T / CELLS[fam][1], eq.T, start=PR.START); err = None
    except Exception as e: u, err = None, f'{type(e).__name__}: {e}'
    return u, err, SP.counter_values(s.c), list(s.e_log), dict(s.c.led.counts), list(s.opts['pass_trace'])

def _same(a, b, what):
    assert (a[0] is None) == (b[0] is None) and a[1] == b[1], (what, a[1], b[1])
    if a[0] is not None: assert np.array_equal(a[0], b[0]), f'{what}: final state differs'
    assert a[2] == b[2], f'{what}: counters differ: ' + str({k: (a[2][k], b[2].get(k)) for k in a[2] if a[2][k] != b[2].get(k)})
    assert a[3] == b[3] and a[4] == b[4] and a[5] == b[5], f'{what}: e_prev log / ledger counts / per-pass trace differ'

# ------------------------------------------------------------------------------------------------------------ defaults
def test_g7_is_the_default_and_g6_legacy_reachable(models):
    assert R3.RULES_DEFAULT == G7 and set(R3.RULES_V) == {G7, G6, LEG, R3.RULES_G8}
    for arm in (BASE, N2, CR):
        s = _b(arm); assert s.rules_v == G7 and s._g7 and s._g6 and not s._floor_net and s._qcap == 0.98 and s._picard_rate == 0.98
        g = _b(arm, rules_v=G6); assert g.rules_v == G6 and not g._g7 and g._floor_net == bool(arm[1].get('pass_net'))
        l = _b(arm, rules_v=LEG); assert l.rules_v == LEG and not l._g7 and not l._g6 and l._qcap == 0.9
    for pf in ('net', 'legacy'):       # 7b replaces the floor option: any explicit pass_floor under g7 is a contradiction
        with pytest.raises(ValueError, match='rule 7b'): _b(N2, pass_floor=pf)
    assert _b(N2, rules_v=G6, pass_floor='net')._floor_net

# ------------------------------------------------------------------------------------------------------------ pin: g6 == ea95704a
@pytest.fixture(scope='module')
def pinned_g6():
    """rhem3.py at PIN_G6 (the g6 rules commit), loaded as a sibling module of the package"""
    here = os.path.dirname(R3.__file__)
    try: src = subprocess.run(['git', 'show', f'{PIN_G6}:./rhem3.py'], cwd=here, capture_output=True, check=True).stdout
    except Exception as e: pytest.fail(f'git show {PIN_G6}: {e}')      # never skipped: this is the bit-identity evidence
    assert b"RULES_G6 = 'g6_20261023'" in src and b'RULES_G7' not in src          # it IS the g6 file
    name = 'HighOrderIntegration.integrators.sanaa._rhem3_pinned_ea95704a'
    spec = importlib.util.spec_from_loader(name, loader=None); mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(here, 'rhem3.py'); mod.__package__ = 'HighOrderIntegration.integrators.sanaa'
    sys.modules[name] = mod; exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    return mod

PIN_CASES = [(a, f, None) for a in JOB_ARMS for f in CELLS] + [(a, 'F3', 0.05) for a in ('base', 'N2', 'N2_Drate', 'N2loop_Drate_gate20')] \
            + [(a, 'F4', 0.3) for a in ('base', 'N2_Drate')] + [(a, 'F3', None, 1e-4) for a in ('N2', 'N2_Drate')]     # retries / fallbacks; floor firing

@pytest.mark.parametrize('case', PIN_CASES, ids=['-'.join(str(x) for x in c) for c in PIN_CASES])
def test_pin_g6_bit_identical_to_ea95704a(models, pinned_g6, monkeypatch, case):
    arm, fam, pr = case[:3]; sc, o = JOB_ARMS[arm]
    o = dict(o, rules_v=G6, **({} if pr is None else dict(picard_rate=pr)), **(dict(newton_tol=case[3]) if len(case) > 3 else {}))
    now = _full(sc, o, fam)
    with monkeypatch.context() as m:
        m.setattr(REG, 'RHEM3', pinned_g6.RHEM3); old = _full(sc, o, fam)
    _same(now, old, f'g6 {case}')
    assert now[0] is not None or now[1]

# ------------------------------------------------------------------------------------------------------------ 7a: the 60-pass cap
CAP = dict(E1=1e-30, newton_tol=0.0, picard_rate=1.5)       # the bound and the floor never hold; round-off rates <= 1.5 pass the rate test: attempts run to the cap

def test_7a_pass_cap_rejects(models):
    s = _b(BASE, 'F6', **CAP); u, rec = _traced(s, 'F6')
    rs = s._rs; P = rec['passes']
    att = {}
    for p in P: att.setdefault((p['step'], p['attempt']), []).append(p)
    capped = [k for k, rr in att.items() if rr[-1]['k'] == 59 and not rr[-1]['stopped']]
    assert capped and rs.n_reject_pass_cap == len(capped) and rs.n_stop_other == 0, (len(capped), rs.n_reject_pass_cap, rs.n_stop_other)
    for k in capped:     # the 60th pass ends the attempt with the rule-7a rejection, nothing accepted
        last = att[k][-1]; assert last['k'] == 59 and last['reject'] == 'pass_cap' and R3.PASS_CAP_MSG in last['exception'] and not last['stopped']
    assert rs.n_retry_uQ + rs.n_retry_uH > 0 and s.c.nsubfb > 0           # -> rule-5 retry -> sub-step fallback
    assert any('pass_cap' in st['rejects'] for st in rec['steps'])
    f = RM.fields(s); assert f['m_reject_pass_cap'] == rs.n_reject_pass_cap and f['m_stop_other'] == 0
    assert 'm_reject_pass_cap' in RM.DEFS and 'm_reject_pass_cap' in RM.SCHEME_KEYS
    # g6: the same attempts are ACCEPTED at the cap (the 24 Oct problem: m_stop_other)
    g = _b(BASE, 'F6', rules_v=G6, **CAP); _adv(g, 'F6')
    assert g._rs.n_reject_pass_cap == 0 and g._rs.n_stop_other > 0 and RM.fields(g)['m_stop_other'] > 0

def test_7a_net_arm_cap(models):
    s = _b(CR, 'F6', **CAP); u = _adv(s, 'F6')
    assert s._rs.n_reject_pass_cap > 0 and s._rs.n_stop_other == 0

# ------------------------------------------------------------------------------------------------------------ 7b: floor on |D_k|
@pytest.mark.parametrize('arm', [N2, CR, ('rHEM3-base', dict(pass_net='n2_v3_loop1', pass_stop='corrected_rate', pass_gate=0.2))], ids=['N2', 'CR', 'gate'])
def test_7b_floor_on_applied_update(models, arm):
    """newton_tol 1e-4 makes the floor fire on the toy. g7: no floor-first skip, the net runs on floor passes, every floor stop has
    |D_k| <= tol (1 + |u_P|) with D_k the applied update incl. c_k; g6: a floor stop never carries a net correction"""
    s = _b(arm, newton_tol=1e-4); u, rec = _traced(s)
    P = [p for p in rec['passes'] if p['mode'] == 'picard']
    assert not any(p['trace_skip'] == 'floor_first' for p in P) and s._rs.n_skip_floor_first == 0 and RM.fields(s)['m_net_skip_floor_first'] == 0
    fl = [p for p in P if p['stop_by'] == 'floor']
    assert fl and all(p['dc_norm'] <= p['floor_tol'] and p['floor_ok'] is True for p in fl)
    if 'pass_gate' not in arm[1]:      # the gated arm rarely runs the net near the floor (q small there)
        assert any(p['c_norm'] > 0 for p in fl), 'g7: no floor stop with the net correction applied on the toy'
    assert s._rs.n_stop_floor == len(fl)
    # every pass whose applied update is at the floor (and not stopped earlier by Phi-first / the bound) is accepted
    for p in P:
        if p['dc_norm'] <= p['floor_tol'] and not p['trace_prestop']: assert p['stopped'], p
    g = _b(arm, rules_v=G6, newton_tol=1e-4); _, rg = _traced(g)
    assert all(p['c_norm'] == 0.0 for p in rg['passes'] if p['stop_by'] == 'floor')

def test_7b_non_net_arm_unchanged(models):
    """base: D_k = d_k, so g7 differs from g6 only by rule 7a; on cells where no attempt reaches the cap the runs are bit-identical"""
    for fam in CELLS:
        for pr in (None, 0.05):
            o = dict(BASE[1], **({} if pr is None else dict(picard_rate=pr)))
            a = _full(BASE[0], dict(o, rules_v=G7), fam); b = _full(BASE[0], dict(o, rules_v=G6), fam)
            s = _b(BASE, fam, **({} if pr is None else dict(picard_rate=pr))); _adv(s, fam)
            if s._rs.n_reject_pass_cap == 0: _same(a, b, f'base {fam} pr={pr}')

# ------------------------------------------------------------------------------------------------------------ trace label
def test_trace_floor_label_only_when_the_floor_accepts(models):
    """job 1903873: D_k arms labelled 727 non-stopping passes 'floor' (the trace re-derived |D_k| <= tol, the scheme's floor block
    refused it). Now stop_by 'floor' only on an accepting pass: it is the last pass of its attempt, with no exception"""
    nfl = 0
    for rv in (G6, G7):
        for arm in (CR, N2):
            s = _b(arm, rules_v=rv, newton_tol=1e-4); _, rec = _traced(s)
            att = {}
            for p in rec['passes']: att.setdefault((p['step'], p['attempt']), []).append(p)
            for rr in att.values():
                for i, p in enumerate(rr):
                    if p['stop_by'] == 'floor': nfl += 1; assert i == len(rr) - 1 and not p['exception'] and p['floor_ok'] is True, (rv, arm, p)
                    elif not p['stopped']: assert p['floor_ok'] is False, (rv, arm, p)      # a pass that went on was never floor-accepted
    assert nfl > 0

# ------------------------------------------------------------------------------------------------------------ base rates, refreshes
def test_base_arm_rates_recorded(models):
    for rv in (G7, G6, LEG):
        s = _b(BASE, rules_v=rv); _, rec = _traced(s)
        want = []
        for p0, p1 in zip(rec['passes'], rec['passes'][1:]):
            if (p1['step'], p1['attempt']) == (p0['step'], p0['attempt']) and p1['k'] == p0['k'] + 1 and p1['mode'] == 'picard': want.append(p1['dc_norm'] / p0['dc_norm'])
        f = RM.fields(s)
        assert want and np.isfinite(f['m_q_D_median']) and np.isfinite(f['m_q_phi_median'])
        assert f['m_q_D_median'] == pytest.approx(float(np.median(want)), rel=1e-12) and f['m_q_phi_median'] == pytest.approx(f['m_q_D_median'], rel=1e-12)

def test_refreshes_main(models):
    """legacy recomputes the in-pass refresh (the only rule set where the main steps refresh here): m_refreshes_main == the
    refreshes counted inside the main steps (spy), < m_refreshes when the start ramp refreshed; g7 / g6 (rule 2): 0"""
    s = _b(N2, rules_v=LEG, picard_rate=0.05); st0 = s.step; per = []
    def step(t, h):
        main = hasattr(s.c, 'start_counts'); r0 = s.c.nLrefresh; fb0 = s.c.nsubfb; u = st0(t, h)
        if main: per.append((s.c.nLrefresh - r0, s.c.nsubfb - fb0))
        return u
    s.step = step; _adv(s)
    f = RM.fields(s)
    assert f['m_refreshes_main'] > 0 and f['m_refreshes_main'] <= f['m_refreshes']
    lo = sum(r for r, fb in per if fb == 0); hi = sum(r for r, _ in per)       # a fallback step's delta also holds rhem2's sub-step refreshes
    assert 0 < lo <= f['m_refreshes_main'] <= hi
    if all(fb == 0 for _, fb in per): assert f['m_refreshes_main'] == hi
    g = _b(N2, picard_rate=0.05); _adv(g); assert RM.fields(g)['m_refreshes_main'] == 0
    assert 'start ramp' in RM.DEFS['m_refreshes'] and 'start ramp' in RM.DEFS['m_L_builds'] and 'm_refreshes_main' in RM.SCHEME_KEYS

# ------------------------------------------------------------------------------------------------------------ the 8 job arms under g7
@pytest.mark.parametrize('key', list(JOB_ARMS))
def test_job_arm_runs_under_g7(models, key):
    sc, o = JOB_ARMS[key]
    for fam in CELLS:
        s = REGISTRY[sc](_eq(fam), backend=PR.BACKEND, **dict(o)); assert s.rules_v == G7
        u = _adv(s, fam, Nt=8); assert u is not None and np.all(np.isfinite(u)) and s.c.nsteps > 0
        f = RM.fields(s); bad = [k for k in RM.SCHEME_KEYS if k not in f]; assert not bad, bad
        assert f['scheme_rules'] == G7 and f['m_net_skip_floor_first'] == 0
        assert f['m_stop_bound'] + f['m_stop_floor'] + f['m_stop_phi_first'] + f['m_stop_accept_phi'] + f['m_stop_other'] + f['m_attempts_rejected'] == f['m_attempts']

# ------------------------------------------------------------------------------------------------------------ cell join key
BENCH = os.path.join(os.path.dirname(os.path.abspath(FT.__file__)), '..', '..', 'benchmark')

def test_cells_join_key_and_root_cause():
    tc = FT._load_cells(os.path.join(BENCH, 'trace_cells_20261023.json')); fc = FT._load_cells(os.path.join(BENCH, 'fullT_cells_20261022.json'))
    assert len(tc) == 175 and len(fc) == 234
    miss = FT.cells_not_in_rows(tc, fc)
    assert len(miss) == 117          # job 1903873's unjoined trace cells: sampled from the evaluate ladder, not from the full-T cells
    assert FT.cells_not_in_rows(fc, fc) == []
    assert FT.cell_id('T1', 'x__N24_Nt8_t1') == 'T1__x__N24_Nt8_t1'

def test_trace_cells_refuses_cells_without_rows(models, tmp_path):
    cells = tmp_path / 'c.json'; rows = tmp_path / 'r.json'
    cells.write_text(json.dumps([dict(group='T1hiM', M=24, Nt=8, label='nope')])); rows.write_text(json.dumps([dict(group='T1hiM', M=24, Nt=16, label='nope')]))
    assert FT.trace_cells('base=rHEM3-base', str(cells), str(tmp_path / 'o'), rows_cells=str(rows)) == 2
    assert not os.path.exists(tmp_path / 'o' / 'csv')

def test_fullT_row_carries_the_trace_cell_key(monkeypatch):
    fam = 'F3'; eq = _eq(fam); kw = dict(eq.params) if hasattr(eq, 'params') else None
    for g in ('T1hiM', 'T5hiM'):
        for f, k_, _n in splits.settings(g):
            if f == fam: kw = dict({a: b for a, b in k_.items() if a != 'M'}, M=24); break
    from HighOrderIntegration.io.naming import run_label
    monkeypatch.setattr(E, 'timed_run', lambda eq, scheme, opts, mode, it, arm=None, vs_base=None: dict(label=run_label(eq, Nt=it), err=1.0, stable=True, M=24))
    rows = E._unit('ladder', 'base', 'rHEM3-base', {}, fam, kw, (8,), 24, {}, False, group='T1hiM')
    lab = run_label(splits.make_equation(fam, kw), Nt=8)
    assert rows and rows[0]['group'] == 'T1hiM' and rows[0]['cell'] == FT.cell_id('T1hiM', lab)
