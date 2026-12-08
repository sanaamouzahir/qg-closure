"""Independent review tests (22 Oct) of the NN2-only arms, the counterfactual pass_stop='drop_corr' and the per-pass trace.

Toy cells only (M = 32, Nt <= 16, a few seconds). Synthetic v3 nets (seeded random weights, saved by the package's own
save_net in a temporary models dir) so every v3 code path runs without the production nets.

  1. every existing arm (base, est, NE) of the working tree is BIT-IDENTICAL to HEAD (git archive of the package; read-only git)
  2. N2 = rHEM3-base:pass_net=..  is bit-identical to NE with NN3 switched off (rHEM3-est:pass_net=..,est=exact,E1=0.1)
  3. pass_stop='drop_corr' on an arm without a pass net is bit-identical to that arm
  4. NEdrop vs NE: identical pass by pass up to the first pass where the BASE test fac*|dup| <= theta e_prev holds; there NEdrop
     stops; NE continues only if its net term kept the bound above the threshold
"""
import os, sys, json, math, subprocess, tempfile, shutil, hashlib
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # .../HighOrderIntegration (bundle root)
PKG_REL = 'HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration'

RUNNER = r'''
import sys, os, json, hashlib, numpy as np
root, models, spec = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, root)
from HighOrderIntegration import paths
paths.MODELS = models
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.banded import Banded
from HighOrderIntegration.ml.training import splits
out = {}
for name, (fam, kw, Nt, scheme, opts) in spec.items():
    p = splits.make_equation(fam, kw); s = REGISTRY[scheme](p, backend=Banded, **opts)
    tr = opts.get('pass_trace')
    if 'pass_trace' in opts: s.opts['pass_trace'] = []
    u = s.advance(p.u0(), p.T / Nt, p.T, start='ramp')
    c = {k: (float(getattr(s.c, k)) if isinstance(getattr(s.c, k), float) else int(getattr(s.c, k))) for k in s.c.FIELDS}
    led = sorted((repr(k), float(v)) for k, v in (s.c.led.counts.items() if hasattr(s.c.led.counts, 'items') else []))
    tot = {}
    for k, v in s.c.led.counts.items():
        key = k[1] if isinstance(k, tuple) and len(k) == 2 else k; tot[repr(key)] = tot.get(repr(key), 0) + v
    split = sorted((repr(k), float(v)) for k, v in s.c.led.counts.items() if not (isinstance(k, tuple) and k[0] in ('bk', 'est')))
    out[name] = dict(u=hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest(), finite=bool(np.all(np.isfinite(u))), c=c,
                     led=hashlib.sha256(repr(led).encode()).hexdigest(), nled=len(led),
                     ledtot=hashlib.sha256(repr(sorted(tot.items())).encode()).hexdigest(), ledsplit=hashlib.sha256(repr(split).encode()).hexdigest(),
                     elog=hashlib.sha256(repr([(float(a), float(b)) for a, b in s.e_log]).encode()).hexdigest(),
                     trace=[list(map(lambda x: x if isinstance(x, (int, str)) else float(x), t)) for t in (s.opts.get('pass_trace') or [])])
print('JSON' + json.dumps(out))
'''

CELLS = {'F3': dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0),
         'F4': dict(M=32, r=3.0, a=1.45, eps=0.07, kappa0=0.07, n_exp=1.0),
         'F6': dict(M=32, A=1.0, nu=0.5, b=0.5, kappa0=0.05, n_exp=1.0)}
NTS = {'F3': 8, 'F4': 16, 'F6': 8}

def _run(root, models, spec):
    r = subprocess.run([sys.executable, '-I', '-c', RUNNER, root, models, json.dumps(spec)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads([l for l in r.stdout.splitlines() if l.startswith('JSON')][-1][4:])

@pytest.fixture(scope='module')
def models_dir():
    torch = pytest.importorskip('torch')
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as Mo, features as F
    from HighOrderIntegration import paths
    td = tempfile.mkdtemp(prefix='nn2rev_'); old = paths.MODELS; paths.MODELS = td
    try:
        torch.manual_seed(1); n2 = Mo.build('N2', 'dil2t', 9, 1)
        with torch.no_grad():
            for prm in n2.parameters(): prm.mul_(0.3)                       # a small, non-zero, non-trivial correction
        Mo.save_net('n2_r', n2, dict(kind='N2', arch='dil2t', cin=9, cout=1, macs_per_point=n2.macs_per_point(), consts=None, features_version=F.FEATURES_VERSION['N2']))
        torch.manual_seed(2); n3 = Mo.build('N3', cin=9)
        Mo.save_net('n3_r', n3, dict(kind='N3', arch='mlp', cin=9, cout=1, macs=n3.macs(), mu=[0.0] * 9, sd=[1.0] * 9, features_version=F.FEATURES_VERSION['N3']))
    finally: paths.MODELS = old
    yield td
    shutil.rmtree(td, ignore_errors=True)

@pytest.fixture(scope='module')
def head_root():
    repo = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT, capture_output=True, text=True)
    if repo.returncode != 0: pytest.skip('no git')
    td = tempfile.mkdtemp(prefix='nn2rev_head_')
    import tarfile, io
    a = subprocess.run(['git', 'archive', '--format=tar', 'HEAD', PKG_REL], cwd=repo.stdout.strip(), capture_output=True)
    if a.returncode != 0: pytest.skip('git archive failed: ' + a.stderr.decode(errors='replace'))
    with tarfile.open(fileobj=io.BytesIO(a.stdout)) as tf: tf.extractall(td)
    yield os.path.join(td, os.path.dirname(PKG_REL))
    shutil.rmtree(td, ignore_errors=True)

ARMS_OLD = {'base': ('rHEM3-base', {}), 'est': ('rHEM3-est', dict(est_model='n3_r', E1=0.1)),
            'NE': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1)),
            'rHEM3': ('rHEM3', {}), 'N2legacy': ('rHEM3-base', dict(pass_net='n2_r'))}

def _spec(arms, extra=None):
    return {f'{a}|{f}': (f, CELLS[f], NTS[f], sc, dict(op, **(extra or {}))) for a, (sc, op) in arms.items() for f in CELLS}

def _strip(d): return {k: dict(v, trace=None) for k, v in d.items()}

NEW_COUNTERS = ('n_refresh_net_rerun',)        # counters added after HEAD: must be 0 on every old arm
def _vs_head(new, old):
    out = {}
    for k in new:
        bad = [f for f in ('u', 'elog') if new[k][f] != old[k][f]]
        if new[k]['ledtot'] != old[k]['ledtot']: bad.append('ledger per-key totals')
        # component split NOT compared: the bookkeeping ruling moves charges out of pass/pred/... into 'bk' (counting only)
        cn, co = new[k]['c'], old[k]['c']
        # a NEW_COUNTERS field is compared as soon as HEAD has it (HEAD a6e9ef8c+ carries n_refresh_net_rerun: dropping it from
        # the new side only made this check fail on runs with identical counters)
        if {x: v for x, v in cn.items() if x in co or x not in NEW_COUNTERS} != co: bad.append('c')
        if any(cn.get(x, 0) != 0 for x in NEW_COUNTERS): bad.append('new_counter_nonzero')
        out[k] = bad
    return out

def test_existing_arms_bit_identical_to_head(models_dir, head_root):
    """trace OFF (default) + pass_stop None: base / est / NE / rHEM3 / base+pass_net = HEAD, bit for bit (state, every counter,
    every ledger key, the e_prev log)"""
    new = _run(ROOT, models_dir, _spec(ARMS_OLD)); old = _run(head_root, models_dir, _spec(ARMS_OLD))
    assert all(v['finite'] for v in new.values()), {k: v['finite'] for k, v in new.items()}
    diff = _vs_head(new, old)
    assert not any(diff.values()), diff

def test_existing_arms_with_old_pass_trace_bit_identical_to_head(models_dir, head_root):
    """the pre-existing opts['pass_trace'] list hook: same tuples and same numerics as HEAD"""
    new = _run(ROOT, models_dir, _spec(ARMS_OLD, dict(pass_trace=[]))); old = _run(head_root, models_dir, _spec(ARMS_OLD, dict(pass_trace=[])))
    assert not any(_vs_head(new, old).values()), _vs_head(new, old)
    assert {k: v['trace'] for k, v in new.items()} == {k: v['trace'] for k, v in old.items()}

def test_n2_equals_ne_with_nn3_off(models_dir):
    arms = {'N2': ('rHEM3-base', dict(pass_net='n2_r')), 'NEx': ('rHEM3-est', dict(pass_net='n2_r', est='exact', est_model='n3_r', E1=0.1))}
    r = _run(ROOT, models_dir, _spec(arms))
    for f in CELLS:
        a, b = r[f'N2|{f}'], r[f'NEx|{f}']
        assert a['finite'] and a['c']['nNN'] > 0 and (a['u'], a['c'], a['led'], a['elog']) == (b['u'], b['c'], b['led'], b['elog']), f
    # and no NN3 at all: N2's net calls = its pass passes with a net (no estimator forward); est NN3 alone adds nNN
    e = _run(ROOT, models_dir, _spec({'est': ('rHEM3-est', dict(est_model='n3_r', E1=0.1))}))
    assert sum(e[f'est|{f}']['c']['nNN'] for f in CELLS) > 0, {f: e[f'est|{f}']['c']['nNN'] for f in CELLS}

def test_drop_corr_is_inert_without_pass_net(models_dir):
    arms = {'base': ('rHEM3-base', {}), 'est': ('rHEM3-est', dict(est_model='n3_r', E1=0.1))}
    a = _run(ROOT, models_dir, _spec(arms)); b = _run(ROOT, models_dir, _spec(arms, dict(pass_stop='drop_corr')))
    assert _strip(a) == _strip(b)

def test_drop_corr_changes_only_the_stopping_pass(models_dir):
    """NEdrop vs NE with the old tuple trace (t, it, mode, rate, nd, thr, refreshed): identical up to the first divergent pass;
    that pass is a stop of NEdrop (its last pass of the step) and NE's pass there is the same pass index"""
    arms = {'NE': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1)),
            'NEd': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1, pass_stop='drop_corr')),
            'N2': ('rHEM3-base', dict(pass_net='n2_r')), 'N2d': ('rHEM3-base', dict(pass_net='n2_r', pass_stop='drop_corr'))}
    r = _run(ROOT, models_dir, _spec(arms, dict(pass_trace=[])))
    ndiff = 0
    for x, y in (('NE', 'NEd'), ('N2', 'N2d')):
        for f in CELLS:
            A, B = r[f'{x}|{f}']['trace'], r[f'{y}|{f}']['trace']
            k = next((i for i, (p, q) in enumerate(zip(A, B)) if p != q), None)
            if k is None:
                # no divergence in the traced tuples: the drop either never fired, or fired on NE's own stopping pass (same tuple,
                # different returned state): then the state may differ but the pass counts are identical
                assert len(A) == len(B) or r[f'{x}|{f}']['u'] != r[f'{y}|{f}']['u'], (x, f)
                continue
            ndiff += 1
            # the divergent tuple is a later pass of the same step in NE: the drop returned early (fewer passes in that step)
            assert A[k][0] == B[k][0] or B[k][1] == 0, (x, f, A[k], B[k])
    # with a non-zero net the counterfactual must change something somewhere on these cells (else the test proves nothing)
    assert ndiff > 0 or any(r[f'NE|{f}']['u'] != r[f'NEd|{f}']['u'] for f in CELLS)

# ---------------------------------------------------------------- trace-cells: trace on == off, and the check is not a tautology
@pytest.fixture()
def toy_unit(models_dir, monkeypatch):
    from HighOrderIntegration import paths
    from HighOrderIntegration.ml.validation import fullT as FT
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    from HighOrderIntegration.benchmark import protocols as PR
    monkeypatch.setattr(paths, 'MODELS', models_dir); monkeypatch.setattr(paths, 'NET_MAP', {})
    monkeypatch.setattr(FT, '_cell_setting', lambda c: (c['family'], CELLS[c['family']]))
    monkeypatch.setattr(E, '_ref_guard', lambda eq: 'test')
    monkeypatch.setattr(PR, 'error_ref', lambda eq, T: np.ones(eq.n))
    return FT

ARMS_T = {'base': ('rHEM3-base', {}), 'NE': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1)),
          'N2': ('rHEM3-base', dict(pass_net='n2_r')), 'NEdrop': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1, pass_stop='drop_corr'))}

@pytest.mark.parametrize('fam', list(CELLS))
def test_trace_unit_same_and_records(toy_unit, fam):
    cell = dict(group='toy', M=32, Nt=NTS[fam], label=f'toy_{fam}', family=fam)
    for k, (sc, o) in ARMS_T.items():
        r = toy_unit.trace_unit(k, sc, o, cell)
        assert r['run']['trace_same'] is True, (k, fam, r['run'].get('fail'))
        assert r['passes'] and r['steps']
        # trace rows carry their own keys only: no production ledger / cost column names in the pass rows
        assert not ({'Cmeas', 'wall', 'T_model', 'price_table', 'ledger_json'} & set(r['passes'][0]) | {'Cmeas', 'wall'} & set(r['run'])), k
        # every reduction finite or an explicit NaN; stop_by consistent with the flags
        for p in r['passes']:
            assert all(x in ('cell', 'arm', 'step', 'attempt', 'k') or x.startswith('trace_') for x in p), sorted(p)
            if p['trace_stop_by'] == 'base_bound_drop_c': assert k == 'NEdrop' and p['trace_base_ok']
            if k != 'NEdrop': assert p['trace_stop_by'] != 'base_bound_drop_c'
            if p['trace_mode'] == 'picard' and k in ('NE', 'N2', 'NEdrop'): assert p['trace_nn2_bound'] >= p['trace_base_bound']
        sh = [p for p in r['passes'] if 'trace_ustar_status' in p]
        assert sh and all(p['trace_ustar_passes'] <= 50 for p in sh)

def test_trace_same_is_not_a_tautology(toy_unit, monkeypatch):
    """a trace that DID change the run (theta changed when the trace switches on) must give trace_same False"""
    FT = toy_unit; real = FT.attach_v3_trace
    def bad(s):
        rec, on, off = real(s)
        def on2(): s.opts['E1'] = 0.01; on()
        return rec, on2, off
    monkeypatch.setattr(FT, 'attach_v3_trace', bad)
    r = FT.trace_unit('NE', *ARMS_T['NE'], dict(group='toy', M=32, Nt=NTS['F3'], label='toy_F3', family='F3'))
    assert r['run']['trace_same'] is False

# ---------------------------------------------------------------- the shadow u* (trace only): capped, NaN-safe, leaves no state
def _fake_frame(G):
    from HighOrderIntegration.integrators.base import Counters
    class Lin: tol = 1e-3; atol = 0.0; direct = False
    class Me: pass
    me = Me(); me.c = Counters(); me.c.nf = 7; me.lin = Lin(); me._L = lambda v: None
    S = ['S0']; calls = []
    def G_(v): calls.append(1); me.c.nf += 1; me.lin.tol = 1e-13; return G(v)
    return dict(self=me, S=S, setup=lambda L: 'shadow', G=G_), me, S, calls

@pytest.mark.parametrize('G, want', [(lambda v: -(v * 1e300) - 1e300, 'nonfinite'), (lambda v: -np.full_like(v, 1e200) * 0 - np.inf, 'nonfinite'), (lambda v: -0.5 * v, 'stalled'),
                                     (lambda v: 0.5 * v, 'converged'), (lambda v: (_ for _ in ()).throw(ValueError('boom')), 'error')])
def test_shadow_capped_nan_safe_and_stateless(G, want):
    from HighOrderIntegration.ml.validation import fullT as FT
    L, me, S, calls = _fake_frame(G)
    us, st, n, nd = FT._shadow_ustar(L, np.ones(8))
    assert st.startswith(want), st
    assert n <= FT.SHADOW_MAX and len(calls) <= FT.SHADOW_MAX
    assert (us is None) == (want in ('nonfinite', 'error'))
    assert S[0] == 'S0' and me.c.nf == 7 and me.lin.tol == 1e-3          # S, counters, solver state restored
    rows = [dict(threshold=1.0)]; FT._shadow_fill(rows, [(np.ones(8), None)], L, np.ones(8), 'test')
    r = rows[0]; assert all(k.startswith('trace_') for k in r if k != 'threshold')
    if want in ('nonfinite', 'error'): assert math.isnan(r['trace_err_base']) and r['trace_err_base_le_thr'] == ''
    assert math.isnan(r['trace_err_corr'])                                # no corrected candidate -> NaN, never 0

def test_shadow_cap_hit():
    from HighOrderIntegration.ml.validation import fullT as FT
    k = [0]
    def G(v): k[0] += 1; return 0.001 * v * (1.0 + 1e-3 * (-1) ** k[0])  # slowly contracting, never stalls within 50 passes
    L, me, S, calls = _fake_frame(G)
    us, st, n, nd = FT._shadow_ustar(L, np.ones(8)); assert len(calls) <= FT.SHADOW_MAX and st in ('cap', 'converged', 'stalled')

# ---------------------------------------------------------------- pass_gate (with drop_corr) and pass_stop='corrected_rate'
def _cmp(r, a, b, f):
    x, y = r[f'{a}|{f}'], r[f'{b}|{f}']
    return [k for k in ('u', 'c', 'led', 'elog') if x[k] != y[k]]

def test_gate_plus_inf_is_base_and_minus_inf_is_drop(models_dir):
    inf = float('inf')
    arms = {'base': ('rHEM3-base', {}), 'Ginf': ('rHEM3-base', dict(pass_net='n2_r', pass_stop='drop_corr', pass_gate=inf)),
            'est': ('rHEM3-est', dict(est_model='n3_r', E1=0.1)), 'EGinf': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1, pass_stop='drop_corr', pass_gate=inf)),
            'N2d': ('rHEM3-base', dict(pass_net='n2_r', pass_stop='drop_corr')), 'Gm': ('rHEM3-base', dict(pass_net='n2_r', pass_stop='drop_corr', pass_gate=-inf)),
            'NEd': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1, pass_stop='drop_corr')),
            'EGm': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1, pass_stop='drop_corr', pass_gate=-inf))}
    r = _run(ROOT, models_dir, _spec(arms))
    bad = {f: {p: _cmp(r, *p, f) for p in (('base', 'Ginf'), ('est', 'EGinf'), ('N2d', 'Gm'), ('NEd', 'EGm'))} for f in CELLS}
    assert not any(v for d in bad.values() for v in d.values()), bad
    assert all(r[f'Ginf|{f}']['c']['nNN'] == 0 and r[f'Ginf|{f}']['c']['nMAC'] == 0 for f in CELLS)     # gated off: never charged for the net

def test_gate_finite_charges_only_open_passes(models_dir):
    arms = {f'G{g}': ('rHEM3-base', dict(pass_net='n2_r', pass_stop='drop_corr', pass_gate=g)) for g in (0.05, 0.1, 0.2)}
    arms['N2d'] = ('rHEM3-base', dict(pass_net='n2_r', pass_stop='drop_corr'))
    r = _run(ROOT, models_dir, _spec(arms))
    for f in CELLS:
        n = [r[f'G{g}|{f}']['c']['nNN'] for g in (0.05, 0.1, 0.2)]
        assert all(r[f'G{g}|{f}']['finite'] for g in (0.05, 0.1, 0.2))
        for g in (0.05, 0.1, 0.2):
            c = r[f'G{g}|{f}']['c']; assert c['nMAC'] == 0 or c['nNN'] > 0                     # MACs only with a net call
        assert all(x <= r[f'N2d|{f}']['c']['nnewton'] for x in n)                               # at most one net call per pass

def test_corrected_rate_needs_net_and_runs(models_dir):
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.integrators.linear.banded import Banded
    from HighOrderIntegration.ml.training import splits
    with pytest.raises(ValueError): REGISTRY['rHEM3-base'](splits.make_equation('F3', CELLS['F3']), backend=Banded, pass_stop='corrected_rate')
    r = _run(ROOT, models_dir, _spec({'N2cr': ('rHEM3-base', dict(pass_net='n2_r', pass_stop='corrected_rate'))}))
    assert all(r[f'N2cr|{f}']['finite'] for f in CELLS)
