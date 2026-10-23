"""Tests (22 Oct) of rHEM3 pass_stop='corrected_rate' (Sanaa's rule): fixed-point iteration on Phi^ = Phi + NN.

Spec under test (v3 pass net, ML-N rules on):
  each pass evaluates Phi^(u_k) = Phi(u_k) + c_k in full, D_k = Phi^(u_k) - u_k = d_k + c_k;
  rate test |D_k| / |D_{k-1}| > picard_rate -> refresh / fallback (as base does with d), the net call before it charged
  (in-pass refresh: L at u_k, d_k again, the net re-run at u_k (n_refresh_net_rerun), no second rate test, the same pass k);
  stop fac(q_k) |D_k| <= theta e_prev, q_k = |D_k| / |D_{k-1}|, fac = q^/(1 - q^), q^ = min(0.9, q) (stop_bound='exact');
  pass 0: the usual rate min(1, carried crate_p); the accepted point is Phi^(u_k) = u_k + D_k.

Toy cells (M = 32, Nt <= 16, seconds). Synthetic v3 nets saved in a temporary models dir: n2_r (small random), n2_z (all
weights zero: c == 0), n2_big (large random: provokes rejected evaluations), n3_r (estimator).

  (a) zero net: corrected_rate == base (state / e_prev log / every structural counter / the pass trace); vs the N2 arm with the
      same zero net: same passes, net calls = N2's + the re-runs; refused without a pass net / with cr_rate / mixing options
  (b) per pass, from record_passes: D_k = d_k + c_k, bound = fac(q_k)|D_k| with q_k = |D_k|/|D_{k-1}| (pass 0: min(1, crate_p)),
      a non-refreshed pass has q_k <= picard_rate, the stop is the first pass with bound <= thr, the accepted state is u_k + D_k
  (c) one net call per evaluation of Phi^, the rejected one included: ledger nn[...] == nNN == npicard + n_refresh_net_rerun (> 0);
      main_plots_v3_adjusted.n_refresh (ledger identity) == its cross-check == the true main-step refresh count
  (d) the option absent: base / est / NE / rHEM3 / N2 == HEAD; NEdrop / N2drop == the working tree with the corrected_rate
      code textually removed
  (e) trace on == trace off for the corrected_rate arms (fullT.trace_unit)
"""
import os, sys, json, math, subprocess, tempfile, shutil, io, tarfile
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # .../HighOrderIntegration (bundle root)
PKG_REL = 'HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration'
RHEM3_REL = os.path.join('HighOrderIntegration', 'integrators', 'sanaa', 'rhem3.py')

RUNNER = r'''
import sys, os, json, hashlib, numpy as np
root, models, spec, want_rec = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4] == '1'
sys.path.insert(0, root)
from HighOrderIntegration import paths
paths.MODELS = models
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.banded import Banded
from HighOrderIntegration.ml.training import splits
H = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
out = {}
for name, (fam, kw, Nt, scheme, opts) in spec.items():
    p = splits.make_equation(fam, kw); s = REGISTRY[scheme](p, backend=Banded, **opts)
    s.opts['pass_trace'] = []
    if want_rec: s.opts['record_passes'] = []
    pr = dict(nn0=None, lr0=None, np0=None, nNN0=None); orig = s.step
    def step(t, h, orig=orig, s=s, pr=pr):
        if pr["nn0"] is None and hasattr(s.c, "start_counts"): pr["nn0"] = s.c.nnewton; pr["lr0"] = s.c.nLrefresh; pr["np0"] = s.c.npicard; pr["nNN0"] = s.c.nNN; pr["rr0"] = getattr(s.c, "n_refresh_net_rerun", 0); pr["tr0"] = len(s.opts["pass_trace"]); pr["c0"] = {k: getattr(s.c, k) for k in ("nsubfb", "npredfb", "nfirstnewton", "nfail")}
        return orig(t, h)
    s.step = step
    u = s.advance(p.u0(), p.T / Nt, p.T, start='ramp')
    c = {k: (float(getattr(s.c, k)) if isinstance(getattr(s.c, k), float) else int(getattr(s.c, k))) for k in s.c.FIELDS}
    led = {repr(k): float(v) for k, v in (s.c.led.counts.items() if hasattr(s.c.led.counts, 'items') else [])}
    rec = []
    if want_rec:
        for q in s.opts['record_passes']:
            rec.append({k: (np.asarray(q[k], dtype=float).tolist() if k in ('u', 'dup', 'delta', 'corr', 'ustar') else float(q[k]))
                        for k in ('t_step', 'k', 'u', 'dup', 'delta', 'corr', 'bound', 'thr', 'ustar', 'crate_start', 'npass', 'refreshed', 'e_prev')})
    rr = getattr(s.c, 'n_refresh_net_rerun', None)
    if rr is None: rr = getattr(s, 'n_refresh_net_rerun', 0)
    out[name] = dict(u=H(u), finite=bool(np.all(np.isfinite(u))), c=c, led=led, led_tot={repr(k): float(v) for k, v in s.c.led.totals_by_key().items()}, by_comp=s.c.led.totals_by_comp(),
                     elog=hashlib.sha256(repr([(float(a), float(b)) for a, b in s.e_log]).encode()).hexdigest(),
                     trace=[[x if isinstance(x, (int, str)) else float(x) for x in t] for t in s.opts['pass_trace']], rec=rec,
                     incomplete=int(getattr(s, 'n_pass_incomplete', 0)), rerun=int(rr),
                     nnewton_start=pr['nn0'], np0=pr['np0'], nNN0=pr['nNN0'], rr0=pr.get('rr0'), c0=pr.get('c0'), tr0=pr.get('tr0'), main_refresh=(None if pr['lr0'] is None else s.c.nLrefresh - pr['lr0']))
print('JSON' + json.dumps(out))
'''

CELLS = {'F3': dict(M=32, case='smooth', mean=1.4, amp=0.45, kappa0=0.15, n_exp=0),
         'F4': dict(M=32, r=3.0, a=1.45, eps=0.07, kappa0=0.07, n_exp=1.0),
         'F6': dict(M=32, A=1.0, nu=0.5, b=0.5, kappa0=0.05, n_exp=1.0)}
NTS = {'F3': 8, 'F4': 16, 'F6': 8}
CR = dict(pass_stop='corrected_rate')
# the structural counters (passes, refreshes, fallbacks, actions); the net / vector-op / timing counters are compared separately
STRUCT = ('nf', 'nft', 'nJ', 'nL', 'nS', 'nphi', 'nlin', 'nnewton', 'npicard', 'nswitch', 'nLrefresh', 'nsubfb', 'npredfb', 'nfail',
          'nrej', 'nsteps', 'nfirstnewton', 'nfirstest', 'nstartrej', 'ninadm')

def _run(root, models, spec, rec=False):
    r = subprocess.run([sys.executable, '-I', '-c', RUNNER, root, models, json.dumps(spec), '1' if rec else '0'], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads([l for l in r.stdout.splitlines() if l.startswith('JSON')][-1][4:])

def _spec(arms, extra=None, cells=None):
    return {f'{a}|{f}': (f, CELLS[f], NTS[f], sc, dict(op, **(extra or {}))) for a, (sc, op) in arms.items() for f in (cells or CELLS)}

def _nn_count(led):
    return sum(v for k, v in led.items() if "'nn[" in k)

@pytest.fixture(scope='module')
def models_dir():
    torch = pytest.importorskip('torch')
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as Mo, features as F
    from HighOrderIntegration import paths
    td = tempfile.mkdtemp(prefix='crate_'); old = paths.MODELS; paths.MODELS = td
    try:
        def n2(name, seed, scale):
            torch.manual_seed(seed); n = Mo.build('N2', 'dil2t', 9, 1)
            with torch.no_grad():
                for prm in n.parameters(): prm.mul_(scale)
            Mo.save_net(name, n, dict(kind='N2', arch='dil2t', cin=9, cout=1, macs_per_point=n.macs_per_point(), consts=None, features_version=F.FEATURES_VERSION['N2']))
        n2('n2_r', 1, 0.3); n2('n2_z', 1, 0.0); n2('n2_big', 3, 4.0); n2('n2_m', 3, 1.0); n2('n2_h', 3, 2.0)
        torch.manual_seed(2); n3 = Mo.build('N3', cin=9)
        Mo.save_net('n3_r', n3, dict(kind='N3', arch='mlp', cin=9, cout=1, macs=n3.macs(), mu=[0.0] * 9, sd=[1.0] * 9, features_version=F.FEATURES_VERSION['N3']))
    finally: paths.MODELS = old
    yield td
    shutil.rmtree(td, ignore_errors=True)

def _same_run(a, b, skip=()):
    """state, e_prev log, structural counters, and the per-pass trace (t, it, mode, rate, |du|, thr, refreshed)"""
    bad = [f for f in ('u', 'elog') if a[f] != b[f]]
    bad += [k for k in STRUCT if k not in skip and a['c'].get(k) != b['c'].get(k)]
    if len(a['trace']) != len(b['trace']): bad.append(('trace_len', len(a['trace']), len(b['trace'])))
    else:
        for p, q in zip(a['trace'], b['trace']):
            if p[:3] + p[4:] != q[:3] + q[4:]: bad.append(('trace', p, q)); break
            # the trace rate under the ML-N rules is the Phi secant capped at 1; with c = 0 it equals |d_k|/|d_{k-1}| to round-off
            if not math.isclose(min(p[3], 1.0), min(q[3], 1.0), rel_tol=1e-12, abs_tol=1e-300): bad.append(('trace_rate', p, q)); break
    return bad

def _build(scheme, opts):
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.integrators.linear.banded import Banded
    from HighOrderIntegration.ml.training import splits
    return REGISTRY[scheme](splits.make_equation('F3', CELLS['F3']), backend=Banded, **opts)

# ------------------------------------------------------------------------------------------------ (a) zero net == base
ARMS_A = {'base': ('rHEM3-base', dict(stop_bound='exact')),
            'N2z': ('rHEM3-base', dict(pass_net='n2_z', stop_bound='exact')),
            'CRz': ('rHEM3-base', dict(pass_net='n2_z', stop_bound='exact', **CR)),
            'est': ('rHEM3-est', dict(est_model='n3_r', E1=0.1, stop_bound='exact')),
            'NECRz': ('rHEM3-est', dict(pass_net='n2_z', est_model='n3_r', E1=0.1, stop_bound='exact', **CR))}

@pytest.fixture(scope='module')
def runs_a(models_dir): return _run(ROOT, models_dir, _spec(ARMS_A))

def _main_fails(R):
    """main-step failed attempts, each = one failed rate test whose net call is charged but whose pass is not counted (ruling
    22 Oct: base's counter convention): sub-step fallbacks + predictor fallbacks + first-step Newton fallbacks"""
    c, c0 = R['c'], R['c0']; return sum(c[k] - c0[k] for k in ('nsubfb', 'npredfb', 'nfirstnewton'))

def _main_nn_identity(R):
    """main steps (after the start ramp): net calls == counted corrections() Picard passes + in-pass refresh re-runs + failed-attempt
    net calls. The counted passes are the pass_trace's picard tuples (one per counted pass, appended right after the update): the
    sub-step fallback's one-step solves also count npicard but run without the pass net (npicard is used when nsubfb == 0)"""
    c = R['c']; npass = sum(1 for t in R['trace'][R['tr0']:] if t[2] == 'picard')
    if c['nsubfb'] == R['c0']['nsubfb']: assert npass == c['npicard'] - R['np0'], ('trace passes != npicard on main steps', npass, c['npicard'] - R['np0'])
    return (c['nNN'] - R['nNN0'], npass + (c['n_refresh_net_rerun'] - R['rr0']) + _main_fails(R))

def test_a_zero_net_equals_base(runs_a):
    """state, e_prev log, every structural counter except npicard (see the next test), the pass trace"""
    r = runs_a; bad = {}
    for f in CELLS:
        assert r[f'CRz|{f}']['finite'] and r[f'CRz|{f}']['c']['nNN'] > 0, f        # the zero net did run
        for x, y in (('base', 'CRz'), ('est', 'NECRz')):
            d = _same_run(r[f'{x}|{f}'], r[f'{y}|{f}'], skip=('npicard',))
            if d: bad[(x, y, f)] = d
        # vs N2 with the same zero net: the same state; N2 refreshes BEFORE its net (one call), corrected_rate after it (re-run)
        A, B = r[f'N2z|{f}'], r[f'CRz|{f}']
        if A['u'] != B['u']: bad[('N2z', 'CRz', f, 'u')] = True
        a, b = _main_nn_identity(B)
        if a != b: bad[('CRz', f, 'nNN main')] = (a, b)
    assert not bad, bad

def test_a_zero_net_npicard_equals_base(runs_a):
    """strict: the Picard-pass counter too (a pass that fails the rate test: base raises BEFORE counting it, corrected_rate
    after its net, i.e. after npicard += 1)"""
    bad = {(x, y, f): (runs_a[f'{x}|{f}']['c']['npicard'], runs_a[f'{y}|{f}']['c']['npicard'], runs_a[f'{y}|{f}']['c']['nsubfb'])
           for f in CELLS for x, y in (('base', 'CRz'), ('est', 'NECRz')) if runs_a[f'{x}|{f}']['c']['npicard'] != runs_a[f'{y}|{f}']['c']['npicard']}
    assert not bad, bad

@pytest.mark.parametrize('scheme, opts', [('rHEM3-base', CR), ('rHEM3-est', dict(est='exact', **CR)),
                                          ('rHEM3-base', dict(pass_stop='corrected_rat'))])
def test_a_refused_without_pass_net(scheme, opts):
    """corrected_rate acts on ML-N pass-net passes only: without a pass net it is refused (never a silent no-op)"""
    with pytest.raises((ValueError, RuntimeError)): _build(scheme, opts)

@pytest.mark.parametrize('extra', [dict(cr_rate='post'), dict(cr_rate='pre'), dict(cr_rate=None), dict(anderson=2), dict(spectral_newton=True)])
def test_a_refused_options(models_dir, monkeypatch, extra):
    """the removed cr_rate option (any value) and the mixing options are refused with corrected_rate"""
    from HighOrderIntegration import paths
    monkeypatch.setattr(paths, 'MODELS', models_dir); monkeypatch.setattr(paths, 'NET_MAP', {})
    _build('rHEM3-base', dict(pass_net='n2_r', **CR))                                    # the arm itself builds
    with pytest.raises((ValueError, RuntimeError)): _build('rHEM3-base', dict(pass_net='n2_r', **CR, **extra))

def test_a_cr_rate_refused_without_corrected_rate():
    for v in ('post', 'pre'):
        with pytest.raises((ValueError, RuntimeError)): _build('rHEM3-base', dict(cr_rate=v))

# ------------------------------------------------------------------------------- (b) the stop / rate tests by hand
def _fac(q):
    q = float(q)
    if not math.isfinite(q) or q < 0: q = 0.9
    q = min(0.9, q); return q / (1.0 - q)

def test_b_stop_and_rate_by_hand(models_dir):
    arms = {'CR': ('rHEM3-base', dict(pass_net='n2_r', stop_bound='exact', picard_rate=0.9, **CR)),
            'CRb': ('rHEM3-base', dict(pass_net='n2_big', stop_bound='exact', picard_rate=0.9, **CR))}
    r = _run(ROOT, models_dir, _spec(arms), rec=True)
    nchk = nstop = nfirst = nmulti = 0
    for key, R in r.items():
        assert R['finite'], key
        assert R['incomplete'] == 0, (key, 'record_passes dropped half-filled pass records', R['incomplete'])
        steps = {}
        for q in R['rec']: steps.setdefault(q['t_step'], []).append(q)
        for t, P in steps.items():
            P = sorted(P, key=lambda q: q['k'])
            assert [int(q['k']) for q in P] == list(range(len(P))), (key, t, [q['k'] for q in P])
            if len(P) >= 2: nmulti += 1
            nprev = None
            for i, q in enumerate(P):
                d, D, c = (np.array(q[k]) for k in ('dup', 'delta', 'corr'))
                assert np.array_equal(D, d + c), (key, t, i)                     # D_k = Phi^(u_k) - u_k = d_k + c_k is the applied update
                nD = float(np.linalg.norm(D))
                if i == 0: qk = min(1.0, q['crate_start']); nfirst += 1          # pass 0: the carried rate, as the current code
                else: qk = nD / nprev if nprev > 0 else 1.0                         # q_k = |D_k| / |D_{k-1}| (not the Phi secant, not |d_k|)
                want = _fac(qk) * nD
                assert math.isclose(q['bound'], want, rel_tol=1e-12, abs_tol=0.0), (key, t, i, q['bound'], want, qk)
                if i > 0 and int(q['refreshed']) == int(P[i - 1]['refreshed']):
                    assert qk <= 0.9, (key, t, i, qk)        # no refresh in this pass: it passed the rate test |D_k|/|D_{k-1}| <= picard_rate
                ok = q['bound'] <= q['thr']
                if i < len(P) - 1: assert not ok, (key, t, i, 'did not stop although fac(q)|D| <= thr', q['bound'], q['thr'])
                else:
                    nu = 1.0 + float(np.linalg.norm(P[0]['u']))
                    assert ok or nD <= 1e-9 * nu, (key, t, i, 'stopped although fac(q)|D| > thr', q['bound'], q['thr'])
                    nstop += ok
                    us, uk = np.array(q['ustar']), np.array(q['u'])
                    assert np.array_equal(us, uk + D), (key, t, i)                  # accepted: Phi^(u_k) = u_k + D_k
                    if np.linalg.norm(c) > 0: assert not np.array_equal(us, uk + d), (key, t, i)   # not Phi(u_k)
                nprev = nD; nchk += 1
    assert nchk > 0 and nstop > 0 and nfirst > 0 and nmulti > 0, (nchk, nstop, nfirst, nmulti)

def test_b_differs_from_n2(models_dir):
    """non-tautology: with a non-zero net the rule changes the run (else (b) proved nothing about the option)"""
    arms = {'N2': ('rHEM3-base', dict(pass_net='n2_r', stop_bound='exact')), 'CR': ('rHEM3-base', dict(pass_net='n2_r', stop_bound='exact', **CR)),
            'N2b': ('rHEM3-base', dict(pass_net='n2_big', stop_bound='exact')), 'CRb': ('rHEM3-base', dict(pass_net='n2_big', stop_bound='exact', **CR))}
    r = _run(ROOT, models_dir, _spec(arms))
    assert any(r[f'{x}|{f}']['u'] != r[f'{y}|{f}']['u'] or r[f'{x}|{f}']['trace'] != r[f'{y}|{f}']['trace'] for f in CELLS for x, y in (('N2', 'CR'), ('N2b', 'CRb')))

# ------------------------------------------------------------- (c) one net call per evaluation, rejected included
# toy (net, picard_rate, cell, Nt) with in-pass refreshes and no sub-step fallback (the exact identities hold), + fallback cells
CASES_C = [('n2_r', 0.3, 'F3', 16), ('n2_m', 0.3, 'F6', 8), ('n2_big', 0.3, 'F3', 16), ('n2_big', 0.5, 'F6', 16), ('n2_h', 0.3, 'F3', 16),
           ('n2_big', 0.3, 'F4', 16)]
SPEC_C = {f'{n}|{pr}|{f}|{Nt}|{sb}': (f, CELLS[f], Nt, 'rHEM3-base', dict(pass_net=n, picard_rate=pr, stop_bound=sb, **CR))
          for (n, pr, f, Nt) in CASES_C for sb in ('q', 'exact')}

@pytest.fixture(scope='module')
def runs_c(models_dir): return _run(ROOT, models_dir, SPEC_C)

def test_c_one_net_call_per_evaluation_including_rejected(runs_c):
    nrej = nfb = 0
    for k, R in runs_c.items():
        c = R['c']
        # N2-only arm (no estimator / predictor net): one N2 call per Picard pass + one per in-pass refresh re-run (the rejected
        # evaluation of Phi^ stays charged); corrected_rate refreshes only after the net, so every Picard refresh is a re-run
        # (the start ramp's one-step solves and the sub-step fallback's re-solves run without the pass net: main steps only)
        assert R['finite'], k
        assert _nn_count(R['led']) == c['nNN'], (k, _nn_count(R['led']), c['nNN'])        # every net call charged in the ledger
        assert R['rerun'] == c['n_refresh_net_rerun'], k
        a, b = _main_nn_identity(R)
        assert a == b, (k, 'main-step net calls != passes + re-runs + failed attempts', a, b, R['c0'], {x: c[x] for x in R['c0']})
        nrej += c['n_refresh_net_rerun'] - R['rr0']; nfb += _main_fails(R)
    # a refresh whose d_k comes out unchanged (L was already J(u_k)) reuses c_k: no re-run; so re-runs may be 0 on toys, the
    # failed-attempt charges must not be
    assert nrej + nfb > 0, 'no rejected evaluation on the toy cells: (c) did not exercise the rejected-pass charge'
    assert nfb > 0, 'no failed attempt (nsubfb > 0) on the toy cells: the failed-attempt charge was not exercised'

def test_c_refresh_identity_equals_check(runs_c):
    """main_plots_v3_adjusted.n_refresh (ledger identity L_form[main] - nsteps - main passes) == its cross-check
    (nLrefresh - (L_form[start] - nrampsteps)) == the true main-step refresh count, on toy runs with refreshes"""
    from HighOrderIntegration.benchmark import main_plots_v3_adjusted as MPA
    nused = 0
    for k, R in runs_c.items():
        c = R['c']
        if c['nsubfb'] > 0 or R['nnewton_start'] is None or not R['main_refresh']: continue
        row = dict(nsteps=c['nsteps'], nnewton=c['nnewton'], nnewton_start=R['nnewton_start'], nLrefresh=c['nLrefresh'],
                   nrampsteps=c['nrampsteps'], nsubfb=c['nsubfb'], arm_opts=json.dumps(SPEC_C[k][4]),
                   n_refresh_net_rerun=R['rerun'])
        doc = dict(counts_by_component=R['by_comp'])
        n, src, alt = MPA.n_refresh(row, doc)
        assert 'identity' in src, (k, src)
        assert n == alt == R['main_refresh'], (k, n, alt, R['main_refresh'], R['rerun'])
        assert MPA.n_rerun(row)[0] == R['rerun'], k
        nused += 1
    assert nused > 0, {k: (R['c']['nsubfb'], R['main_refresh']) for k, R in runs_c.items()}

# ------------------------------------------------------------------------------------- (d) old arms unchanged
@pytest.fixture(scope='module')
def head_root():
    repo = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT, capture_output=True, text=True)
    if repo.returncode != 0: pytest.skip('no git')
    td = tempfile.mkdtemp(prefix='crate_head_')
    a = subprocess.run(['git', 'archive', '--format=tar', 'HEAD', PKG_REL], cwd=repo.stdout.strip(), capture_output=True)
    if a.returncode != 0: pytest.skip('git archive failed: ' + a.stderr.decode(errors='replace'))
    with tarfile.open(fileobj=io.BytesIO(a.stdout)) as tf: tf.extractall(td)
    yield os.path.join(td, os.path.dirname(PKG_REL))
    shutil.rmtree(td, ignore_errors=True)

def _ind(l): return len(l) - len(l.lstrip())

def _strip_crate(src):
    """the working-tree rhem3.py with the corrected_rate code paths of corrections() removed: the crate_post flag, the forced
    rho = 0 (and the floor-pass rho of pass_floor='net'), the `for _run in (0, 1)` wrapper (body dedented), its post-net
    rate-test / re-run tail, and the corrected_rate entry of STOP_RULES (23 Oct: the stop rate / bound / carried D-rate live in
    _rule_drate since the stop test was factored). Each anchor must match exactly once (else the test errors: update the anchors)."""
    L = src.splitlines(keepends=True); out = []; i = 0
    hits = dict(flag=0, rho=0, flrho=0, loop=0, tail=0, stop=0)
    while i < len(L):
        s = L[i].strip()
        if s.startswith('crate_post = self._crate_rule'): hits['flag'] += 1; i += 1; continue
        if s.startswith('if crate_post: rho = 0.0'): hits['rho'] += 1; i += 1; continue
        if s.startswith('if fl_on and crate_post and it > 0'): hits['flrho'] += 1; i += 1; continue
        if s.startswith('for _run in (0, 1):'):
            hits['loop'] += 1; base = _ind(L[i]); i += 1
            while i < len(L) and (not L[i].strip() or _ind(L[i]) > base):
                t = L[i].strip()
                if (t.startswith('if not (crate_post') or t.startswith('if pre_stop or not (crate_post') or t.startswith('if pre_stop or gate_off or floor_pre or not (crate_post')) and t.endswith('break'):
                    hits['tail'] += 1; i += 1
                    while i < len(L) and (not L[i].strip() or _ind(L[i]) > base): i += 1      # the rest of the loop body = the crate tail
                    break
                out.append((L[i][4:] if L[i].strip() else L[i]).replace('if _run == 0 and ', 'if ').replace('if (_run == 0 and ', 'if (')); i += 1
            continue
        if s.startswith("'corrected_rate': StopRule(_rule_drate,") and s.endswith('}'):
            hits['stop'] += 1; out.append(L[i][:_ind(L[i])] + '}' + L[i][len(L[i].rstrip('\r\n')):]); i += 1; continue
        out.append(L[i]); i += 1
    assert all(v == 1 for v in hits.values()), hits
    out = [l for l in out if not l.strip().startswith('if crate_post and it > 0: self.c.npicard += 1')]
    txt = ''.join(out)
    o2 = "self.c.npicard += 0 if (crate_post and it > 0) else 1"
    assert txt.count(o2) == 1, 'npicard anchor moved'
    txt = txt.replace(o2, "self.c.npicard += 1")
    assert 'crate_post' not in txt and '_run' not in txt.split('def _step_core')[1], 'corrected_rate code left after the strip'
    return txt

@pytest.fixture(scope='module')
def stripped_root():
    td = tempfile.mkdtemp(prefix='crate_strip_')
    shutil.copytree(os.path.join(ROOT, 'HighOrderIntegration'), os.path.join(td, 'HighOrderIntegration'), ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    p = os.path.join(td, RHEM3_REL)
    with open(p, encoding='utf-8') as fh: src = fh.read()
    txt = _strip_crate(src); compile(txt, p, 'exec')
    with open(p, 'w', encoding='utf-8', newline='') as fh: fh.write(txt)
    yield td
    shutil.rmtree(td, ignore_errors=True)

ARMS_OLD = {'base': ('rHEM3-base', {}), 'est': ('rHEM3-est', dict(est_model='n3_r', E1=0.1)),
            'NE': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1)),
            'rHEM3': ('rHEM3', {}), 'N2': ('rHEM3-base', dict(pass_net='n2_r'))}
ARMS_DROP = {'NEdrop': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1, pass_stop='drop_corr')),
             'N2drop': ('rHEM3-base', dict(pass_net='n2_r', pass_stop='drop_corr')),
             'NE': ARMS_OLD['NE'], 'base': ARMS_OLD['base'], 'est': ARMS_OLD['est']}

# the ledger is compared by PER-KEY TOTALS: the bookkeeping tags (component 'bk') move charges between components by design
def _full(a, keys=None): return (a['u'], {k: v for k, v in a['c'].items() if keys is None or k in keys}, a['led_tot'], a['elog'], a['trace'])

def test_d_old_arms_equal_head(models_dir, head_root):
    new = _run(ROOT, models_dir, _spec(ARMS_OLD)); old = _run(head_root, models_dir, _spec(ARMS_OLD))
    # counters new since HEAD (n_refresh_net_rerun) must be 0 on the old arms; the others compared bit for bit
    for k in new: assert all(v == 0 for c, v in new[k]['c'].items() if c not in old[k]['c']), (k, {c: v for c, v in new[k]['c'].items() if c not in old[k]['c']})
    bad = [k for k in new if _full(new[k], old[k]['c']) != _full(old[k])]
    assert all(v['finite'] for v in new.values()) and not bad, bad

def test_d_drop_arms_equal_without_corrected_rate_code(models_dir, stripped_root):
    new = _run(ROOT, models_dir, _spec(ARMS_DROP)); old = _run(stripped_root, models_dir, _spec(ARMS_DROP))
    bad = [k for k in new if _full(new[k]) != _full(old[k])]
    assert all(v['finite'] for v in new.values()) and not bad, bad

# ------------------------------------------------------------------------------------- (e) trace on == trace off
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

ARMS_E = {'N2cr': ('rHEM3-base', dict(pass_net='n2_r', **CR)),
          'NEcr': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1, **CR)),
          'NEcrX': ('rHEM3-est', dict(pass_net='n2_r', est_model='n3_r', E1=0.1, stop_bound='exact', picard_rate=0.9, **CR)),
          'N2cr_big': ('rHEM3-base', dict(pass_net='n2_big', picard_rate=0.3, **CR))}

@pytest.mark.parametrize('fam', list(CELLS))
def test_e_trace_on_equals_off(toy_unit, fam):
    cell = dict(group='toy', M=32, Nt=NTS[fam], label=f'toy_{fam}', family=fam)
    bad = {}
    for k, (sc, o) in ARMS_E.items():
        r = toy_unit.trace_unit(k, sc, o, cell)
        if r['run']['trace_same'] is not True: bad[k] = r['run'].get('fail')
        elif not r['passes']: bad[k] = 'no traced pass'
        else:
            by = {p.get('trace_stop_by') for p in r['passes']}
            assert 'base_bound_drop_c' not in by, (k, by)
    assert not bad, bad
