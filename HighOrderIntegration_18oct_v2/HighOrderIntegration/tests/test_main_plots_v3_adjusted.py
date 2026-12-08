"""benchmark/main_plots_v3_adjusted (Sanaa 22 Oct): C_adj = C_meas - C_start - n_refresh pi_refresh / pi_f.

1. test_refresh_multiset_exact: the per-refresh key multiset of refresh_counts() is checked against the charges ACTUALLY made by
   every main-step slow-pass refresh of rhem3.py corrections() (refreshed += 1; nLrefresh += 1; S[0] = setup(L(u)); g = G(u);
   dup = -g; ndp = |dup|; _V scale, norm), on tiny runs of the v3 test families (F1 heater: non-autonomous; F3 sindecay:
   autonomous; F5 low-Mach: non-autonomous, n = M + 1), banded back-end, picard_rate small enough to force refreshes.
   Window: opened when nLrefresh is incremented from rhem3.py corrections() AFTER the start (led_start set; the start ramp's
   one-step solver and the substep fallback increment it from rhem2._one_step_solve and are excluded), closed at the first
   norm[n] charged in component 'newton' after it (the ndp norm: setup / G charge no norm in 'newton' -- G's vector ops are in
   'pass'). Tagged by 'window open', not by component (nested 'pass' / 'einv' replace the current one).
   test_start_component_undercount: the ledger's 'start' component holds only the charges made DIRECTLY in it; the ramp's
   nested 'pass' / 'einv' charges are elsewhere (quantified against Counters.led_start).
   n_refresh (the script's main-step ledger identity) is checked against the tagged count on the same runs.
2. driver tests on a synthetic --root tree (cells, ledger jsons, price table, run rows rows_<group>_M<M>.csv read by the
   real refresh_lookup)."""
import collections, csv, hashlib, json, math, os, shutil, sys, tempfile
import numpy as np, pytest
from HighOrderIntegration.benchmark import ledger as LG
from HighOrderIntegration.benchmark import protocols
from HighOrderIntegration.benchmark import main_plots_v3_adjusted as MPA
from HighOrderIntegration.benchmark import group as BG
from HighOrderIntegration.benchmark.cost import cost_at
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.ml.training.splits import make_equation

# ================================================================ 1. the refresh multiset, exactly
class _TagLedger(LG.Ledger):
    """a Ledger that also records every (unsuppressed) charge made while a refresh window is open"""
    def __init__(self, n):
        super().__init__(); self.win = None; self.wins = []; self.close_key = f'norm[n={n}]'
    def charge(self, key, k=1):
        sup = self._supp; bk = self._bk; super().charge(key, k)
        if sup or self.win is None: return
        if not bk: self.win[key] += int(k)          # nofeat_nobk_arith_v1: bookkeeping charges (ledger 'bk') are not in Cmeas
        if key == self.close_key and (bk or self._comp[-1] == 'newton'): self.wins.append(dict(self.win)); self.win = None

class _TagCounters(Counters):
    """nLrefresh as a property: an increment from rhem3.py corrections() after the start opens a refresh window"""
    @property
    def nLrefresh(self): return self.__dict__.get('_nLr', 0)
    @nLrefresh.setter
    def nLrefresh(self, v):
        fr = sys._getframe(1)
        if self.led_start is not None and fr.f_code.co_name == 'corrections' and fr.f_code.co_filename.endswith('rhem3.py'):
            assert self.led.win is None, 'refresh window opened twice'
            self.led.win = collections.Counter()
            self.n_main_refresh = getattr(self, 'n_main_refresh', 0) + 1
        self.__dict__['_nLr'] = v
    @property
    def led_start(self): return self.__dict__.get('_ls')
    @led_start.setter
    def led_start(self, v):            # set by Integrator._advance at the end of the start: nnewton there = evaluate.py's nnewton_start
        if v is not None: self.nnewton_start = self.nnewton
        self.__dict__['_ls'] = v

def _tagged(s):
    v = s.c.__dict__.pop('nLrefresh'); ls = s.c.__dict__.pop('led_start'); s.c.__class__ = _TagCounters; s.c.nLrefresh = v; s.c.led_start = ls
    s.c.led = _TagLedger(s.n); return s

# (family, kwargs: the v3 T1 / T5 physics at a tiny M, picard_rate)
EQS = {'F1_nonaut': ('F1', dict(M=32, S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=3.0), 0.01),
       'F3_aut': ('F3', dict(M=32, case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=1.0), 0.3),
       'F5_nonaut': ('F5', dict(M=32, S=5.0, kappa0=0.05, n_exp=1.0), 0.01),
       'F3_aut_subfb': ('F3', dict(M=32, case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=1.0), 0.05)}   # substep fallbacks

def _run(name, tweak=None):
    fam, kw, pr = EQS[name]; p = make_equation(fam, kw)
    s = _tagged(REGISTRY['rHEM3-base'](p, backend=protocols.BACKEND, picard_rate=pr))
    if tweak is not None: tweak(s)
    u = s.advance(p.u0(), p.T / 24, p.T, start='ramp')
    assert u is not None and np.all(np.isfinite(u))
    return p, s

def _doc(led): return {'totals_by_key': led.totals_by_key(), 'counts_by_component': led.totals_by_comp()}

def _expected(n, nonaut, ndiag=3):
    """the multiset written out by hand (independent of REFRESH_MULTISET): banded, bw = 1, periodic corners (s = 2)"""
    d = {'L_form[bw=1]': 1, 'L_apply': 5, 'f': 1, 'jv': 1, f'scale[n={n}]': 8 + ndiag, f'axpy[n={n}]': 28, f'caxpy[n={n}]': 1,
         'gbtrf[bw=1,r]': 1, 'gbtrf[bw=1,c]': 1, 'gbtrs[bw=1,r]': 1, 'gbtrs[bw=1,c]': 1,
         'wood_setup[bw=1,s=2,r]': 1, 'wood_setup[bw=1,s=2,c]': 1, 'wood_apply[bw=1,s=2,r]': 1, 'wood_apply[bw=1,s=2,c]': 1}
    if nonaut: d['f_t'] = 1
    return d

def _check_windows(p, s):
    led = s.c.led
    assert led.win is None, f'a refresh window never closed: {dict(led.win)}'
    assert led.wins and len(led.wins) == s.c.n_main_refresh, (len(led.wins), getattr(s.c, 'n_main_refresh', 0))
    rc, ndiag = MPA.refresh_counts(_doc(led), int(getattr(p, "M", p.n)))
    for i, w in enumerate(led.wins):
        diff = {k: (w.get(k, 0), rc.get(k, 0)) for k in set(w) | set(rc) if w.get(k, 0) != rc.get(k, 0)}
        assert not diff, f'refresh {i}: (tagged, refresh_counts) differ: {diff}'
    return rc, ndiag

def _row(c):
    """the run-row fields n_refresh reads (evaluate.py rows: Counters FIELDS + attribution nnewton_start)"""
    return {k: str(getattr(c, k)) for k in ('nsteps', 'nnewton', 'nnewton_start', 'nLrefresh', 'nrampsteps', 'nsubfb')}

@pytest.mark.parametrize('name', sorted(EQS))
def test_refresh_multiset_exact(name):
    p, s = _run(name)
    rc, ndiag = _check_windows(p, s)
    nonaut = not getattr(p, 'autonomous', True)
    assert ('f_t' in rc) == nonaut
    assert rc == _expected(p.n, nonaut, ndiag) and ndiag == 3, rc
    # the script's n_refresh (ledger identity) against the tagged count of main-step refreshes
    n, src, alt = MPA.n_refresh(_row(s.c), _doc(s.c.led)); nw = len(s.c.led.wins)
    if s.c.nsubfb == 0: assert n == nw and alt == nw, (n, alt, nw, src)
    else: assert n == 0 and 'not separable' in src, (n, src)
    print(f'\n{name}: n={p.n} main refreshes tagged={nw} n_refresh={n} check={alt} nLrefresh={s.c.nLrefresh} nsubfb={s.c.nsubfb}; '
          f'per refresh: {json.dumps(rc, sort_keys=True)}')

def test_refresh_multiset_exact_v3_ml_arm():
    """the v3 N_2 pass net + N_3 estimator path (tiny random torch nets, as test_scheme_counts_rhem): the refresh is the same work"""
    torch = pytest.importorskip('torch')
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as M
    def tweak(s):
        torch.manual_seed(0); n2 = M.build('N2', 'tiny', 9, 1).double().float(); n3 = M.build('N3', cin=9); n2.eval(); n3.eval()
        s.opts['pass_net'] = 'random_N2'; s._ml_pass = (n2, dict(consts=None, macs_per_point=n2.macs_per_point())); s._v3_pass = True; s._pass_rules = True
        s.opts['est'] = 'ml'; s.opts['est_check'] = 4; s._ml_est = (n3, dict(mu=np.zeros(9), sd=np.ones(9), macs=n3.macs())); s._v3_est = True
    p, s = _run('F1_nonaut', tweak)
    if not s.c.led.wins: pytest.skip('no main-step refresh on this run')
    rc, ndiag = _check_windows(p, s)
    assert rc == _expected(p.n, True, ndiag)
    n, src, alt = MPA.n_refresh(_row(s.c), _doc(s.c.led)); nw = len(s.c.led.wins)
    if s.c.nsubfb == 0: assert n == nw and alt == nw, (n, alt, nw, src)
    print(f'\nv3 ML arm F1: main refreshes tagged={nw} n_refresh={n} check={alt} nsubfb={s.c.nsubfb}')

def test_start_component_undercount():
    """the 'start' component is only what is charged directly in it: the ramp's nested 'pass' / 'einv' charges are not in it"""
    p, s = _run('F1_nonaut')
    ls = s.c.led_start; inn, allc = collections.Counter(), collections.Counter()
    for (c, k), n in ls.items():
        allc[k] += n
        if c == 'start': inn[k] += n
    assert dict(inn) == dict(collections.Counter(s.c.led.totals_by_comp().get('start', {})))   # nothing is charged to 'start' later
    comps = sorted({c for c, _ in ls})
    assert 'pass' in comps and 'einv' in comps, comps
    rows = {k: (inn[k], allc[k]) for k in ('f', 'jv', 'f_t', 'L_apply', 'gbtrf[bw=1,r]', 'gbtrs[bw=1,r]', f'axpy[n={p.n}]')}
    print('\nstart: key: (start component, whole start = led_start all components) ' + json.dumps(rows))
    assert inn['f'] < allc['f'] and inn['gbtrs[bw=1,r]'] < allc['gbtrs[bw=1,r]']

# ================================================================ 2. the driver on a synthetic tree
PHYS = 'F1_heater_S55_tau0.055_w0.45_kappa1.1T0_diff2_arith_Lexact'
CELL_COLS = ('family', 'setting', 'M', 'Nt', 'dt', 'method', 'kind', 'label', 'err', 'stable', 'rejected_regime', 'Cmeas', 'ledger_json')
N = 512
PRICES = {'f': 1e-3, 'jv': 8e-4, 'f_t': 1e-4, 'L_apply': 5e-5, 'L_form[bw=1]': 2e-4, 'gbtrf[bw=1,r]': 3e-4, 'gbtrf[bw=1,c]': 6e-4,
          'gbtrs[bw=1,r]': 1e-4, 'gbtrs[bw=1,c]': 2e-4, f'scale[n={N}]': 1e-6, f'axpy[n={N}]': 2e-6, f'caxpy[n={N}]': 4e-6, f'norm[n={N}]': 1.5e-6}
UNIT = {'L_form[bw=1]': 1, 'L_apply': 5, 'f': 1, 'jv': 1, 'f_t': 1, f'scale[n={N}]': 11, f'axpy[n={N}]': 28, f'caxpy[n={N}]': 1,
        'gbtrf[bw=1,r]': 1, 'gbtrf[bw=1,c]': 1, 'gbtrs[bw=1,r]': 1, 'gbtrs[bw=1,c]': 1}     # no corners in this synthetic ledger
C_UNIT = sum(n * PRICES[k] for k, n in UNIT.items()) / PRICES['f']

def _write(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)

def _ledger(Nt, nref, passes):
    """a self-consistent synthetic ledger of a run of Nt steps: one L_form key whose 'main' count obeys the main-step identity
    L_form[main] = nsteps + passes + n_refresh; real + complex gbtrf; 3 einv scales per set-up"""
    nset = 4 + 2 * Nt
    comp = {'start': {'f': 20, 'L_apply': 40, 'L_form[bw=1]': 6},
            'main': {'L_form[bw=1]': Nt + passes + nref, 'L_apply': 30 * Nt, 'jv': 3 * Nt, 'f_t': 3 * Nt},
            'pass': {'f': 3 * Nt, f'axpy[n={N}]': 40 * Nt, f'scale[n={N}]': 10 * Nt},
            'einv': {f'scale[n={N}]': 3 * nset, 'gbtrf[bw=1,r]': nset, 'gbtrf[bw=1,c]': nset, 'gbtrs[bw=1,r]': 6 * Nt, 'gbtrs[bw=1,c]': 6 * Nt,
                     f'axpy[n={N}]': 6 * Nt, f'caxpy[n={N}]': 6 * Nt},
            'newton': {f'norm[n={N}]': 5 * Nt, f'axpy[n={N}]': 9 * Nt},
            'bk': {f'norm[n={N}]': 4 * Nt, f'axpy[n={N}]': 2 * Nt, 'gbtrs[bw=1,r]': Nt}}      # bookkeeping: not in Cmeas (nobk)
    tot = collections.Counter()
    for d in comp.values(): tot.update(d)
    return comp, dict(tot)

def _priced(counts): return sum(n * PRICES[k] for k, n in counts.items()) / PRICES['f']
C_START = (20 * PRICES['f'] + 40 * PRICES['L_apply'] + 6 * PRICES['L_form[bw=1]']) / PRICES['f']

def _tree(root, nref_of=lambda m, Nt: 2, cmeas_fudge=None):
    """<root>/data/comparators/testing/png/<PKG>/compare_T1hiM_M512/csv/cost_v1_cells.csv + ledger jsons + price table +
    the run rows <root>/data/comparators/testing/<PKG>/csv/rows_T1hiM_M512.csv (the default --rows-root)"""
    T = os.path.join(root, 'data', 'comparators', 'testing')
    stem = os.path.join(T, 'png', MPA.PKG, 'compare_T1hiM_M512')
    pt = os.path.join(root, 'p', 'prices_F1_M512.csv'); _write(pt, ('key', 'median_s'), [dict(key=k, median_s=repr(v)) for k, v in PRICES.items()])
    sha = hashlib.sha256(open(pt, 'rb').read()).hexdigest()
    arm_of = {v: k for k, v in MPA.MP.ARM_LABELS.items()}
    st = f'{PHYS}__N512_t0.3'; cells, rows = [], []
    for m in list(MPA.ML_ARMS) + ['ARK3', 'ARK3-NI']:
        for k, Nt in enumerate((4, 8, 16, 32)):
            lab = f'{PHYS}__N512_Nt{Nt}_t0.3'; r = dict(family='F1', setting=st, M=N, Nt=Nt, dt=0.3 / Nt, method=m, kind='arm', label=lab,
                                                     err=10.0 ** (-3 - 2 * k), stable='True', rejected_regime='False')
            if m in MPA.ML_HUE:
                nref, passes = nref_of(m, Nt), 3 * Nt
                comp, tot = _ledger(Nt, nref, passes); lj = os.path.join(root, 'l', f'{len(cells)}.json')
                os.makedirs(os.path.dirname(lj), exist_ok=True)
                with open(lj, 'w') as fh: json.dump(dict(counts_by_component=comp, totals_by_key=tot, price_table=pt, price_table_sha256=sha, cost_convention=BG.COST_CONVENTION), fh)
                c = _priced(tot) - _priced(comp['bk']); r.update(Cmeas=repr(c * (cmeas_fudge(m, Nt) if cmeas_fudge else 1.0)), ledger_json=lj)
                # start: 6 L_form = nrampsteps 5 + 1 start refresh; main: nref refreshes -> nLrefresh = 1 + nref
                rows.append(dict(arm=arm_of[m], label=lab, nsteps=Nt, nnewton=11 + passes, nnewton_start=11, nLrefresh=1 + nref, nrampsteps=5,
                                 nsubfb=0, C_start=repr(C_START)))
            else: r.update(Cmeas=repr(100.0 * Nt), ledger_json='')
            cells.append(r)
    _write(os.path.join(stem, 'csv', 'cost_v1_cells.csv'), CELL_COLS, cells)
    _write(os.path.join(T, MPA.PKG, 'csv', 'rows_T1hiM_M512.csv'), list(rows[0]), rows)

@pytest.fixture
def outdirs():
    out = tempfile.mkdtemp(prefix='ma'); csvd = tempfile.mkdtemp(prefix='mc'); md = tempfile.mkdtemp(prefix='mm')
    MPA._PT.clear()
    yield out, csvd, md
    for d in (out, csvd, md): shutil.rmtree(d, ignore_errors=True)

def _main(root, outdirs):
    out, csvd, md = outdirs
    return MPA.main(['--root', str(root), '--out', out, '--csv-dir', csvd, '--md-dir', md])

def _log(csvd):
    with open(os.path.join(csvd, 'adjusted_cost.csv'), newline='', encoding='utf-8') as fh: return list(csv.DictReader(fh))

def test_no_stem_exit2(tmp_path, outdirs):
    os.makedirs(os.path.join(str(tmp_path), 'data', 'comparators', 'testing', 'png', MPA.PKG))
    assert _main(tmp_path, outdirs) == 2
    assert MPA.main(['--root', str(tmp_path), '--dry-run']) == 2

def test_valid_tree_exit0(tmp_path, outdirs):
    _tree(str(tmp_path))
    assert _main(tmp_path, outdirs) == 0
    out, csvd, md = outdirs
    assert os.path.isfile(os.path.join(out, 'cost_vs_error', 'T1hiM_M512', f'{PHYS}.png'))
    assert os.path.isfile(os.path.join(out, 'cost_vs_M', 'T1', f'{PHYS}.png'))
    files = [f for _, _, fs in os.walk(out) for f in fs]
    assert files and all(f.endswith('.png') for f in files)                       # PNG-only tree
    assert os.path.isfile(os.path.join(md, 'captions_adjusted.md')) and os.path.isfile(os.path.join(csvd, 'cost_at_levels.csv'))
    log = _log(csvd); assert len(log) == len(MPA.ML_ARMS) * 4          # every ML arm (incl. the NN2-only pair) x 4 rungs
    for r in log:
        assert r['status'] == 'ok', r['status']
        cm, cs, cr, ca = (float(r[k]) for k in ('Cmeas', 'C_start', 'C_refresh', 'C_adj'))
        assert abs(ca - (cm - cs - cr)) <= 1e-12 * cm
        assert int(r['n_refresh']) == 2 and int(r['n_refresh_check']) == 2 and 'ledger identity' in r['n_refresh_source']
        assert math.isclose(float(r['C_refresh_unit']), C_UNIT, rel_tol=1e-12) and math.isclose(cr, 2 * C_UNIT, rel_tol=1e-12)
        assert math.isclose(cs, C_START, rel_tol=1e-12)
        assert int(r['n_diag']) == 3 and json.loads(r['refresh_keys']) == UNIT

def test_nonpositive_adjusted_cost_fails_exit4(tmp_path, outdirs):
    _tree(str(tmp_path), nref_of=lambda m, Nt: 10 ** 6 if (m == MPA.ML_ARMS[0] and Nt == 8) else 2)
    assert _main(tmp_path, outdirs) == 4
    bad = [r for r in _log(outdirs[1]) if r['status'].startswith('FAILED')]
    assert len(bad) == 1 and bad[0]['method'] == MPA.ML_ARMS[0] and bad[0]['Nt'] == '8' and '<= 0' in bad[0]['status'], bad

def test_ledger_cmeas_mismatch_fails(tmp_path, outdirs):
    _tree(str(tmp_path), cmeas_fudge=lambda m, Nt: 1.01 if (m == MPA.ML_ARMS[1] and Nt == 16) else 1.0)
    assert _main(tmp_path, outdirs) == 4
    bad = [r for r in _log(outdirs[1]) if r['status'].startswith('FAILED')]
    assert len(bad) == 1 and bad[0]['method'] == MPA.ML_ARMS[1] and 'ledger Cmeas' in bad[0]['status'], bad

def test_read_off_reproduces_cost_at():
    def lad(errs, Cs, stable=None):
        return [dict(dt=repr(0.1 / 2 ** i), err=repr(e), C=repr(c), stable=str(True if stable is None else stable[i]), rejected_regime='False')
                for i, (e, c) in enumerate(zip(errs, Cs))]
    def ref(rows, lev):
        rr = [dict(stable=r['stable'] == 'True', rejected_regime=False, err=float(r['err']), dt=float(r['dt']), C=float(r['C'])) for r in rows]
        return cost_at(rr, lev, key='C')
    errs, Cs = [1e-2, 1e-4, 1e-6, 1e-8], [10.0, 20.0, 40.0, 80.0]
    # interpolation between the bracketing rungs (1e-4 > 1e-5 >= 1e-6): log-log between C = 20 and 40
    v, how = MPA.read_off(lad(errs, Cs), 1e-5)
    assert how == 'interp' and math.isclose(v, math.exp(0.5 * (math.log(20.0) + math.log(40.0))), rel_tol=1e-12)
    assert (v, how) == ref(lad(errs, Cs), 1e-5)
    # exactly on a rung
    v, how = MPA.read_off(lad(errs, Cs), 1e-6); assert how == 'interp' and math.isclose(v, 40.0, rel_tol=1e-12)
    # not reached -> nan
    v, how = MPA.read_off(lad(errs, Cs), 1e-10); assert math.isnan(v) and how == 'not reached' and ref(lad(errs, Cs), 1e-10) == (None, 'not reached')
    # stability-limited: the coarsest STABLE rung already beats the target (the coarser unstable rung is ignored)
    rows = lad([1.0] + errs[1:], [5.0] + Cs[1:], stable=[False, True, True, True])
    v, how = MPA.read_off(rows, 1e-3); assert how == 'stability-limited' and v == 20.0 and ref(rows, 1e-3) == (20.0, 'stability-limited')
    # a failed deduction (C = nan) on a stable rung: no guessed number
    rows = lad(errs, [10.0, math.nan, 40.0, 80.0]); v, how = MPA.read_off(rows, 1e-5); assert math.isnan(v) and how == 'invalid'
