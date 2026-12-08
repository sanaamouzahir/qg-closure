"""main_plots_v3_adjusted under the bookkeeping-tagged frozen rhem3 (cost convention group.COST_CONVENTION =
nofeat_nobk_arith_v1), independent verification on REAL toy ledgers of the 7 NN2-only arms of scripts/submit_nn2only_trace.sh
(base, N2, N2drop, N2gate10, N2-Drate, N2-Drate-pre, N2-q0; the arm strings are read from that script).

Each arm runs on a toy F3 cell (M = 24, Nt = 32, seconds), three times: with its production options (no refresh on this
cell), with picard_rate = 0.26 (main-step slow-pass refreshes, no substep fallback: the identity is exact) and with
picard_rate = 0.05 (substep fallbacks: n_refresh must say 'not separable' and deduct nothing).
On these cells the corrected_rate in-pass refresh always finds d_k unchanged (L is already J(u_k), L_at = 'iterate'), so c_k
is reused and no net re-run occurs (n_rerun = 0, checked equal to the tagged count); the re-run multiset itself is covered by
tests/test_adjusted_net_rerun.py. The ledger is a tagged subclass that records, OUTSIDE the scheme:
  - every main-step slow-pass refresh window (opened when rhem3.corrections() increments nLrefresh after the start, closed at
    the |dup| norm after it), its non-bk / non-feat charges;
  - every corrected_rate pass-net re-run window (opened when n_refresh_net_rerun is incremented, closed at the first non-bk
    axpy after it: du = dup + corr), its non-bk / non-feat charges.
The row is priced by the pipeline (group.ledger_cost_fields, synthetic price table) and read back by main_plots_v3_adjusted:
  1. n_diag (inferred from the einv scales) == 2 bw + 1 (bw of the run's own L_form key) == 3
  2. refresh_counts() == every tagged refresh window, key by key (the bk-tagged |dup| norm is not in it)
  3. n_refresh (ledger identity) == n_refresh_check == the tagged main-step refresh count (nsubfb = 0), else 'not separable'
  4. n_rerun == tagged re-runs == Counters.n_refresh_net_rerun; rerun_counts() == every tagged re-run window
  5. C_adj recomputed from the raw (comp, key) counts, independently of deduce(): Cmeas = sum over non-bk non-feat charges
     (nn at its arithmetic price), C_start = the kept part of component 'start', pi = the priced tagged windows;
     deduce's C_adj equals it and C_adj + C_start + C_refresh + C_rerun == the row Cmeas (bk not subtracted twice)
  6. 0 < C_adj <= Cmeas on every arm and variant."""
import collections, csv, json, math, os, re, sys, zlib
import numpy as np, pytest

torch = pytest.importorskip('torch')

from HighOrderIntegration import paths
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.benchmark import protocols as PR, group as BG, ledger as LG, main_plots_v3_adjusted as MPA
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E, features as F, models as Mo

FAM, M, NT = 'F3', 24, 32
SEVEN = ('base', 'N2', 'N2drop', 'N2gate10', 'N2-Drate', 'N2-Drate-pre', 'N2-q0')
SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'submit_nn2only_trace.sh')
VARIANTS = {'prod': {}, 'refresh': dict(picard_rate=0.26), 'subfb': dict(picard_rate=0.05)}   # 0.26: refreshes, no substep fallback; 0.05: fallbacks

def _script_arms():
    txt = open(SCRIPT, encoding='utf-8').read()
    m = re.search(r"^ARMS1='([^']*)'", txt, re.M); assert m, 'ARMS1 not found in the submit script'
    a = E.parse_arms(m.group(1))
    key = lambda k: k if k in a else k.replace('-', '_')          # ARMS1 spells the trace's '-' as '_' (the fullT script refuses '-')
    miss = [k for k in SEVEN if key(k) not in a]
    assert not miss, f'arms {miss} not in the submit script ARMS1 (in either spelling)'
    return {k: a[key(k)] for k in SEVEN}

ARMS = _script_arms()

@pytest.fixture(scope='module')
def models(tmp_path_factory):
    root = str(tmp_path_factory.mktemp('bkmodels')); old = paths.MODELS; paths.MODELS = root
    try:
        torch.manual_seed(0)
        consts = [[-1.76, 3.49, -10.67, -1.69], [0.54, 0.94, 3.89, 0.94]]
        for nm, scale in (('n2_v3', 0.05), ('n2_v3_loop1', 0.02)):          # non-zero corrections on every pass
            net = Mo.build('N2', 'dil2t', 9, 1)
            with torch.no_grad():
                for p in net.parameters(): p.mul_(scale)
            Mo.save_net(nm, net, dict(kind='N2', arch='dil2t', cin=9, cout=1, features_version=F.FEATURES_VERSION['N2'], consts=consts,
                                      macs_per_point=net.macs_per_point(), data=dict(loop=nm.endswith('loop1'))))
    finally: paths.MODELS = old
    mp = pytest.MonkeyPatch(); mp.setattr(paths, 'MODELS', root); mp.setenv('HOI_MODELS', root); mp.setattr(paths, 'NET_MAP', {})
    mp.delenv('HOI_NET_MAP', raising=False); BG._ARITH_SPECS.clear()
    yield root
    mp.undo(); BG._ARITH_SPECS.clear()

# ---------------------------------------------------------------- the tagged ledger / counters (outside the frozen scheme)
class _TagLedger(LG.Ledger):
    def __init__(self, n):
        super().__init__(); self.n = n; self.rwin = None; self.rwins = []; self.xwin = None; self.xwins = []
    def charge(self, key, k=1):
        sup, bk, comp = self._supp, self._bk, self._comp[-1]
        super().charge(key, k)
        if sup: return
        kept = not bk and not LG.is_feat_charge(comp, key)
        for w in (self.rwin, self.xwin):
            if w is not None and kept: w[key] += int(k)
        if self.rwin is not None and key == f'norm[n={self.n}]' and (bk or comp == 'newton'):      # the |dup| norm after the refresh
            self.rwins.append(dict(self.rwin)); self.rwin = None
        if self.xwin is not None and kept and key == f'axpy[n={self.n}]':                          # du = dup + corr
            self.xwins.append(dict(self.xwin)); self.xwin = None

class _TagCounters(Counters):
    @property
    def nLrefresh(self): return self.__dict__.get('_nLr', 0)
    @nLrefresh.setter
    def nLrefresh(self, v):
        fr = sys._getframe(1)
        if self.led_start is not None and fr.f_code.co_name == 'corrections' and fr.f_code.co_filename.endswith('rhem3.py'):
            assert self.led.rwin is None, 'refresh window opened twice'
            self.led.rwin = collections.Counter(); self.n_main_refresh = getattr(self, 'n_main_refresh', 0) + 1
        self.__dict__['_nLr'] = v
    @property
    def n_refresh_net_rerun(self): return self.__dict__.get('_nrr', 0)
    @n_refresh_net_rerun.setter
    def n_refresh_net_rerun(self, v):
        if v > self.__dict__.get('_nrr', 0) and getattr(self, 'led', None) is not None:
            assert self.led.xwin is None and self.led.rwin is None, 're-run window opened inside another window'
            self.led.xwin = collections.Counter()
        self.__dict__['_nrr'] = v
    @property
    def led_start(self): return self.__dict__.get('_ls')
    @led_start.setter
    def led_start(self, v): self.__dict__['_ls'] = v

def _tag(s):
    d = s.c.__dict__; v, rr, ls = d.pop('nLrefresh'), d.pop('n_refresh_net_rerun'), d.pop('led_start')
    s.c.__class__ = _TagCounters; s.c.led = _TagLedger(s.n); s.c.nLrefresh = v; s.c.led_start = ls; s.c.n_refresh_net_rerun = rr
    return s

def _eq():
    for g in ('T1hiM', 'T5hiM'):
        for f, kw, _ in splits.settings(g):
            if f == FAM: return splits.make_equation(f, dict({k: v for k, v in kw.items() if k != 'M'}, M=M))
    return splits.make_equation(FAM, dict(M=M))

def _price(key):
    """deterministic positive synthetic prices (s); axpy[n] = 1e-6 + 4.5e-10 n (the slope the arithmetic nn price reads)"""
    if key.startswith('axpy[n='): return 1e-6 + 4.5e-10 * int(key[len('axpy[n='):-1])
    if key == 'f': return 1e-4
    return 1e-6 * (1 + (zlib.crc32(key.encode()) % 997) / 97.0)

def _tables(root, keys):
    os.makedirs(os.path.join(root, 'csv'), exist_ok=True)
    for m in (M, 2 * M, 4 * M):
        ks = (set(keys) if m == M else set()) | {f'axpy[n={m}]', f'axpy[n={m + 1}]', 'f'}    # the run's keys in its own table only (axpy_slope refuses foreign-n rows)
        with open(os.path.join(root, 'csv', f'prices_{FAM}_M{m}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['key', 'median_s'])
            for k in sorted(ks): w.writerow([k, repr(_price(k))])

def _run(arm, var):
    scheme, o = ARMS[arm]; eq = _eq(); s = _tag(REGISTRY[scheme](eq, backend=PR.BACKEND, **dict(o, **VARIANTS[var])))
    pr = E._attach_trace(s)                         # evaluate's own probe: nnewton at the first main step = the row's nnewton_start
    u = s.advance(eq.u0(), eq.T / NT, eq.T, start=PR.START)
    assert u is not None and np.all(np.isfinite(u)), (arm, var)
    led = s.c.led; assert led.rwin is None and led.xwin is None, f'{arm}/{var}: a tagged window never closed'
    s._u_final = np.array(u, copy=True)
    return eq, s, pr

def _pc(counts, pr):
    return sum(float(n) * pr[k] for k, n in counts.items()) / pr['f']

RESULTS = {}

@pytest.mark.parametrize('var', sorted(VARIANTS))
@pytest.mark.parametrize('arm', SEVEN)
def test_adjusted_cost_on_bk_tagged_real_ledger(models, arm, var, tmp_path):
    eq, s, pr = _run(arm, var); c = s.c; led = c.led
    assert any(comp == LG.BK_COMPONENT for comp, _ in led.counts), f'{arm}: no bookkeeping charges (rhem3 not tagged?)'
    pd = str(tmp_path / 'prices'); _tables(pd, led.totals_by_key())
    out = BG.ledger_cost_fields(led, FAM, M, 1.0, f'{arm}_{var}__toy', str(tmp_path / 'side'), price_dir=pd)
    assert out['cost_convention'] == BG.COST_CONVENTION == 'nofeat_nobk_arith_v1'
    doc = json.load(open(out['ledger_json']))
    row = {k: str(getattr(c, k)) for k in ('nsteps', 'nnewton', 'nLrefresh', 'nrampsteps', 'nsubfb', 'n_refresh_net_rerun')}
    row.update(nnewton_start=str(pr['nn0'] or 0), C_start=repr(out['C_start']), arm_opts=json.dumps(dict(ARMS[arm][1], **VARIANTS[var])))

    # 1. n_diag
    rc, ndiag = MPA.refresh_counts(doc, M)
    lf = [k for k in doc['totals_by_key'] if k.startswith('L_form[bw=')]; assert len(lf) == 1, lf
    bw = int(lf[0][len('L_form[bw='):-1])
    assert ndiag == 2 * bw + 1 == 3, (arm, var, ndiag, bw)
    # 2. the refresh multiset against every tagged main-step refresh
    for i, w in enumerate(led.rwins):
        diff = {k: (w.get(k, 0), rc.get(k, 0)) for k in set(w) | set(rc) if w.get(k, 0) != rc.get(k, 0)}
        assert not diff, f'{arm}/{var} refresh {i}: (tagged, refresh_counts) differ: {diff}'
    # 3. n_refresh: identity == check == tagged
    ntag = getattr(c, 'n_main_refresh', 0); assert ntag == len(led.rwins)
    nref, src, alt = MPA.n_refresh(row, doc)
    if c.nsubfb == 0: assert nref == alt == ntag, (arm, var, nref, alt, ntag, src)
    else: assert nref == 0 and 'not separable' in src, (arm, var, nref, src)
    # 4. n_rerun and its multiset
    nrr, _ = MPA.n_rerun(row, {})
    assert nrr == c.n_refresh_net_rerun == len(led.xwins), (arm, var, nrr, c.n_refresh_net_rerun, len(led.xwins))
    if ARMS[arm][1].get('pass_stop') != 'corrected_rate': assert nrr == 0
    if nrr:
        xc = MPA.rerun_counts(doc)
        for i, w in enumerate(led.xwins): assert w == xc, f'{arm}/{var} re-run {i}: tagged {w} != rerun_counts {xc}'
    # 5. C_adj, independently from the raw (comp, key) counts
    d = MPA.deduce({'Cmeas': repr(out['Cmeas'])}, doc, M, nref, {}, row, nrr)
    prices = LG.load_prices(FAM, M, pd); pa = dict(prices); pa.update({k: float(v) for k, v in doc['price_overrides'].items()})
    keep = lambda comp, k: comp != LG.BK_COMPONENT and not LG.is_feat_charge(comp, k)
    cm = sum(n * pa[k] for (comp, k), n in led.counts.items() if keep(comp, k)) / pa['f']
    cs = sum(n * pa[k] for (comp, k), n in led.counts.items() if comp == 'start' and keep(comp, k)) / pa['f']
    cref = sum(_pc(w, pa) for w in led.rwins) if c.nsubfb == 0 else 0.0
    crr = sum(_pc(w, pa) for w in led.xwins)
    assert math.isclose(out['Cmeas'], cm, rel_tol=1e-12) and math.isclose(d['Cmeas_ledger'], cm, rel_tol=1e-12), (arm, var)
    assert math.isclose(d['C_start'], cs, rel_tol=1e-12, abs_tol=1e-15) and math.isclose(out['C_start'], cs, rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(d['C_refresh'], cref, rel_tol=1e-12, abs_tol=1e-15), (arm, var, d['C_refresh'], cref)
    assert math.isclose(d['C_rerun'], crr, rel_tol=1e-12, abs_tol=1e-15), (arm, var, d['C_rerun'], crr)
    assert math.isclose(d['C_adj'], cm - cs - cref - crr, rel_tol=1e-12), (arm, var)
    assert math.isclose(d['C_adj'] + d['C_start'] + d['C_refresh'] + d['C_rerun'], out['Cmeas'], rel_tol=1e-12)   # bk not subtracted twice
    assert out['C_bookkeeping_excluded'] > 0 and math.isclose(d['C_bookkeeping_excluded'], out['C_bookkeeping_excluded'], rel_tol=1e-12)
    # 6. bounds
    assert 0 < d['C_adj'] <= out['Cmeas'], (arm, var, d['C_adj'], out['Cmeas'])
    RESULTS[(arm, var)] = (nref, alt, ntag, nrr, c.nsubfb, ndiag, d['C_adj'], s._u_final)
    print(f"\n{arm:13s} {var:7s}: Cmeas {out['Cmeas']:.5g} bk {out['C_bookkeeping_excluded']:.4g} C_start {d['C_start']:.4g} "
          f"n_refresh {nref} (check {alt}, tagged {ntag}) n_rerun {nrr} n_diag {ndiag} C_refresh {d['C_refresh']:.4g} "
          f"C_rerun {d['C_rerun']:.4g} C_adj {d['C_adj']:.5g} nsubfb {c.nsubfb}")

def test_variants_exercise_the_deductions(models):
    """the refresh variant refreshes with no fallback on every arm (checks 2-3 not vacuous); the subfb variant falls back on
    at least one arm ('not separable' path). Independent end-to-end check of pi_refresh: on this cell a forced refresh does not
    change the solution (L is already J(u_k)), so where the final state is bit-identical to the production run, C_adj must be
    identical too: the deduction removes exactly the extra work the refreshes cost, nothing more, nothing less"""
    if len(RESULTS) < len(VARIANTS) * len(SEVEN): pytest.skip('run with the parametrized test (whole file)')
    nsame = 0
    for a in SEVEN:
        nref, alt, ntag, nrr, nsubfb, ndiag, cadj, u = RESULTS[(a, 'refresh')]
        assert nsubfb == 0 and nref == ntag > 0, (a, RESULTS[(a, 'refresh')][:6])
        p = RESULTS[(a, 'prod')]
        if p[0] == 0 and p[4] == 0 and np.array_equal(p[7], u):
            assert math.isclose(cadj, p[6], rel_tol=1e-12), (a, cadj, p[6]); nsame += 1
    assert nsame > 0, 'no arm with a solution-neutral forced refresh: the C_adj invariance was not exercised'
    assert any(RESULTS[(a, 'subfb')][4] > 0 for a in SEVEN), {a: RESULTS[(a, 'subfb')][:6] for a in SEVEN}
