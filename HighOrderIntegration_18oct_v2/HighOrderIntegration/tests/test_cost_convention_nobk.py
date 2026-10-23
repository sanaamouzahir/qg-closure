"""INDEPENDENT checks of cost convention nofeat_nobk_arith_v1 (group.COST_CONVENTION, Sanaa rulings 22 Oct). Every expected
number is built BY HAND in this file (no ledger.split_cost / price_run / group.axpy_slope / nn_arith_overrides on the expected
side); the pipeline (group.ledger_cost_fields) is only the thing under test.
  (a) a hand-built ledger (components main / pass / est / feat / bk, bk split by kind) on hand-written price tables:
      Cmeas = sum over non-feat non-bk charges n * pi + nn calls * (72 + 4) * n_state * b, all by hand; every column by hand
  (b) REAL toy runs of the frozen rhem3 (rHEM3-base, rHEM3-base:pass_net=n2_v3; fixtures of tests/test_nn2only_trace.py):
      per-key TOTALS over components == the same run on HEAD's rhem3 (git archive -> scratch, read-only); only the split moves;
      the bk component holds only norm / axpy / scale / vop / admissible / estimate-solve keys, f / jv / f_t under kind 'est'
      only (Sanaa ruling 22 Oct: the whole error estimate is bookkeeping); never L_form, gbtrf, nn
  (c) the arithmetic nn price on the EXISTING price tables (HOI_PRICE_DIR): ~8.5-9.8 us at M = 256, ~68-78 us at M = 2048
  (d) old-convention Cmeas == Cmeas + C_feat_excluded + C_bookkeeping_excluded + (C_nn_timed - C_nn_arith), exactly"""
import csv, glob, importlib.util, io, json, math, os, re, subprocess, sys, tarfile
import numpy as np, pytest

torch = pytest.importorskip('torch')

from HighOrderIntegration import paths
from HighOrderIntegration.benchmark import group as BG, ledger as LG, protocols as PR
from HighOrderIntegration.integrators.sanaa import rhem3 as R3
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as Mo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_nn2only_trace import models, _eq, _build, FAM, M as TOY_M, NT      # noqa: F401  (module fixture re-used)

CONV_KEY = 'nn[ConvNet:aec3644f]'      # the dil2t(9 -> 2 -> 2 -> 1, kernel 3) N_2 net's ledger key (crc32 of its param shapes)
MAC_PT = 9 * 2 * 3 + 2 * 2 * 3 + 2 * 1 * 3   # 54 + 12 + 6 = 72 multiply-adds per point
TANH_PT = 2 + 2                              # two hidden layers of width 2
B_AXPY = 0.47e-9                             # hand-chosen axpy slope (s / point)
A_AXPY = 1.1e-6                              # and intercept
TIMED_NN = 3.3e-4                            # the timed nn price in the table (the OLD convention's)
MS = (256, 512, 1024, 2048)

def _price_tab(fam, n_off):
    """{M: {key: s}}: hand-written tables; vector keys at n = M + n_off and M + n_off + 1 (n_off = 1 mimics F5's M + 1 state)"""
    out = {}
    for m in MS:
        P = {'f': 1.0e-4, 'jv': 1.3e-4, 'L_form[bw=2]': 2.1e-4, 'gbtrf[bw=2,r]': 1.7e-4, 'gbtrs[bw=2,r]': 4.4e-5, 'kappa': 6e-6,
             'admissible': 2e-6, 'feat[_pc_v3]': 3.1e-3, 'nn[MLP:x]': 5.5e-5, CONV_KEY: TIMED_NN}
        for n in (m + n_off, m + n_off + 1):
            P[f'axpy[n={n}]'] = A_AXPY + B_AXPY * n; P[f'norm[n={n}]'] = 1.9e-6; P[f'scale[n={n}]'] = 1.2e-6; P[f'vop[n={n}]'] = 7e-7
        out[m] = P
    return out

def _write_tabs(root, fam, tabs):
    os.makedirs(os.path.join(root, 'csv'), exist_ok=True)
    for m, P in tabs.items():
        with open(os.path.join(root, 'csv', f'prices_{fam}_M{m}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['key', 'median_s'])
            for k, v in P.items(): w.writerow([k, repr(v)])

@pytest.fixture
def hand_models(tmp_path, monkeypatch):
    md = tmp_path / 'models'
    for nm in ('n2_v3', 'n2_v3_loop1'):
        (md / nm).mkdir(parents=True)
        (md / nm / 'manifest.json').write_text(json.dumps(dict(kind='N2', arch='dil2t', cin=9, cout=1, macs_per_point=72)))
    monkeypatch.setattr(paths, 'MODELS', str(md)); BG._ARITH_SPECS.clear()
    yield str(md)
    BG._ARITH_SPECS.clear()

def _hand_ledger(n):
    """a real Ledger filled by hand: main / pass / est / feat / bk (bk under three kinds, one nested component inside bk)"""
    L = LG.Ledger()
    for _ in range(7): L.charge('f')
    L.charge(f'axpy[n={n}]', 11); L.charge(f'norm[n={n}]', 3); L.charge('L_form[bw=2]', 2)
    with L.component('pass'):
        L.charge('jv', 5); L.charge('gbtrs[bw=2,r]', 9); L.charge(CONV_KEY, 4); L.charge(f'scale[n={n}]', 4); L.charge(f'axpy[n={n}]', 4)
    with L.component('est'):
        L.charge('gbtrf[bw=2,r]', 1); L.charge('nn[MLP:x]', 2); L.charge(f'vop[n={n}]', 6)
    with L.component('feat'):
        L.charge('feat[_pc_v3]', 4); L.charge('kappa', 4); L.charge(f'vop[n={n}]', 40); L.charge(f'axpy[n={n}]', 8)
    with L.bookkeeping('tests'):
        L.charge(f'norm[n={n}]', 13); L.charge(f'vop[n={n}]', 2)
        with L.component('einv'): L.charge(f'scale[n={n}]', 1)          # nested component inside bk: still bk, kind tests
    with L.bookkeeping('secant'): L.charge(f'axpy[n={n}]', 6); L.charge(f'norm[n={n}]', 6)
    with L.bookkeeping('est'):
        L.charge('gbtrs[bw=2,r]', 3); L.charge(f'scale[n={n}]', 3)
        with L.bookkeeping('guess'): L.charge('admissible', 1)          # nested kind: the OUTERMOST (est) owns it
    with L.bookkeeping('guess'): L.charge('admissible', 2); L.charge(f'axpy[n={n}]', 2)
    return L

@pytest.mark.parametrize('fam,n_off', [('F1', 0), ('F5', 1)])
def test_a_hand_built_ledger(hand_models, tmp_path, fam, n_off):
    Mrow = 512; n = Mrow + n_off
    tabs = _price_tab(fam, n_off); pd = str(tmp_path / 'prices'); _write_tabs(pd, fam, tabs); P = tabs[Mrow]; pf = P['f']
    L = _hand_ledger(n)
    out = BG.ledger_cost_fields(L, fam, Mrow, None, f'hand_{fam}', str(tmp_path / 'side'), price_dir=pd)
    ax, nm, sc, vo = (P[f'{k}[n={n}]'] for k in ('axpy', 'norm', 'scale', 'vop'))
    arith = (MAC_PT + TANH_PT) * n * B_AXPY                       # 76 axpy-points per state point, no fixed part
    # kept = main + pass + est, by hand (nn ConvNet at the arithmetic price, nn MLP at its table price)
    main = 7 * P['f'] + 11 * ax + 3 * nm + 2 * P['L_form[bw=2]']
    pss = 5 * P['jv'] + 9 * P['gbtrs[bw=2,r]'] + 4 * arith + 4 * sc + 4 * ax
    est = 1 * P['gbtrf[bw=2,r]'] + 2 * P['nn[MLP:x]'] + 6 * vo
    feat = 4 * P['feat[_pc_v3]'] + 4 * P['kappa'] + 40 * vo + 8 * ax
    bk_tests = 13 * nm + 2 * vo + 1 * sc; bk_sec = 6 * ax + 6 * nm; bk_est = 3 * P['gbtrs[bw=2,r]'] + 3 * sc + 1 * P['admissible']
    bk_guess = 2 * P['admissible'] + 2 * ax; bk = bk_tests + bk_sec + bk_est + bk_guess
    rel = dict(rel_tol=1e-12, abs_tol=0.0)
    assert out['cost_convention'] == 'nofeat_nobk_arith_v1' == BG.COST_CONVENTION
    assert math.isclose(out['Cmeas'], (main + pss + est) / pf, **rel), (out['Cmeas'], (main + pss + est) / pf)
    assert math.isclose(out['T_model'], main + pss + est, **rel)
    assert math.isclose(out['C_main'], main / pf, **rel) and math.isclose(out['C_pass'], pss / pf, **rel) and math.isclose(out['C_est'], est / pf, **rel)
    assert out.get('C_feat', 0.0) == 0.0 and out.get('C_bk', 0.0) == 0.0 and out.get('C_einv', 0.0) == 0.0     # nested einv under bk
    assert math.isclose(out['C_feat_excluded'], feat / pf, **rel)
    assert math.isclose(out['C_bookkeeping_excluded'], bk / pf, **rel)
    for kd, v in (('tests', bk_tests), ('secant', bk_sec), ('est', bk_est), ('guess', bk_guess)):
        assert math.isclose(out[f'C_bk_{kd}'], v / pf, **rel), (kd, out[f'C_bk_{kd}'], v / pf)
    assert math.isclose(out['C_nn_timed'], 4 * TIMED_NN / pf, **rel) and math.isclose(out['C_nn_arith'], 4 * arith / pf, **rel)
    assert out['nn_arith_keys'] == CONV_KEY
    doc = json.load(open(out['ledger_json']))
    assert math.isclose(doc['price_overrides'][CONV_KEY], arith, **rel)
    assert doc['counts_by_component']['bk'] == {f'norm[n={n}]': 19, f'vop[n={n}]': 2, f'scale[n={n}]': 4, f'axpy[n={n}]': 8,
                                                'gbtrs[bw=2,r]': 3, 'admissible': 3}
    # (d) on the same ledger: the OLD convention (every charge at its table price, timed nn), by hand
    old = (main - 0 + pss - 4 * arith + 4 * TIMED_NN + est + feat + bk) / pf
    assert math.isclose(old, out['Cmeas'] + out['C_feat_excluded'] + out['C_bookkeeping_excluded'] + (out['C_nn_timed'] - out['C_nn_arith']), **rel)

def test_a_no_nn_no_feat_no_bk_is_plain_sum(hand_models, tmp_path):
    Mrow = 256; tabs = _price_tab('F1', 0); pd = str(tmp_path / 'p'); _write_tabs(pd, 'F1', tabs); P = tabs[Mrow]
    L = LG.Ledger(); L.charge('f', 10); L.charge(f'axpy[n={Mrow}]', 30)
    out = BG.ledger_cost_fields(L, 'F1', Mrow, None, 'plain', str(tmp_path / 's'), price_dir=pd)
    assert out['Cmeas'] == pytest.approx((10 * P['f'] + 30 * P[f'axpy[n={Mrow}]']) / P['f'], rel=1e-14)
    assert out['C_feat_excluded'] == 0.0 and out['C_bookkeeping_excluded'] == 0.0 and out['C_nn_timed'] == 0.0 == out['C_nn_arith']
    assert all(out[f'C_bk_{kd}'] == 0.0 for kd in ('est', 'secant', 'guess', 'tests'))

# ------------------------------------------------------------------------------------------------- (b) real toy runs vs HEAD
_RHEM3_REL = 'HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/integrators/sanaa'

@pytest.fixture(scope='module')
def head_rhem3(tmp_path_factory):
    """HEAD's rhem3 AND its parent rhem2 (git archive -> scratch, read-only), loaded as sibling modules of the package; the
    scratch rhem3 imports the scratch rhem2 (the working-tree rhem2 also carries bookkeeping tags: both sides must be HEAD)"""
    here = os.path.dirname(R3.__file__)
    top = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=here, capture_output=True, text=True)
    if top.returncode != 0: pytest.skip('not a git checkout: HEAD rhem3 unavailable')
    rel = os.path.relpath(here, top.stdout.strip()).replace(os.sep, '/')
    p = subprocess.run(['git', 'archive', '--format=tar', f'HEAD:{rel}', 'rhem2.py', 'rhem3.py'], cwd=top.stdout.strip(), capture_output=True)
    assert p.returncode == 0, p.stderr.decode()
    d = str(tmp_path_factory.mktemp('head_rhem3'))
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tf:
        for nm in ('rhem2.py', 'rhem3.py'):
            open(os.path.join(d, nm), 'wb').write(tf.extractfile(nm).read())
    pkg = 'HighOrderIntegration.integrators.sanaa'; n2, n3 = f'{pkg}._rhem2_head_costtest', f'{pkg}._rhem3_head_costtest'
    src3 = open(os.path.join(d, 'rhem3.py'), encoding='utf-8').read()
    for nm in ('rhem2.py', 'rhem3.py'): assert 'LG.bookkeeping' not in open(os.path.join(d, nm), encoding='utf-8').read(), f'HEAD {nm} already tagged: vacuous'
    assert src3.count('from .rhem2 import') == 1
    open(os.path.join(d, 'rhem3_h.py'), 'w', encoding='utf-8').write(src3.replace('from .rhem2 import', 'from ._rhem2_head_costtest import'))
    mods = []
    for name, fn in ((n2, 'rhem2.py'), (n3, 'rhem3_h.py')):
        spec = importlib.util.spec_from_file_location(name, os.path.join(d, fn)); mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod; spec.loader.exec_module(mod); mods.append(mod)
    yield mods[1]
    for name in (n2, n3): sys.modules.pop(name, None)

ARMS_B = {'base': {}, 'N2': dict(pass_net='n2_v3')}
BASE_KW = dict(solver='hybrid', picard_rate=0.9, stop_bound='exact')       # registry 'rHEM3-base' (unchanged file)

def _toy(cls_or_scheme, opts):
    eq = _eq()
    s = _build(cls_or_scheme, opts, eq) if isinstance(cls_or_scheme, str) else cls_or_scheme(eq, backend=PR.BACKEND, **{**BASE_KW, **opts})
    u = s.advance(eq.u0(), eq.T / NT, eq.T, start=PR.START)
    assert u is not None and np.all(np.isfinite(u))
    return u, s.c.led

def _totals(led):
    t = {}
    for (c, k), n in led.counts.items(): t[k] = t.get(k, 0) + n
    return t

BK_OK = re.compile(r'^(norm|axpy|scale|vop|caxpy)\[n=\d+\]$|^admissible$|^gbtrs\[|^wood_apply\[|^L_apply$|^solve')       # estimate solve = E^-1 apply (gbtrs / Woodbury) + L_apply

@pytest.mark.parametrize('arm', sorted(ARMS_B))
def test_b_real_toy_totals_equal_head(models, head_rhem3, arm):
    BG._ARITH_SPECS.clear()
    u_w, led_w = _toy('rHEM3-base', ARMS_B[arm]); u_h, led_h = _toy(head_rhem3.RHEM3, ARMS_B[arm])
    assert np.array_equal(u_w, u_h), f'{arm}: the tagged rhem3 changed the solution'
    tw, th = _totals(led_w), _totals(led_h)
    diff = {k: (tw.get(k), th.get(k)) for k in set(tw) | set(th) if tw.get(k) != th.get(k)}
    assert not diff, f'{arm}: per-key totals differ from HEAD rhem3: {diff}'
    assert not any(c == 'bk' for c, _ in led_h.counts), 'HEAD has bk charges?'

@pytest.mark.parametrize('arm', sorted(ARMS_B))
def test_b_bk_component_keys(models, arm):
    BG._ARITH_SPECS.clear()
    _, led_w = _toy('rHEM3-base', ARMS_B[arm])
    bk = sorted({k for c, k in led_w.counts if c == 'bk'})
    assert bk, f'{arm}: no bookkeeping booked'
    if arm == 'N2': assert any(k == CONV_KEY for _, k in led_w.counts) and not any(c == 'bk' and k.startswith('nn[') for c, k in led_w.counts)
    # the per-kind split sums to the bk counts (Ledger.bk_kinds), kinds within BK_KINDS
    kk = {}
    for (kd, k), n in led_w.bk_kinds.items():
        assert kd in ('est', 'secant', 'guess', 'tests'); kk[k] = kk.get(k, 0) + n
    assert kk == {k: n for (c, k), n in led_w.counts.items() if c == 'bk'}
    # the spec (Sanaa ruling 22 Oct: the whole error estimate is bookkeeping): bk = norm / axpy / scale / vop / admissible /
    # estimate-solve keys; f, jv, f_t ONLY under kind 'est' (the first-step estimate's own evaluations); never L_form, gbtrf, nn
    est_only = {'f', 'jv', 'f_t'}
    bad = [k for k in bk if not (BK_OK.match(k) or k in est_only)]
    where = sorted((kd, k, n) for (kd, k), n in led_w.bk_kinds.items() if k in bad)
    assert not bad, f'{arm}: bk component holds non-bookkeeping keys {bad} (kind, key, n: {where}; all bk keys: {bk})'
    wrong_kind = sorted((kd, k, n) for (kd, k), n in led_w.bk_kinds.items() if k in est_only and kd != 'est')
    assert not wrong_kind, f'{arm}: f / jv / f_t booked as bookkeeping outside the estimate: {wrong_kind}'
    for k in bk: assert not (k.startswith('L_form') or k.startswith('gbtrf') or k.startswith('nn[')), k

# ------------------------------------------------------------------------------------------------- (c) the existing tables
def _real_price_dir():
    for d in [os.environ.get('HOI_PRICE_DIR', '')] + glob.glob(os.path.join(paths.__dict__.get('RESULTS', '') or '.', 'testing', '*', 'prices')):
        if d and glob.glob(os.path.join(d, 'csv', 'prices_*_M256.csv')) and glob.glob(os.path.join(d, 'csv', 'prices_*_M2048.csv')): return d
    return None

def test_c_arith_price_on_existing_tables():
    pd = _real_price_dir()
    if pd is None: pytest.skip('no existing price tables (set HOI_PRICE_DIR to the job prices dir with M256 + M2048 tables)')
    fams = sorted({re.match(r'^prices_(.+)_M\d+\.csv$', os.path.basename(p)).group(1) for p in glob.glob(os.path.join(pd, 'csv', 'prices_*_M*.csv'))})
    checked = 0
    for fam in fams:
        pts = []
        for fp in glob.glob(os.path.join(pd, 'csv', f'prices_{fam}_M*.csv')):
            for r in csv.DictReader(open(fp, newline='')):
                m = re.match(r'^axpy\[n=(\d+)\]$', r['key'])
                if m: pts.append((int(m.group(1)), float(r['median_s'])))
        if len({n for n, _ in pts}) < 3: continue
        x = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts]); b = np.polyfit(x, y, 1)[0]     # by hand (numpy)
        for Mrow, lo, hi in ((256, 8.5e-6, 9.8e-6), (2048, 68e-6, 78e-6)):
            pr = (MAC_PT + TANH_PT) * Mrow * b
            assert lo <= pr <= hi, f'{fam}: arithmetic nn price at M={Mrow} = {pr * 1e6:.2f} us outside [{lo * 1e6}, {hi * 1e6}] us (b = {b:.3e} s/pt)'
            bg, _, _ = BG.axpy_slope(pd, fam); assert math.isclose(bg, b, rel_tol=1e-9), (fam, bg, b)
        checked += 1
    assert checked, f'no family in {pd} has axpy rows at >= 3 lengths'

# ------------------------------------------------------------------------------------------------- (d) old-convention identity on real toy rows
@pytest.mark.parametrize('arm', sorted(ARMS_B))
def test_d_old_row_identity_real_toy(models, tmp_path, arm):
    BG._ARITH_SPECS.clear()
    _, led = _toy('rHEM3-base', ARMS_B[arm]); tot = _totals(led)
    tabs = {}
    for m in (TOY_M, 2 * TOY_M, 4 * TOY_M):
        P = {k: 1e-6 * (1 + (sum(map(ord, k)) % 89) / 13.0) for k in tot if not k.startswith('axpy[')}; P['f'] = 1e-4
        for n in (m, m + 1): P[f'axpy[n={n}]'] = A_AXPY + B_AXPY * n     # only this table's own lengths (as the real tables)
        tabs[m] = P
    pd = str(tmp_path / 'p'); _write_tabs(pd, FAM, tabs); P = tabs[TOY_M]
    out = BG.ledger_cost_fields(led, FAM, TOY_M, None, f'{arm}_toy', str(tmp_path / 's'), price_dir=pd)
    old = sum(n * P[k] for k, n in tot.items()) / P['f']                         # old convention: every charge, table prices
    rhs = out['Cmeas'] + out['C_feat_excluded'] + out['C_bookkeeping_excluded'] + (out['C_nn_timed'] - out['C_nn_arith'])
    assert math.isclose(old, rhs, rel_tol=1e-12), (arm, old, rhs)
    assert out['C_bookkeeping_excluded'] > 0
    if arm == 'N2':
        nnc = tot[CONV_KEY]
        assert math.isclose(out['C_nn_arith'], nnc * (MAC_PT + TANH_PT) * TOY_M * B_AXPY / P['f'], rel_tol=1e-9)
        assert math.isclose(out['C_nn_timed'], nnc * P[CONV_KEY] / P['f'], rel_tol=1e-12) and out['C_feat_excluded'] > 0
    else: assert out['C_nn_timed'] == 0.0 == out['C_nn_arith'] and out['C_feat_excluded'] == 0.0
    s = sum(out[f'C_bk_{kd}'] for kd in ('est', 'secant', 'guess', 'tests'))
    assert math.isclose(s, out['C_bookkeeping_excluded'], rel_tol=1e-12)
