"""cost lane machine check, ML arms (job 1903678 class, 22 Oct; second occurrence of the 1903655 "no price for counted key"
class -> this machine check). Every nn[...] / feat[...] key the ledger counts when an ML arm RUNS must be in the shared
(family, M) price table after stage 0 has priced the arms, and the static enumeration group.arm_price_keys must contain
every such key (a conditional key -- pass net only on a Picard pass, estimator only on uniform steps -- missed by the old
capture-only price_arm_nets is exactly the 1903678 failure mode).
For every family F1..F6 at a tiny M, for each arm of the fullT v3 job (+ the v2 arm):
  est    rHEM3-est:est_model=n3_v3,E1=0.1                       (v3 MLP estimator N_3)
  NE     rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1        (v3 conv N_2 out-of-loop + N_3)
  NEloop rHEM3-est:pass_net=n2_v3_loop1,est_model=n3_v3,E1=0.1  (in-loop N_2 + N_3)
  v2     SANAA5-ML-v2                                           (v2 predictor + v2 estimator, numpy nets)
the base table is measured on the family default constructor (prices.measure_prices, as tests/test_price_key_coverage.py),
stage 0's arm path (group.price_arm_nets) appends the arm keys, then the arm is RUN through evaluate.timed_run (the ladder's
own timed / counted path; PRICES_REQUIRED on, so ledger.price_run raising = PricingError = test failure).
The v3 nets are tiny synthetic nets of the SAME classes and manifest format as models/n3_v3, n2_v3, n2_v3_loop1 on mseas
(v3 models.save_net: weights.pt + manifest.json, framework torch), in a temporary models dir (paths.MODELS / HOI_MODELS);
the v2 nets are the local estimator3 / predictor3_small_h3 copied under the v2 names (same classes and arch as the v2 pair).
Price dir: the measured M = 24 table + 4 slope-only tables (M = 256 ... 2048: f + axpy[n = M, M + 1]; _slope_tables), so the
v3 ConvNet key's arithmetic price (group.nn_arith_overrides: LSQ axpy slope over the family's tables) is defined.
Negative test: one ML key removed from a copy of a table -> evaluate.price_coverage reports it MISSING; the CLI exits 3."""
import csv, json, os, shutil
import numpy as np, pytest

torch = pytest.importorskip('torch')

from HighOrderIntegration import paths
from HighOrderIntegration.benchmark import group as BG, ledger as LG, prices
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E, features as F, models as Mo

M = 24                                        # tiny (F5 n = M + 1)
RUNGS = (32,)                                 # constant-step rung(s) over the full T. 32: F4 rejects 18 of 29 steps (sub-step
                                              # fallback branch) and accepts the rest (estimator + pass net fire); at 16 F4 rejects
                                              # every step and calls no net (the conditional-key trap of 1903678)
NT = RUNGS[0]
GM_MAX = 8
FAST = dict(n_warm=0, n_trials=1, min_batch_s=1e-5)
FAMS = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6')
ARMS_SPEC = ('est=rHEM3-est:est_model=n3_v3,E1=0.1;NE=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1;'
             'NEloop=rHEM3-est:pass_net=n2_v3_loop1,est_model=n3_v3,E1=0.1;v2=SANAA5-ML-v2')
ARMS = E.parse_arms(ARMS_SPEC)
ML_PREFIX = ('nn[', 'feat[')
UNVERIFIED_PREFIX = 'GMRES_COUNTS_UNVERIFIED'  # laptop scipy provenance flag (see test_price_key_coverage.py): not a price

# ----------------------------------------------------------------------------------------------------- synthetic models
def _save_v3(name, net, meta):
    Mo.save_net(name, net, meta)

def _build_models(root):
    """n3_v3 / n2_v3 / n2_v3_loop1 (v3, torch; manifest fields as the real ones: kind, arch, cin, cout, features_version, mu/sd
    or consts, macs / macs_per_point) + estimator3_v2 / predictor3_v2 (v2 numpy pickles, local copies)"""
    old = paths.MODELS; paths.MODELS = root
    try:
        torch.manual_seed(0)
        n3 = Mo.build('N3', cin=9)
        with torch.no_grad():
            for p in n3.parameters(): p.mul_(0.1)
        _save_v3('n3_v3', n3, dict(kind='N3', arch='mlp', cin=9, cout=1, features_version=F.FEATURES_VERSION['N3'],
                                   mu=[0.0] * 9, sd=[1.0] * 9, macs=n3.macs(), target='log10(e_sharp/e_bound)'))
        consts = [[-1.76, 3.49, -10.67, -1.69], [0.54, 0.94, 3.89, 0.94]]       # the real n2_v3 consts, rounded
        for nm, scale in (('n2_v3', 0.0), ('n2_v3_loop1', 1e-3)):            # zero / tiny correction: Picard behaviour kept
            net = Mo.build('N2', 'dil2t', 9, 1)
            with torch.no_grad():
                for p in net.parameters(): p.mul_(scale)
            _save_v3(nm, net, dict(kind='N2', arch='dil2t', cin=9, cout=1, features_version=F.FEATURES_VERSION['N2'], consts=consts,
                                   macs_per_point=net.macs_per_point(), data=dict(loop=nm.endswith('loop1'))))
        here = os.path.join(paths.PKG_ROOT, 'models')
        for srcs, dst in ((('estimator3_v2', 'estimator3'), 'estimator3_v2'), (('predictor3_v2', 'predictor3_small_h3'), 'predictor3_v2')):
            src = next((os.path.join(here, x) for x in srcs if os.path.isdir(os.path.join(here, x))), None)   # mseas bundle: the v2 pair itself; laptop repo: same-arch copies
            if src is None: pytest.skip(f'no v2 net for {dst} under {here} (tried {srcs})')
            shutil.copytree(src, os.path.join(root, dst))
    finally: paths.MODELS = old

@pytest.fixture(scope='session')
def env(tmp_path_factory):
    """tmp models dir + price root + ledger dir; paths.MODELS / HOI_MODELS / HOI_PRICE_DIR / HOI_LEDGER_DIR pointed at them"""
    base = tmp_path_factory.mktemp('price_cov_ml'); mdir = str(base / 'models'); proot = str(base / 'prices'); ldir = str(base / 'ledger')
    _build_models(mdir)
    mp = pytest.MonkeyPatch()
    mp.setattr(paths, 'MODELS', mdir); mp.setenv('HOI_MODELS', mdir); mp.setenv('HOI_PRICE_DIR', proot); mp.setenv('HOI_LEDGER_DIR', ldir)
    mp.delenv('HOI_NET_MAP', raising=False); mp.delenv('HOI_PRICE_FAMILY_KEY', raising=False)
    mp.setattr(paths, 'NET_MAP', {})
    mp.setattr(E, 'WALL_REPEATS', 1); mp.setattr(E, 'WALL_WARMUP', 0); mp.setattr(E, 'PRICES_REQUIRED', True)
    yield dict(models=mdir, prices=proot, ledger=ldir, base=str(base))
    mp.undo()

# ----------------------------------------------------------------------------------------------------- per family state
def _setting(fam):
    """the first T1hiM / T5hiM physics of the family at M (stage 0 prices the first setting per (family, M)); default if none"""
    for g in ('T1hiM', 'T5hiM'):
        for f, kw, _ in splits.settings(g):
            if f == fam: return dict({k: v for k, v in kw.items() if k != 'M'}, M=M)
    return dict(M=M)

_STATE = {}
SLOPE_MS = (256, 512, 1024, 2048)             # the extra tables (cost convention nofeat_nobk_arith_v1, 22 Oct)
B_AXPY = 0.45e-9                              # s per point: the marginal axpy price the extra tables carry

def _slope_tables(root, fam):
    """the arithmetic nn price (group.nn_arith_overrides) reads b = the LSQ slope of axpy[n] vs n over EVERY prices_<fam>_M*.csv
    of the price dir; one measured M = 24 table has only n = 24, 25: no slope (PricingError by design). A real stage-0 dir holds
    several M; here 4 more tables (M = 256 ... 2048) with axpy rows at n = M and M + 1 on the line a0 + B_AXPY n fitted
    to the MEASURED axpy rows at fixed slope (a0 = mean(pi_n - B_AXPY n)), so the LSQ slope over all tables is B_AXPY up to
    O(noise / 1000), plus 'f' copied from the M = 24 table.
    They only feed the slope: nothing prices a row at M >= 256 in this test"""
    P = LG.load_prices(fam, M, root)
    meas = [(int(k[len('axpy[n='):-1]), float(v)) for k, v in P.items() if k.startswith('axpy[n=')]    # measured (n = M, M + 1; F5 + 1)
    a0 = sum(v - B_AXPY * n for n, v in meas) / len(meas)     # intercept through the measured rows' MEAN (their residuals sum to 0):
    # anchoring on one row instead puts the timer noise of the other (x mean ~ 1000 away) into the slope (F6: negative, observed)
    for m in SLOPE_MS:
        fp = os.path.join(root, 'csv', f'prices_{fam}_M{m}.csv')
        if os.path.isfile(fp): continue
        with open(fp, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['key', 'median_s']); w.writerow(['f', repr(float(P['f']))])
            for n in (m, m + 1): w.writerow([f'axpy[n={n}]', repr(a0 + B_AXPY * n)])
    b, _, _ = BG.axpy_slope(root, fam)
    assert 0.8 * B_AXPY < b < 1.2 * B_AXPY, (fam, b, meas)

def _patch_group(mp, fam):
    """the stage-0 / coverage entry points read the group settings at M through evaluate.group_settings + check_group_M; a
    tiny group (the family's first T1hiM / T5hiM physics at M = 24) stands in for T1hiM at M >= 512"""
    kw = _setting(fam)
    mp.setattr(E, 'group_settings', lambda group, Mx, families=None, mode='ladder':
               [(fam, dict(kw), (NT,))] if int(Mx) == M and (not families or fam in families) else [])
    mp.setattr(E, 'check_group_M', lambda group, Mx, allow256=False, what='evaluate': int(Mx))
    mp.setattr(prices, 'N_WARM', FAST['n_warm']); mp.setattr(prices, 'N_TRIALS', FAST['n_trials'])
    mp.setattr(prices, 'MIN_BATCH_S', FAST['min_batch_s'])
    return kw

def _cli(argv):
    """evaluate.main in-process -> exit code (SystemExit code, None -> 0); HOI_PRICE_DIR (main sets it from --price-dir) restored"""
    old = os.environ.get('HOI_PRICE_DIR')
    try:
        try: rc = E.main(argv)
        except SystemExit as e: rc = e.code
    finally:
        if old is None: os.environ.pop('HOI_PRICE_DIR', None)
        else: os.environ['HOI_PRICE_DIR'] = old
    return 0 if rc is None else rc

def _stage0(root, fam):
    return ['prices', '--groups', 'T1hiM', '--M', str(M), '--price-dir', root, '--arms', ARMS_SPEC, '--families', fam]

def _family(env, fam):
    """base table (prices.measure_prices on the default constructor, as tests/test_price_key_coverage.py) -> STAGE 0 itself
    (`evaluate prices`: the base table is present, the arms' keys are priced by group.price_arm_nets, price_coverage must be
    clean: exit 0) -> each arm RUN through evaluate.timed_run (the ladder's timed / counted / ledger-priced path).
    Returns {arm: dict(scheme, opts, appended, static, static_only, runs, counted)}; cached per family"""
    if fam in _STATE: return _STATE[fam]
    root = env['prices']
    prices.measure_prices(fam, M, root, state='u0', gmres_m_max=GM_MAX, gmres_m_cap='auto', protocol=FAST)
    _slope_tables(root, fam)                  # several M in the dir: the arithmetic nn price has a slope
    keys0 = set(LG.load_prices(fam, M, root)); kw = _setting(fam); out = {}
    with pytest.MonkeyPatch.context() as mp:
        _patch_group(mp, fam); rc = _cli(_stage0(root, fam))
    assert rc == 0, f'{fam}: stage 0 (evaluate prices) exited {rc}'
    appended = sorted(set(LG.load_prices(fam, M, root)) - keys0)
    for key, (scheme, o) in ARMS.items():
        static = set(BG.arm_price_keys(scheme, splits.make_equation(fam, kw), dict(o)))
        static_only = set(BG.arm_static_sites(scheme, splits.make_equation(fam, kw), dict(o)))   # static enumeration alone: no step
        runs = []
        for nt in RUNGS:
            row = E.timed_run(splits.make_equation(fam, kw), scheme, dict(o), 'ladder', nt, arm=key,
                              vs_base=dict(is_base=True, u_base=None, state_path=None))
            with open(row['ledger_json']) as fh: runs.append((nt, row, json.load(fh)))
        out[key] = dict(scheme=scheme, opts=o, appended=appended, static=static, static_only=static_only, runs=runs,
                        counted=set().union(*(set(doc['totals_by_key']) for _, _, doc in runs)))
    _STATE[fam] = out
    return out

def _net_key(name):
    return LG.net_key(Mo.load_net(os.path.join(paths.MODELS, name))[0])

# ----------------------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize('fam', FAMS)
def test_ml_arm_counted_keys_priced_and_enumerated(env, fam):
    st = _family(env, fam); have = set(LG.load_prices(fam, M, env['prices'])); miss = []; unenum = []
    for key, d in st.items():
        for nt, row, doc in d['runs']:
            counts = {(comp, k): n for comp, kk in doc['counts_by_component'].items() for k, n in kk.items()}
            LG.price_run(counts, LG.load_prices(fam, M, env['prices']))     # raises ValueError on any unpriced counted key
            assert row['Cmeas_def'] == BG.LEDGER_DEF and np.isfinite(row['Cmeas']) and row['Cmeas'] > 0, (key, nt, row.get('Cmeas_source'))
        for k in sorted(d['counted']):
            if k.startswith(UNVERIFIED_PREFIX): continue
            if k not in have: miss.append((key, k))
            if k.startswith(ML_PREFIX) and k not in d['static']: unenum.append((key, k))
            if k.startswith(ML_PREFIX) and k not in d['static_only']: unenum.append((key, k + ' (static enumeration alone: group.arm_static_sites)'))
        assert all(k in have for k in d['static']), (key, sorted(d['static'] - have))    # stage 0 priced the whole static set
    assert not miss, f'{fam}: counted keys not in the price table: {miss}'
    assert not unenum, f'{fam}: counted ML keys missing from group.arm_price_keys (static enumeration incomplete): {unenum}'

def _feats(c): return {k for k in c if k.startswith('feat[')}

@pytest.mark.parametrize('fam', FAMS)
def test_conditional_branches_fire(env, fam):
    """teeth: the runs above DO call the estimator (every arm) and the pass net (NE, NEloop), so the coverage check is not
    vacuous. Key CLASSES only (nn[MLP:, nn[ConvNet:, feat[); the key names come from ledger.net_key / feat_key, never hard-coded"""
    st = _family(env, fam); kN3, kN2, kN2l = _net_key('n3_v3'), _net_key('n2_v3'), _net_key('n2_v3_loop1')
    assert kN3.startswith('nn[MLP:') and kN2.startswith('nn[ConvNet:') and kN2l.startswith('nn[ConvNet:')
    est_feats = _feats(st['est']['counted'])
    assert kN3 in st['est']['counted'] and len(est_feats) == 1, (fam, sorted(st['est']['counted']))      # N_3 + its one builder
    for key in ('est', 'NE', 'NEloop'):
        c = st[key]['counted']
        assert kN3 in c and est_feats <= c, (fam, key, sorted(k for k in c if k.startswith(ML_PREFIX)))
        assert max(row['nNN'] for _, row, _ in st[key]['runs']) > 0 and max(row['nfeat'] for _, row, _ in st[key]['runs']) > 0
    for key, k2 in (('NE', kN2), ('NEloop', kN2l)):
        c = st[key]['counted']; pass_feats = _feats(c) - est_feats                    # the v3 pass-channel builder
        # rules_v g6 (23 Oct): on F2 (linear) Phi-first / floor-first stop every pass before the net, so the real run counts no
        # pass net; the price capture still reaches it (group._capture turns the pre-net tests off: test_ml_arm_counted_keys_*)
        if fam == 'F2' and k2 not in c: assert not pass_feats, (fam, key, sorted(c)); continue
        assert k2 in c and len(pass_feats) == 1, (fam, key, sorted(k for k in c if k.startswith(ML_PREFIX)))
    assert not any(k.startswith('nn[ConvNet:') for k in st['est']['counted'])         # est arm: no pass net
    c = st['v2']['counted']; nn = [k for k in c if k.startswith('nn[')]
    assert len(nn) >= 2 and len(_feats(c)) >= 2, (fam, sorted(k for k in c if k.startswith(ML_PREFIX)))

@pytest.mark.parametrize('fam', FAMS)
def test_v3_est_feat_key_differs_from_v2(env, fam):
    """regression (v2/v3 key collision, 22 Oct): the v3 estimator's feature key is NOT the v2 one, so a v2 feat row
    (feat[est_features] in every mseas table) can never price the v3 builder. Checked on the counted keys of the runs
    (every family) and on the static enumeration of the two builders' call sites"""
    from HighOrderIntegration.ml import features as F2
    st = _family(env, fam); k_v2 = LG.feat_key(F2.est_features)              # the v2 builder passed directly at its call site
    (k_v3,) = _feats(st['est']['counted'])                                    # the v3 N_3 arm's one feature key
    assert k_v2 in st['v2']['counted'], (fam, k_v2, sorted(st['v2']['counted']))
    assert k_v3 != k_v2, f'{fam}: v3 estimator features charged as {k_v3} == the v2 key: the v2 price row would price the v3 builder'
    assert not (_feats(st['est']['counted']) & _feats(st['v2']['counted'])), (fam, sorted(_feats(st['est']['counted'])), sorted(_feats(st['v2']['counted'])))
    assert not (_feats(st['est']['static_only']) & _feats(st['v2']['static_only'])), (fam, sorted(st['est']['static_only']), sorted(st['v2']['static_only']))

def test_key_sets_report(env, capsys):
    """prints the (arm x family) ML key sets observed (counted) and enumerated (static) -- the record for the report"""
    lines = []
    for fam in FAMS:
        for key, d in _family(env, fam).items():
            lines.append(f'{fam} {key:7s} counted={sorted(k for k in d["counted"] if k.startswith(ML_PREFIX))} '
                         f'static={sorted(d["static"])} appended={d["appended"]}')
    with capsys.disabled(): print('\n' + '\n'.join(lines))

# ----------------------------------------------------------------------------------------------------- negative test
def _drop_row(csv_path, key):
    with open(csv_path, 'rb') as fh: raw = fh.read().decode('utf-8')
    eol = '\r\n' if '\r\n' in raw else '\n'; lines = raw.split(eol)
    keep = [ln for ln in lines if not (ln.startswith(key + ',') or ln.startswith('"' + key + '",'))]
    assert len(keep) == len(lines) - 1, (key, csv_path)
    with open(csv_path, 'wb') as fh: fh.write(eol.join(keep).encode('utf-8'))

@pytest.fixture
def tiny_group(monkeypatch):
    return _patch_group(monkeypatch, 'F1')

def test_missing_key_reported_and_cli_exits_3(env, tiny_group, tmp_path):
    _family(env, 'F1')                                                     # the full F1 table (base + all arms)
    full = env['prices']
    rows = E.price_coverage(['T1hiM'], [M], full, ARMS_SPEC, families=['F1'])
    assert rows and all(r['status'] == 'priced' for r in rows), [r for r in rows if r['status'] != 'priced']
    assert _cli(['price-coverage', '--groups', 'T1hiM', '--M', str(M), '--price-dir', full, '--arms', ARMS_SPEC, '--families', 'F1']) == 0
    cp = str(tmp_path / 'prices'); shutil.copytree(full, cp)
    gone = _net_key('n2_v3')                                       # == the loop1 key (same class + shapes)
    _drop_row(BG.price_table_path(cp, 'F1', M), gone)
    rows = E.price_coverage(['T1hiM'], [M], cp, ARMS_SPEC, families=['F1'])
    bad = [r for r in rows if r['status'] != 'priced']
    assert bad and all(r['status'] == 'MISSING' and r['key'] == gone for r in bad), bad
    assert {r['arm'] for r in bad} >= {'NE'}
    assert all(r['status'] == 'priced' for r in rows if r['arm'] == 'est'), rows
    assert _cli(['price-coverage', '--groups', 'T1hiM', '--M', str(M), '--price-dir', cp, '--arms', ARMS_SPEC, '--families', 'F1']) == 3
    # stage 0 on the damaged copy re-prices exactly the missing key (append-only: the old rows stay byte-identical) -> exit 0
    tp = BG.price_table_path(cp, 'F1', M)
    with open(tp, 'rb') as fh: before = fh.read()
    assert _cli(_stage0(cp, 'F1')) == 0
    with open(tp, 'rb') as fh: after = fh.read()
    assert after.startswith(before) and gone in set(LG.load_prices('F1', M, cp)), 'stage 0 did not restore the missing key append-only'
    assert all(r['status'] == 'priced' for r in E.price_coverage(['T1hiM'], [M], cp, ARMS_SPEC, families=['F1']))
