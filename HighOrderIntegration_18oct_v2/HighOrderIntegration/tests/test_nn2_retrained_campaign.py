"""tests/test_nn2_retrained_campaign.py -- the retrained-NN2 full-T campaign (25 Oct 2026; scripts/submit_nn2_retrained_fullT_g7.sh).

Checks on REAL modules (arm table, arm guard, stage-0 pricing, the ladder's timed / priced path, the per-pass trace), with tiny
NN2 nets of the real format (ml/nn2/train.main on sampled records of a short Burgers run) saved under the PRODUCTION names
nn2_A_sampled_w4 / nn2_B_sampled_w4 in a temporary models dir, and the local n2_v3_loop1 copy for the reference arm:
  - the six campaign arms are in the arm table with plain folder names, construct through the production path under rules
    g7_20261024 (arm_guard.check_arms), and load the new nets through rhem3's NN2 branch (_nn2_load), the reference through v3;
  - stage 0 (evaluate prices) appends the NN2 keys (nn[NN2:<model>], feat[_nn2_ch]) to a COPY of an existing price table and
    leaves every earlier row byte-identical (the shared tables are only ever copied);
  - a ladder run of every NN2 arm is priced under nofeat_nobk_arith_v1: the feature build is in C_feat_excluded only (never in
    Cmeas), the net forward is at the arithmetic price (MAC + tanh) x n x b_axpy, and Cmeas is reproduced from the kept counts;
  - the per-pass trace (fullT.attach_v3_trace) records NN2 passes and leaves the run bit-identical."""
import csv, json, os, shutil
import numpy as np, pytest

torch = pytest.importorskip('torch')

from HighOrderIntegration import paths
from HighOrderIntegration.benchmark import arm_tree as AT, arm_guard as AG, group as BG, ledger as LG, prices
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.equations.burgers import BurgersConduction1D
from HighOrderIntegration.io.records import write_records
from HighOrderIntegration.ml.nn2 import stepmap, sample, train as T
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E

FAM = 'F3'; M = 24; NT = 32
FAST = dict(n_warm=0, n_trials=1, min_batch_s=1e-5)
NN2_ARMS = ('NN2A_Drate_gate20', 'NN2A_Drate', 'NN2B_Drate_gate20', 'NN2B_Drate')
SLOPE_MS = (256, 512, 1024, 2048); B_AXPY = 0.45e-9


def _spec(keys): return ';'.join(f'{k}={AT.ARMS[k]["spec"]}' for k in keys)


def _tiny_nn2(root):
    """nn2_A_sampled_w4 / nn2_B_sampled_w4 = tiny nets of the real format (2 epochs on sampled records of one short run)"""
    old = paths.MODELS; paths.MODELS = os.path.join(root, 'models')
    try:
        eq = BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5); rec = []
        s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / 12, eq.T, start='ramp')
        rng = np.random.default_rng(2); recs = []
        for r in rec[2:8]:
            rs, _ = sample.records_for_step(stepmap.from_record(s, r), r, rng, per_step=6, p_hist=0.6, q_min=0.0); recs += rs
        sroot = os.path.join(root, 'sampled')
        for split, part in (('train', recs[: len(recs) * 2 // 3]), ('val', recs[len(recs) * 2 // 3:])):
            write_records(os.path.join(sroot, split, 'F3', 'x'), part, dict(record_fields=dict(kind='F3', velocity_convention='transport_speed')))
        for name, design in (('nn2_A_sampled_w4', 'A'), ('nn2_B_sampled_w4', 'B')):
            T.main(name, design=design, width=4, epochs=2, sampled_root=sroot, out_dir=os.path.join(root, 'out', name))
    finally: paths.MODELS = old
    here = os.path.join(paths.PKG_ROOT, 'models', 'n2_v3_loop1')
    if not os.path.isdir(here): pytest.skip(f'no local n2_v3_loop1 under {here}')
    shutil.copytree(here, os.path.join(root, 'models', 'n2_v3_loop1'))


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    base = str(tmp_path_factory.mktemp('nn2_retrained')); _tiny_nn2(base)
    mdir = os.path.join(base, 'models'); proot = os.path.join(base, 'prices'); ldir = os.path.join(base, 'ledger')
    mp = pytest.MonkeyPatch()
    mp.setattr(paths, 'MODELS', mdir); mp.setenv('HOI_MODELS', mdir); mp.setenv('HOI_PRICE_DIR', proot); mp.setenv('HOI_LEDGER_DIR', ldir)
    mp.delenv('HOI_NET_MAP', raising=False); mp.delenv('HOI_PRICE_FAMILY_KEY', raising=False); mp.setattr(paths, 'NET_MAP', {})
    mp.setattr(E, 'WALL_REPEATS', 1); mp.setattr(E, 'WALL_WARMUP', 0); mp.setattr(E, 'PRICES_REQUIRED', True)
    yield dict(base=base, models=mdir, prices=proot)
    mp.undo()


def test_campaign_arms_in_table_and_construct_under_g7(env):
    from HighOrderIntegration.integrators.sanaa import rhem3 as R3
    assert AT.RETRAINED_JOB_KEYS == ('base', 'N2loop_Drate_gate20') + NN2_ARMS
    assert AT.check_table() and AT.campaign_path(AT.MAIN_CAMPAIGN, None, AT.MODEL_NN2_RETRAINED)
    folders = [AT.folder(k) for k in AT.RETRAINED_JOB_KEYS]
    assert len(set(folders)) == 6 and all(AT.FOLDER_RE.match(f) for f in folders)
    for k in NN2_ARMS:
        a = AT.ARMS[k]; assert not a['in_job'] and a['title'] and a['label'] and a['hue'] and 'offline_sampled_design_' in a['folder']
        assert ('gate_q0p2' in a['folder']) == ('pass_gate=0.2' in a['spec']) and 'pass_stop=corrected_rate' in a['spec']
    assert k not in AT.job_keys()                       # the g6 lists are unchanged
    lines = []
    AG.check_arms(_spec(AT.RETRAINED_JOB_KEYS), R3.RULES_G7, echo=lines.append)
    eq = BurgersConduction1D(M=32)
    for k in AT.RETRAINED_JOB_KEYS:
        sch, o = E.parse_arms(_spec([k]))[k]; s = REGISTRY[sch](eq, backend=KrylovRational, **o); s.step  # noqa: B018
        if k.startswith('NN2'): assert s.rules_v == R3.RULES_G7


def _slope_tables(root, fam):
    P = LG.load_prices(fam, M, root)
    meas = [(int(k[len('axpy[n='):-1]), float(v)) for k, v in P.items() if k.startswith('axpy[n=')]
    a0 = sum(v - B_AXPY * n for n, v in meas) / len(meas)
    for m in SLOPE_MS:
        fp = os.path.join(root, 'csv', f'prices_{fam}_M{m}.csv')
        with open(fp, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['key', 'median_s']); w.writerow(['f', repr(float(P['f']))])
            for n in (m, m + 1): w.writerow([f'axpy[n={n}]', repr(a0 + B_AXPY * n)])


def _setting():
    for g in ('T1hiM',):
        for f, kw, _ in splits.settings(g):
            if f == FAM: return dict({k: v for k, v in kw.items() if k != 'M'}, M=M)
    return dict(M=M)


_ST = {}
def _priced(env):
    """base table measured, copied (the 'shared' table stays as it was), stage 0 on the COPY with the four NN2 arms"""
    if _ST: return _ST
    shared = env['prices']; cp = os.path.join(env['base'], 'prices_job_copy')
    prices.measure_prices(FAM, M, shared, state='u0', gmres_m_max=8, gmres_m_cap='auto', protocol=FAST); _slope_tables(shared, FAM)
    p_sh = BG.price_table_path(shared, FAM, M)
    with open(p_sh, 'rb') as fh: before = fh.read()
    shutil.copytree(shared, cp)
    kw = _setting(); spec = _spec(('base',) + NN2_ARMS)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(E, 'group_settings', lambda group, Mx, families=None, mode='ladder': [(FAM, dict(kw), (NT,))] if int(Mx) == M else [])
        mp.setattr(E, 'check_group_M', lambda group, Mx, allow256=False, what='evaluate': int(Mx))
        mp.setattr(prices, 'N_WARM', 0); mp.setattr(prices, 'N_TRIALS', 1); mp.setattr(prices, 'MIN_BATCH_S', 1e-5)
        old = os.environ.get('HOI_PRICE_DIR')
        try:
            try: rc = E.main(['prices', '--groups', 'T1hiM', '--M', str(M), '--price-dir', cp, '--arms', spec, '--families', FAM])
            except SystemExit as e: rc = e.code
        finally: os.environ['HOI_PRICE_DIR'] = old
    with open(p_sh, 'rb') as fh: after_shared = fh.read()
    with open(BG.price_table_path(cp, FAM, M), 'rb') as fh: after_copy = fh.read()
    runs = {}
    os.environ['HOI_PRICE_DIR'] = cp
    try:
        for k in NN2_ARMS:
            sch, o = E.parse_arms(_spec([k]))[k]
            row = E.timed_run(splits.make_equation(FAM, kw), sch, dict(o), 'ladder', NT, arm=k, vs_base=dict(is_base=True, u_base=None, state_path=None))
            with open(row['ledger_json']) as fh: runs[k] = (row, json.load(fh))
    finally: os.environ['HOI_PRICE_DIR'] = old
    _ST.update(rc=0 if rc is None else rc, before=before, after_shared=after_shared, after_copy=after_copy, copy=cp, runs=runs)
    return _ST


def test_stage0_appends_nn2_keys_to_the_copy_only(env):
    st = _priced(env)
    assert st['rc'] == 0
    assert st['after_shared'] == st['before']                             # the shared table is never written
    assert st['after_copy'].startswith(st['before'].rstrip(b'\r\n'))      # append-only on the copy
    have = set(LG.load_prices(FAM, M, st['copy']))
    for name in ('nn2_A_sampled_w4', 'nn2_B_sampled_w4'): assert f'nn[NN2:{name}]' in have
    assert 'feat[_nn2_ch]' in have


def test_nn2_rows_priced_arith_and_features_excluded(env):
    st = _priced(env); P = LG.load_prices(FAM, M, st['copy']); called = 0
    for k, (row, doc) in st['runs'].items():
        assert row['cost_convention'] == BG.COST_CONVENTION == 'nofeat_nobk_arith_v1' and np.isfinite(row['Cmeas']) and row['Cmeas'] > 0
        name = AT.ARMS[k]['spec'].split('pass_net=')[1].split(',')[0]; key = f'nn[NN2:{name}]'
        feat = doc['counts_by_component'].get('feat', {})
        n_nn = doc['totals_by_key'].get(key, 0)
        if n_nn == 0: continue
        called += 1
        assert feat.get('feat[_nn2_ch]', 0) > 0 and float(row['C_feat_excluded']) > 0          # booked, and excluded
        assert key in str(row['nn_arith_keys']).split()
        sp = BG.nn2_arith_specs(env['models'])[key]; b, _, _ = BG.axpy_slope(st['copy'], FAM)
        arith = n_nn * (sp['macs_per_point'] + sp['tanh_per_point']) * BG.state_length(
            {(c, kk): n for c, d in doc['counts_by_component'].items() for kk, n in d.items()}, M) * b / float(P['f'])
        assert np.isclose(float(row['C_nn_arith']), arith, rtol=1e-9)
        # Cmeas reproduced from the kept counts only (no 'feat' component, no bookkeeping), nets at the arithmetic price
        kept, excl, bk = LG.split_cost({(c, kk): n for c, d in doc['counts_by_component'].items() for kk, n in d.items()})
        assert not any(c == LG.FEAT_COMPONENT for (c, _) in kept)
        ov, _ = BG.nn_arith_overrides(kept, st['copy'], FAM, M); pz = dict(P, **ov)
        cm = sum(n * float(pz[kk]) for (_, kk), n in kept.items()) / float(P['f'])
        assert np.isclose(cm, float(row['Cmeas']), rtol=1e-9), (k, cm, row['Cmeas'])
    assert called >= 2, 'no NN2 arm called its net on the test setting: the pricing checks would be vacuous'


def test_trace_records_nn2_passes_and_keeps_the_run(env):
    from HighOrderIntegration.ml.validation import fullT as FT
    from HighOrderIntegration.benchmark import protocols as PR, step_profile as SP
    eq0 = BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5)
    for k in ('NN2A_Drate', 'NN2B_Drate'):
        sch, o = E.parse_arms(_spec([k]))[k]
        mk = lambda: REGISTRY[sch](BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5), backend=PR.BACKEND, **dict(o))
        s0 = mk(); u0 = s0.advance(eq0.u0(), eq0.T / 12, eq0.T, start='ramp')
        s = mk(); rec, on, off = FT.attach_v3_trace(s); on()
        try: u = s.advance(eq0.u0(), eq0.T / 12, eq0.T, start='ramp')
        finally: off()
        assert rec['passes'] and np.array_equal(u, u0) and SP.counter_values(s0.c) == SP.counter_values(s.c)
        assert s0.c.led.counts == s.c.led.counts
