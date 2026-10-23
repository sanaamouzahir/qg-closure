"""cost convention group.COST_CONVENTION (nofeat_nobk_arith_v1) end to end on REAL toy rows of the frozen rhem3 (bookkeeping tags
in the scheme), every arm type of the NN2-only job (base, est, NE, NEloop, N2, N2loop, NEdrop, NE corrected_rate): the row is
priced by group.ledger_cost_fields (the pipeline's code) on a synthetic price table, then main_plots_v3_adjusted reads it back:
C_start (row == ledger component), n_refresh (ledger identity == nLrefresh cross-check), n_rerun, n_diag inference, the rerun
multiset, 0 < C_adj <= Cmeas, Cmeas = (all charges) - bk - feat with the arithmetic nn price, exactly."""
import csv, json, math, os, zlib
import numpy as np, pytest

torch = pytest.importorskip('torch')

from HighOrderIntegration import paths
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.benchmark import protocols as PR, group as BG, ledger as LG, main_plots_v3_adjusted as MPA
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E, features as F, models as Mo

FAM, M, NT = 'F3', 24, 32
ARMS = E.parse_arms(';'.join(['base=rHEM3-base', 'est=rHEM3-est:est_model=n3_v3,E1=0.1', 'NE=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1',
                              'NEloop=rHEM3-est:pass_net=n2_v3_loop1,est_model=n3_v3,E1=0.1', E.NN2_ONLY_ARMS,
                              'NEdrop=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1,pass_stop=drop_corr',
                              'NEcrate=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1,pass_stop=corrected_rate']))

@pytest.fixture(scope='module')
def models(tmp_path_factory):
    root = str(tmp_path_factory.mktemp('ccmodels')); old = paths.MODELS; paths.MODELS = root
    try:
        torch.manual_seed(0)
        n3 = Mo.build('N3', cin=9)
        with torch.no_grad():
            for p in n3.parameters(): p.mul_(0.1)
        Mo.save_net('n3_v3', n3, dict(kind='N3', arch='mlp', cin=9, cout=1, features_version=F.FEATURES_VERSION['N3'], mu=[0.0] * 9, sd=[1.0] * 9,
                                      macs=n3.macs(), target='log10(e_sharp/e_bound)'))
        consts = [[-1.76, 3.49, -10.67, -1.69], [0.54, 0.94, 3.89, 0.94]]
        for nm, scale in (('n2_v3', 0.05), ('n2_v3_loop1', 0.02)):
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

def _eq():
    for g in ('T1hiM', 'T5hiM'):
        for f, kw, _ in splits.settings(g):
            if f == FAM: return splits.make_equation(f, dict({k: v for k, v in kw.items() if k != 'M'}, M=M))
    return splits.make_equation(FAM, dict(M=M))

def _price(key):
    """a deterministic positive synthetic price per key (s); axpy[n] = 1e-6 + 4.5e-10 n (the slope the arithmetic nn price reads)"""
    if key.startswith('axpy[n='): return 1e-6 + 4.5e-10 * int(key[len('axpy[n='):-1])
    if key == 'f': return 1e-4
    return 1e-6 * (1 + (zlib.crc32(key.encode()) % 997) / 97.0)

def _tables(root, keys):
    os.makedirs(os.path.join(root, 'csv'), exist_ok=True)
    for m in (M, 2 * M, 4 * M):
        ks = (set(keys) if m == M else set()) | {f'axpy[n={m}]', f'axpy[n={m + 1}]', 'f'}     # the run's keys only in its own table (axpy_slope refuses foreign-n axpy rows)
        with open(os.path.join(root, 'csv', f'prices_{FAM}_M{m}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['key', 'median_s'])
            for k in sorted(ks): w.writerow([k, repr(_price(k))])

def _run(arm):
    scheme, o = ARMS[arm]; eq = _eq(); s = REGISTRY[scheme](eq, backend=PR.BACKEND, **dict(o))
    pr = E._attach_trace(s)
    u = s.advance(eq.u0(), eq.T / NT, eq.T, start=PR.START)
    assert u is not None and np.all(np.isfinite(u)), arm
    return eq, s, pr

@pytest.mark.parametrize('arm', sorted(ARMS))
def test_real_toy_row_end_to_end(models, arm, tmp_path):
    eq, s, pr = _run(arm); led = s.c.led
    comps = {c for c, _ in led.counts}
    assert 'bk' in comps, f'{arm}: no bookkeeping tags in the ledger (rhem3 not tagged?)'
    pd = str(tmp_path / 'prices'); _tables(pd, led.totals_by_key())
    out = BG.ledger_cost_fields(led, FAM, M, 1.0, f'{arm}__toy', str(tmp_path / 'side'), price_dir=pd)
    assert out['cost_convention'] == BG.COST_CONVENTION == 'nofeat_nobk_arith_v1'
    # Cmeas = all charges - bk - feat, with the nn ConvNet key at its arithmetic price
    prices = LG.load_prices(FAM, M, pd); pa = dict(prices)
    ckeys = sorted({k for k in led.totals_by_key() if k.startswith('nn[ConvNet')})
    if ckeys:
        assert ckeys == ['nn[ConvNet:aec3644f]']
        b, _, _ = BG.axpy_slope(pd, FAM); assert math.isclose(b, 4.5e-10, rel_tol=1e-9)
        n = BG.state_length(led.counts, M); pa[ckeys[0]] = (72 + 4) * n * b
    pf = prices['f']
    full = sum(v * pa[k] for (c, k), v in led.counts.items()) / pf
    bk = sum(v * pa[k] for (c, k), v in led.counts.items() if c == 'bk') / pf
    ft = sum(v * prices[k] for (c, k), v in led.counts.items() if c != 'bk' and LG.is_feat_charge(c, k)) / pf
    assert math.isclose(out['Cmeas'], full - bk - ft, rel_tol=1e-12), arm
    assert math.isclose(out['C_bookkeeping_excluded'], bk, rel_tol=1e-12) and math.isclose(out['C_feat_excluded'], ft, rel_tol=1e-12)
    assert bk > 0 and (ft > 0) == ('pass_net' in ARMS[arm][1] or 'est_model' in ARMS[arm][1])
    # the bookkeeping split by kind sums to the total; every arm has the step-3 estimate and tests; the secant only with pass rules
    parts = {kd: out[f'C_bk_{kd}'] for kd in LG.BK_KINDS}
    assert math.isclose(sum(parts.values()), bk, rel_tol=1e-12), (arm, parts, bk)
    assert parts['tests'] > 0 and (parts['secant'] > 0) == ('pass_net' in ARMS[arm][1])
    assert (parts['est'] > 0) == ('est_model' not in ARMS[arm][1] or parts['est'] > 0)       # est arms: the NN3 branch is untagged
    sk = {(f, l): k for (f, l), k in LG._SITE_KIND.items() if f.endswith('rhem3.py')}
    assert set(sk.values()) <= set(LG.BK_KINDS)
    # main_plots_v3_adjusted on this row
    doc = json.load(open(out['ledger_json'])); c = s.c
    row = {k: str(getattr(c, k)) for k in ('nsteps', 'nnewton', 'nLrefresh', 'nrampsteps', 'nsubfb', 'n_refresh_net_rerun')}
    row['nnewton_start'] = str(pr['nn0'] or 0); row['C_start'] = repr(out['C_start'])
    row['arm_opts'] = json.dumps(ARMS[arm][1])
    nref, src, alt = MPA.n_refresh(row, doc)
    if c.nsubfb == 0: assert nref == alt, (arm, nref, alt, src)
    nrr, _ = MPA.n_rerun(row, {})
    d = MPA.deduce({'Cmeas': repr(out['Cmeas'])}, doc, M, nref, {}, row, nrr)
    assert math.isclose(d['C_start_component'], out['C_start'], rel_tol=1e-12, abs_tol=1e-15), (arm, d['C_start_component'], out['C_start'])
    assert d['n_diag'] == 3, (arm, d['n_diag'])
    assert 0 < d['C_adj'] <= out['Cmeas']
    assert math.isclose(d['Cmeas_ledger'], out['Cmeas'], rel_tol=1e-12) and math.isclose(d['C_bookkeeping_excluded'], bk, rel_tol=1e-12)
    if nrr: assert 'feat[' not in d['rerun_keys'] and 'norm[' not in d['rerun_keys']
    print(f"\n{arm}: Cmeas {out['Cmeas']:.4g} bk {bk:.4g} feat {ft:.4g} C_start {d['C_start']:.4g} n_refresh {nref} (check {alt}) "
          f"n_rerun {nrr} n_diag {d['n_diag']} C_adj {d['C_adj']:.4g} nsubfb {c.nsubfb}")
