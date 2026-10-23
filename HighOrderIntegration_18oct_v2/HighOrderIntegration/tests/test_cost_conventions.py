"""cost convention nofeat_arith_v1 (Sanaa rulings 22 Oct): no feature-build cost (component 'feat' + feat[...] keys) in any cost;
the v3 N_2 forward nn[ConvNet:...] priced at pure arithmetic cost (MAC/pt + tanh/pt) x n x b_axpy, b_axpy = LSQ slope of the
family's axpy[n] rows; the timed price only in C_nn_timed. Checked on group.ledger_cost_fields and main_plots_v3_adjusted.deduce."""
import csv, json, math, os
import pytest
from HighOrderIntegration.benchmark import group as BG, ledger as LG, main_plots_v3_adjusted as MPA

B = 0.44e-9; A = 1.0e-6                          # synthetic axpy price a + b n (s)
TIMED_NN = 2.0e-4
MS = (256, 512, 1024, 2048)

def _tables(root, M_row):
    for M in MS:
        P = {'f': 1.0e-4, 'jv': 1.2e-4, 'kappa': 5e-6, 'L_apply': 3e-5, 'L_form[bw=1]': 2e-4, 'gbtrf[bw=1,r]': 1.5e-4, 'gbtrf[bw=1,c]': 2.5e-4,
             'gbtrs[bw=1,r]': 4e-5, 'gbtrs[bw=1,c]': 6e-5, 'nn[MLP:x]': 5e-5, 'feat[_pc_v3]': 3e-3, 'feat[_ef_v3]': 7e-3}
        for n in (M, M + 1):
            P[f'axpy[n={n}]'] = A + B * n; P[f'scale[n={n}]'] = 1.3e-6; P[f'norm[n={n}]'] = 1.7e-6; P[f'caxpy[n={n}]'] = 4e-6
            P[f'fft[n={n}]'] = 2e-5; P[f'rfft[n={n}]'] = 1.4e-5; P[f'vop[n={n}]'] = 8e-7
        os.makedirs(os.path.join(root, 'csv'), exist_ok=True)
        with open(os.path.join(root, 'csv', f'prices_F1_M{M}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['key', 'median_s'])
            for k, v in P.items(): w.writerow([k, repr(v)])
    return None

@pytest.fixture
def env(tmp_path, monkeypatch):
    pd = str(tmp_path / 'prices'); _tables(pd, 512)
    md = tmp_path / 'models'
    for name in ('n2_v3', 'n2_v3_loop1'):
        (md / name).mkdir(parents=True)
        (md / name / 'manifest.json').write_text(json.dumps(dict(kind='N2', arch='dil2t', cin=9, cout=1, macs_per_point=72)))
    from HighOrderIntegration import paths
    monkeypatch.setattr(paths, 'MODELS', str(md)); BG._ARITH_SPECS.clear()
    key = next(iter(BG.nn_arith_specs(str(md))))
    # the timed nn price in the tables (the old one)
    for M in MS:
        p = os.path.join(pd, 'csv', f'prices_F1_M{M}.csv')
        with open(p, 'a', newline='') as fh: csv.writer(fh).writerow([key, repr(TIMED_NN)])
    return pd, str(md), key, tmp_path

def _counts(M, key=None, feat=True):
    n = M
    c = {('main', 'f'): 300, ('pass', 'jv'): 300, ('pass', 'L_apply'): 900, ('main', 'L_form[bw=1]'): 120, ('einv', 'gbtrf[bw=1,r]'): 60,
         ('einv', 'gbtrf[bw=1,c]'): 60, ('pass', 'gbtrs[bw=1,r]'): 300, ('pass', 'gbtrs[bw=1,c]'): 300, ('main', f'scale[n={n}]'): 2000,
         ('main', f'axpy[n={n}]'): 5000, ('pass', f'caxpy[n={n}]'): 300, ('newton', f'norm[n={n}]'): 1500, ('einv', f'scale[n={n}]'): 180,
         ('start', 'f'): 20, ('start', f'axpy[n={n}]'): 40}
    if key: c[('main', key)] = 40; c[('main', f'scale[n={n}]')] += 40
    if feat:
        c.update({('feat', 'feat[_pc_v3]'): 40, ('feat', 'kappa'): 40, ('feat', f'vop[n={n}]'): 800, ('feat', f'axpy[n={n}]'): 80,
                  ('feat', f'scale[n={n}]'): 160, ('feat', f'fft[n={n}]'): 2})
    return c

def test_arith_price_hand_computed(env):
    pd, md, key, _ = env
    sp = BG.nn_arith_specs(md)[key]
    assert sp['macs_per_point'] == 9 * 2 * 3 + 2 * 2 * 3 + 2 * 1 * 3 == 72 and sp['tanh_per_point'] == 4
    b, a, _ = BG.axpy_slope(pd, 'F1'); assert math.isclose(b, B, rel_tol=1e-9) and math.isclose(a, A, rel_tol=1e-6)
    for M, us in ((256, 76 * 256 * B * 1e6), (2048, 76 * 2048 * B * 1e6)):
        ov, prov = BG.nn_arith_overrides(_counts(M, key), pd, 'F1', M, md)
        assert math.isclose(ov[key] * 1e6, us, rel_tol=1e-9)
    assert 8.0 < 76 * 256 * B * 1e6 < 9.0 and 67 < 76 * 2048 * B * 1e6 < 69          # about 8 and 68 us

def test_manifest_mac_mismatch_and_missing_fail(env, tmp_path):
    pd, md, key, _ = env
    bad = tmp_path / 'bad'; (bad / 'n2_v3').mkdir(parents=True)
    (bad / 'n2_v3' / 'manifest.json').write_text(json.dumps(dict(kind='N2', arch='dil2t', cin=9, cout=1, macs_per_point=70)))
    BG._ARITH_SPECS.clear()
    with pytest.raises(BG.PricingError, match='macs_per_point'): BG.nn_arith_specs(str(bad))
    BG._ARITH_SPECS.clear()
    with pytest.raises(BG.PricingError, match='no v3 N_2 manifest'): BG.nn_arith_overrides(_counts(512, key), pd, 'F1', 512, str(tmp_path / 'none'))

def _old_cmeas(counts, prices):
    return LG.price_run(counts, prices)['Cmeas']

def test_ledger_cost_fields_nn_arm_and_base(env):
    pd, md, key, tmp = env; M = 512
    prices = LG.load_prices('F1', M, pd); pf = prices['f']
    # NN2 arm: Cmeas = old - feature builds - timed nn + arithmetic nn, exactly
    c = _counts(M, key); out = BG.ledger_cost_fields(c, 'F1', M, None, 'nn_arm', str(tmp / 'side'), price_dir=pd)
    feat = sum(n * prices[k] for (comp, k), n in c.items() if comp == 'feat') / pf
    arith = 76 * M * B; nnc = c[('main', key)]
    exp = _old_cmeas(c, prices) - feat - nnc * TIMED_NN / pf + nnc * arith / pf
    assert math.isclose(out['Cmeas'], exp, rel_tol=1e-12)
    assert math.isclose(out['C_feat_excluded'], feat, rel_tol=1e-12) and out['C_feat'] == 0.0
    assert math.isclose(out['C_nn_timed'], nnc * TIMED_NN / pf, rel_tol=1e-12) and math.isclose(out['C_nn_arith'], nnc * arith / pf, rel_tol=1e-12)
    assert out['cost_convention'] == BG.COST_CONVENTION == 'nofeat_nobk_arith_v1' and out['nn_arith_keys'] == key
    doc = json.load(open(out['ledger_json']))
    assert doc['cost_convention'] == BG.COST_CONVENTION and math.isclose(doc['price_overrides'][key], arith, rel_tol=1e-12)
    assert doc['counts_by_component']['feat']['feat[_pc_v3]'] == 40               # counts kept complete in the sidecar
    # base row: no feature, no nn -> Cmeas unchanged
    cb = _counts(M, None, feat=False); ob = BG.ledger_cost_fields(cb, 'F1', M, None, 'base', str(tmp / 'side'), price_dir=pd)
    assert ob['Cmeas'] == _old_cmeas(cb, prices) and ob['C_feat_excluded'] == 0.0 and ob['C_nn_timed'] == 0.0

def test_deduce_consistent_under_convention(env):
    pd, md, key, tmp = env; M = 512
    c = _counts(M, key); out = BG.ledger_cost_fields(c, 'F1', M, None, 'nn_arm', str(tmp / 'side'), price_dir=pd)
    doc = json.load(open(out['ledger_json'])); cell = {'Cmeas': out['Cmeas']}
    d = MPA.deduce(cell, doc, M, 2, {}, n_rr=0)
    assert math.isclose(d['Cmeas_ledger'], out['Cmeas'], rel_tol=1e-12) and 0 < d['C_adj'] <= out['Cmeas']
    # an OLD row (no convention: no bookkeeping tags) cannot be re-costed -> Bad, never a mixed-convention C_adj
    prices = LG.load_prices('F1', M, pd)
    old = dict(doc); old.pop('cost_convention'); old.pop('price_overrides')
    with pytest.raises(MPA.Bad, match='cannot be re-costed'): MPA.deduce({'Cmeas': _old_cmeas(c, prices)}, old, M, 2, {}, n_rr=0)
    # a cell whose Cmeas does not match its convention fails loudly
    with pytest.raises(MPA.Bad, match='ledger Cmeas'): MPA.deduce({'Cmeas': _old_cmeas(c, prices)}, doc, M, 2, {}, n_rr=0)

def test_bookkeeping_context_books_bk_whatever_is_open():
    L = LG.Ledger()
    with L.component('newton'):
        with L.bookkeeping():
            L.charge('norm[n=8]')
            with L.component('einv'): L.charge('gbtrs[bw=1,r]')
            with L.component('feat'): L.charge('vop[n=8]')
        L.charge('norm[n=8]')
    assert L.counts == {('bk', 'norm[n=8]'): 1, ('bk', 'gbtrs[bw=1,r]'): 1, ('bk', 'vop[n=8]'): 1, ('newton', 'norm[n=8]'): 1}
    with LG.activate(L):
        with LG.bookkeeping(): LG.charge('f')
    assert L.counts[('bk', 'f')] == 1
    with LG.bookkeeping(): pass                                         # no active ledger: a no-op

def test_cmeas_is_old_minus_bk_and_feat_exactly(env):
    pd, md, key, tmp = env; M = 512
    prices = LG.load_prices('F1', M, pd); pf = prices['f']
    c = _counts(M, key); c.update({('bk', f'norm[n={M}]'): 700, ('bk', f'axpy[n={M}]'): 90, ('bk', 'gbtrs[bw=1,r]'): 24, ('bk', f'scale[n={M}]'): 24})
    out = BG.ledger_cost_fields(c, 'F1', M, None, 'nn_arm', str(tmp / 'side'), price_dir=pd)
    pa = dict(prices); pa[key] = 76 * M * B
    full = sum(n * pa[k] for (_, k), n in c.items()) / pf
    bk = sum(n * pa[k] for (comp, k), n in c.items() if comp == 'bk') / pf
    feat = sum(n * prices[k] for (comp, k), n in c.items() if comp == 'feat') / pf
    assert math.isclose(out['Cmeas'], full - bk - feat, rel_tol=1e-12)
    assert math.isclose(out['C_bookkeeping_excluded'], bk, rel_tol=1e-12) and math.isclose(out['C_feat_excluded'], feat, rel_tol=1e-12)
    assert all(out.get(f'C_{x}', 0.0) == 0.0 for x in ('bk', 'feat'))
    doc = json.load(open(out['ledger_json'])); d = MPA.deduce({'Cmeas': out['Cmeas']}, doc, M, 2, {}, n_rr=1)
    assert math.isclose(d['C_bookkeeping_excluded'], bk, rel_tol=1e-12) and 0 < d['C_adj'] <= out['Cmeas']

def test_tags_are_counting_only_on_a_real_run(monkeypatch):
    """rHEM3-base, tiny F1: the tagged run books bookkeeping under 'bk'; with the context disabled (charges stay in their
    components) the final state is bit-identical and the per-key totals are equal: the tags move counts, nothing else"""
    import numpy as np
    from HighOrderIntegration.benchmark import protocols
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.ml.training.splits import make_equation
    def run():
        p = make_equation('F1', dict(M=32, S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=3.0))
        s = REGISTRY['rHEM3-base'](p, backend=protocols.BACKEND, picard_rate=0.01)
        u = s.advance(p.u0(), p.T / 24, p.T, start='ramp'); return u, s.c.led
    u1, l1 = run()
    import contextlib
    monkeypatch.setattr(LG.Ledger, 'bookkeeping', lambda self, kind='tests': contextlib.nullcontext(self))
    u2, l2 = run()
    assert u1 is not None and np.array_equal(u1, u2)
    assert l1.totals_by_key() == l2.totals_by_key()
    assert sum(n for (comp, _), n in l1.counts.items() if comp == 'bk') > 0 and not any(comp == 'bk' for comp, _ in l2.counts)
    # Cmeas of the tagged run = the untagged one minus exactly the bk part (any price table: here 1 per key, f = 1)
    pr = {k: 1.0 for k in l1.totals_by_key()}; pr['f'] = 1.0
    k1, _, b1 = LG.split_cost(l1.counts)
    assert LG.price_run(k1, pr)['Cmeas'] == LG.price_run(l2.counts, pr)['Cmeas'] - sum(b1.values())

def test_every_rhem3_tag_site_has_its_kind():
    """static: every _B / _bk site of the frozen rhem3 resolves to the kind of the classification table (est 3 sites:
    first-step estimate, alpha, exact estimate; secant 3: gate, pass rules, after a refresh; guess 1; the rest tests)"""
    import types
    from HighOrderIntegration.integrators.sanaa import rhem3
    path = rhem3.__file__; src = open(path, encoding='utf-8').read().split('\n')
    kinds = {}
    for i, line in enumerate(src, 1):
        t = line.strip()
        if t.startswith('def _B(') or t.startswith('def _bk(') or t.startswith('#'): continue
        if '_B(' in line or 'with _bk()' in line:
            fr = types.SimpleNamespace(f_code=types.SimpleNamespace(co_filename=path), f_lineno=i)
            kinds[i] = LG._site_kind(fr)
    by = {}
    for i, k in kinds.items(): by.setdefault(k, []).append(i)
    assert len(by.get('est', [])) == 3 and len(by.get('secant', [])) == 3 and len(by.get('guess', [])) == 1, by
    assert all('_guess(' in src[i] + src[i + 1] for i in by['guess'])
    assert all("_B('axpy', u.size, 2); _B('norm', u.size, 2)" in src[i - 1] for i in by['secant'])
