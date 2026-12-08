"""benchmark/main_plots_v3_adjusted: the pass-net re-run deduction of the stop-on-corrected-rate arms (coordinator ruling 22 Oct).

C_adj = C_meas - C_start - C_refresh - n_refresh_net_rerun * pi_rerun / pi_f, pi_rerun = feat[pass builder] + nn[pass net] +
scale + 3 axpy + 3 norm (rhem3.py corrections(): net block + the secant recomputed after the refresh). Column missing: 0 unless
pass_stop = 'corrected_rate' (then FAILED). 0 < C_adj <= C_meas still enforced."""
import csv, hashlib, json, math
import pytest
from HighOrderIntegration.benchmark import main_plots_v3_adjusted as MPA, group as BG

N = 8
PRICE = {'f': 1.0, 'jv': 1.2, 'L_apply': 0.3, 'L_form[bw=1]': 2.0, 'gbtrf[bw=1,r]': 1.5, 'gbtrf[bw=1,c]': 2.5,
         'gbtrs[bw=1,r]': 0.4, 'gbtrs[bw=1,c]': 0.6, f'scale[n={N}]': 0.01, f'axpy[n={N}]': 0.02, f'caxpy[n={N}]': 0.03,
         f'norm[n={N}]': 0.015, 'feat[_pc_v3]': 0.7, 'nn[PassNet:aaaa]': 3.0, 'nn[EstNet:bbbb]': 5.0, 'feat[est_features]': 0.2}

def _setup(tmp_path, n_pass=40, n_est=10):
    p = tmp_path / 'prices_F1_M512.csv'
    with open(p, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['key', 'median_s']); [w.writerow([k, v]) for k, v in PRICE.items()]
    main = {'f': 300, 'jv': 300, 'L_apply': 900, 'L_form[bw=1]': 120, 'gbtrf[bw=1,r]': 60, 'gbtrf[bw=1,c]': 60,
            'gbtrs[bw=1,r]': 300, 'gbtrs[bw=1,c]': 300, f'scale[n={N}]': 2000, f'axpy[n={N}]': 5000, f'caxpy[n={N}]': 300,
            f'norm[n={N}]': 1500, 'feat[_pc_v3]': n_pass, 'nn[PassNet:aaaa]': n_pass, 'nn[EstNet:bbbb]': n_est, 'feat[est_features]': n_est}
    einv = {f'scale[n={N}]': 60 * 3}
    tot = dict(main); tot[f'scale[n={N}]'] += einv[f'scale[n={N}]']
    doc = dict(totals_by_key=tot, counts_by_component={'main': main, 'einv': einv}, price_table=str(p),
               price_table_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), cost_convention=BG.COST_CONVENTION)
    cmeas = sum(n * PRICE[k] for k, n in tot.items() if not k.startswith('feat[')) / PRICE['f']      # nofeat: feature keys not in Cmeas
    return doc, {'Cmeas': cmeas}

def test_rerun_counts_keys(tmp_path):
    doc, _ = _setup(tmp_path)
    assert MPA.rerun_counts(doc) == {'nn[PassNet:aaaa]': 1, f'scale[n={N}]': 1, f'axpy[n={N}]': 1}   # nobk: no secant / |corr|

def test_rerun_nn_key_ambiguous_fails(tmp_path):
    doc, _ = _setup(tmp_path, n_pass=10, n_est=10)      # estimator and pass net called equally often: not separable
    with pytest.raises(MPA.Bad, match='ambiguous'): MPA.rerun_counts(doc)

def test_deduce_subtracts_reruns_exactly(tmp_path):
    doc, cell = _setup(tmp_path)
    d0 = MPA.deduce(cell, doc, 512, 2, {}, n_rr=0); d3 = MPA.deduce(cell, doc, 512, 2, {}, n_rr=3)
    unit = (3.0 + 0.01 + 0.02) / PRICE['f']          # nofeat_v1: no feat key in the re-run
    assert d0['C_rerun'] == 0 and math.isclose(d3['C_rerun_unit'], unit, rel_tol=1e-12)
    assert math.isclose(d0['C_adj'] - d3['C_adj'], 3 * unit, rel_tol=1e-12)
    assert 0 < d3['C_adj'] <= cell['Cmeas']

def test_rerun_overdeduction_fails(tmp_path):
    doc, cell = _setup(tmp_path)
    with pytest.raises(MPA.Bad, match='<= 0'): MPA.deduce(cell, doc, 512, 0, {}, n_rr=10 ** 6)

def test_missing_column_rules():
    cr = {'arm_opts': json.dumps({'pass_net': 'n2_v3', 'pass_stop': 'corrected_rate'})}
    dc = {'arm_opts': json.dumps({'pass_net': 'n2_v3', 'pass_stop': 'drop_corr'})}
    assert MPA.n_rerun({}, {})[0] == 0 and MPA.n_rerun(dc, {})[0] == 0
    with pytest.raises(MPA.Bad, match='missing'): MPA.n_rerun(cr, {})
    assert MPA.n_rerun(dict(cr, n_refresh_net_rerun='4'), {})[0] == 4
    assert MPA.n_rerun(cr, {'n_refresh_net_rerun': 2})[0] == 2          # from the cell when the run row lacks it
    with pytest.raises(MPA.Bad, match='not a count'): MPA.n_rerun(dict(cr, n_refresh_net_rerun='1.5'), {})
