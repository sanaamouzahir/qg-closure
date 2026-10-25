"""tests/test_rejected_regime_investigation.py -- stage (c) of scripts/submit_nn2_g7_rerun_and_failure_investigation.sh (25 Oct 2026):
the arm strings under g6 / g7 (same 8 keys and specs as the unseen-equation lane, only rules_v appended), the 8 investigation cells
(all unseen-equation full-T cells, they resolve), the trace's new fb_reason field (record only: the traced run stays bit-identical),
and the reduction to tables on two real traces (one per rule set) of a short run."""
import csv, os
import numpy as np, pytest

from HighOrderIntegration.benchmark import generalisation as G, rejected_regime_investigation as RI
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.sanaa import rhem3 as R3
from HighOrderIntegration.ml.validation import fullT as FT
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
from HighOrderIntegration.benchmark import protocols as PR
from HighOrderIntegration.equations.burgers import BurgersConduction1D


def test_specs_only_append_rules_v():
    base = E.parse_arms(G.arm_specs())
    for rules in (R3.RULES_G6, R3.RULES_G7):
        arms = E.parse_arms(RI.arm_specs(rules))
        assert list(arms) == list(base) and len(arms) == 8
        for k, (sc, o) in arms.items():
            o2 = dict(o); assert o2.pop('rules_v') == rules and (sc, o2) == base[k]
    with pytest.raises(ValueError): RI.arm_specs('no_such_rules')


def test_cells_are_unseen_equation_cells_and_resolve():
    G.install()
    cs = FT._load_cells(RI.cells_path()); gen = FT._load_cells(os.path.join(os.path.dirname(RI.cells_path()), G.CELLS_FILE))
    have = {(c['group'], int(c['M']), int(c['Nt']), c['label']) for c in gen}
    assert len(cs) == 8 and all((c['group'], int(c['M']), int(c['Nt']), c['label']) in have for c in cs)
    assert not FT.cells_not_in_rows(cs, gen)
    for c in cs: FT._cell_setting(c)


def _trace(rules, key='N2loop_Drate_gate20'):
    sc, o = E.parse_arms(RI.arm_specs(rules))[key]
    mk = lambda: REGISTRY[sc](BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5), backend=PR.BACKEND, **dict(o))
    eq = BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5)
    s0 = mk(); u0 = s0.advance(eq.u0(), eq.T / 12, eq.T, start='ramp')
    s = mk(); rec, on, off = FT.attach_v3_trace(s); on()
    try: u = s.advance(eq.u0(), eq.T / 12, eq.T, start='ramp')
    finally: off()
    assert s.rules_v == rules and np.array_equal(u, u0) and s0.c.led.counts == s.c.led.counts
    assert rec['passes'] and all('fb_reason' in p for p in rec['passes'])
    return key, sc, o, rec


def test_trace_both_rules_and_summarize(tmp_path):
    traces = {}
    for rules in (R3.RULES_G6, R3.RULES_G7):
        key, sc, o, rec = _trace(rules); d = tmp_path / rules; (d / 'csv').mkdir(parents=True)
        tag = dict(cell='GX__test', arm=key); ids = ('step', 'attempt', 'k')
        pre = lambda x: {(k if (k in ids or k.startswith('trace_')) else 'trace_' + k): v for k, v in x.items()}
        FT._write_rows(str(d / 'csv' / 'runs.csv'), [dict(cell='GX__test', arm=key, nsteps=1, nsubfb=0, m_attempts_rejected=0, err=0.0, trace_same=True, fail='')])
        for n in ('passes', 'rates', 'steps'): FT._write_rows(str(d / 'csv' / f'{n}.csv'), [dict(tag, **pre(x)) for x in rec[n]])
        traces[rules] = str(d)
    out = tmp_path / 'tables'
    assert RI.summarize(traces, str(out)) == 0
    for f in ('per_pass_g6_20261023.csv', 'per_pass_g7_20261024.csv', 'attempts_g7_20261024.csv', 'cells_by_rule_set.csv', 'README.txt'): assert (out / f).is_file()
    with open(out / 'per_pass_g7_20261024.csv', newline='') as fh: rows = list(csv.DictReader(fh))
    assert rows and set(RI.PASS_COLS) <= set(rows[0]) and any(r['stopped'] == 'True' for r in rows)
    with open(out / 'cells_by_rule_set.csv', newline='') as fh: c = list(csv.DictReader(fh))
    assert len(c) == 1 and 'g6_20261023:nsubfb' in c[0] and 'g7_20261024:nsubfb' in c[0]
    assert RI.summarize({'g6_20261023': str(tmp_path / 'missing')}, str(out)) == 2
