"""evaluate --cells (22 Oct, the reduced full-T stage of scripts/submit_nn2only_trace.sh): a cell list restricts a ladder campaign
to exactly the listed (setting, N_t) rungs through the SAME unit path as the group run (same unit arguments apart from the rung
list and the floor stop, hence the same rows / ledger / cost columns); a label that does not resolve, or a cell outside the run
plan, is refused. No integration is run here: the units are captured (the row path itself is the group run's, untouched)."""
import json, os
import pytest
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
from HighOrderIntegration.io.naming import run_label
from HighOrderIntegration.ml.training import splits

G, M = 'T1hiM', 512

def _two_cells():
    """two real cells of (T1hiM, 512): the first two settings of the group at their first two campaign rungs"""
    sts = E.group_settings(G, M)[:2]; lad = E.campaign_items(G, sts[0][2])[0]
    return [dict(group=G, M=M, Nt=int(lad[i]), label=run_label(splits.make_equation(f, kw), Nt=int(lad[i])), why='toy')
            for i, (f, kw, _) in enumerate(sts)]

def _capture(monkeypatch, tmp_path, cells_path):
    units = []
    monkeypatch.setattr(E, 'cost_setup', lambda out, needs, price_dir=None: None)
    monkeypatch.setattr(E, '_unit', lambda *u, **k: units.append((u, k)) or [])
    monkeypatch.setattr(E, 'read_rows', lambda out: [])
    monkeypatch.setattr(E, 'CELLS', cells_path)
    E.ladder(str(tmp_path / f'rows_{len(os.listdir(tmp_path))}.csv'), 'base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3', M, verbose=False, group=G)
    return units

def test_cells_restrict_units(monkeypatch, tmp_path):
    cells = _two_cells(); p = tmp_path / 'cells.json'; p.write_text(json.dumps(cells))
    full = _capture(monkeypatch, tmp_path, None); red = _capture(monkeypatch, tmp_path, str(p))
    assert len(red) == 2 * len(cells)                                                   # 2 arms x 2 cells
    fk = {(u[1], u[4], json.dumps(u[5], sort_keys=True)): (u, k) for u, k in full}
    for u, k in red:
        g, gk = fk[(u[1], u[4], json.dumps(u[5], sort_keys=True))]
        c = next(c for c in cells if run_label(splits.make_equation(u[4], u[5]), Nt=c['Nt']) == c['label'])
        assert u[6] == (c['Nt'],) and k['floor'] is None                               # the listed rung only, no floor stop
        assert u[:6] == g[:6] and u[7:] == g[7:], 'a --cells unit differs from the group unit beyond its rungs'
        assert {x: k[x] for x in ('group', 'lad', 'vsb')} == {x: gk[x] for x in ('group', 'lad', 'vsb')}       # (sink: each run's own CSV)

def test_cells_bad_label_refused(tmp_path):
    cells = _two_cells(); cells[1] = dict(cells[1], label=cells[1]['label'] + 'X'); p = tmp_path / 'c.json'; p.write_text(json.dumps(cells))
    with pytest.raises(SystemExit, match='do not resolve'): E.cells_for(str(p), G, M)

def test_cells_check_plan(tmp_path):
    cells = _two_cells(); p = tmp_path / 'c.json'; p.write_text(json.dumps(cells))
    assert E.check_cells(str(p), [(G, M)]) == 2
    with pytest.raises(SystemExit, match='outside the run plan'): E.check_cells(str(p), [('T5hiM', M)])
    with pytest.raises(SystemExit, match='resolved'): (p.write_text(json.dumps(cells + cells[:1])), E.check_cells(str(p), [(G, M)]))
