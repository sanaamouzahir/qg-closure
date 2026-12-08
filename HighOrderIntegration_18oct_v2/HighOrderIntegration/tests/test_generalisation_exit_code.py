"""job 1903872 (24 Oct): every full-T stage (generalisation evaluate ladder) died AFTER writing its rows with
TypeError int() ... not 'list' -- evaluate.main returns the ladder's rows list and generalisation.main did int(r or 0).
This runs the failing path generalisation.main(['evaluate', 'ladder', ...]) -- argument parsing, install(), the group / M gate,
--cells resolution through evaluate.cells_for -- on all 70 cells of the real cells file, the 10 (group, M) stages exactly as the
job script calls them; only evaluate.ladder (the time integration) is replaced by a stub returning a rows list. No integration."""
import os
import pytest

CELLS_REL = 'HighOrderIntegration/benchmark/generalisation_cells_20261023.json'


def _root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_exit_code_contract():
    from HighOrderIntegration.benchmark.generalisation import exit_code
    assert exit_code(None) == 0 and exit_code(0) == 0 and exit_code(3) == 3
    assert exit_code([{'arm': 'base'}]) == 0 and exit_code([]) == 0 and exit_code({'t': 1}) == 0


def test_ladder_stage_path_on_all_70_cells(tmp_path, monkeypatch):
    from HighOrderIntegration.benchmark import generalisation as G
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    for k in ('HOI_PRICE_DIR', 'HOI_REF_NOBUILD', E.NOREF_CAP_ENV, E.REF256_ENV): monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(E, 'CELLS', None); monkeypatch.setattr(E, 'REF_BUILD', False)
    monkeypatch.chdir(_root())
    seen = []

    def stub_ladder(out, arms, M, families=None, verbose=True, workers=1, group='val'):
        cf = E.cells_for(E.CELLS, group, M, families, 'ladder')          # the real --cells resolution of _campaign
        keys = list(E.parse_arms(arms))
        rows = [dict(arm=k, group=group, M=M, Nt=nt, family=f) for (f, _), nts in cf.items() for nt in nts for k in keys]
        seen.append((group, M, sum(len(v) for v in cf.values()))); return rows

    monkeypatch.setattr(E, 'ladder', stub_ladder)
    arms = G.arm_specs(); assert len(E.parse_arms(arms)) == 8
    stages = [(lo, 256) for _, lo, _ in G.groups()] + [(hi, 1024) for _, _, hi in G.groups()]
    assert len(stages) == 10
    for g, m in stages:
        argv = ['evaluate', 'ladder', str(tmp_path / f'rows_{g}_M{m}.csv'), '--M', str(m), '--group', g, '--arms', arms,
                '--workers', '1', '--cells', CELLS_REL, '--price-dir', str(tmp_path / 'prices')]
        if m == 256: argv.append('--allow-resolution-check-256')
        assert G.main(argv) == 0, (g, m)
    assert sum(n for _, _, n in seen) == 70, seen
    assert all(n > 0 for _, _, n in seen), seen


def test_check_cells_through_generalisation(monkeypatch):
    from HighOrderIntegration.benchmark import generalisation as G
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    for k in ('HOI_REF_NOBUILD', E.NOREF_CAP_ENV, E.REF256_ENV): monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(E, 'CELLS', None); monkeypatch.setattr(E, 'REF_BUILD', False)
    monkeypatch.chdir(_root())
    hi = ','.join(hi for _, _, hi in G.groups())
    assert G.main(['evaluate', 'check-cells', '--cells', CELLS_REL, '--groups', hi, '--M', '1024',
                   '--allow-resolution-check-256']) == 0
