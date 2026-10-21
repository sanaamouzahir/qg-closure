"""F4 (bistable Burgers) default end time T = 5 (Sanaa, 19 Oct): the simulations reach the saturated two-plateau regime and
the fronts. The training / validation DATA keep T = 2 (frozen 673d8444 deploy): splits pin it (DATA_T), labels unchanged;
the a-posteriori validation lane and the test groups / benchmark rows run F4 to T = 5; a T = 2 row or limit never mixes
with a T = 5 one."""
import os, json, pytest
from HighOrderIntegration import paths
from HighOrderIntegration.equations import BistableBurgers1D, Heater1D
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.io.naming import run_label, parse_label
from HighOrderIntegration.benchmark import cost, protocols

def test_f4_default_end_time_is_5():
    assert BistableBurgers1D().T == 5.0 and BistableBurgers1D(T=2.0).T == 2.0

@pytest.mark.parametrize('split', ['train', 'val'])
def test_training_and_validation_data_keep_t2(split):
    S = [(f, kw, l) for f, kw, l in splits.settings(split) if f == 'F4']; assert S
    for f, kw, lad in S:
        eq = splits.make_equation(f, kw); assert kw['T'] == 2.0 and eq.T == 2.0
        assert run_label(eq, Nt=lad[0]).endswith('_t2')                                  # the labels of the frozen data
        kw0 = {k: v for k, v in kw.items() if k != 'T'}                                   # the 673d8444 kwargs + the default T then (2)
        assert run_label(BistableBurgers1D(T=2.0, **kw0), Nt=lad[0]) == run_label(eq, Nt=lad[0])
    for f, kw, _ in splits.settings(split):
        if f != 'F4': assert 'T' not in kw                                                # no other family touched

def test_validation_simulations_run_f4_to_t5_and_nothing_else_changes():
    A, B = splits.settings('val'), splits.simulation_settings('val'); assert len(A) == len(B)
    for (fa, ka, la), (fb, kb, lb) in zip(A, B):
        assert fa == fb and la == lb
        if fa == 'F4': assert splits.make_equation(fb, kb).T == 5.0 and splits.make_equation(fa, ka).T == 2.0
        else: assert ka == kb

def test_test_groups_inherit_t5():
    T = splits.test_settings(); n = 0
    for g, S in T.items():
        for f, kw, _ in S:
            if f == 'F4': n += 1; assert splits.make_equation(f, kw).T == 5.0, g
    assert n == 9                                                                         # T1 (2 settings), T2 (1), T7 (3: M 128, 512, 1024 - T7 extended to M = 1024, R13), T1hiM (3: M 512, 1024, 2048; v3 r2)

def test_t2_and_t5_rows_never_share_a_label_or_a_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'RESULTS', str(tmp_path))
    kw = dict(M=32, r=3.0, a=1.45, eps=0.07, kappa0=0.07, n_exp=1.0)
    e2, e5 = BistableBurgers1D(T=2.0, **kw), BistableBurgers1D(**kw)
    assert run_label(e2, Nt=16) != run_label(e5, Nt=16)                                   # row files differ (T in the label)
    from HighOrderIntegration.benchmark.compare import by_setting
    rows = [dict(label=run_label(e, Nt=16), M=32, T=e.T, scheme='ARK3', stable=True, err=1e-3, dt=e.T / 16) for e in (e2, e5)]
    assert len(by_setting(rows)) == 2                                                     # tables keep them apart
    protocols.save_limit(dict(scheme='ARK3', dt_max=0.1, capped=False), e2, 'ARK3', 'g')    # a limit bisected at T = 2 ...
    with pytest.raises(ValueError, match='stale|T = 2'): cost.dt_max('g', [rows[1]], 'ARK3')   # ... is refused for the T = 5 rows
    assert cost.dt_max('g', [rows[0]], 'ARK3')[0] == 0.1                                  # and still read for its own T
