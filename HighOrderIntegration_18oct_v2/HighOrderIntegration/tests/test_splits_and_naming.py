from HighOrderIntegration.ml.validation.leak_audit import audit
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.io.naming import run_label, parse_label
from HighOrderIntegration.equations import Heater1D
def test_no_leak(): assert audit(verbose=False) == []
def test_label_roundtrip():
    lab = run_label(Heater1D(M=256, kappa0=0.025), Nt=64); d = parse_label(lab)
    assert d['family'] == 'F1' and d['N'] == 256 and d['Nt'] == 64 and abs(d['t'] - 0.3) < 1e-12 and 'kappa0.025T3' in lab
def test_every_setting_constructs():
    for s in ('train', 'val', 'T0', 'T5', 'T6'):
        for f, kw, _ in splits.settings(s)[:20]: splits.make_equation(f, kw)
