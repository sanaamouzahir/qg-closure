"""paths.py — the only place that knows where data, models and results live. Root = HOI_ROOT env var, else the
repository root (the parent of this package). No other module may hard-code a path."""
import os
ROOT = os.environ.get('HOI_ROOT') or os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.environ.get('HOI_DATA') or os.path.join(ROOT, 'data'); MODELS = os.environ.get('HOI_MODELS') or os.path.join(PKG_ROOT, 'models'); RESULTS = os.environ.get('HOI_RESULTS') or os.path.join(ROOT, 'results')
def model_path(name): return os.path.join(MODELS, name, 'weights.pkl')
# Legacy splits (legacy_*) live under their OWN data root. They reuse train/val run labels on purpose (same physics, same
# role), so keeping them out of DATA keeps the strict on-disk leak audit meaningful. Override with HOI_DATA_LEGACY.
DATA_LEGACY = os.environ.get('HOI_DATA_LEGACY') or os.path.join(ROOT, 'data_legacy')
# Test groups (T0..T7, T0campaign, T3sweep, ...) live under DATA/test/<group>/ (ruling R2, 19 Oct): evaluation only.
# Training, validation, early stopping and model selection must never read there: the gate is
# ml.training.datasets.assert_role (raises TestDataAccess); the on-disk leak audit lists test/ as present and untouched.
TEST_SUBDIR = 'test'
def is_test_split(split): return len(split) > 1 and split[0] == 'T' and split[1].isdigit()
def test_root(): return os.path.join(DATA, TEST_SUBDIR)
def data_root(split):
    if split.startswith('legacy_'): return DATA_LEGACY
    return test_root() if is_test_split(split) else DATA
def under_test_root(path):
    """True if path is (inside) DATA/test, whatever the spelling (realpath, case-insensitive on Windows)"""
    a, b = os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(test_root()))
    return a == b or a.startswith(b + os.sep)
def data_dir(split, family=None):
    base = data_root(split)
    return os.path.join(base, split, family) if family else os.path.join(base, split)
def results_dir(group): return os.path.join(RESULTS, 'rows', group)
