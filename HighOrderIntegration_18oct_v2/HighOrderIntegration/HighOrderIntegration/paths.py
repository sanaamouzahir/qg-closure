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
def data_root(split): return DATA_LEGACY if split.startswith('legacy_') else DATA
def data_dir(split, family=None):
    base = data_root(split)
    return os.path.join(base, split, family) if family else os.path.join(base, split)
def results_dir(group): return os.path.join(RESULTS, 'rows', group)
