"""paths.py — the only place that knows where data, models and results live. Root = HOI_ROOT env var, else the
repository root (the parent of this package). No other module may hard-code a path."""
import os
ROOT = os.environ.get('HOI_ROOT') or os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.environ.get('HOI_DATA') or os.path.join(ROOT, 'data'); MODELS = os.environ.get('HOI_MODELS') or os.path.join(PKG_ROOT, 'models'); RESULTS = os.environ.get('HOI_RESULTS') or os.path.join(ROOT, 'results')
# HOI_NET_MAP (19 Oct night, R18/R19): 'estimator3=estimator3_v2,predictor3_small_h3=predictor3_v2' points the five SANAA arms
# (registry: est_model estimator3, pred_model small_h3) at the v2 nets without new registry keys; unset = no change.
NET_MAP = dict(kv.split('=', 1) for kv in os.environ.get('HOI_NET_MAP', '').split(',') if '=' in kv)
def model_path(name): return os.path.join(MODELS, NET_MAP.get(name, name), 'weights.pkl')
# Legacy splits (legacy_*) live under their OWN data root. They reuse train/val run labels on purpose (same physics, same
# role), so keeping them out of DATA keeps the strict on-disk leak audit meaningful. Override with HOI_DATA_LEGACY.
DATA_LEGACY = os.environ.get('HOI_DATA_LEGACY') or os.path.join(ROOT, 'data_legacy')
# ML-1e tight predictor targets (19 Oct): a separate root mirroring the splits, DATA_TIGHT/<split>/<family>/<run_label>/
# (u1_tight.npz + meta_tight.json, ml/training/tight_targets.py); the records under DATA are never written. HOI_DATA_TIGHT overrides.
DATA_TIGHT = os.environ.get('HOI_DATA_TIGHT') or os.path.join(ROOT, 'data_tight')
def tight_dir(split, family=None): return os.path.join(DATA_TIGHT, split, family) if family else os.path.join(DATA_TIGHT, split)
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
# ---- results layout (R7, Sanaa 19 Oct; BINDING): results/<stage>/<ext>/<sub...>. results_dir is the ONLY place that
# builds a result path (tests/test_results_layout.py enforces it); results_file and rows_dir are thin wrappers of it.
STAGES = ('training', 'validation', 'testing')
def results_dir(stage, ext, *sub, root=None):
    """results/<stage>/<ext>/<sub...>. stage: training (loss curves, history, D.5 acceptance curves + verdicts, balance
    tables), validation (evaluate.py on val, val figures), testing (evaluate.py on test groups, benchmark rows, tables,
    figures, stability limits, reference cache). ext: the type of every file in the folder (png, pdf, csv, json, txt
    for captions, md for tables, pkl). sub: group / model sub-folders. root replaces RESULTS (tests, --out); RESULTS is
    read at call time. Does not create the folder."""
    if stage not in STAGES: raise ValueError(f'results_dir: stage must be one of {STAGES}, got {stage!r}')
    e = str(ext).lstrip('.').lower()
    if not e.isalnum(): raise ValueError(f'results_dir: ext must be a bare file type (png, csv, ...), got {ext!r}')
    sub = tuple(str(s) for s in sub)
    for s in sub:
        if not s or os.path.isabs(s) or '..' in s.replace('\\', '/').split('/'): raise ValueError(f'results_dir: bad sub-folder {s!r}')
    return os.path.join(root or RESULTS, stage, e, *sub)
def results_file(stage, filename, *sub, root=None, make=True):
    """results_dir(stage, <extension of filename>, *sub)/filename, the folder created when make"""
    ext = os.path.splitext(filename)[1]
    if not ext: raise ValueError(f'results_file: {filename!r} has no extension')
    d = results_dir(stage, ext, *sub, root=root)
    if make: os.makedirs(d, exist_ok=True)
    return os.path.join(d, filename)
def rows_dir(group, root=None):
    """benchmark row files of a results group (one CSV per run): results/testing/csv/rows/<group>/"""
    return results_dir('testing', 'csv', 'rows', group, root=root)
def stage_of_split(split):
    """validation for val splits (val, val*, *_val*), training for train splits (train*, *_train*), testing for every
    other split (T0..T7 and the other test groups). A comma list must be one stage; a mix raises."""
    def one(s):
        s = s.strip().lower()
        if s.startswith('val') or '_val' in s: return 'validation'
        if s.startswith('train') or '_train' in s: return 'training'
        return 'testing'
    st = {one(s) for s in str(split).split(',') if s.strip()} or {'testing'}
    if len(st) > 1: raise ValueError(f'split {split!r} mixes stages {sorted(st)}; evaluate them separately')
    return st.pop()
