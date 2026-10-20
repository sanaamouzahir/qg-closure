"""integrators/sanaa/vs_ctrl.py — the tuned step-size controllers of the SANAA5-VS arms (ML-2 lane VS, 19-20 Oct).
The controller parameters are fitted like a net's weights: benchmark/vs_tune.py select writes them to
<HOI_MODELS>/controller_vs_tuned_<base>/ctrl.json with a manifest (lane, commit, nets' sha256, tuning set T7, scores). The
registry arms read them here at construction and VALIDATE them (unknown keys / inadmissible values raise here, never as a
silent 'unstable' row later). A missing file is an error, never a silent default. T7 is the TUNING set: rows on T7 tuning
cells are in-sample."""
import os, json
from ... import paths

def tuned_dir(base): return os.path.join(paths.MODELS, f'controller_vs_tuned_{base}')      # paths.MODELS read at call time
def tuned_ctrl_path(base): return os.path.join(tuned_dir(base), 'ctrl.json')

def load_tuned_ctrl(base, path=None):
    from ..base import adapt_ctrl, ADAPT_CTRL_DEFAULTS
    p = path or tuned_ctrl_path(base)
    if not os.path.exists(p):
        raise FileNotFoundError(f'tuned controller for {base}: no {p} (run python -m HighOrderIntegration.benchmark.vs_tune select)')
    with open(p) as fh: d = json.load(fh)
    if not isinstance(d, dict) or not isinstance(d.get('ctrl'), dict): raise ValueError(f'{p}: no ctrl dict')
    D = ADAPT_CTRL_DEFAULTS
    adapt_ctrl({'ctrl': d['ctrl']}, D['safety'], D['fac_max'], D['fac_min'], D['dead'])      # raises ValueError on a malformed ctrl
    return dict(d['ctrl'])
