"""E31 WINS lane (Sanaa rulings 19-25, 2026-10-14): the X1 cheap-win arms as switches of the E31 runner.

Arms (entry-id options, composable except the two E1 factors, OFF by default; the default path never imports this module's X1 part):
  +e1f03   E1 acceptance factor 0.1 -> 0.3   (accept when s_hat <= 0.3 e_est)
  +e1f1    E1 acceptance factor 0.1 -> 1.0
  +fftpc   heat-factor COCG preconditioner Jacobi -> diagonally scaled FFT (constant-coefficient inverse at mean face
           kappa and mean D; same tolerance, factors and 6c Richardson)
Implementation: IMPORTED from X1 (experiments/X1_autonomous_improvements/code/x1_run.py, install_variant), never
re-implemented (lesson L011).  x1_run sets JAX_PLATFORMS=cpu and some guard defaults at import: every environment change
made by that import is reverted right after it (the GPU process keeps its own environment; jax is already initialised).
Pure python at import.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.dirname(HERE)
EXP = os.path.dirname(os.path.dirname(E31C))
X1C = os.path.join(EXP, "X1_autonomous_improvements", "code")
ARMS = {"e1f03": "e1f0p3", "e1f1": "e1f1", "fftpc": "fftpc",   # runner option -> X1 variant name
        "e1f001": "e1f0p01", "e1f0001": "e1f0p001"}               # X3 item 4: E1 factors 0.01 / 0.001


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def x1_module():
    """Import x1_run with its import-time environment changes reverted.  Returns (module, env_changes_reverted)."""
    if "x1_run" in sys.modules:
        return sys.modules["x1_run"], []
    before = dict(os.environ)
    if X1C not in sys.path:
        sys.path.append(X1C)                          # appended: never shadows a runner module
    import x1_run
    changed = []
    for k in set(before) | set(os.environ):
        if os.environ.get(k) != before.get(k):
            changed.append(k)
            if k in before:
                os.environ[k] = before[k]
            else:
                del os.environ[k]
    assert dict(os.environ) == before, "WINS: environment not restored after importing x1_run"
    return x1_run, sorted(changed)


E1_ARMS = ("e1f03", "e1f1", "e1f001", "e1f0001")   # X3 item 4 adds 0.01 / 0.001 (alternatives of one parameter)


def split_opts(opts):
    """(list of WINS arms in canonical order, the other options).  Arms compose (coordinator 2026-10-14 night: e.g.
    '+e1f1+fftpc'), except the two E1 factors, which are alternatives of one parameter."""
    w = [o for o in opts if o in ARMS]
    assert len(w) == len(set(w)), ("WINS: repeated arm", opts)
    assert sum(1 for o in w if o in E1_ARMS) <= 1, ("WINS: +e1f03 and +e1f1 are alternatives", opts)
    return [a for a in ARMS if a in w], [o for o in opts if o not in ARMS]


def install(R31, arms):
    """Install the arms (one name or a list) into the runner module R31 (e31_run, or __main__ when run as a script),
    after stall2g / ramp predictor / conv and before O.install_set -- the X1 order.  The arms touch disjoint code (E1Rule.shat
    vs o1_gpu.make_mheat_r2), so the order between them is immaterial.  Returns the description written into the entry."""
    arms = [arms] if isinstance(arms, str) else list(arms)
    arms, rest = split_opts(arms)
    assert arms and not rest, arms
    x1, reverted = x1_module()
    descs = [x1.install_variant(R31, ARMS[a]) for a in arms]
    e1 = [a for a in arms if a in E1_ARMS]
    return {"opts": arms, "x1_variants": [ARMS[a] for a in arms], "x1_desc": descs,
            "env_reverted_after_x1_import": reverted,
            "impl": "X1 code/x1_run.py install_variant (imported, not copied)",
            "x1_run_sha256": _sha(os.path.join(X1C, "x1_run.py")),
            "e1_scaled": getattr(getattr(R31.F, "E1Rule", None), "_x1_scaled", None) if e1 else None}
