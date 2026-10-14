"""L-O1 shared helpers (no physics here): paths, the M ladder, pair orders, the A M^2 + B M^4 fit, json I/O, the
converged-solve rule constants taken from E31 (e31_run.make_dconv_rule, imported, never re-typed), CPU policy.

Spec: ../spec/LO1_spec.md (Version 1).  Nothing outside experiments/LO1_AM2_origin is written by any L-O1 script.
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LO1 = os.path.dirname(HERE)
EXP = os.path.dirname(LO1)
RES = os.environ.get("LO1_RES") or os.path.join(LO1, "results")      # env: smoke tests only
SETS = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets")
SETNAME = "pe_pfloor"
MS = (2, 5, 10, 20)                       # spec: M = 2, 5, 10, 20 (step units h_RK3 of the base state)
PAIRS = ((2, 5), (5, 10), (10, 20))
KFACS = (0.3, 1.0, 3.0)                    # arm (b): kappa x 0.3, x 1, x 3 of each state's own kappa factor
E31C = os.path.join(EXP, "E31_lock_scheme", "code")


def kfac_tag(k):
    return ("%g" % k).replace(".", "p")


def set_json():
    return json.load(open(os.path.join(SETS, SETNAME + ".json")))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()[:16]


def code_shas():
    return {f: sha_file(os.path.join(HERE, f)) for f in sorted(os.listdir(HERE)) if f.endswith((".py", ".sh"))}


def jsonable(o):
    import numpy as np
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w", newline="\n") as fh:
        json.dump(jsonable(obj), fh, indent=1, default=str)
    os.replace(tmp, path)


def load_json(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def pair_orders(errs):
    """errs {M: e} -> {'2->5': log(e5/e2)/log(5/2), ...} (None where a value is missing or not positive)."""
    out = {}
    for a, b in PAIRS:
        ea, eb = errs.get(a), errs.get(b)
        ok = ea is not None and eb is not None and ea > 0 and eb > 0
        out["%d->%d" % (a, b)] = (math.log(eb / ea) / math.log(b / a)) if ok else None
    return out


def fit_AB(errs):
    """Least squares e ~ A M^2 + B M^4 over the available M (relative residuals: minimise sum ((A M^2 + B M^4)/e - 1)^2,
    every M weighted alike), plus the absolute-residual fit beside it.  Reports the residuals (max |fit/e - 1|)."""
    import numpy as np
    Ms = [m for m in MS if errs.get(m) is not None and errs[m] > 0]
    if len(Ms) < 2:
        return None
    e = np.array([errs[m] for m in Ms], float)
    M = np.array(Ms, float)
    out = {"Ms": Ms}
    Ar = np.stack([M ** 2 / e, M ** 4 / e], axis=1)
    (A, B), *_ = np.linalg.lstsq(Ar, np.ones_like(e), rcond=None)
    fit = A * M ** 2 + B * M ** 4
    out["rel"] = {"A": float(A), "B": float(B), "max_misfit": float(np.max(np.abs(fit / e - 1))),
                  "misfit_per_M": {int(m): float(x) for m, x in zip(Ms, fit / e - 1)},
                  "M2_share_per_M": {int(m): float(A * m ** 2 / errs[m]) for m in Ms}}
    Aa = np.stack([M ** 2, M ** 4], axis=1)
    (A2, B2), *_ = np.linalg.lstsq(Aa, e, rcond=None)
    fit2 = A2 * M ** 2 + B2 * M ** 4
    out["abs"] = {"A": float(A2), "B": float(B2), "max_misfit": float(np.max(np.abs(fit2 / e - 1)))}
    return out


def dconv_class():
    """E31's converged-solve rule class built on a neutral adapter base (the decision code is e31_run's, verbatim; the
    1D step feeds it the pass update norms).  Returns (DconvRule, DTOL, STALL)."""
    if E31C not in sys.path:
        sys.path.insert(0, E31C)
    import e31_run as E31

    class _Base:
        def __init__(self):
            self.log = [{}]

            class _St:
                _e1_d = []
            self.st = _St()
            self.st._e1_d = []

        def update(self, g):
            self.log.append({})
            return False, None, None
    DC = E31.make_dconv_rule(_Base)
    return DC, DC.DTOL, DC.STALL


def set_cpu_policy():
    """Below-normal priority, two spare cores (laptop etiquette, as the other laptop lanes)."""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        n = psutil.cpu_count()
        cores = list(range(max(1, n - 2)))
        p.cpu_affinity(cores)
        return {"priority": "below_normal", "cores": cores}
    except Exception as ex:                       # noqa: BLE001
        return {"error": repr(ex)}


def peak_rss_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2 ** 30
    except Exception:                             # noqa: BLE001
        return None
