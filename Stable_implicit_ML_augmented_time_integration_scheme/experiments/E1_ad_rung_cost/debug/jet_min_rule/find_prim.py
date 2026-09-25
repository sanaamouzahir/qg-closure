"""Locate the jet primitive whose Taylor rule raises
'select cases must have the same shapes, got [(), (17,16,16)]' on the WENO5-Z/HLLC residual.

Wraps EVERY entry of jet_mod.jet_rules with a try/except reporter (primitive name, params,
primal shapes/dtypes, series term shapes) and keeps a ring buffer of the last processed
primitives.  Runs jet order 1 on the term-set A, 16^3 wrapper exactly as audit_jet.py builds it.
Nothing in ../../code is modified; e1_ad is imported so its patches are live.
"""
import collections, json, os, sys, traceback
import numpy as np

# restructure 2026-09-25: this dir is E1_ad_rung_cost/debug/jet_min_rule/; the E1 modules live in ../../code/,
# the base setups in ../../setup/ (was: parent dir for both, when this dir was E1_ad_rung_cost/debug_jet/).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code")))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax.experimental import jet as jet_mod
from jax import lax

from e1_wrapper import Residual, make_case_setup, make_numerical_setup
import e1_ad
from e1_ad import make_ad

HERE = os.path.dirname(os.path.abspath(__file__))
PAR = os.path.abspath(os.path.join(HERE, "..", "..", "setup"))      # case_hit.json, num_weno.json
N = int(os.environ.get("E1_AUDIT_N", 16))
NSTEPS = 10
TERMSET = os.environ.get("E1_TERMSET", "A")

print("jax", jax.__version__, "min rule is patched:",
      jet_mod.jet_rules[lax.min_p].__name__, flush=True)

recent = collections.deque(maxlen=8)
report = {}


def _shape(x):
    return tuple(getattr(x, "shape", np.shape(x)))


def _dtype(x):
    return str(getattr(x, "dtype", type(x).__name__))


def wrap(prim, rule):
    def wrapped(primals_in, series_in, **params):
        recent.append(prim.name)
        try:
            return rule(primals_in, series_in, **params)
        except Exception as e:
            if not report:
                report["primitive"] = prim.name
                report["rule"] = getattr(rule, "__name__", str(rule))
                report["exception"] = f"{type(e).__name__}: {e}"
                report["params"] = {k: str(v)[:200] for k, v in params.items()}
                report["primal_shapes"] = [_shape(x) for x in primals_in]
                report["primal_dtypes"] = [_dtype(x) for x in primals_in]
                report["series_shapes"] = [[_shape(t) for t in s] for s in series_in]
                report["recent_primitives"] = list(recent)
                print("\n#### OFFENDING JET RULE", flush=True)
                for k, v in report.items():
                    print("   ", k, "=", v, flush=True)
                print("####\n", flush=True)
            raise
    wrapped.__name__ = "wrapped_" + getattr(rule, "__name__", prim.name)
    return wrapped


for _p, _r in list(jet_mod.jet_rules.items()):
    jet_mod.jet_rules[_p] = wrap(_p, _r)

case = make_case_setup(json.load(open(os.path.join(PAR, "case_hit.json"))), N,
                       os.path.join(HERE, "dbg_results", "find_prim"))
num = make_numerical_setup(json.load(open(os.path.join(PAR, "num_weno.json"))), TERMSET)
R = Residual(case, num)
u = R.advance(NSTEPS)
u1 = jax.jit(R.f)(u)
print("state", u.shape, "f finite", bool(np.isfinite(np.asarray(u1)).all()), flush=True)

try:
    _, out = jet_mod.jet(R.f, (u,), ((u1,),))
    print("jet order 1 SUCCEEDED, shapes", [_shape(o) for o in out], flush=True)
    report["status"] = "no failure"
except Exception as e:
    print("jet order 1 failed:", type(e).__name__, str(e)[:300], flush=True)
    traceback.print_exc()

json.dump(report, open(os.path.join(HERE, "find_prim.json"), "w"), indent=1, default=str)
print("wrote find_prim.json", flush=True)
