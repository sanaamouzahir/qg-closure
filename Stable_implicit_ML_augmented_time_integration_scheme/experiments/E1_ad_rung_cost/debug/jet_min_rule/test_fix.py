"""Verify jet_fixes.py: (a) a scalar-vs-array toy function, jet vs nested jvp, orders 1..4;
(b) the 16^3 JAX-Fluids residual, WENO5-Z/HLLC term sets A and C, jet orders 1..4 vs nested jvp
(rel_l2 + cellwise, e1_checks.check_jet_vs_nested).  E1 modules (../../code) imported read-only.
"""
import json, os, sys, traceback
import numpy as np

# restructure 2026-09-25: this dir is E1_ad_rung_cost/debug/jet_min_rule/; the E1 modules live in ../../code/,
# the base setups in ../../setup/ (was: parent dir for both, when this dir was E1_ad_rung_cost/debug_jet/).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code")))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax.experimental import jet as jet_mod

from e1_wrapper import Residual, make_case_setup, make_numerical_setup
import e1_ad                      # e1_ad's own jet patches first ...
from e1_ad import make_ad
import jet_fixes                  # ... then the corrected min/max rules override them
from e1_checks import check_jet_vs_nested, finite

HERE = os.path.dirname(os.path.abspath(__file__))
PAR = os.path.abspath(os.path.join(HERE, "..", "..", "setup"))      # case_hit.json, num_weno.json
N = int(os.environ.get("E1_AUDIT_N", 16))
NSTEPS = 10
out = {"jax": jax.__version__, "n": N,
       "min_rule": jet_mod.jet_rules[jax.lax.min_p].__name__,
       "max_rule": jet_mod.jet_rules[jax.lax.max_p].__name__}
print("rules in force:", out["min_rule"], out["max_rule"], flush=True)


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


# ---------------------------------------------------------------- (a) toy unit test
def toy(x):
    """scalar-vs-array min AND max: s is a t-dependent scalar, 0.0 a constant scalar."""
    s = 0.3 * jnp.sum(x ** 2)
    a = jnp.minimum(s, x ** 3 - 0.2)        # (), (6,)
    b = jnp.maximum(0.0, jnp.sin(x))        # constant scalar vs array
    c = jnp.minimum(jnp.cos(x), 0.4 * s)    # reversed operand order
    return a * jnp.cos(x) + b + c * x


x0 = jnp.array([0.3, -1.2, 0.7, 2.0, -0.5, 1.1], dtype=jnp.float64)
v = jnp.array([1.0, 0.5, -0.3, 0.2, 0.9, -0.7], dtype=jnp.float64)
ad_t = make_ad(toy)
nested_t = [ad_t["d1"](x0, v), ad_t["d2"](x0, v, v), ad_t["d3"](x0, v, v, v),
            ad_t["d4"](x0, v, v, v, v)]
z = jnp.zeros_like(v)
_, jt = jet_mod.jet(toy, (x0,), ((v, z, z, z),))
out["toy_rel_k1..4"] = [rel(a, b) for a, b in zip(jt, nested_t)]
out["toy_finite"] = [finite(a) for a in jt]
print("[toy] jet vs nested rel k=1..4:", out["toy_rel_k1..4"], "finite:", out["toy_finite"], flush=True)

# ---------------------------------------------------------------- (b) weno A and C at 16^3
base_case = json.load(open(os.path.join(PAR, "case_hit.json")))
base_num = json.load(open(os.path.join(PAR, "num_weno.json")))
out["configs"] = {}
for ts in ("A", "C"):
    key = f"weno_{ts}"
    rec = {}
    out["configs"][key] = rec
    print(f"=== {key}", flush=True)
    try:
        case = make_case_setup(base_case, N, os.path.join(HERE, "dbg_results", key))
        R = Residual(case, make_numerical_setup(base_num, ts))
        u = R.advance(NSTEPS)
        ad = make_ad(R.f)
        u1 = jax.jit(R.f)(u)
        rec["shape"], rec["f_norm"] = list(u.shape), float(jnp.linalg.norm(u1))
        n1 = ad["d1"](u, u1)
        n2 = ad["N2"](u, u1, n1)
        n3 = ad["N3"](u, u1, n1, n2)
        n4 = ad["N4"](u, u1, n1, n2, n3)
        series, nested = (u1, n1, n2, n3), (n1, n2, n3, n4)
        rec["nested_finite"] = [finite(x) for x in nested]
        rec["jet"] = {}
        for k in range(1, 5):
            try:
                outk = ad["jet_k"](u, series[:k])
                rec["jet"][k] = {"status": "ok",
                                 "finite": bool(all(finite(o) for o in outk)),
                                 "cellwise": check_jet_vs_nested(outk, nested[:k])}
            except Exception as e:
                rec["jet"][k] = {"status": f"fail: {type(e).__name__}: {str(e)[:300]}"}
            print(f"   jet{k}:", rec["jet"][k], flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-2000:]
        print("   ERROR", rec["error"], flush=True)

json.dump(out, open(os.path.join(HERE, "test_fix.json"), "w"), indent=1, default=str)
print("wrote test_fix.json", flush=True)
