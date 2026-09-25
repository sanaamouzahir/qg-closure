"""E1 step 1 (CPU, 16^3): (a) jet convention on sin; (b) primitives of the traced wrapper vs
jet's rule table; (c) jet orders 1..4 attempted; (d) check 0: wrapper f vs the SimulationManager's
own EULER step.  Runs both numerical setups (weno, aldm) x term sets A,B,C.  Writes audit.json.
Layout (restructure 2026-09-25): setups from ../setup/; audit.json -> ../results/audit/tables/;
JAX-Fluids save paths -> ../results/audit/audit_results/<numerics>_<set>/."""
import json, os, sys, traceback, math
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax.experimental import jet as jet_mod
from e1_wrapper import Residual, make_case_setup, make_numerical_setup
from e1_ad import make_ad
from e1_checks import check_d1_vs_fd, check_d2_symmetry, check_jet_vs_nested, finite

HERE = os.path.dirname(os.path.abspath(__file__))                     # E1_ad_rung_cost/code
SETUP = os.path.abspath(os.path.join(HERE, "..", "setup"))
AUDIT = os.path.abspath(os.path.join(HERE, "..", "results", "audit"))
N = int(os.environ.get("E1_AUDIT_N", 16))
NSTEPS = 10
out = {"n": N, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}

def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))

# (a) convention test: f = sin, path u(t) with u1..u4 arbitrary
f_s = jnp.sin
u0, s = 0.3, (1.0, 0.5, -0.2, 0.1)
ad_s = make_ad(f_s)
u, u1, u2, u3, u4 = map(jnp.float64, (u0, *s))
nest = [ad_s["d1"](u, u1),
        ad_s["N2"](u, u1, u2),
        ad_s["N3"](u, u1, u2, u3),
        ad_s["N4"](u, u1, u2, u3, u4)]
_, jt = jet_mod.jet(f_s, (u,), ((u1, u2, u3, u4),))
# analytic: d^k/dt^k sin(u(t)) by Faa di Bruno with these u^(k)
c, sn = math.cos(u0), math.sin(u0)
ana = [c*s[0],
       c*s[1] - sn*s[0]**2,
       c*s[2] - 3*sn*s[0]*s[1] - c*s[0]**3,
       c*s[3] - 4*sn*s[0]*s[2] - 3*sn*s[1]**2 - 6*c*s[0]**2*s[1] + sn*s[0]**4]
out["convention_sin"] = {
    "nested": [float(x) for x in nest], "jet": [float(x) for x in jt], "analytic": ana,
    "rel_jet_vs_nested": [rel(a, b) for a, b in zip(jt, nest)],
    "rel_nested_vs_analytic": [rel(a, b) for a, b in zip(nest, ana)],
    "convention": "jet series term k == d^k/dt^k f(u(t)) (factorial_scaled default)"}
print("[a] convention:", out["convention_sin"]["rel_jet_vs_nested"], out["convention_sin"]["rel_nested_vs_analytic"])
from e1_ad import scatter_mul_rule_selftest
out["scatter_mul_rule_selftest_rel_k1..4"] = scatter_mul_rule_selftest()
print("[a2] scatter-mul rule vs nested jvp:", out["scatter_mul_rule_selftest_rel_k1..4"], flush=True)

# helpers for (b)
try:
    from jax.extend.core import Jaxpr, ClosedJaxpr
except Exception:
    from jax.core import Jaxpr, ClosedJaxpr
JET_RULES = {p.name for p in jet_mod.jet_rules}

def primitives_of(closed):
    names = set()
    def walk(j):
        for e in j.eqns:
            names.add(e.primitive.name)
            for v in e.params.values():
                for x in (v if isinstance(v, (tuple, list)) else (v,)):
                    if isinstance(x, ClosedJaxpr): walk(x.jaxpr)
                    elif isinstance(x, Jaxpr): walk(x)
    walk(closed.jaxpr)
    return names

base_case = json.load(open(os.path.join(SETUP, "case_hit.json")))
nums = {"weno": json.load(open(os.path.join(SETUP, "num_weno.json"))),
        "aldm": json.load(open(os.path.join(SETUP, "num_aldm.json")))}
out["configs"] = {}
for numname, base_num in nums.items():
    for ts in "ABC":
        key = f"{numname}_{ts}"; rec = {}; out["configs"][key] = rec
        print(f"=== {key}", flush=True)
        try:
            case = make_case_setup(base_case, N, os.path.join(AUDIT, "audit_results", key))
            R = Residual(case, make_numerical_setup(base_num, ts))
            u = R.advance(NSTEPS)
            rec["t"], rec["dt"], rec["shape"] = R.t, R.dt, list(u.shape)
            fu = jax.jit(R.f)(u)
            rec["f_finite"] = bool(np.isfinite(np.asarray(fu)).all())
            rec["f_norm"] = float(jnp.linalg.norm(fu))
            # (b) primitives
            prims = primitives_of(jax.make_jaxpr(R.f)(u))
            rec["primitives"] = sorted(prims)
            rec["missing_jet_rules"] = sorted(prims - JET_RULES)
            print("   missing jet rules:", rec["missing_jet_rules"], flush=True)
            # (c) jet orders
            ad = make_ad(R.f)
            u1 = fu
            n1 = ad["d1"](u, u1); n2 = ad["N2"](u, u1, n1); n3 = ad["N3"](u, u1, n1, n2)
            series = (u1, n1, n2, n3); nested = (n1, n2, n3, ad["N4"](u, u1, n1, n2, n3))
            rec["jet"] = {}
            for k in range(1, 5):
                try:
                    outk = ad["jet_k"](u, series[:k])
                    rec["jet"][k] = {"status": "ok",
                                     "rel_vs_nested": [rel(outk[i], nested[i]) for i in range(k)],
                                     "finite": bool(all(np.isfinite(np.asarray(o)).all() for o in outk)),
                                     "cellwise": check_jet_vs_nested(outk, nested[:k])}
                except Exception as e:
                    rec["jet"][k] = {"status": f"fail: {type(e).__name__}: {str(e)[:300]}"}
                print(f"   jet{k}:", rec["jet"][k], flush=True)
            # spec checks 1 and 2 at this grid (real directions)
            fj = jax.jit(R.f)
            rec["check1_d1_vs_fd"] = check_d1_vs_fd(fj, jax.jit(ad["d1"]), u, u1)
            rec["check2_d2_symmetry"] = check_d2_symmetry(jax.jit(ad["d2"]), u, u1, n1)
            rec["nested_finite"] = [finite(x) for x in nested]
            print("   check1:", rec["check1_d1_vs_fd"], flush=True)
            print("   check2:", rec["check2_d2_symmetry"], flush=True)
            # (d) check 0 — one EULER step of the SimulationManager from the same state
            RE = Residual(case, make_numerical_setup(base_num, ts, integrator="EULER"))
            RE.set_state_from(R)
            u_new = RE.advance(1)
            dt_used = RE.dt
            diff = np.asarray(u_new - u).ravel(); fv = np.asarray(fu).ravel()
            dt_fit = float(diff @ fv / (fv @ fv))
            rec["check0"] = {"dt_after_step": dt_used, "dt_fit": dt_fit,
                             "rel_err_with_dt_after": rel(diff / dt_used, fv),
                             "rel_err_with_dt_fit": rel(diff / dt_fit, fv)}
            print("   check0:", rec["check0"], flush=True)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"; rec["traceback"] = traceback.format_exc()[-3000:]
            print("   ERROR", rec["error"], flush=True)

os.makedirs(os.path.join(AUDIT, "tables"), exist_ok=True)
json.dump(out, open(os.path.join(AUDIT, "tables", "audit.json"), "w"), indent=1, default=str)
print("wrote", os.path.join(AUDIT, "tables", "audit.json"))
