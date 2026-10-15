"""X3 per-step operator-count logging (Sanaa 2026-10-15): laptop checks, WSL JAX CPU (~/venvs/u1wsl; Windows jaxlib is
blocked by Smart App Control).  Every output -> out/perstep/.

  unit                    L008 independent count on REAL solves (H1_128 restricted to 32^3, the test_jax_local.py
                          shim of e6_core = production source text: _poly_B, jacobi_diag, Kernels): e6_core._poly_B and
                          x3_heatpc.A2 are wrapped with a jax.debug.callback counter BEFORE any trace, so every execution
                          inside the jitted (CO)CG while loops is counted at run time.  Per solve: counted S applications
                          == S_cg + S_pc of x3_heatpc.solve_counts(its, pc), counted A2 applications per level ==
                          mg_level_apps; Jacobi (production Kernels.cg), +mgpc and +chebpc kernels, real and complex
                          shifts, M = 10 / 450 / 2600 and the split shift at tau 1e-10.
  run <arm> <on|off> [count]
                          runner level, HOT_64 x50 (ramp 3 steps + 1 step), the versioned runner e31_run_x3.py through
                          E35's laptop bootstrap (imported read-only); arm base | pslog | mgpc | chebpc; on/off =
                          x3_heatpc.PERSTEP; 'count' adds the callback counters (L008 one-step cross-check; NOT used for
                          the identity comparison, the callback changes the traced program).  Writes fingerprints
                          (u / f / q sha256 per step, e31_run step_fingerprint) + the x3_perstep records.
  split <arm> <on|off> [count]
                          split comparator, HOT_64: E26 split_setup + 3 substeps, arm none | pslog | mgpc | chebpc;
                          fingerprints = sha256 of u after every substep; x3 substep records; counters as above.
  ids                     switch-off identity of e31_run_x3.py: E35 idrun TGVm_64 x10 (ramp + 1 step), compared bitwise
                          with E35's fingerprints of the previous runner (results/checks/id/TGVm_64_x10_a.json).
  eval                    verdicts -> out/perstep/checks.json
"""
import hashlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
E35C = os.path.join(EXP, "E35_robustness_cost_arms", "code")
OUT = os.path.join(HERE, "out", "perstep")
RUN_CASE, RUN_M, RUN_NINT = "HOT_64", 50, 2
sys.path.insert(0, HERE)
CNT = {}


def _dump(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def _sha(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def counted(fn, key_of):
    """fn wrapped: at trace time the key is fixed (python), at run time a debug callback adds 1 to CNT[key]."""
    import jax

    def w(*a, **k):
        key = key_of(*a, **k)
        jax.debug.callback(lambda: CNT.__setitem__(key, CNT.get(key, 0) + 1))
        return fn(*a, **k)
    return w


def _barrier():
    import jax
    jax.effects_barrier()


# ------------------------------------------------------------------------------------------------ unit (L008 solves)
def job_unit():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import ast
    import types
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import lax
    import numpy as np
    import check_item1 as CK
    src = open(CK.E6C, encoding="utf-8").read()
    tree = ast.parse(src)
    mod = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    e6 = types.ModuleType("e6_core")
    e6.__dict__.update(jnp=jnp, np=np, jax=jax, lax=lax)
    for nm in ("_poly_B", "_poly_q", "jacobi_diag"):
        exec(compile(ast.Module(body=[mod[nm]], type_ignores=[]), CK.E6C, "exec"), e6.__dict__)
    kcls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Kernels"][0]
    exec(compile(ast.Module(body=[kcls], type_ignores=[]), CK.E6C, "exec"), e6.__dict__)
    e6.INNER_MAXIT = 3000
    e6._poly_B = counted(e6._poly_B, lambda K, Pm, c, dt, w: "S")         # Kernels.cg looks it up as a global
    sys.modules["e6_core"] = e6
    import x3_heatpc as X
    X.A2 = counted(X.A2, lambda xp, L, c0, c1dt, y: "A2_%d" % y.shape[0])
    u, T, kf, D, dx, nsn, info = CK.load_state(32)
    nsj = CK.prod_namespace(dx, None, None, None, None)
    nsj["jnp"] = jnp
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScalarAny"][0]
    init = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"][0]
    nested = {n.name: n for n in init.body if isinstance(n, ast.FunctionDef)}
    for nm in ("grad4", "Lk", "diagK"):
        exec(compile(ast.Module(body=[nested[nm]], type_ignores=[]), CK.E6C, "exec"), nsj)
    Lk = nsj["Lk"]
    K = lambda Pm, y: Lk(Pm[0], y)                           # noqa: E731
    kfj = tuple(jnp.asarray(k) for k in kf)
    Dj = jnp.asarray(D)
    Pm = (kfj, Dj)
    er = types.SimpleNamespace(_K=K, dK=nsj["diagK"](kfj), D=Dj)
    kp = e6.Kernels(er)
    kern = X.jax_kernels(K, dx)
    rng = np.random.default_rng(3)
    rows, ok = [], True
    cases = []
    for M_ in (10, 450, 2600):
        for p in (4.157020644472195, complex(1.112756461670451, 5.139273716300031)):
            cases.append((M_ * CK.H_RK3, np.asarray([1.0 + 0j, -1.0 / p]) if isinstance(p, complex)
                          else np.asarray([1.0, -1.0 / p]), 1e-3, "M=%d p=%s" % (M_, p)))
    gs = 1.0 - 1.0 / np.sqrt(2.0)
    cases.append((0.5 * 1000 * CK.H_RK3, np.asarray([1.0, -gs]), 1e-10, "split shift M=1000 tau=1e-10"))
    for dt, cn, tau, lab in cases:
        cplx = bool(np.iscomplexobj(cn))
        c = jnp.asarray(cn)
        dS = jnp.asarray(e6.jacobi_diag(er, cn, dt))
        b = rng.standard_normal(D.shape) + (1j * rng.standard_normal(D.shape) if cplx else 0.0)
        bj = jnp.asarray(b)
        args = (Pm, c, dt, bj, jnp.zeros_like(bj), jnp.asarray(tau), jnp.asarray(3000), dS, jnp.asarray(True))
        for arm, fn, pc in (("jacobi", kp.cg, "jacobi"), ("mgpc", kern["mg_cg"], "mg"), ("chebpc", kern["cheb_cg"], "cheb")):
            if arm == "chebpc" and cplx:
                continue                                       # production: CHEB_COMPLEX = 'jacobi' on pairs
            _barrier()
            CNT.clear()
            y, its, rel = fn(*args)
            y.block_until_ready()
            _barrier()
            got = dict(CNT)
            d = X.solve_counts(int(its), pc, D.shape[0])
            lv = {"A2_%d" % (D.shape[0] >> l): n for l, n in enumerate(d["mg_level_apps"] or [])}
            exp_ = {"S": d["S_total"]}
            exp_.update({k: v for k, v in lv.items() if v})
            r = {"case": lab, "arm": arm, "its": int(its), "rel": float(rel), "counted": got, "formula": exp_,
                 "equal": got == exp_}
            ok &= r["equal"]
            rows.append(r)
            print("%-32s %-7s its %4d counted %s formula %s %s" % (lab, arm, int(its), got, exp_,
                                                                  "OK" if r["equal"] else "MISMATCH"), flush=True)
    res = {"jax": jax.__version__, "grid": 32, "rows": rows, "pass": bool(ok)}
    _dump(os.path.join(OUT, "unit.json"), res)
    print("UNIT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ runner level
def _bootstrap(tag, hot):
    """E35 bootstrap with e31_run_x3.py preloaded under the module name e31_run (E35 imports 'e31_run')."""
    sys.path.insert(0, E35C)
    import e35_common as C
    C.E35 = OUT
    C.DATA = os.path.join(OUT, "data")
    C.RESULTS = OUT
    C.STEPDIR = os.path.join(C.DATA, "steps")
    if E31C not in sys.path:
        sys.path.insert(0, E31C)
    spec = importlib.util.spec_from_file_location("e31_run", os.path.join(E31C, "e31_run_x3.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["e31_run"] = m
    spec.loader.exec_module(m)
    R31 = C.bootstrap(tag, hot=hot)
    assert R31 is m and R31.__file__.endswith("e31_run_x3.py"), R31.__file__
    return C, R31


def _patch_counters(R31):
    import e6_core as C6
    C6._poly_B = counted(C6._poly_B, lambda K, Pm, c, dt, w: "S_deg%d_%s" % (c.shape[0] - 1, type(Pm[0]).__name__))
    import x3_heatpc as X
    X.A2 = counted(X.A2, lambda xp, L, c0, c1dt, y: "A2_%d" % y.shape[0])


def job_run(arm, onoff, count):
    import x3_heatpc as X
    X.PERSTEP["on"] = onoff == "on"
    C, R31 = _bootstrap("x3ps_run_%s_%s%s" % (arm, onoff, "_count" if count else ""), hot=True)
    if count:
        _patch_counters(R31)
    desc = {}

    def post(cx):
        if arm != "base":
            desc.update(X.install(R31, [arm]))
        return {}
    cx, binfo = C.base_install(R31, RUN_CASE, "linear", post_base=post)
    orig_one = R31.run_one_step
    fps, recs, cnts = [], [], []

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M_):
        _barrier()
        c0 = dict(CNT)
        out = orig_one(S, cx_, hist, dt, mem, e_hist, j, M_)
        u, fu, q, info, mo, rec, st = out
        _barrier()
        cnts.append({k: CNT.get(k, 0) - c0.get(k, 0) for k in set(CNT) | set(c0)})
        fps.append(R31.step_fingerprint(u, fu, q, rec, mo, info))
        recs.append(rec)                                     # post_step fills rec['x3_perstep'] afterwards (same dict)
        return out
    R31.run_one_step = wrapper
    if arm != "base" and X.PERSTEP["on"]:                    # X3 wrapper outermost, as in run_entry (opens the buffers)
        pass
    t0 = time.perf_counter()
    row = R31.march(cx, RUN_CASE, RUN_M, RUN_NINT, "X3PS|%s|x%d|%s" % (RUN_CASE, RUN_M, arm), "base", "ramp", set())
    res = {"case": RUN_CASE, "M": RUN_M, "nint": RUN_NINT, "arm": arm, "perstep": onoff, "count": bool(count),
           "status": row.get("status"), "fingerprints": fps, "x3_perstep": [r.get("x3_perstep") for r in recs],
           "callback_counts": cnts if count else None, "err_end": row.get("err_end"),
           "self_check": desc.get("self_check"), "wall_s": time.perf_counter() - t0, "peak_rss_gb": C.peak_rss_gb(),
           "code_sha256": dict(C.code_shas(), **{"x3_heatpc.py": X.sha_self(),
                                                 "e31_run_x3.py": C.sha_file(R31.__file__)})}
    _dump(os.path.join(OUT, "run_%s_%s%s.json" % (arm, onoff, "_count" if count else "")), res)
    print("RUN %s %s count=%s: %s, %d steps, peak %.2f GB" % (arm, onoff, count, res["status"], len(fps),
                                                             res["peak_rss_gb"] or -1), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ split
def job_split(arm, onoff, count):
    import x3_heatpc as X
    X.PERSTEP["on"] = onoff == "on"
    C, R31 = _bootstrap("x3ps_split_%s_%s%s" % (arm, onoff, "_count" if count else ""), hot=True)
    if count:
        _patch_counters(R31)
    Z = R31.Z
    desc = X.install_split(Z, arm) if arm != "none" else None
    cx = R31.make_ctx31(RUN_CASE)
    Z.split_setup(cx)
    SP = Z.SP
    rk3f, cond, dt_ac, cg_its = SP["rk3f"], SP["cond"], SP["dt_ac"], SP["cg_its"]
    h, u = cx.S.h_rk3, cx.S.u
    cg_its.clear()
    if arm != "none" and X.PERSTEP["on"]:
        X.split_take(None)
    fps, cnts, subs = [], [], []
    for k in range(3):
        sub = min(RUN_M * h, float(dt_ac(u)))
        i0 = len(cg_its)
        _barrier()
        c0 = dict(CNT)
        u = Z.F.split_substep(rk3f, cond, u, sub)
        _barrier()
        cnts.append({kk: CNT.get(kk, 0) - c0.get(kk, 0) for kk in set(CNT) | set(c0)})
        fps.append(_sha(u))
        if arm != "none" and X.PERSTEP["on"]:
            subs.append(X.split_take(cg_its[i0:], 1, None, h))
    res = {"case": RUN_CASE, "arm": arm, "perstep": onoff, "count": bool(count), "fingerprints": fps,
           "x3_perstep": subs, "callback_counts": cnts if count else None, "desc_self_check": (desc or {}).get(
               "self_check"), "peak_rss_gb": C.peak_rss_gb(), "x3_heatpc.py": X.sha_self()}
    _dump(os.path.join(OUT, "split_%s_%s%s.json" % (arm, onoff, "_count" if count else "")), res)
    print("SPLIT %s %s count=%s: %d substeps" % (arm, onoff, count, len(fps)), flush=True)
    return 0


def job_ids(plain=False):
    import x3_heatpc  # noqa: F401  (not installed: switch-off path)
    sys.path.insert(0, E35C)
    import e35_common as C
    C.E35 = OUT
    C.DATA = os.path.join(OUT, "data")
    C.RESULTS = OUT
    C.STEPDIR = os.path.join(C.DATA, "steps")
    if E31C not in sys.path:
        sys.path.insert(0, E31C)
    if not plain:                                  # plain: the committed e31_run.py itself (same-platform baseline)
        spec = importlib.util.spec_from_file_location("e31_run", os.path.join(E31C, "e31_run_x3.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["e31_run"] = m
        spec.loader.exec_module(m)
    import e35_checks as K
    return K.idrun("TGVm_64", 10, 2, "base", os.path.join(OUT, "ids_TGVm_64_x10%s.json" % ("_e31run" if plain else "")))


# ------------------------------------------------------------------------------------------------ eval
def job_eval():
    J = lambda n: json.load(open(os.path.join(OUT, n))) if os.path.exists(os.path.join(OUT, n)) else None  # noqa
    out, ok = {}, []
    u = J("unit.json")
    if u:
        out["unit_L008_solves"] = {"pass": u["pass"], "n": len(u["rows"])}
        ok.append(u["pass"])
    a = J("ids_TGVm_64_x10.json")
    if a:
        b = json.load(open(os.path.join(EXP, "E35_robustness_cost_arms", "results", "checks", "id", "TGVm_64_x10_a.json")))
        out["switch_off_identity_e31_run_x3"] = {"bitwise": a["fingerprints"] == b["fingerprints"],
                                                 "n_steps": len(a["fingerprints"]),
                                                 "previous_runner_sha": b["code_sha256"].get("e31_run.py"),
                                                 "this_runner_sha": a["code_sha256"].get("e31_run.py")}
        c = J("ids_TGVm_64_x10_e31run.json")
        if c:                                      # same platform (WSL): e31_run.py vs e31_run_x3.py, the binding laptop check
            out["switch_off_identity_same_platform"] = {"bitwise": a["fingerprints"] == c["fingerprints"],
                                                        "n_steps": len(a["fingerprints"]),
                                                        "note": "E35 reference is a Windows-jaxlib file; WSL vs Windows "
                                                                "is reported, the same-platform pair decides"}
            ok.append(out["switch_off_identity_same_platform"]["bitwise"])
            out["switch_off_identity_e31_run_x3"]["platform_note"] = "WSL run vs Windows reference (not a verdict)"
        else:
            ok.append(out["switch_off_identity_e31_run_x3"]["bitwise"])
    pairs = [("run_base_on.json", "run_pslog_on.json", "runner: no token vs +pslog (Jacobi, logging on)"),
             ("run_mgpc_off.json", "run_mgpc_on.json", "runner: +mgpc logging off vs on"),
             ("run_chebpc_off.json", "run_chebpc_on.json", "runner: +chebpc logging off vs on"),
             ("split_none_on.json", "split_pslog_on.json", "split: no token vs pslog"),
             ("split_mgpc_off.json", "split_mgpc_on.json", "split: mgpc logging off vs on")]
    out["bit_identity"] = []
    for x, y, lab in pairs:
        A, B = J(x), J(y)
        if not (A and B):
            continue
        same = A["fingerprints"] == B["fingerprints"] and len(A["fingerprints"]) > 0
        out["bit_identity"].append({"what": lab, "a": x, "b": y, "n": len(A["fingerprints"]), "bitwise": same})
        ok.append(same)
    out["L008_one_step"] = []
    for n in ("run_pslog_on_count.json", "run_mgpc_on_count.json", "run_chebpc_on_count.json"):
        R = J(n)
        if not R:
            continue
        for i, (ps, cc) in enumerate(zip(R["x3_perstep"], R["callback_counts"])):
            hs = ps["heat"]
            S_counted = sum(v for k, v in cc.items() if k.startswith("S_deg1"))
            lv = {"A2_%d" % (64 >> l): v for l, v in enumerate(hs["mg_level_apps"] or []) if v}
            A2c = {k: v for k, v in cc.items() if k.startswith("A2_") and v}
            S_exp = hs["S_total"] + ps["pred"]["S_cg"]
            e = {"file": n, "step_index": i, "j": ps["j"], "ramp": ps["ramp"], "S_counted_deg1": S_counted,
                 "S_formula_heat_plus_pred": S_exp, "A2_counted": A2c, "A2_formula": lv,
                 "other_counted": {k: v for k, v in cc.items() if not k.startswith(("S_deg1", "A2_")) and v},
                 "equal": S_counted == S_exp and A2c == lv, "consistency": ps["consistency"]}
            out["L008_one_step"].append(e)
            ok.append(e["equal"])
    for n in ("split_pslog_on_count.json", "split_mgpc_on_count.json"):
        R = J(n)
        if not R:
            continue
        for i, (ps, cc) in enumerate(zip(R["x3_perstep"], R["callback_counts"])):
            st = ps["step"]
            S_counted = sum(v for k, v in cc.items() if k.startswith("S_deg1"))
            lv = {"A2_%d" % (64 >> l): v for l, v in enumerate(st["mg_level_apps"] or []) if v}
            A2c = {k: v for k, v in cc.items() if k.startswith("A2_") and v}
            e = {"file": n, "substep": i, "S_counted_deg1": S_counted, "S_formula": st["S_total"], "A2_counted": A2c,
                 "A2_formula": lv, "equal": S_counted == st["S_total"] and A2c == lv,
                 "other_counted": {k: v for k, v in cc.items() if not k.startswith(("S_deg1", "A2_")) and v}}
            out["L008_one_step"].append(e)
            ok.append(e["equal"])
    out["PASS"] = bool(ok) and all(ok)
    out["n_checks"] = len(ok)
    _dump(os.path.join(OUT, "checks.json"), out)
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["PASS"] else 1


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if a[0] == "unit":
        return job_unit()
    if a[0] == "run":
        return job_run(a[1], a[2], len(a) > 3 and a[3] == "count")
    if a[0] == "split":
        return job_split(a[1], a[2], len(a) > 3 and a[3] == "count")
    if a[0] == "ids":
        return job_ids(plain=len(a) > 1 and a[1] == "plain")
    if a[0] == "eval":
        return job_eval()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
