"""GPU bit-identity of the package against the production code on the 3-D JAX-Fluids stack (one L40S, float64,
deterministic XLA).  Run by identity_3d.slurm; ONE python process per (what, path, case), so no state is shared
between the reference and the package (JAX caches, e6_core kernel caches, ops.un).

    python identity_3d.py run --what scheme --path ref_v2|ref_v3|pkg --case C --M M --nint K --out DIR
    python identity_3d.py run --what rk3|split|sbdf2 --path ref|pkg --case C --M M --nsteps K --out DIR
    python identity_3d.py compare --a DIR_A --b DIR_B --out FILE.json        (exit 0 = IDENTICAL, 1 = DIFFERENT,
                                                                               2 = NOT EXERCISED: nothing to compare)
What is compared (L008: two independent code paths, the reference imported read-only, never the package with itself):
  scheme  ref_v2 = e31_run_x4r2.py + x4_re31_v2.run + x4_rhem2_v2 (the code that produced the production results);
          ref_v3 = e31_run_x4r2_v3.py + x4_re31_v3.run + x4_rhem2_v3 (the spec's named runner);
          pkg    = the same case context (e31_run_x4r2_v3.make_ctx31) + integrators.rhs.jaxfluids_heat.Prob3D +
                   integrators.scheme (addons.build, march.march).
          Every state after every two-step step (+allst on both sides; saving does not touch the numerics), and per
          step: n_f, n_J, n_H, n_L, n_S (real / complex), n_actions, n_krylov, corrections (all / functional / Newton),
          n_switch, n_rho, Krylov vectors per correction, V-cycles per shifted solve, e_est, rho, modes, stop, guard,
          crate; the halvings; failed attempts (v3 and pkg).
  rk3     ref = e12_gpu.build_rk3(counted_rhs) (the E26 / E31 reference integrator); pkg = baseline.rk3 on
          rhs.jaxfluids_split.flow_rhs, jax.jit; K steps at dt = M h from u0.
  split   ref = e15 split_substep(e15 split_tools rk3f, e19 make_cond_nl cond) at the e15 dt_ac; pkg =
          baseline.strang.strang_substep(rhs.jaxfluids_split.conduction, baseline.rk3 on f - f_heat) at
          rhs.jaxfluids_split.acoustic_dt_max; K sub-steps from u0; also the CG iteration list and the Picard records.
  sbdf2   ref = e8_scheme.pred_sbdf2_exact(u_n = one ref RK3 step from u0, u_{n-1} = u0, dt = M h, tau 1e-3); pkg =
          baseline.sbdf2.sbdf2_step with rhs.jaxfluids_split.sbdf2_solver; the solve's GMRES record.
Outputs per run: DIR/meta.json (provenance: sha256 of every file used, versions, GPU), DIR/records.json, DIR/states/
s_<k>.npy (float64), and the sha256 of every state inside records.json.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

DETFLAG = "--xla_gpu_deterministic_ops=true"
assert "jax" not in sys.modules
if DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

GPU_DIR = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(GPU_DIR))
ROOT = os.path.dirname(PKG)
EXP = os.path.join(ROOT, "experiments")
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
X4C = os.path.join(EXP, "X4_hem_novelty", "scheme", "code")

REF_SHA = {   # the reference files, sha256 asserted before use (same values as the production job scripts)
    os.path.join(E31C, "e31_run_x4r2.py"): "4387a0d51d0d136604bfa5e82c403d7c6425d7bedb8f4ba589faaa8b429f139f",
    os.path.join(E31C, "e31_run_x4r2_v3.py"): "4c8f919dc7fda4b2e2239a66b30f5a97bc068fd25a1b24c316128c75549cc168",
    os.path.join(X4C, "x4_re31_v2.py"): "668a59603e2a3ac09bd67ed61e50ab56cf8cb109a02fe17500886b9cb943d8b7",
    os.path.join(X4C, "x4_rhem2_v2.py"): "11526ba59b8a0c1d5004ace8a6a53a6f738287331d39c58555ca701b214eee42",
    os.path.join(X4C, "x4_re31_v3.py"): "ecd0eb36170e193214e0a5e36c888f85b39ddd208b9b41b3c5b2201a20207400",
    os.path.join(X4C, "x4_rhem2_v3.py"): "f206955a4cf01cc6b640274637840f0e76a9537ed16f4cf38bcd369e216e0ceb",
    os.path.join(EXP, "X3_numerics_lane", "code", "item1_heatpc", "x3_heatpc.py"):
        "3151edd6f28a0f2089dc71e6e0de1c55f87f0435c17d8a2d6275a65d6dafd15f",
}
SCHEME_KEYS = ("t", "dt", "start", "start_part", "guard", "tight", "e_est", "n_corr_step", "krylov_per_corr", "modes",
               "rho", "stop", "crate_p", "crate_n", "n_f", "n_J", "n_H", "n_L", "n_S", "n_S_real", "n_S_cplx",
               "n_actions", "n_krylov", "n_corr", "n_corr_func", "n_corr_newton", "n_switch", "n_rho", "cost_C",
               "vcycles", "vcycles_total", "vcycles_max")
V3_KEYS = ("status", "kind", "fail", "loop", "predictor", "G_per_corr", "gmres_rel_per_corr", "backtrack_per_corr",
           "switch_at")
SCHEME_OPTS = ("nohess", "nopred", "embnd", "gstop", "newtonk", "polewise")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (bool, int, str)) or o is None:
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else repr(o)
    try:
        return float(o)
    except Exception:                                    # noqa: BLE001
        return str(o)


class Out:
    def __init__(self, d):
        self.d = d
        os.makedirs(os.path.join(d, "states"), exist_ok=False)
        self.k = 0
        self.state_sha = []

    def state(self, u):
        import numpy as np
        a = np.asarray(u)
        assert a.dtype == np.float64, a.dtype
        p = os.path.join(self.d, "states", "s_%04d.npy" % self.k)
        np.save(p, a)
        self.state_sha.append(hashlib.sha256(a.tobytes()).hexdigest())
        self.k += 1

    def write(self, name, obj):
        with open(os.path.join(self.d, name), "w", encoding="utf-8") as fh:
            json.dump(jsonable(obj), fh, indent=1)


def check_ref_files():
    for p, want in REF_SHA.items():
        got = sha_file(p)
        assert got == want, ("reference file changed: STOP", p, got, want)


def pkg_files():
    out = {}
    for d, dirs, files in os.walk(PKG):
        dirs[:] = [x for x in dirs if x not in ("__pycache__", "results")]
        for f in files:
            if f.endswith(".py") or f.endswith(".json") or f in ("VERSION",):
                p = os.path.join(d, f)
                out[os.path.relpath(p, PKG).replace(os.sep, "/")] = sha_file(p)
    return out


def context(runner, case):
    """The production prelude of run_entry (x4_re31_v*.run_entry): recon UPWIND5, setup_process, make_ctx31, RK3
    forbidden.  runner: 'e31_run_x4r2' or 'e31_run_x4r2_v3' (read-only import)."""
    if E31C not in sys.path:
        sys.path.insert(0, E31C)
    import importlib
    R31 = importlib.import_module(runner)
    R31.REFMODE["legacy"] = False
    R31.RUN["recon"] = "UPWIND5"
    d0 = R31.setup_process(case)
    assert d0 is not None, "no GPU visible to JAX"
    cx = R31.make_ctx31(case)
    R31.forbid_rk3(cx)
    return R31, cx


def parse_M(m):
    """'200' -> 200 (int, as the runner's entry parser gives for x200), '7.5' / '7p5' -> 7.5."""
    m = str(m).replace("p", ".")
    v = float(m)
    return int(v) if v == int(v) and "." not in m else v


def parse_opts(s):
    opts = [o for o in (s or "").split("+") if o]
    for o in opts:
        assert o in SCHEME_OPTS or o == "allst", ("option not offered in the identity harness", o)
    return opts


# ------------------------------------------------------------------------------------------------ scheme
def run_scheme_ref(args, out):
    v = args.path[-2:]
    runner = "e31_run_x4r2" if v == "v2" else "e31_run_x4r2_v3"
    R31, cx = context(runner, args.case)
    sys.path.append(X4C)
    import importlib
    A = importlib.import_module("x4_re31_v2" if v == "v2" else "x4_re31_v3")
    assert os.path.dirname(os.path.abspath(A.__file__)) == X4C
    cfg = A.parse_opts(parse_opts(args.opts) + ["allst"])
    recs, logs = [], []
    R31.write_step = lambda eid, tag, rec: recs.append(dict(rec, _tag=tag))
    R31.save_state = lambda eid, c, u, tag="u": (out.state(u), "captured")[1]
    R31.log = lambda msg: logs.append(msg)
    mode = "n%d" % args.nint
    M = parse_M(args.M)
    eid = "%s|%s|x%s|%s" % (A.KIND, args.case, args.M, mode + "".join("+" + o for o in parse_opts(args.opts)))
    t0w = time.perf_counter()
    row = A.run(R31, cx, args.case, M, mode, cfg, eid)
    rows = [r for r in recs]
    return {"status": row.get("status"), "halvings": row.get("halvings"), "records": rows, "logs": logs[-50:],
            "acoustic_cfl_u0": row.get("acoustic_cfl_u0"), "wall_s": time.perf_counter() - t0w,
            "hess_mode": row.get("hess_mode"), "tangent_weight_f": row.get("tangent_weight_f"),
            "runner": runner, "adapter": A.__file__, "core": A.R.__file__}


def run_scheme_pkg(args, out):
    R31, cx = context("e31_run_x4r2_v3", args.case)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from integrators.rhs import jaxfluids_heat as JH
    from integrators.scheme import addons as PA
    from integrators.scheme import march as PM
    import integrators
    assert os.path.dirname(os.path.abspath(integrators.__file__)) == PKG
    h, u0, t0 = cx.S.h_rk3, cx.S.u, cx.S.t
    M = parse_M(args.M)
    dt = M * h
    nint = max(2, args.nint)                              # x4_re31 n_intervals for mode n<k>
    t_end = t0 + nint * M * h                            # the reference's expression, same association
    rule = "ramp4" if args.case in R31.HOT_CASES else "half2"
    smax = R31.make_smax(cx)
    acfl0 = JH.acoustic_cfl(smax, u0, dt, cx.ops.sc.dx)
    if acfl0 > JH.ACFL_MAX:
        return {"status": "not_run:outside_envelope_acoustic_cfl", "acoustic_cfl_u0": acfl0, "records": [],
                "halvings": []}
    prob = JH.Prob3D(cx, JH.norm_weights(R31.Z, u0))
    sw = {o: True for o in parse_opts(args.opts) if o != "allst"}
    sch = PA.build(prob, sw)
    try:
        uc = JH.unit_costs(prob, u0, dt)                 # as the reference driver (fail-soft, not numerics)
    except Exception as ex:                              # noqa: BLE001
        uc = {"unavailable": "%s: %s" % (type(ex).__name__, str(ex)[:300])}
    recs = []

    def on_start(S, srecs):
        prob.take()

    def on_step(S, rec, u_prev):
        rec["solves_summary"] = JH.summarize_solves(prob.take())
        out.state(S["u"])

    t0w = time.perf_counter()
    res = PM.march(sch, u0, t0, dt, t_end, start=rule, on_start=on_start, on_step=on_step,
                   on_fail=lambda ex, info: prob.take())
    status = res["status"]
    return {"status": status, "halvings": res["halvings"], "records": res["records"], "acoustic_cfl_u0": acfl0,
            "wall_s": time.perf_counter() - t0w, "hess_mode": prob.hess_mode,
            "tangent_weight_f": uc.get("tangent_weight_f"), "package_version": integrators.VERSION,
            "switches": PA.active(sw)}


# ------------------------------------------------------------------------------------------------ baselines
def _ctx_base(args):
    R31, cx = context("e31_run_x4r2_v3", args.case)
    Z = R31.Z
    return R31, cx, Z


def run_rk3(args, out):
    R31, cx, Z = _ctx_base(args)
    import jax
    h, u = cx.S.h_rk3, cx.S.u
    dt = parse_M(args.M) * h
    if args.path == "ref":
        fC, fG = Z.X.counted_rhs(cx)
        step = Z.X.build_rk3(fC, fG)
        src = Z.X.__file__
    else:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from integrators.baseline import rk3 as RK
        from integrators.rhs import jaxfluids_split as JS
        fC, fG, _ = JS.flow_rhs(cx)
        step = RK.make_rk3(fC, jit=jax.jit)
        src = RK.__file__
    for _ in range(args.nsteps):
        u = step(u, dt)
        out.state(u)
    return {"status": "ok", "dt": dt, "nsteps": args.nsteps, "source": src}


def run_split(args, out):
    R31, cx, Z = _ctx_base(args)
    import jax
    F, Y19 = Z.F, Z.Y19
    if not hasattr(Y19, "S6"):                           # e19's lazy jax imports (globals np, jax, C, S6, WK)
        Y19._imports()
    h, u = cx.S.h_rk3, cx.S.u
    cg, pic, kev = [], [], [0]
    if args.path == "ref":
        rk3f, _cond_prod, dt_ac, _cg = F.split_tools(cx, Z.TAU_SPLIT)
        cond = Y19.make_cond_nl(cx, cg, pic, kev)

        def sub(v, s):
            return F.split_substep(rk3f, cond, v, s)
        src = [F.__file__, Y19.__file__]
    else:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from integrators.baseline import rk3 as RK
        from integrators.baseline import strang as ST
        from integrators.rhs import jaxfluids_split as JS
        assert Y19.TAU == Z.TAU_SPLIT
        cond = JS.conduction(cx, Y19.S6._KERN, Y19.TAU, Y19.PIC_MAX, Y19.PIC_TOL, cg, pic, kev)
        _, _, fd = JS.flow_rhs(cx)
        flow = RK.make_rk3(fd, jit=jax.jit)
        dt_ac = JS.acoustic_dt_max(cx, F.WK._prims)

        def sub(v, s):
            return ST.strang_substep(cond, flow, v, s, sync=F.S6.sync)
        src = [ST.__file__, JS.__file__]
    dts = []
    for _ in range(args.nsteps):
        s = dt_ac(u)
        dts.append(s)
        u = sub(u, s)
        out.state(u)
    return {"status": "ok", "substeps": args.nsteps, "dt_ac": dts, "cg_its": cg, "picard": pic, "kev": kev[0],
            "h": h, "source": src}


def run_sbdf2(args, out):
    R31, cx, Z = _ctx_base(args)
    S6 = Z.S6
    assert hasattr(S6, "pred_sbdf2_exact"), S6.__file__
    ops = cx.ops
    h, u0 = cx.S.h_rk3, cx.S.u
    fC, fG = Z.X.counted_rhs(cx)
    un = Z.X.build_rk3(fC, fG)(u0, h)                    # u_n: one reference RK3 step (both paths)
    out.state(un)
    fn, fn1 = ops._f(un), ops._f(u0)
    dt = parse_M(args.M) * h
    tau = 1e-3
    if args.path == "ref":
        uP, info = S6.pred_sbdf2_exact(ops, un, u0, fn, fn1, dt, tau)
        rec = {k: info.get(k) for k in ("gmres_its", "gmres_status", "gmres_rel_residual", "matvecs")}
        src = S6.__file__
    else:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from integrators.baseline import sbdf2 as SB
        from integrators.rhs import jaxfluids_split as JS
        Lx, solve = JS.sbdf2_solver(ops, un, dt, tau, S6)
        uP, b, extra = SB.sbdf2_step(un, u0, fn, fn1, dt, Lx, solve)
        r = extra[0] if extra else {}
        rec = {"gmres_its": r.get("its"), "gmres_status": r.get("status"), "gmres_rel_residual": r.get("rel_residual"),
               "matvecs": r.get("matvecs")}
        src = SB.__file__
    out.state(uP)
    return {"status": "ok", "dt": dt, "tau": tau, "solve": rec, "source": src}


# ------------------------------------------------------------------------------------------------ compare
def _load(d):
    import numpy as np
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    res = json.load(open(os.path.join(d, "records.json"), encoding="utf-8"))
    sd = os.path.join(d, "states")
    st = [np.load(os.path.join(sd, f)) for f in sorted(os.listdir(sd))]
    return meta, res, st


def compare(a, b, outp):
    ma, ra, sa = _load(a)
    mb, rb, sb = _load(b)
    diffs = []
    assert ma["what"] == mb["what"] and ma["case"] == mb["case"], (ma, mb)
    if len(sa) != len(sb):
        diffs.append("number of states %d vs %d" % (len(sa), len(sb)))
    for i, (x, y) in enumerate(zip(sa, sb)):
        if not (x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()):
            import numpy as np
            diffs.append("state %d differs (max |diff| %.3e)" % (i, float(np.max(np.abs(x - y)))))
    if ra.get("status") != rb.get("status"):
        diffs.append("status %s vs %s" % (ra.get("status"), rb.get("status")))
    exercised = len(sa) > 0 and len(sa) == len(sb)
    if ma["what"] == "scheme":
        keys = SCHEME_KEYS + (V3_KEYS if "v2" not in (ma["path"], mb["path"]) else ())
        xa = [r for r in ra["records"] if "fail" not in r or "status" in r]
        xb = [r for r in rb["records"] if "fail" not in r or "status" in r]
        acc_a = [r for r in xa if r.get("status", "accepted") not in ("failed_attempt", "discarded_substep")]
        acc_b = [r for r in xb if r.get("status", "accepted") not in ("failed_attempt", "discarded_substep")]
        if len(acc_a) != len(acc_b):
            diffs.append("accepted records %d vs %d" % (len(acc_a), len(acc_b)))
        for i, (x, y) in enumerate(zip(acc_a, acc_b)):
            for k in keys:
                if x.get(k) != y.get(k):
                    diffs.append("record %d key %s: %r vs %r" % (i, k, x.get(k), y.get(k)))
        if "v2" not in (ma["path"], mb["path"]):
            fa = [r for r in xa if r.get("status") in ("failed_attempt", "discarded_substep")]
            fb = [r for r in xb if r.get("status") in ("failed_attempt", "discarded_substep")]
            if len(fa) != len(fb):
                diffs.append("failed-attempt records %d vs %d" % (len(fa), len(fb)))
            for i, (x, y) in enumerate(zip(fa, fb)):
                for k in ("status", "dt", "t", "fail", "loop", "modes", "rho", "n_f", "n_J", "n_S", "n_krylov",
                          "n_switch", "krylov_per_corr"):
                    if x.get(k) != y.get(k):
                        diffs.append("failed record %d key %s: %r vs %r" % (i, k, x.get(k), y.get(k)))
        ha = [(h_.get("reason"), h_.get("dt_before")) for h_ in (ra.get("halvings") or [])]
        hb = [(h_.get("reason"), h_.get("dt_before")) for h_ in (rb.get("halvings") or [])]
        if ha != hb:
            diffs.append("halvings %r vs %r" % (ha, hb))
        exercised = exercised and len(acc_a) > 0
        summary = {"accepted_records": len(acc_a), "n_f": [sum(r.get("n_f") or 0 for r in acc_a),
                                                           sum(r.get("n_f") or 0 for r in acc_b)],
                   "n_krylov": [sum(r.get("n_krylov") or 0 for r in acc_a), sum(r.get("n_krylov") or 0 for r in acc_b)],
                   "n_corr": [sum(r.get("n_corr") or 0 for r in acc_a), sum(r.get("n_corr") or 0 for r in acc_b)],
                   "halvings": len(ha)}
    else:
        for k in ("cg_its", "picard", "kev", "dt_ac", "solve"):
            if ra.get(k) != rb.get(k):
                diffs.append("%s: %r vs %r" % (k, ra.get(k), rb.get(k)))
        summary = {k: ra.get(k) for k in ("cg_its", "kev", "dt_ac", "solve") if k in ra}
    verdict = "IDENTICAL" if exercised and not diffs else ("DIFFERENT" if diffs else "NOT_EXERCISED")
    rep = {"verdict": verdict, "a": a, "b": b, "what": ma["what"], "case": ma["case"], "paths": [ma["path"], mb["path"]],
           "n_states": [len(sa), len(sb)], "state_sha256_a": ra.get("state_sha256"),
           "state_sha256_b": rb.get("state_sha256"), "status": [ra.get("status"), rb.get("status")],
           "differences": diffs[:200], "summary": summary}
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(jsonable(rep), fh, indent=1)
    print("== %s %s %s vs %s: %s (%d states%s)" % (ma["what"], ma["case"], ma["path"], mb["path"], verdict, len(sa),
                                                   "; " + "; ".join(diffs[:5]) if diffs else ""))
    return {"IDENTICAL": 0, "DIFFERENT": 1, "NOT_EXERCISED": 2}[verdict]


def preflight():
    """No jax: the reference shas, the package imports pure-python, the reference modules import jax-free."""
    check_ref_files()
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import integrators
    from integrators.scheme import rhem2, march, addons  # noqa: F401
    from integrators.rhs import jaxfluids_heat, jaxfluids_split  # noqa: F401
    from integrators.baseline import rk3, strang, sbdf2  # noqa: F401
    sys.path.append(X4C)
    import x4_re31_v2, x4_re31_v3  # noqa: F401
    assert "jax" not in sys.modules, "a module imported jax at import time"
    assert os.path.dirname(os.path.abspath(integrators.__file__)) == PKG, integrators.__file__
    print("== preflight ok: references sha-checked, package %s imports jax-free (%d package files)"
          % (integrators.VERSION, len(pkg_files())))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--what", required=True, choices=("scheme", "rk3", "split", "sbdf2"))
    r.add_argument("--path", required=True, choices=("ref_v2", "ref_v3", "pkg", "ref"))
    r.add_argument("--case", required=True)
    r.add_argument("--M", default="1")
    r.add_argument("--nint", type=int, default=3)
    r.add_argument("--nsteps", type=int, default=4)
    r.add_argument("--opts", default="")
    r.add_argument("--out", required=True)
    sp.add_parser("preflight")
    c = sp.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "compare":
        sys.exit(compare(a.a, a.b, a.out))
    if a.cmd == "preflight":
        sys.exit(preflight())
    check_ref_files()
    if a.what == "scheme":
        assert a.path in ("ref_v2", "ref_v3", "pkg"), a.path
    else:
        assert a.path in ("ref", "pkg"), a.path
    out = Out(a.out)
    meta = {"what": a.what, "path": a.path, "case": a.case, "M": a.M, "nint": a.nint, "nsteps": a.nsteps,
            "opts": a.opts, "xla_flags": os.environ.get("XLA_FLAGS"), "job": os.environ.get("SLURM_JOB_ID"),
            "node": os.environ.get("SLURMD_NODENAME"), "reference_sha256": {os.path.relpath(p, ROOT): s
                                                                           for p, s in REF_SHA.items()},
            "package_sha256": pkg_files(), "python": sys.version}
    t0 = time.perf_counter()
    try:
        fn = {"scheme": run_scheme_pkg if a.path == "pkg" else run_scheme_ref, "rk3": run_rk3, "split": run_split,
              "sbdf2": run_sbdf2}[a.what]
        res = fn(a, out)
    except Exception as ex:                              # noqa: BLE001  recorded: compare reports it
        import traceback
        res = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
               "traceback": traceback.format_exc()[-4000:], "records": [], "halvings": []}
    import jax
    meta.update(gpu=str(jax.devices()[0].device_kind), x64=bool(jax.config.read("jax_enable_x64")),
                wall_s=time.perf_counter() - t0, jax_version=jax.__version__)
    res["state_sha256"] = out.state_sha
    out.write("meta.json", meta)
    out.write("records.json", res)
    print("== run %s %s %s: status %s, %d states, %.1f s" % (a.what, a.path, a.case, res.get("status"), out.k,
                                                             meta["wall_s"]))
    sys.exit(0 if not str(res.get("status", "")).startswith("error") else 3)


if __name__ == "__main__":
    main()
