"""Warm-started shifted solves + the E^-1 action audit (design note item (h), no ML), one case per process:

    python -B ws_run.py run   --case C --mode cold|warm --M a,b [--steps 20] [--repeats 2] --root R
    python -B ws_run.py smoke --case C --M m --steps n --out F.json [--warm on|off] [--code-root T] [--save-state F.npy]
    python -B ws_run.py table --root R

What one run is: the three-step scheme under the 1-D data-lane rules (integrators/scheme/rhem3.RULES_1D: rational
predictor, first step = estimate at the predictor, L at the iterate after every pass + up to 3 slow-pass refreshes, NO
Newton, pass cap 60 with the iterate kept, a failing step redone by one-step sub-steps h/16, h/16, h/8, h/4, h/2) from the
case's t0 with the 1-D ramp start (levels t0 + dt, t0 + 2 dt, t0 + 3 dt), then --steps three-step steps of dt = M h_RK3
exactly (the stability probe's march: t_end = t0 + (3 + steps) dt).  Mode 'cold' = the scheme as it is (option
warm_start not passed: its default 'off'); mode 'warm' = warm_start 'on': every shifted solve (real and complex pole of
E^-1) starts from the previous solve of the same shift, role family and dt.  Nothing else differs.

Per (case, mode, M): one first run (compiles; the errors against the stored RK3 reference at every reference point the
march passes are taken in this run) and --repeats timed runs (no host work beyond the scheme's own); wall = median of
the timed runs.  Recorded: walls, the solves' own wall, peak GPU memory of the process, status, sub-step fallbacks,
passes per step, L refreshes, the E^-1 action audit by role (rhem3.RHEM3.action_audit: actions, solves, Krylov
iterations = V-cycles, operator applications, warm guesses tried / kept), the ledger (priced keys + warm_resid info),
the end state's sha256 (saved as .npy for the cold-vs-warm difference).  The warm process, when the cold state of the
same rung exists, records |u_warm - u_cold| / |u_cold| in the scheme norm.

Outputs (<what>/<campaign>/<sub>, R = experiments/S5_3d/warmstart/warmstart_20261022):
    R/json/<case>__<mode>__M<M>.json   one per rung (the finished marker: a rerun skips it)
    R/states/<case>__<mode>__M<M>.npy  end state (float64)
    R/md/WARMSTART_TABLE.md, R/json/warmstart_table.json   (table)
smoke: one run (no timing repeats), prints and writes the end-state sha256, the ledger and the audit; with --code-root
the scheme, adapter and driver are imported from that tree (the bit-identity check against the previous deployed tree).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN = "warmstart_20261022"


def _paths(code_root=None):
    """import the driver stack from code_root (default: this tree)"""
    if code_root:
        code = os.path.join(os.path.abspath(code_root), "experiments", "S5_3d", "code")
        sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
        for d in (os.path.abspath(code_root), code):
            if d not in sys.path:
                sys.path.insert(0, d)
    elif HERE not in sys.path:
        sys.path.insert(0, HERE)
    import s5_run as S5                                  # noqa: E402  (deterministic XLA flag; jax-free at import)
    return S5


def _tag(M):
    return ("%g" % M).replace(".", "p")


def _sha(u):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(u, dtype=np.float64)).tobytes()).hexdigest()


def one_run(S5, case, M, steps, warm, obs=None):
    """one march; warm None = the option not passed at all (the tree may predate it), False = 'off', True = 'on'"""
    from integrators.scheme import rhem3 as R3, march3 as M3
    import numpy as np
    dt = float(M) * case.h
    t_end = case.t0 + (3 + int(steps)) * dt
    o = dict(R3.RULES_1D)
    if warm is not None:
        o["warm_start"] = "on" if warm else "off"
    sch = R3.RHEM3(case.prob, **o)
    steps_l, solve_wall = [], [0.0]
    r0 = []

    def eat():
        ss = case.prob.take()
        for s in ss:
            solve_wall[0] += float(s.get("wall_s") or 0.0)
            if s.get("warm") and s.get("r0_rel") is not None:
                r0.append(float(s["r0_rel"]))

    def on_step(S, rec, u_prev):
        eat()
        steps_l.append({"t": float(S["t"]), "npass": rec.get("npass"), "fallback": bool(rec.get("substep_fallback")),
                        "stop": rec.get("stop"), "nLrefresh_pass": int(rec.get("n_Lrefresh_pass", 0) or 0)})
        if obs is not None:
            obs(S["t"], S["u"])

    def on_start(S, recs):
        eat()
        if obs is not None:
            obs(S["t"], S["u"])

    case.prob.take()
    t1 = time.perf_counter()
    res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", max_halvings=0, on_step=on_step,
                   on_start=on_start, on_fail=lambda ex, info: eat())
    u = res["u"]
    S5._block(u)
    wall = time.perf_counter() - t1
    c = sch.cnt.d
    pp = [s["npass"] for s in steps_l if s["npass"] is not None and not s["fallback"]]
    audit = sch.action_audit() if hasattr(sch, "action_audit") else None
    r0s = sorted(r0)
    info = {"status": res["status"], "fail_reason": res.get("fail_reason"), "t_end": float(res["t"]),
            "t_end_planned": t_end, "steps_done": len(steps_l), "nsubfb": int(c.get("n_subfb", 0)),
            "rejected_regime": S5.rejected_regime(int(c.get("n_subfb", 0)), len(steps_l)),
            "nLrefresh": int(c.get("n_Lrefresh", 0)), "nLrefresh_pass": int(c.get("n_Lrefresh_pass", 0)),
            "nLrefresh_sub": int(c.get("n_Lrefresh_sub", 0)), "nswitch": int(c.get("n_switch", 0)),
            "n_pass": int(c.get("n_pass", 0)), "n_actions": int(c.get("n_actions", 0)),
            "passes_per_step": pp, "passes_mean": (sum(pp) / len(pp)) if pp else None, "steps": steps_l,
            "audit": audit, "ledger": sch.led.totals_by_key(), "ledger_by_comp": sch.led.totals_by_comp(),
            "counters": dict(c), "solve_wall_s": solve_wall[0], "retraces": sch.retrace.retraced(),
            "warm_r0_rel": ({"n": len(r0s), "median": r0s[len(r0s) // 2], "max": r0s[-1]} if r0s else None),
            "scheme_options": {k: sch.o[k] for k in sorted(sch.o)},
            "finite_end": bool(np.all(np.isfinite(np.asarray(u)))), "sha256_end": _sha(u)}
    return u, wall, info


def run_rung(S5, case, M, steps, warm, repeats):
    import numpy as np
    errs = {}

    def obs(tt, uu):                                     # errors at every reference point the march passes
        cc = (tt - case.t0) / case.h
        if abs(cc - round(cc)) < 1e-6:
            e = case.err(int(round(cc)), uu)
            if e is not None:
                errs[int(round(cc))] = e
    dt = float(M) * case.h
    row = {"case": case.name, "mode": "warm" if warm else "cold", "M": M, "dt": dt, "h_rk3": case.h, "t0": case.t0,
           "dx": case.dx, "steps_planned": int(steps), "Nt": 3 + int(steps), "T": case.t0 + (3 + int(steps)) * dt,
           "c_T": (3 + int(steps)) * float(M), "acoustic_cfl_t0": float(case.smax(case.u0)) * dt / min(case.dx),
           "rules": "1d", "start": "ramp1d"}
    u, w0, info0 = one_run(S5, case, M, steps, warm, obs=obs)
    row["wall_first_s"] = w0
    row["errors"] = errs
    if errs:
        cl = max(errs)
        row["err_last"] = {"c": cl, "e": errs[cl]}
    walls, solve_walls, shas, auds = [], [], [], []
    info = info0
    for _ in range(int(repeats)):
        u2, w, info = one_run(S5, case, M, steps, warm)
        walls.append(w)
        solve_walls.append(info["solve_wall_s"])
        shas.append(info["sha256_end"])
        auds.append(json.dumps(info["audit"], sort_keys=True))
    row.update(info)
    row["walls_s"] = walls
    row["wall_s"] = sorted(walls)[len(walls) // 2] if walls else w0
    row["solve_walls_s"] = solve_walls
    row["solve_wall_s"] = sorted(solve_walls)[len(solve_walls) // 2] if solve_walls else info0["solve_wall_s"]
    row["end_identical_over_runs"] = len(set(shas + [info0["sha256_end"]])) == 1
    row["audit_identical_over_runs"] = len(set(auds + [json.dumps(info0["audit"], sort_keys=True)])) == 1
    import jaxstats
    row["peak_memory_process"] = jaxstats.peak_memory()
    row["end_state"] = u
    return row


def cmd_run(a):
    S5 = _paths()
    root = a.root
    for sub in ("json", "states", "md"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    Ms = [float(x) if "." in x else int(x) for x in a.M.split(",") if x]
    warm = a.mode == "warm"
    todo = []
    for M in Ms:
        jp = os.path.join(root, "json", "%s__%s__M%s.json" % (a.case, a.mode, _tag(M)))
        if os.path.exists(jp):
            print("== %s %s M %g: SKIP (finished)" % (a.case, a.mode, M), flush=True)
        else:
            todo.append((M, jp))
    if not todo:
        return 0
    t1 = time.perf_counter()
    case = S5.Case(a.case, refs=True)
    import jax
    ctx = {"context_s": time.perf_counter() - t1, "gpu": str(jax.devices()[0].device_kind), "jax": jax.__version__,
           "x64": bool(jax.config.read("jax_enable_x64")), "xla_flags": os.environ.get("XLA_FLAGS"),
           "job": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME")}
    print("== %s %s: context %.1f s on %s" % (a.case, a.mode, ctx["context_s"], ctx["gpu"]), flush=True)
    rc = 0
    for M, jp in todo:
        try:
            row = run_rung(S5, case, M, a.steps, warm, a.repeats)
            u = row.pop("end_state")
            import numpy as np
            sp = os.path.join(root, "states", "%s__%s__M%s.npy" % (a.case, a.mode, _tag(M)))
            tmp = sp[:-4] + ".tmp.%d.npy" % os.getpid()
            np.save(tmp, np.asarray(u, dtype=np.float64))
            os.replace(tmp, sp)
            row["state_file"] = sp
            other = os.path.join(root, "states", "%s__%s__M%s.npy" % (a.case, "cold" if warm else "warm", _tag(M)))
            if os.path.exists(other):
                import jax.numpy as jnp
                uo = jnp.asarray(np.load(other))
                nrm = float(case.prob.norm(uo))
                row["rel_diff_vs_other_mode"] = float(case.prob.norm(u - uo)) / nrm if nrm > 0 else None
                row["bit_identical_vs_other_mode"] = _sha(uo) == row["sha256_end"]
            row["context"] = ctx
        except Exception as ex:                          # noqa: BLE001  (no marker: retried on resubmission)
            row = {"case": a.case, "mode": a.mode, "M": M, "status": "error:%s" % type(ex).__name__,
                   "error": str(ex)[:2000], "traceback": traceback.format_exc()[-4000:]}
            rc = 1
            print("== %s %s M %g: ERROR %s" % (a.case, a.mode, M, row["error"][:300]), flush=True)
            continue
        S5.write_json_atomic(jp, row)
        au = (row.get("audit") or {}).get("total") or {}
        print("== %s %s M %g: %s, steps %d, sub-step fallbacks %d, actions %s, Krylov r/c %s/%s, wall %.1f s "
              "(solves %.1f s), err_last %s, diff vs other mode %s" % (
                  a.case, a.mode, M, row["status"], row["steps_done"], row["nsubfb"], au.get("actions"),
                  au.get("krylov_r"), au.get("krylov_c"), row["wall_s"], row["solve_wall_s"], row.get("err_last"),
                  row.get("rel_diff_vs_other_mode")), flush=True)
    return rc


def cmd_smoke(a):
    S5 = _paths(a.code_root)
    import integrators
    t1 = time.perf_counter()
    case = S5.Case(a.case, refs=False)
    M = float(a.M) if "." in a.M else int(a.M)
    warm = None if a.warm == "absent" else (a.warm == "on")
    u, wall, info = one_run(S5, case, M, a.steps, warm)
    import numpy as np
    out = {"case": a.case, "M": M, "steps": a.steps, "warm": a.warm, "code_root": a.code_root or "this tree",
           "s5_run_file": S5.__file__, "integrators_file": integrators.__file__, "wall_s": wall,
           "total_s": time.perf_counter() - t1}
    out.update({k: info[k] for k in ("status", "sha256_end", "ledger", "counters", "audit", "nsubfb", "passes_per_step",
                                     "steps_done", "finite_end")})
    if a.save_state:
        np.save(a.save_state, np.asarray(u, dtype=np.float64))
    if a.compare_state and os.path.exists(a.compare_state):
        import jax.numpy as jnp
        uo = jnp.asarray(np.load(a.compare_state))
        out["rel_diff_vs_compare"] = float(case.prob.norm(u - uo)) / float(case.prob.norm(uo))
    S5.write_json_atomic(a.out, out)
    au = (info.get("audit") or {}).get("total") or {}
    print("== smoke %s M %g steps %d warm=%s (%s): %s sha256 %s  actions %s  Krylov r/c %s/%s  wall %.1f s%s" % (
        a.case, M, a.steps, a.warm, out["code_root"], info["status"], info["sha256_end"], au.get("actions"),
        au.get("krylov_r"), au.get("krylov_c"), wall,
        ("  rel diff %.3g" % out["rel_diff_vs_compare"]) if "rel_diff_vs_compare" in out else ""), flush=True)
    return 0 if str(info["status"]).startswith("ok") and info["finite_end"] else 1


def smoke_compare(a):
    """two smoke jsons: identical end-state sha256, ledger and counters -> exit 0, else 1"""
    A, B = json.load(open(a.a)), json.load(open(a.b))
    same = {k: A.get(k) == B.get(k) for k in ("sha256_end", "ledger", "counters", "status")}
    ok = all(same.values())
    print("== bit-identity %s vs %s: %s  %s" % (A.get("code_root"), B.get("code_root"), "IDENTICAL" if ok else
                                                "DIFFERENT", same), flush=True)
    return 0 if ok else 1


def _pct(c, w):
    try:
        return 100.0 * (float(c) - float(w)) / float(c) if float(c) else None
    except (TypeError, ValueError):
        return None


def cmd_table(a):
    import glob
    rows = {}
    for p in sorted(glob.glob(os.path.join(a.root, "json", "*__*__M*.json"))):
        r = json.load(open(p))
        rows[(r["case"], float(r["M"]), r["mode"])] = r
    keys = sorted({(c, M) for (c, M, _) in rows})
    g = lambda x, f="%.3g": "-" if x is None else (f % x)   # noqa: E731
    L = ["# Warm-started shifted solves: cold vs warm per (case, M)", "",
         "The three-step scheme, 1-D data-lane rules, ramp start then the probe's steps; cold = every shifted solve "
         "starts from 0, warm = from the previous solve of the same shift, role family and dt. Krylov = GMRES "
         "iterations (one V-cycle each), real + complex. Saved = (cold - warm) / cold. Wall = median of the timed runs. "
         "Error = scheme norm against the RK3 reference at the last reference point the march passes (c). Difference = "
         "|u_warm - u_cold| / |u_cold| at the end.", "",
         "| case | M | dt | steps | sub-step fallbacks c/w | actions c/w | Krylov c/w | Krylov saved | operator appl. c/w "
         "| wall c/w s | wall saved | solve wall c/w s | error c/w (at c) | difference | peak GPU MB c/w |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for c, M in keys:
        C, W = rows.get((c, M, "cold"), {}), rows.get((c, M, "warm"), {})
        ac, aw = ((C.get("audit") or {}).get("total") or {}), ((W.get("audit") or {}).get("total") or {})
        kc = (ac.get("krylov_r", 0) + ac.get("krylov_c", 0)) if ac else None
        kw = (aw.get("krylov_r", 0) + aw.get("krylov_c", 0)) if aw else None
        bc = (ac.get("Bapply_r", 0) + ac.get("Bapply_c", 0)) if ac else None
        bw = (aw.get("Bapply_r", 0) + aw.get("Bapply_c", 0)) if aw else None
        ec, ew = (C.get("err_last") or {}), (W.get("err_last") or {})
        pm = lambda r: ((r.get("peak_memory_process") or {}).get("peak_bytes_in_use") or 0) / 2 ** 20 or None  # noqa: E731
        d = {"case": c, "M": M, "dt": C.get("dt") or W.get("dt"), "steps": C.get("steps_done"),
             "nsubfb": [C.get("nsubfb"), W.get("nsubfb")], "actions": [ac.get("actions"), aw.get("actions")],
             "krylov": [kc, kw], "krylov_saved_pct": _pct(kc, kw), "Bapply": [bc, bw], "Bapply_saved_pct": _pct(bc, bw),
             "wall_s": [C.get("wall_s"), W.get("wall_s")], "wall_saved_pct": _pct(C.get("wall_s"), W.get("wall_s")),
             "solve_wall_s": [C.get("solve_wall_s"), W.get("solve_wall_s")],
             "solve_wall_saved_pct": _pct(C.get("solve_wall_s"), W.get("solve_wall_s")),
             "err_last": [ec, ew], "rel_diff": W.get("rel_diff_vs_other_mode"), "peak_MB": [pm(C), pm(W)],
             "audit_cold": C.get("audit"), "audit_warm": W.get("audit"), "status": [C.get("status"), W.get("status")]}
        out.append(d)
        L.append("| %s | %g | %s | %s | %s/%s | %s/%s | %s/%s | %s | %s/%s | %s/%s | %s | %s/%s | %s/%s (c=%s) | %s | %s/%s |" % (
            c, M, g(d["dt"]), g(d["steps"], "%d"), g(d["nsubfb"][0], "%d"), g(d["nsubfb"][1], "%d"),
            g(d["actions"][0], "%d"), g(d["actions"][1], "%d"), g(kc, "%d"), g(kw, "%d"), g(d["krylov_saved_pct"], "%.1f%%"),
            g(bc, "%d"), g(bw, "%d"), g(d["wall_s"][0], "%.1f"), g(d["wall_s"][1], "%.1f"), g(d["wall_saved_pct"], "%.1f%%"),
            g(d["solve_wall_s"][0], "%.1f"), g(d["solve_wall_s"][1], "%.1f"), g(ec.get("e")), g(ew.get("e")),
            ec.get("c", "-"), g(d["rel_diff"]), g(d["peak_MB"][0], "%.0f"), g(d["peak_MB"][1], "%.0f")))
    L += ["", "## E^-1 actions and Krylov iterations by role (cold / warm)", "",
          "Roles: pass = Picard passes of accepted formula steps; refresh = slow-pass L refreshes; pred = the rational "
          "predictor; est = the embedded estimate at the accepted state; est_first = the first step's estimate at the "
          "predictor; start = the ramp start (all its sub-steps); substep = the one-step sub-steps of a sub-step fallback; "
          "rejected_<role> = the work of a formula attempt that was then redone by sub-steps.", "",
          "| case | M | role | actions c/w | Krylov real c/w | Krylov complex c/w | warm guesses kept / tried |",
          "|---|---|---|---|---|---|---|"]
    for d in out:
        A0, A1 = d["audit_cold"] or {}, d["audit_warm"] or {}
        for role in sorted(set(A0) | set(A1), key=lambda r: (r == "total", r)):
            x, y = A0.get(role, {}), A1.get(role, {})
            L.append("| %s | %g | %s | %s/%s | %s/%s | %s/%s | %s / %s |" % (
                d["case"], d["M"], role, x.get("actions", "-"), y.get("actions", "-"), x.get("krylov_r", "-"),
                y.get("krylov_r", "-"), x.get("krylov_c", "-"), y.get("krylov_c", "-"),
                (y.get("warm_used_r", 0) + y.get("warm_used_c", 0)) if y else "-",
                (y.get("warm_tried_r", 0) + y.get("warm_tried_c", 0)) if y else "-"))
    os.makedirs(os.path.join(a.root, "md"), exist_ok=True)
    os.makedirs(os.path.join(a.root, "json"), exist_ok=True)
    open(os.path.join(a.root, "md", "WARMSTART_TABLE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    tmp = os.path.join(a.root, "json", "warmstart_table.json.tmp.%d" % os.getpid())
    json.dump(out, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, os.path.join(a.root, "json", "warmstart_table.json"))
    print("\n".join(L))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--mode", required=True, choices=("cold", "warm"))
    r.add_argument("--M", required=True)
    r.add_argument("--steps", type=int, default=20)
    r.add_argument("--repeats", type=int, default=2)
    r.add_argument("--root", required=True)
    s = sp.add_parser("smoke")
    s.add_argument("--case", required=True)
    s.add_argument("--M", required=True)
    s.add_argument("--steps", type=int, default=2)
    s.add_argument("--warm", choices=("absent", "off", "on"), default="absent")
    s.add_argument("--code-root", default="")
    s.add_argument("--out", required=True)
    s.add_argument("--save-state", default="")
    s.add_argument("--compare-state", default="")
    c = sp.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    t = sp.add_parser("table")
    t.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "smoke":
        return cmd_smoke(a)
    if a.cmd == "compare":
        return smoke_compare(a)
    return cmd_table(a)


if __name__ == "__main__":
    sys.exit(main())
