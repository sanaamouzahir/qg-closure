"""Laptop check of the warm-start option on the REAL 3-D solve path (laptop JAX venv, CPU, 16^3 ctx16 wiring cases):

    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/code/test_warmstart_real.py --old-tree <dir> [--orcd-sha F]
        [--overlay D] [--cases TGV16,SLAB16] [--M 2] [--steps 5]

Real modules: L3D (rhs/jaxfluids_heat) builds on e6_core.EnergyRow / Kernels and x3_heatpc's multigrid; ctx16 on
e2_wrapper, e6_core, e17_gpu.register_upwind5.  --orcd-sha = the ORCD sha256 list of experiments/*/code/*.py (fetched
read-only); every experiments module the children load must match it, except the files in --overlay (ORCD copies,
fetched read-only, put first on the path).  Lesson 22 Oct: laptop stubs passed and three ORCD jobs failed.

One child process per (tree, option) and case, the 1-D rules + ramp start, then `steps` steps of dt = M h_RK3:
  old tree (HEAD before the change, option absent) | new tree option absent | new tree 'off' | new tree 'on'
Asserted: old == new absent == new off, bit for bit (end-state sha256, ledger keys, counters); 'on': status ok, finite,
error against the RK3 reference within 1.05x of cold + 1e-9 (absolute), |u_on - u_off| / |u_off| <= 1e-7, Krylov
iterations (real + complex) strictly fewer, the same number of E^-1 actions +- 10 %, the ledger carries warm_resid.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LAPTOP_EXP = r"C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments"


def child(a):
    root = os.path.abspath(a.tree)
    exp = os.environ.get("INTEGRATORS_EXPERIMENTS", LAPTOP_EXP)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
    for d in (os.path.join(exp, "E15_final_config_validation", "code"), os.path.join(exp, "E6_scheme_ml_free", "code"),
              os.path.join(exp, "E17_tgv_linear_weights", "code")):     # (an overlay e17_gpu finds E15 through the path)
        sys.path.insert(0, d)
    if a.overlay:
        sys.path.insert(0, os.path.abspath(a.overlay))
    for d in (root, os.path.join(root, "experiments", "S5_3d", "code")):
        sys.path.insert(0, d)
    import s5_run as S5
    from integrators.scheme import rhem3 as R3, march3 as M3
    import numpy as np
    case = S5.Case(a.case, refs=a.refs == "on")
    o = dict(R3.RULES_1D)
    if a.warm != "absent":
        o["warm_start"] = a.warm
    sch = R3.RHEM3(case.prob, **o)
    dt = a.M * case.h
    errs = {}

    def obs(S, *_):
        c = (S["t"] - case.t0) / case.h
        if a.refs == "on" and abs(c - round(c)) < 1e-6:
            e = case.err(int(round(c)), S["u"])
            if e is not None:
                errs[int(round(c))] = e
    res = M3.march(sch, case.u0, case.t0, dt, case.t0 + (3 + a.steps) * dt, start="ramp1d", max_halvings=0,
                   on_step=lambda S, rec, up: (case.prob.take(), obs(S)), on_start=lambda S, r: (case.prob.take(), obs(S)))
    u = np.asarray(res["u"], dtype=np.float64)
    np.save(a.state, u)
    mods = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None) or ""
        if f.endswith(".py") and (os.path.abspath(f).startswith(os.path.abspath(exp)) or
                                  (a.overlay and os.path.abspath(f).startswith(os.path.abspath(a.overlay)))):
            mods[os.path.abspath(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    out = {"tree": root, "warm": a.warm, "case": a.case, "status": res["status"], "finite": bool(np.all(np.isfinite(u))),
           "sha256_end": hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest(),
           "ledger": sch.led.totals_by_key(), "counters": dict(sch.cnt.d),
           "audit": sch.action_audit() if hasattr(sch, "action_audit") else None, "errors": errs,
           "norm_end": float(case.prob.norm(res["u"])), "modules": mods,
           "s5_run": S5.__file__, "rhem3": R3.__file__}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--tree", default=NEW)
    ap.add_argument("--old-tree", default="")
    ap.add_argument("--case", default="TGV16")
    ap.add_argument("--cases", default="TGV16,SLAB16")
    ap.add_argument("--warm", default="absent")
    ap.add_argument("--refs", default="on")
    ap.add_argument("--M", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--overlay", default="")
    ap.add_argument("--orcd-sha", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--state", default="")
    a = ap.parse_args()
    if a.child:
        return child(a)
    assert a.old_tree and os.path.isdir(a.old_tree), "--old-tree <dir> (git archive of the commit before the change)"
    orcd = {}
    if a.orcd_sha:
        for ln in open(a.orcd_sha):
            h, f = ln.split(None, 1)
            orcd[os.path.normpath(f.strip().lstrip("*").lstrip("./"))] = h
    tmp = tempfile.mkdtemp(prefix="wsreal_")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", INTEGRATORS_EXPERIMENTS=LAPTOP_EXP)
    fails = []
    for case in a.cases.split(","):
        R = {}
        for tag, tree, warm in (("old", a.old_tree, "absent"), ("absent", NEW, "absent"), ("off", NEW, "off"),
                                ("on", NEW, "on")):
            js, st = os.path.join(tmp, "%s_%s.json" % (case, tag)), os.path.join(tmp, "%s_%s.npy" % (case, tag))
            cmd = [sys.executable, "-B", os.path.abspath(__file__), "--child", "--tree", tree, "--case", case, "--warm",
                   warm, "--M", str(a.M), "--steps", str(a.steps), "--out", js, "--state", st,
                   "--refs", "off" if tag == "old" else "on"] + (["--overlay", a.overlay] if a.overlay else [])
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=tmp)
            if r.returncode != 0:
                print(r.stdout[-2000:], r.stderr[-4000:])
                raise SystemExit("child %s %s failed" % (case, tag))
            R[tag] = json.load(open(js))
            R[tag]["state"] = st
        import numpy as np
        old, ab, off, on = R["old"], R["absent"], R["off"], R["on"]
        for k in ("sha256_end", "ledger", "counters", "status"):
            for x, nm in ((ab, "new/absent"), (off, "new/off")):
                if old[k] != x[k]:
                    fails.append("%s: old != %s in %s" % (case, nm, k))
        uo, uw = np.load(off["state"]), np.load(on["state"])
        rel = float(np.linalg.norm(uw - uo) / np.linalg.norm(uo))
        ta, tw = off["audit"]["total"], on["audit"]["total"]
        kc, kw = ta["krylov_r"] + ta["krylov_c"], tw["krylov_r"] + tw["krylov_c"]
        ec = max(off["errors"].items(), key=lambda kv: int(kv[0])) if off["errors"] else None
        ew = on["errors"].get(ec[0]) if ec else None
        print("%s: old == new(absent) == new(off) bit for bit: %s | on: status %s, Krylov %d -> %d (%.1f%% saved), "
              "actions %d -> %d, warm kept %d of %d, |u_on - u_off|/|u_off| %.2e, error at c=%s: %.3e (cold) %.3e (warm)" % (
                  case, not [f for f in fails if f.startswith(case + ":")], on["status"], kc, kw,
                  100.0 * (kc - kw) / max(kc, 1), ta["actions"], tw["actions"],
                  tw["warm_used_r"] + tw["warm_used_c"], tw["warm_tried_r"] + tw["warm_tried_c"], rel,
                  ec[0] if ec else "-", ec[1] if ec else float("nan"), ew if ew is not None else float("nan")))
        if not (str(on["status"]).startswith("ok") and on["finite"]):
            fails.append("%s: warm run status %s finite %s" % (case, on["status"], on["finite"]))
        if not kw < kc:
            fails.append("%s: Krylov not reduced (%d -> %d)" % (case, kc, kw))
        if abs(tw["actions"] - ta["actions"]) > 0.1 * ta["actions"]:
            fails.append("%s: actions changed by > 10 %% (%d -> %d)" % (case, ta["actions"], tw["actions"]))
        if rel > 1e-7:
            fails.append("%s: |u_on - u_off| / |u_off| = %.2e > 1e-7" % (case, rel))
        if ec and (ew is None or ew > 1.05 * ec[1] + 1e-9):
            fails.append("%s: warm error %s vs cold %s at c=%s" % (case, ew, ec[1], ec[0]))
        if not any(k.startswith("warm_resid_") for k in on["ledger"]):
            fails.append("%s: ledger lacks warm_resid" % case)
        if orcd:
            for f, h in on["modules"].items():
                if a.overlay and os.path.abspath(f).startswith(os.path.abspath(a.overlay)):
                    continue
                rel_f = os.path.normpath(os.path.relpath(f, LAPTOP_EXP))
                if rel_f not in orcd:
                    fails.append("%s: module %s not on ORCD" % (case, rel_f))
                elif orcd[rel_f] != h:
                    fails.append("%s: module %s differs from ORCD" % (case, rel_f))
            print("%s: %d experiments modules loaded, all = ORCD sha (overlay: %s)" % (
                case, len(on["modules"]), ", ".join(os.path.basename(f) for f in on["modules"]
                                                    if a.overlay and f.startswith(os.path.abspath(a.overlay))) or "none"))
    for f in fails:
        print("FAIL", f)
    print("ALL PASS" if not fails else "FAILURES: %d" % len(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
