"""test_s8_arms_smoke.py -- laptop (WSL CPU) smoke of s8_arms.py on the REAL modules at S8_TEST_NSCALE (16^2), runs cut
by S8_TEST_MAXSTEPS; every child one after the other (low memory).  Laptop only (refused inside Slurm).
    python -B test_s8_arms_smoke.py WORKDIR COEF_JSON [D] [rung]
Checks: (1) arm 'off' (every switch off) = Stage 3 BITWISE, per part: state_tf.npy bytes, the ledger, the counters, the
passes' q; (2) arm a_cache vs Stage 3 (L_lambda0 + L_mu): the exact state difference (max abs, max rel), q per pass
side by side, the set-up counts (Stage 3 solve_setup_r / _c vs the arm's s8_setup_*) and the cache record; (3) arm
b_tol3e-7 and c_B40 run and record their live tolerance / budget; (4) in process: the arm's inverse() and the cache's
S are bitwise Stage 3's (LS8._minv, LS8.symbol); price_extras gives the five keys.  Writes WORKDIR/smoke_report.json."""
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PY = sys.executable
FAILS = []


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAILS.append(name)


def run(args, env):
    p = subprocess.run([PY, "-B"] + args, cwd=SI, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = "\n".join(l for l in p.stdout.splitlines() if "Warning" not in l)[-1500:]
    print("  rc %d: %s" % (p.returncode, " ".join(os.path.basename(x) for x in args[:3])), flush=True)
    if p.returncode != 0:
        print(tail, flush=True)
    return p.returncode


def rj(p):
    with open(p) as fh:
        return json.load(fh)


def end_of(out, rid):
    e = rj(os.path.join(out, "runs", rid, "end.json"))
    return e, os.path.join(out, "runs", rid, e["attempt_dir"])


def qs(d):
    p = os.path.join(d, "hl_records", "passes.csv")
    with open(p, newline="") as fh:
        return [(r.get("kind"), r.get("q")) for r in csv.DictReader(fh)]


def main():
    if os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("laptop only")
    work, coef = sys.argv[1], sys.argv[2]
    D = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    i = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    import numpy as np
    env = dict(os.environ, S8_TEST_NSCALE=os.environ.get("S8_TEST_NSCALE", "0.25"),
               S8_TEST_MAXSTEPS=os.environ.get("S8_TEST_MAXSTEPS", "6"), S8_SERIAL="1", S8_TEST_NO_REFS="1")
    os.environ.setdefault("S8_TEST_NSCALE", env["S8_TEST_NSCALE"])     # the in-process part (4) builds the same context
    K = HERE
    rep = dict(D=D, rung=i, nscale=env["S8_TEST_NSCALE"], maxsteps=env["S8_TEST_MAXSTEPS"])
    task = "herm:%g:%d" % (D, i)
    outb = os.path.join(work, "arms")
    run([os.path.join(K, "s8_arms.py"), "stage", "--outb", outb, "--arms", "off,a_cache,b_tol3e-7,c_B40", "--coef", coef],
        env)
    import s8_stage3 as S3
    for part in ("lambda0", "lambda0+mu"):
        pk = S3.PKEY[part]
        rid = S3.row_id(D, part, "HERM31", i)
        e3 = dict(env, S8_PART=part)
        o3 = os.path.join(work, "st3_%s" % pk)
        if not os.path.isfile(os.path.join(o3, "runs", rid, "end.json")):
            run([os.path.join(K, "s8_stage3.py"), "stage", "--out", o3, "--coef", coef], e3)
            run([os.path.join(K, "s8_stage3.py"), "child", "--out", o3, "--task", task], e3)
        oo = os.path.join(outb, "off_%s" % pk)
        if not os.path.isfile(os.path.join(oo, "runs", rid, "end.json")):
            run([os.path.join(K, "s8_arms.py"), "child", "--out", oo, "--task", task], e3)
        (E3, d3), (EO, do) = end_of(o3, rid), end_of(oo, rid)
        b3 = open(os.path.join(d3, "state_tf.npy"), "rb").read()
        bo = open(os.path.join(do, "state_tf.npy"), "rb").read()
        check("off %s: state bitwise = Stage 3" % pk, b3 == bo)
        check("off %s: ledger = Stage 3" % pk, E3["ledger"] == EO["ledger"])
        check("off %s: counters = Stage 3" % pk, E3["counters"] == EO["counters"])
        check("off %s: q per pass = Stage 3" % pk, qs(d3) == qs(do))
        check("off %s: arm record (3e-10, B 19, no cache)" % pk, EO["arm_record"]["newton_tol_live"] == 3e-10 and
              EO["arm_record"]["exit_budget_live"] == 19 and not EO["arm_record"]["setup_cache"], EO["arm_record"])
        rep["off_%s" % pk] = dict(bitwise=b3 == bo, status=EO["status"], gpu=EO["arm_record"]["gpu"])
        if part == "lambda0+mu":
            oa = os.path.join(outb, "a_cache_%s" % pk)
            if not os.path.isfile(os.path.join(oa, "runs", rid, "end.json")):
                run([os.path.join(K, "s8_arms.py"), "child", "--out", oa, "--task", task], e3)
            EA, da = end_of(oa, rid)
            U3, UA = np.load(os.path.join(d3, "state_tf.npy")), np.load(os.path.join(da, "state_tf.npy"))
            dmax = float(np.max(np.abs(U3 - UA)))
            drel = float(np.linalg.norm(U3 - UA) / np.linalg.norm(U3))
            q3, qa = qs(d3), qs(da)
            fq = [(a[1], b[1]) for a, b in zip(q3, qa) if a[0] == "full"]
            dq = max((abs(float(x) - float(y)) for x, y in fq if x not in ("", None) and y not in ("", None)), default=None)
            l3, la = E3["ledger"], EA["ledger"]
            tot = lambda L, k: sum(v for ck, v in L.items() if ck.split("|", 1)[1] == k)  # noqa: E731
            c3 = {k: tot(l3, k) for k in ("solve_setup_r", "solve_setup_c", "L_form[3d]", "solve_r", "solve_c")}
            ca = {k: tot(la, k) for k in ("solve_setup_r", "solve_setup_c", "L_form[3d]", "solve_r", "solve_c") + tuple(
                __import__("s8_arms").SETUP_KEYS)}
            cr = EA["arm_record"].get("setup_cache_record")
            check("a_cache: ran", EA["status"] == E3["status"], (EA["status"], E3["status"]))
            check("a_cache: same pass count", len(q3) == len(qa), (len(q3), len(qa)))
            check("a_cache: no solve_setup_* charged", ca["solve_setup_r"] == 0 and ca["solve_setup_c"] == 0, ca)
            check("a_cache: S computed fewer times than L formed", cr and cr["sym"] < c3["solve_setup_r"], (cr, c3))
            check("a_cache: energy-row set-ups = Stage 3 set-ups (per pass, locked)",
                  ca["s8_setup_E_r"] == c3["solve_setup_r"] and ca["s8_setup_E_c"] == c3["solve_setup_c"], (ca, c3))
            check("a_cache: state within 1e-9 relative of Stage 3", drel < 1e-9, (dmax, drel))
            rep["a_cache"] = dict(state_max_abs_diff=dmax, state_rel_l2_diff=drel, bitwise=bool(dmax == 0.0),
                                  q_full_pairs=fq, q_max_abs_diff=dq, counts_stage3=c3, counts_arm=ca, cache=cr,
                                  status=EA["status"])
            print("  a_cache: |dU|max %.3g rel %.3g, q max diff %s, counts st3 %s arm %s" % (dmax, drel, dq, c3, ca))
    # (3) b and c arms live (c: L_lambda0 D = 10 rung 8; at 16^2 the D = 2 plan rungs differ from the context's by one
    # step (laptop scaling of s8_stage3.make_ctx's check), and L_lambda0 + L_mu D = 10 rung 0 has N < 20 there)
    for arm, part, tk in (("b_tol3e-7", "lambda0+mu", task), ("c_B40", "lambda0", "herm:10:8")):
        pk = S3.PKEY[part]
        o = os.path.join(outb, "%s_%s" % (arm, pk))
        Dd, ii = float(tk.split(":")[1]), int(tk.split(":")[2])
        rid = S3.row_id(Dd, part, "HERM31", ii)
        if not os.path.isfile(os.path.join(o, "runs", rid, "end.json")):
            run([os.path.join(K, "s8_arms.py"), "child", "--out", o, "--task", tk], dict(env, S8_PART=part))
        E, _d = end_of(o, rid)
        ar = E["arm_record"]
        want = (3e-7, 19) if arm.startswith("b") else (3e-10, 40)
        check("%s: live tol / budget" % arm, (ar["newton_tol_live"], ar["exit_budget_live"]) == want and
              E["s8_piece"]["budget"] == want[1], ar)
        rep[arm] = dict(status=E["status"], arm_record=ar, ledger_passes=E["herm"].get("passes_total"))
    # (4) in process
    sys.path.insert(0, HERE)
    import lk_ctx as LC
    LC.enable_x64()
    import jax.numpy as jnp
    import s8_arms as A
    import s8_linear as SL
    from integrators.scheme import rhem3 as R3
    from integrators.tools import ledger3d as LG
    os.environ["S8_PART"] = "lambda0+mu"
    plan = S3.plan_of(os.path.join(outb, "a_cache_L0mu"))
    cx, c, rg = S3.make_ctx(plan, D)
    prob = SL.make_prob(cx, "lambda0+mu")
    u = cx.S.u
    L1 = prob.Lmake(u)
    ref_r, ref_c = L1._minv(R3.G1, 1e-3), L1._minv(R3.G2, 1e-3)
    S_ref = L1.symbol()
    check("inverse() bitwise LS8._minv (real, complex)", bool(jnp.all(A.inverse(jnp, S_ref, R3.G1, 1e-3) == ref_r)) and
          bool(jnp.all(A.inverse(jnp, S_ref, R3.G2, 1e-3) == ref_c)))
    cache = A.StepSetupCache(LG.Ledger())
    L2 = prob.Lmake(u)
    check("cache S bitwise LS8.symbol", bool(jnp.all(cache.symbol(L2) == S_ref)))
    ex = A.price_extras(prob, u, 1e-3, R3.G1, R3.G2)
    check("price_extras: five keys", sorted(ex) == sorted(A.SETUP_KEYS))
    check("price_extras run", all(getattr(f(), "shape", None) is not None for f in ex.values()))
    rep["fails"] = FAILS
    with open(os.path.join(work, "smoke_report.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print("test_s8_arms_smoke: %s" % ("ALL OK" if not FAILS else "FAILS %s" % FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    sys.exit(main())
