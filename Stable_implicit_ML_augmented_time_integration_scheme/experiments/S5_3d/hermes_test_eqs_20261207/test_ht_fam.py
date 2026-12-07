"""test_ht_fam.py -- the K / R / U families (ht_spec / ht_fam), the C0 extractor and the job scripts, through the REAL
modules (laptop, `env -i`):
  unit             (no jax) T1 rungs: K = the PLAN FINAL table (19 snapped dt, 4 digits), R / U lists, C0 rung 4 = CFL 0.65 by
                   pa's formula (equal to pa_spec.rungs on its 4 CFLs; 4.975e-4 at the nominal s0); every save time on
                   the step grid; ck_every; T2 task counts (job 1: C0 HERMES 10 + HERM 1, U 15 + 2 refs, R 75 + 10 refs;
                   job 2: 456 + 16); T3 extractor == ht_passes.csv on the REAL records named by HT_EXTRACT_SEGS (seg dirs
                   holding hl_records/hl_rec.json + ht_passes.csv); T4 bash -n of the slurms + pa_job's environment block
                   verbatim in both job scripts; T5 code list: every tree file in the import dumps HT_IMPORT_DUMPS (json
                   lists written by HT_TRACE_IMPORTS) is in ht_code_files.txt, and every listed file exists
  build --side orig|ht --case CID [--k-flux stock|smooth] --out NPZ      (jax) the case built by its ORIGINAL path
                   (orig: K = cs_case.setup's own steps: ltj stack, ljc._jax, CASES registration, cs_case._ctx; R =
                   rc_chain.apply + lk_ctx.make_ctx; U = lk_ctx.make_ctx) or by pa_run's bound path (ht: pa_ctx.make_ctx
                   after ht_fam.bind, exactly the call pa_run._build makes): u(0), f(u0), J v, J_G v (fixed v), h_RK3,
                   lambda_max, flux d, IC check
  cmp A B          bit-for-bit equality of every array + the scalars -> exit 0 equal, 1 differ"""
import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
PA = os.path.join(S5, "paper_anchored_herm_20261206")
for _d in (HERE, PA):
    if _d not in sys.path:
        sys.path.insert(0, _d)
OUT = []


def ok(name, cond, msg=""):
    OUT.append(("ok  " if cond else "FAIL") + " %s %s" % (name, msg))
    print(OUT[-1], flush=True)
    return bool(cond)


# PLAN FINAL, JOB 2 table: snapped dt per KH rung (4 significant digits)
PLAN_K = {6: 0.12500, 8: 9.524e-2, 10: 7.407e-2, 14: 5.405e-2, 20: 3.774e-2, 24: 3.175e-2, 28: 2.703e-2, 34: 2.247e-2,
          40: 1.905e-2, 57: 1.342e-2, 70: 1.093e-2, 80: 9.569e-3, 90: 8.511e-3, 113: 6.780e-3, 160: 4.785e-3,
          320: 2.395e-3, 640: 1.198e-3, 1280: 5.990e-4, 1810: 4.236e-4}
PLAN_R = {547: 1.8282e-3, 711: 1.4065e-3, 1015: 9.8522e-4, 1421: 7.0373e-4, 1973: 5.0684e-4}
PLAN_U = {160: 6.25e-3, 320: 3.125e-3, 640: 1.5625e-3, 1280: 7.8125e-4, 1810: 5.5249e-4}


def sig(x, n=4):
    return float("%.*e" % (n - 1, x))


def unit():
    import ht_spec as HS
    import pa_spec as P
    allok = True
    for fam, plan, nd in (("K", PLAN_K, 4), ("R", PLAN_R, 5), ("U", PLAN_U, 5)):
        rg = HS.rungs(fam)
        got = {r[0]: r[1] for r in rg}
        bad = [(n, got.get(n), v) for n, v in plan.items() if sig(got.get(n, -1), nd) != sig(v, nd)]
        allok &= ok("T1 %s rungs = PLAN" % fam, not bad and len(rg) == len(plan), "%d rungs, mismatches %s" % (len(rg), bad))
        grid = all(abs(t / r[1] - round(t / r[1])) < 1e-6 for r in rg for t in HS.T_SAVE[fam])
        steps = all(r[3] == round(8.0 / r[1]) and r[2] == 1 for r in rg)
        allok &= ok("T1 %s saves on the step grid" % fam, grid and steps, "t %s" % (HS.T_SAVE[fam],))
        cks = [HS.ck_every(r[1]) for r in rg]
        allok &= ok("T1 %s ck_every" % fam, all(c >= 1 and abs(c * r[1] - 0.1) <= 0.5 * r[1] + 1e-12 or c == 1
                                                for c, r in zip(cks, rg)), "%s" % cks)
    s0, dxm = P.FAM["C"]["s0"], P.dx_min("C")
    pa4 = P.rungs("C", s0, dxm)
    ht5 = HS.rungs("C", s0, dxm)
    mine = [HS.c_rung(s0, dxm, c) for c in P.CFL["C"]]
    allok &= ok("T1 C rungs 0..3 = pa_spec.rungs", ht5[:4] == list(pa4) and mine == list(pa4), "%s" % (pa4,))
    allok &= ok("T1 C rung 4 = CFL 0.65, dt 4.975e-4", ht5[4][0] == 0.65 and sig(ht5[4][1]) == 4.975e-4 and
                ht5[4][2] == 201, "%s" % (ht5[4],))
    allok &= ok("T1 pa cases delegated", HS.case("C0") == P.case("C0") and HS.T_SAVE["C"] == P.T_SAVE["C"] and
                HS.nu_of("C0", 2e-5) == P.nu_of("C0", 2e-5), "")
    import ht_pool as HP
    from collections import Counter
    c1 = Counter((t[1], t[2].split(":")[1][0]) for t in HP.all_tasks(1, False))
    want1 = {("HERM", "C"): 1, ("N2C", "C"): 5, ("N2W", "C"): 5, ("HERM", "U"): 5, ("N2C", "U"): 5, ("N2W", "U"): 5,
             ("REF", "U"): 2, ("HERM", "R"): 25, ("N2C", "R"): 25, ("N2W", "R"): 25, ("REF", "R"): 10}
    allok &= ok("T2 job 1 tasks", dict(c1) == want1, "%s" % dict(c1))
    t1 = HP.all_tasks(1, False)
    g0 = [t for t in t1 if t[0] == 0]
    allok &= ok("T2 job 1 group 0 = C0 + U (first)", all(t[2].split(":")[1] in ("C0", "U0") for t in g0) and len(g0) == 28
                and t1[:len(g0)] == g0, "%d" % len(g0))
    c2 = Counter(t[1] for t in HP.all_tasks(2, False))
    allok &= ok("T2 job 2 tasks", dict(c2) == {"HERM": 152, "N2C": 152, "N2W": 152, "REF": 16}, "%s" % dict(c2))
    import ht_extract_c0 as XC
    segs = [s for s in os.environ.get("HT_EXTRACT_SEGS", "").split(os.pathsep) if s]
    allok &= ok("T3 extractor inputs given", bool(segs), "%d seg dirs" % len(segs))
    for seg in segs:
        tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "ht_x_%d.csv" % os.getpid())
        XC.write(XC.seg_rows(seg), tmp)
        r = XC.compare(tmp, os.path.join(seg, "ht_passes.csv"))
        allok &= ok("T3 extractor == ht_passes.csv", r["n_diff"] == 0 and r["rows_a"] > 0, "%s rows %d diffs %d %s" % (
            seg, r["rows_a"], r["n_diff"], r["diff"][:2]))
        os.remove(tmp)
    pj = open(os.path.join(PA, "pa_job.slurm")).read().splitlines()
    blocks = [pj[20:23], pj[41:47]]          # pa_job.slurm lines 21-23 and 42-47 (the environment block)
    for f in ("ht_job1.slurm", "ht_job2.slurm"):
        p = os.path.join(HERE, f)
        rc = subprocess.call(["bash", "-n", p])
        allok &= ok("T4 bash -n %s" % f, rc == 0, "rc %d" % rc)
        lines = open(p).read().splitlines()
        found = []
        for b in blocks:
            found.append(any(lines[i:i + len(b)] == b for i in range(len(lines))))
        allok &= ok("T4 %s: pa_job's environment block verbatim" % f, all(found), "%s" % found)
        txt = "\n".join(lines)
        allok &= ok("T4 %s: exclude list, USR1@600, requeue, COMMIT.txt, code-sha check" % f,
                    "--exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,"
                    "node1600,node3205,node3505,node3512" in txt and "--signal=B:USR1@600" in txt and "--requeue" in txt
                    and "COMMIT.txt" in txt and "sha256sum -c" in txt and "trap 'stop_requeue TERM' TERM" in txt, "")
    listed = [l.strip() for l in open(os.path.join(HERE, "ht_code_files.txt")) if l.strip() and not l.startswith("#")]
    missing_files = [f for f in listed if not os.path.isfile(os.path.join(SI, f))]
    allok &= ok("T5 every listed file exists", not missing_files, "%s" % missing_files)
    dumps = [p for p in os.environ.get("HT_IMPORT_DUMPS", "").split(os.pathsep) if p]
    seen = set()
    for p in dumps:
        for g in glob.glob(p):
            seen |= set(json.load(open(g)))
    unl = sorted(seen - set(listed))
    allok &= ok("T5 code list covers every imported tree file", bool(seen) and not unl, "%d imported, not listed %s" % (
        len(seen), unl))
    print("ALL OK" if allok else "SOME FAILED", flush=True)
    return 0 if allok else 1


def build(a):
    import ht_spec as HS0
    HS0.trace_imports()
    import numpy as np
    import tempfile
    import shutil
    cid = a.case
    import ht_spec as HS
    fam = HS.fam_of(cid)
    coef = HS.coef_of(cid)
    info = dict(side=a.side, case=cid, fam=fam, k_flux=a.k_flux)
    if a.side == "orig":
        if fam == "K":
            for d in (os.path.join(S5, "lean_two_jobs", "code"), os.path.join(S5, "nn2_inloop1", "cs16")):
                sys.path.insert(1, d)
            import cs_case as CC
            import ljc
            try:
                CC._stack()
                ljc._jax()
                info["stack"] = "cs_case.setup's: ltj stack + ljc._jax (nnj first)"
            except Exception as ex:  # noqa: BLE001
                import jax
                jax.config.update("jax_enable_x64", True)
                info["stack"] = "ltj stack NOT importable here (%s: %s); jax x64 directly" % (type(ex).__name__,
                                                                                            str(ex)[:120])
            lab = CC.label_of("KH", coef)
            CC.CASES[lab] = dict(flow="KH", kappa0=coef)
            CC.extend([lab])
            tmp = tempfile.mkdtemp(prefix="ht_orig_")
            try:
                cx, files, words, case, parent, src = CC._ctx(tmp, lab, coef, "setup")
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            fd = None
            if a.k_flux == "smooth":
                sys.path.insert(1, os.path.join(S5, "lecoanet_kh2d"))
                import lk_ctx as LC
                g = float(cx.gas[0])
                fd = LC.SOFT_D * LC.mean_sound_speed(cx.S.u, gamma=g)
                cx.ops.flux = LC.install_soft_flux(cx.ops, fd, g)
            cx.flux_d = fd
            ic = ljc.ic_rel_diff(cx.S.u, case, N=64)
        else:
            sys.path.insert(1, os.path.join(S5, "lecoanet_kh2d"))
            import lk_ctx as LC
            if fam == "R":
                sys.path.insert(1, os.path.join(S5, "lecoanet_kh2d_radcond_20261130"))
                import rc_chain
                rc_chain.apply()
            cx = LC.make_ctx(HS.NEW_FAM[fam]["N"], coef)
            ic = LC.ic_check(cx, np)
    else:
        import pa_run as R
        import ht_fam as F
        F.bind(None, None, cid)
        F.STATE["k_flux"] = a.k_flux
        import pa_ctx as X
        cx = X.make_ctx(cid, coef)
        ic = R.ic_check(np, cx)
        info["family_state"] = F.summary()
    import jax.numpy as jnp
    u = cx.S.u
    v = jnp.asarray(np.random.default_rng(11).standard_normal(u.shape))
    arr = dict(u0=np.asarray(u), f0=np.asarray(cx.ops._f(u)), jC=np.asarray(cx.ops._jC(u, v)),
               jG=np.asarray(cx.ops._jG(u, v)))
    sc = dict(h_rk3=float(cx.S.h_rk3), lambda_max=float(cx.lambda_max), flux_d=getattr(cx, "flux_d", None),
              t0=float(cx.S.t), ic=ic, ic_max=max(float(x) for x in ic.values()))
    np.savez(a.out, **arr)
    json.dump(dict(info, **sc), open(a.out + ".json", "w"), indent=1, default=str)
    print("built %s %s: h %r lam %r d %r ic_max %.3g shape %s" % (a.side, cid, sc["h_rk3"], sc["lambda_max"], sc["flux_d"],
                                                                 sc["ic_max"], arr["u0"].shape), flush=True)
    return 0


def cmp(a):
    import numpy as np
    A, B = np.load(a.a), np.load(a.b)
    ja, jb = json.load(open(a.a + ".json")), json.load(open(a.b + ".json"))
    allok = True
    for k in ("u0", "f0", "jC", "jG"):
        eq = A[k].shape == B[k].shape and np.array_equal(A[k], B[k])
        d = float(np.max(np.abs(A[k] - B[k]))) if A[k].shape == B[k].shape else None
        allok &= ok("identity %s %s" % (ja["case"], k), eq, "max abs diff %s" % d)
    for k in ("h_rk3", "lambda_max", "flux_d", "t0"):
        va, vb = ja.get(k), jb.get(k)
        if k == "flux_d":                    # K stock: the original build has no d (None); ht records 0.0 (= stock)
            va, vb = (0.0 if va is None else va), (0.0 if vb is None else vb)
        allok &= ok("identity %s %s" % (ja["case"], k), va == vb, "%r vs %r" % (ja.get(k), jb.get(k)))
    allok &= ok("identity %s IC check <= 1e-12 (both)" % ja["case"], ja["ic_max"] <= 1e-12 and jb["ic_max"] <= 1e-12,
                "%.3g / %.3g" % (ja["ic_max"], jb["ic_max"]))
    print("IDENTITY", "EQUAL" if allok else "DIFFER", ja["case"], ja.get("stack", jb.get("stack")), flush=True)
    return 0 if allok else 1


def resume(a):
    """self-requeue check through the REAL writer (pa_run's resume_test pattern): ht_run child of TASK in a fresh RUN
    (scaled.json + options copied from --src), SIGTERM once its rolling checkpoint reached --kill-at -> rc 75 -> rerun
    from the checkpoint -> rc 0; the end state vs the uninterrupted run of the same task (--ref, a run dir) -> rel L2"""
    import signal
    import time
    import numpy as np
    o = a.out
    os.makedirs(os.path.join(o, "inputs"), exist_ok=True)
    for f in ("scaled.json", os.path.join("inputs", "herm_scheme_options.json")):
        if not os.path.isfile(os.path.join(o, f)):
            open(os.path.join(o, f), "w").write(open(os.path.join(a.src, f)).read())
    cmd = [sys.executable, "-B", os.path.join(HERE, "ht_run.py"), "child", "--arm", "HERM", "--out", o, "--task", a.task]
    env = dict(os.environ, PA_TEST_TEND=repr(a.tend))
    d = os.path.join(o, "runs", a.task.split(":")[1], "rung" + a.task.split(":")[2])
    log = open(os.path.join(o, "resume.log"), "a")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=SI)
    t0, sent = time.time(), None
    while time.time() - t0 < 7200 and p.poll() is None:
        ck = json.load(open(os.path.join(d, "ckpt.json"))) if os.path.isfile(os.path.join(d, "ckpt.json")) else {}
        if float(ck.get("t") or 0) >= a.kill_at - 1e-9:
            p.send_signal(signal.SIGTERM)
            sent = ck.get("t")
            break
        time.sleep(1)
    rc1 = p.wait()
    rc2 = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=SI)
    A = np.load(os.path.join(d, "ckpt.npy"))
    B = np.load(os.path.join(a.ref, "ckpt.npy"))
    rel = float(np.linalg.norm(A - B) / np.linalg.norm(B))
    segs = sorted(x for x in os.listdir(d) if x.startswith("seg_"))
    e1 = json.load(open(os.path.join(d, segs[0], "end.json"))) if segs else {}
    allok = ok("resume %s" % a.task, rc1 == 75 and rc2 == 0 and len(segs) == 2 and e1.get("status") == "term",
               "TERM at ckpt t %s -> rc %s, rerun rc %s, segs %s, seg_00 status %s" % (sent, rc1, rc2, segs,
                                                                                     e1.get("status")))
    ok("resume %s end state vs uninterrupted (record)" % a.task, True, "rel L2 %.3e (the restart re-runs the ramp start "
       "from the checkpoint, pa's rule; pa's resume test records it, its pass rule is the return codes)" % rel)
    return 0 if allok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("unit")
    r = sp.add_parser("resume")
    r.add_argument("--out", required=True)
    r.add_argument("--src", required=True)
    r.add_argument("--task", required=True)
    r.add_argument("--ref", required=True)
    r.add_argument("--tend", type=float, default=0.3)
    r.add_argument("--kill-at", type=float, default=0.1)
    b = sp.add_parser("build")
    b.add_argument("--side", required=True, choices=("orig", "ht"))
    b.add_argument("--case", required=True)
    b.add_argument("--k-flux", default="stock", choices=("stock", "smooth"))
    b.add_argument("--out", required=True)
    c = sp.add_parser("cmp")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "unit":
        return unit()
    if a.cmd == "resume":
        return resume(a)
    return build(a) if a.cmd == "build" else cmp(a)


if __name__ == "__main__":
    sys.exit(main())
