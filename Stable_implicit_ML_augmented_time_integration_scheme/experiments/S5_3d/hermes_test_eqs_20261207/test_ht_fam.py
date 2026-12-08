"""test_ht_fam.py -- the K / R / U families (ht_spec / ht_fam), the C0 extractor and the job scripts, through the REAL
modules (laptop, `env -i`):
  unit             (no jax; T6 numpy) T1 rungs: K = the PLAN FINAL table (19 snapped dt, 4 digits), R / U lists, C0 rung 4 = CFL 0.65 by
                   pa's formula (equal to pa_spec.rungs on its 4 CFLs; 4.975e-4 at the nominal s0); every save time on
                   the step grid; ck_every; T2 task counts (job 1: C0 HERMES 10 + HERM 1, U 15 + 2 refs, R 75 + 10 refs;
                   job 2: 456 + 16); T3 extractor == ht_passes.csv on the REAL records named by HT_EXTRACT_SEGS (seg dirs
                   holding hl_records/hl_rec.json + ht_passes.csv); T4 bash -n of the slurms + pa_job's environment block
                   verbatim in both job scripts; T5 code list: every tree file in the import dumps HT_IMPORT_DUMPS (json
                   lists written by HT_TRACE_IMPORTS) is in ht_code_files.txt / ht_overlay_files.txt, every listed file
                   exists; T6 U's independent cross-check mapping on the REAL V_4 snap_t0 (HT_XCHECK_DIR) vs our u(0)
                   (HT_XCHECK_U0, an identity-build npz) + the observed-order solver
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
        rg = HS.rungs(fam)[:HS.n_ladder(fam)]
        got = {r[0]: r[1] for r in rg}
        bad = [(n, got.get(n), v) for n, v in plan.items() if sig(got.get(n, -1), nd) != sig(v, nd)]
        allok &= ok("T1 %s rungs = PLAN" % fam, not bad and len(rg) == len(plan), "%d rungs, mismatches %s" % (len(rg), bad))
        grid = all(abs(t / r[1] - round(t / r[1])) < 1e-6 for r in rg for t in HS.T_SAVE[fam])
        steps = all(r[3] == round(8.0 / r[1]) and r[2] == 1 for r in rg)
        allok &= ok("T1 %s saves on the step grid" % fam, grid and steps, "t %s" % (HS.T_SAVE[fam],))
        cks = [HS.ck_every(r[1]) for r in rg]
        allok &= ok("T1 %s ck_every" % fam, all(c >= 1 and abs(c * r[1] - 0.1) <= 0.5 * r[1] + 1e-12 or c == 1
                                                for c, r in zip(cks, rg)), "%s" % cks)
    hr = HS.rungs("K")[HS.n_ladder("K"):]
    allok &= ok("T1 K href legs: h_ref = 2/18884, h_ref/2 = 2/37768, saves on grid",
                [r[0] for r in hr] == ["href_h", "href_h2"] and hr[0][1] == 2.0 / 18884 and hr[1][1] == 2.0 / 37768 and
                [r[3] for r in hr] == [75536, 151072] and HS.href_pa_task("href:K0p003:h2") == "herm:K0p003:20",
                "%s" % (hr,))
    kw_ok, worst, ndiv = True, 0.0, 0
    for c in HS.K_IDS:
        rg = HS.k_rungs(c)
        tau = HS.T_END - HS.k_t0(c)
        for i, r in enumerate(rg[:19]):
            dtn = HS.KH_TW / HS.KH_LADDER[i]
            kw_ok &= r[1] <= dtn * (1 + 1e-12) and abs(r[3] * r[1] - tau) < 1e-12 * tau
            worst = max(worst, 1.0 - r[1] / dtn)
            ndiv += HS.k_divisible(c, i) is not None
        kw_ok &= rg[19][1] == rg[18][1] / 4 and rg[20][1] == rg[18][1] / 8
        kw_ok &= HS.k_tsave(c)[0] == 0.0 and abs(HS.k_tsave(c)[-1] - tau) < 1e-15
    allok &= ok("T1 K windowed: dt = (8 - t0) / ceil((8 - t0) / dt_native) <= native, ends at 8 exactly, href = /4, /8",
                kw_ok, "max reduction %.2f %%; rungs with a dt <= native (within 5 %%) dividing both (2 - t0) and 2: %d "
                       "(none: nearest-step saves)" % (100 * worst, ndiv))
    hu = HS.rungs("U")[HS.n_ladder("U"):]
    allok &= ok("T1 U href legs: h_ref = 2/14480, h_ref/2 = 2/28960", [r[1] for r in hu] == [2.0 / 14480, 2.0 / 28960] and
                [r[3] for r in hu] == [57920, 115840] and HS.href_pa_task("href:U0:h2") == "herm:U0:6", "%s" % (hu,))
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
             ("HREF", "U"): 2, ("HERM", "R"): 25, ("N2C", "R"): 25, ("N2W", "R"): 25, ("REF", "R"): 10}
    allok &= ok("T2 job 1 tasks", dict(c1) == want1, "%s" % dict(c1))
    t1 = HP.all_tasks(1, False)
    g0 = [t for t in t1 if t[0] == 0]
    allok &= ok("T2 job 1 group 0 = C0 + U (first)", all(t[2].split(":")[1] in ("C0", "U0") for t in g0) and len(g0) == 28
                and t1[:len(g0)] == g0, "%d" % len(g0))
    t2 = HP.all_tasks(2, False)
    c2 = Counter(t[1] for t in t2)
    allok &= ok("T2 job 2 tasks (K refs = HERM self-references, no RK3)",
                dict(c2) == {"HERM": 133, "N2C": 133, "N2W": 133, "HREF": 14} and
                sorted(t[2] for t in t2[:14]) == sorted("href:%s:%s" % (c, l) for c in HS.K_IDS_JOB2 for l in ("h", "h2"))
                and all(t[0] == 0 for t in t2[:14]) and all(t[0] == 1 for t in t2[14:]) and "K0p003" not in HS.K_IDS_JOB2,
                "%s; head %s (K0p003 held out: KHr fingerprint)" % (dict(c2), t2[0]))
    t1b = HP.all_tasks(1, False)
    allok &= ok("T2 job 1: U refs = HERM self-references at the head, R keeps RK3 (10 legs)",
                [t[2] for t in t1b[:2]] == ["href:U0:h", "href:U0:h2"] and
                sum(t[1] == "REF" for t in t1b) == 10 and all(t[2].split(":")[1].startswith("R") for t in t1b
                                                              if t[1] == "REF"), "%s" % (t1b[:2],))
    sm1 = HP.all_tasks(1, True)
    allok &= ok("T2 job 1 smoke: one U href pair first, no U RK3 ref", [t[2] for t in sm1[:2]] == ["href:U0:h", "href:U0:h2"]
                and not any(t[1] == "REF" and ":U0:" in t[2] for t in sm1), "%s" % (sm1[:2],))
    sm2 = HP.all_tasks(2, True)
    allok &= ok("T2 job 2 smoke: one href pair first, no RK3 ref", [t[1] for t in sm2[:2]] == ["HREF", "HREF"] and
                not any(t[1] == "REF" for t in sm2), "%s" % (sm2[:2],))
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
    ovl = [l.strip() for l in open(os.path.join(HERE, "ht_overlay_files.txt")) if l.strip() and not l.startswith("#")]
    missing_files = [f for f in listed if not os.path.isfile(os.path.join(SI, f))]
    missing_files += ["(overlay) " + f for f in ovl if not os.path.isfile(os.path.join(SI, "experiments", f))]
    listed = listed + ["experiments/" + f for f in ovl]      # the overlay list is relative to $S5_EXPERIMENTS
    allok &= ok("T5 every listed file exists", not missing_files, "%s" % missing_files)
    dumps = [p for p in os.environ.get("HT_IMPORT_DUMPS", "").split(os.pathsep) if p]
    seen = set()
    for p in dumps:
        for g in glob.glob(p):
            seen |= set(json.load(open(g)))
    unl = sorted(seen - set(listed))
    allok &= ok("T5 code list covers every imported tree file", bool(seen) and not unl, "%d imported, not listed %s" % (
        len(seen), unl))
    xs, xu = os.environ.get("HT_XCHECK_DIR"), os.environ.get("HT_XCHECK_U0")
    allok &= ok("T6 U cross-check inputs given", bool(xs and xu), "%s %s" % (xs, xu))
    if xs and xu:
        import types
        import numpy as np
        r = HP.u_xcheck(types.SimpleNamespace(u_xcheck=xs), np, np.load(xu)["u0"], 0.0)
        allok &= ok("T6 U cross-check mapping on the REAL V_4 snap_t0 vs our U0 u(0) (256 x 512 x 5)",
                    r.get("rel_l2") is not None and r["rel_l2"] < 1e-14 and r["rho_w_max_val"] == 0.0 and
                    r["z_uniform_ours"] == 0.0, "rel L2 %s per field %s" % (r.get("rel_l2"), r.get("rel_l2_per_field")))
    allok &= ok("T6 observed order: synthetic e ~ dt^5 at (8, 2) x h2 -> 5", abs(HP.observed_order(
        (8 ** 5 - 1) * 1e-9, (2 ** 5 - 1) * 1e-9) - 5.0) < 1e-9 and HP.observed_order(1.0, 1.0) is None, "")
    # T7 the run order HT_ORDER (Sanaa 8 Dec): job 1 = C0, then every R task, then every U task incl. its href legs
    import itertools
    o0 = os.environ.get("HT_ORDER")
    try:
        os.environ["HT_ORDER"] = "c0:r:u"
        q = HP.queue(HP.all_tasks(1, False))
        blocks = [(k, len(list(g))) for k, g in itertools.groupby(HS.fam_of(t[2].split(":")[1]) for t in q)]
        allok &= ok("T7 HT_ORDER c0:r:u: job 1 queue = C0 block, R block, U block (incl. href)",
                    blocks == [("C", 11), ("R", 85), ("U", 17)] and q[0][0] == 0 and
                    {t[2] for t in q if t[1] == "HREF"} <= {t[2] for t in q[-17:]}, "%s" % blocks)
        os.environ.pop("HT_ORDER")
        q2 = HP.queue(HP.all_tasks(1, False))
        allok &= ok("T7 no HT_ORDER: the stage order unchanged (C0 + U group 0 first, then R)",
                    {HS.fam_of(t[2].split(":")[1]) for t in q2[:28]} == {"C", "U"}, "")
    finally:
        if o0 is not None:
            os.environ["HT_ORDER"] = o0
    # T8 the resume audit on a synthetic RUN: refuses an undeclared change, accepts a declared one, keeps the old pin
    import tempfile
    import ht_resume as RS
    run = tempfile.mkdtemp(prefix="ht_resume_t_")
    lst = [x.strip() for x in open(os.path.join(HERE, "ht_code_files.txt")) if x.strip() and not x.startswith("#")]
    man = {f: RS.sha(os.path.join(SI, *f.split("/"))) for f in lst}
    env0 = {k: os.environ.get(k) for k in ("HT_RESUME_FROM", "HT_TREE", "S5_CODE_ROOT")}
    try:
        def write(man_):
            with open(os.path.join(run, "CODE_SHA256_ht.txt"), "w") as fh:
                for f, h in man_.items():
                    fh.write("%s  %s" % (h, f) + chr(10))
            with open(os.path.join(run, "TREE_ht.txt"), "w") as fh:
                fh.write("aaaaaaaa" + chr(10))
        os.environ.update(HT_RESUME_FROM="aaaaaaaa", HT_TREE="bbbbbbbb", S5_CODE_ROOT=SI)
        und = "experiments/S5_3d/hermes_test_eqs_20261207/ht_fam.py"
        write(dict(man, **{und: "0" * 64}))
        r1 = RS.audit(run)
        allok &= ok("T8 resume audit REFUSES an undeclared change (%s)" % und.split("/")[-1], r1 == 2 and
                    os.path.isfile(os.path.join(run, "TREE_ht.txt")), "rc %s" % r1)
        dec = "experiments/S5_3d/hermes_test_eqs_20261207/ht_pool.py"
        write(dict(man, **{dec: "0" * 64}))
        r2 = RS.audit(run)
        rec = json.load(open(os.path.join(run, "checks", "resume_aaaaaaaa_bbbbbbbb.json")))
        allok &= ok("T8 resume audit ACCEPTS a declared change, keeps the old pin, writes the record",
                    r2 == 0 and os.path.isfile(os.path.join(run, "TREE_ht.txt.aaaaaaaa")) and
                    os.path.isfile(os.path.join(run, "CODE_SHA256_ht.txt.aaaaaaaa")) and
                    open(os.path.join(run, "TREE_ht.txt")).read().strip() == "bbbbbbbb" and rec["changed"] == [dec],
                    "rc %s changed %s" % (r2, rec["changed"]))
        os.environ["HT_RESUME_FROM"] = "cccccccc"
        write(man)
        r3 = RS.audit(run)
        allok &= ok("T8 resume audit REFUSES a wrong HT_RESUME_FROM", r3 == 2, "rc %s" % r3)
    finally:
        for k, v in env0.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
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


def kwin(a):
    """K from the windowed start (ht_fam.build_Kw, the REAL builder): the f / J f fingerprint at the warmed start vs the
    windowed runs' sfc reference record (FP_TOL 1e-12), with and without smooth positivity (which f the windowed runs
    used); the stored start state sha-checked; through pa_run's bound make_ctx when --via-pa"""
    import ht_spec as HS
    import pa_run as R  # noqa: F401  (paths)
    import ht_fam as F
    cid = a.case
    if a.via_pa:
        F.bind(None, None, cid)
        F.STATE["k_start"] = "window"
        import pa_ctx as X
        cx = X.make_ctx(cid, HS.coef_of(cid))
    else:
        cx = F.build_Kw(cid, HS.coef_of(cid), spos=not a.no_spos, check_fp=False)
    fpd = cx.fingerprint_rel_diff
    st = HS.K_START[cid]
    rec = dict(case=cid, label=st["label"], t0=cx.S.t, spos=not a.no_spos, fingerprint=cx.fingerprint, record=st["fp"],
               rel_diff=fpd, h_rk3=float(cx.S.h_rk3), h_record=st["h_rk3"], d=cx.flux_d, base=cx.info["start"]["base"])
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    return 0 if ok("K window %s spos %s: fingerprint vs the windowed record" % (cid, not a.no_spos), fpd <= HS.K_FP_TOL,
                   "rel diff %.3e (f %r / %r, Jf %r / %r), h %r (record %r), d %r; %s" % (
                       fpd, cx.fingerprint["f_norm"], st["fp"]["f_norm"], cx.fingerprint["jf_norm"], st["fp"]["jf_norm"],
                       float(cx.S.h_rk3), st["h_rk3"], cx.flux_d, rec["base"])) else 1


def kwerr(a):
    """the K errors phase (ht_pool.errors, the REAL writer) on a synthetic RUN laid out exactly as the children write it:
    every state = 1 + (its ACTUAL saved tau) (rungs saved at their nearest step; href h/2 branch states at every actual tau
    via ht_branch's index; h = h/2 + 1e-9): exact-time pairing gives rel L2 = 0 on every row, a nominal-time pairing
    would not; every row's t_saved = t0 + the rung's actual tau; no row at a nominal t without its actual time"""
    import types
    import numpy as np
    import ht_spec as HS
    import ht_pool as HP
    cid = "K0p048"
    run = a.out
    t0 = HS.k_t0(cid)
    tau_end = HS.T_END - t0
    per, taus = HS.k_save_taus(cid)
    nl = HS.n_ladder("K")
    sh = (5, 2, 2, 2)
    for arm in HS.ARMS + ("HREF",):
        d0 = HP.arm_run(run, arm)
        os.makedirs(d0, exist_ok=True)
        json.dump({cid: dict(k_start="window")}, open(os.path.join(d0, "scaled.json"), "w"))
    for arm in HS.ARMS:
        for i in range(nl):
            d = HP.tdir(run, arm, "herm:%s:%d" % (cid, i))
            os.makedirs(d, exist_ok=True)
            for j, x in enumerate((2.0, 4.0, 6.0)):
                np.save(os.path.join(d, "state_t%s.npy" % (("%g" % (x - t0)).replace(".", "p"))),
                        np.full(sh, 1.0 + per[i][j]))
            np.save(os.path.join(d, "state_t%s.npy" % (("%g" % tau_end).replace(".", "p"))), np.full(sh, 1.0 + tau_end))
    for leg, eps in (("h2", 0.0), ("h", 1e-9)):
        d = HP.tdir(run, "HREF", "href:%s:%s" % (cid, leg))
        os.makedirs(os.path.join(d, "branch"), exist_ok=True)
        np.save(os.path.join(d, "state_t%s.npy" % (("%g" % tau_end).replace(".", "p"))), np.full(sh, 1.0 + tau_end + eps))
        with open(os.path.join(d, "branch", "branch_index.jsonl"), "w") as fh:
            for tau in taus:
                fn = "state_tau%s.npy" % repr(float(tau)).replace(".", "p")
                np.save(os.path.join(d, "branch", fn), np.full(sh, 1.0 + tau + eps))
                fh.write(json.dumps(dict(tau=tau, tau_key=repr(float(tau)), ok=True, file=fn, h_branch=1e-5,
                                         t_from=tau - 1e-5, passes=3)) + chr(10))
    HP.errors(types.SimpleNamespace(run=run, job=2, smoke=False, c0_run=None, u_xcheck=None))
    rep = json.load(open(os.path.join(run, "report", "errors_job2.json")))
    rows = [r for r in rep["rows"] if r.get("case") == cid]
    test = [r for r in rows if r.get("arm") in HS.ARMS]
    allok = ok("K errors: one row per arm x rung x t", len(test) == 3 * nl * 4, "%d rows" % len(test))
    bad_t = [r for r in test if r["t"] < 8 and abs(r["t_saved"] - (t0 + per[r["rung"]][[2.0, 4.0, 6.0].index(r["t"])]))
             > 1e-12]
    allok &= ok("K errors: every row at the rung's ACTUAL saved time", not bad_t, "%d off" % len(bad_t))
    nz = [r for r in test if r.get("rel_l2") is None or r["rel_l2"] > 1e-15]
    allok &= ok("K errors: exact-time pairing (synthetic states 1 + tau: rel L2 0 on every row)", not nz,
                "%d rows nonzero / missing, e.g. %s" % (len(nz), nz[:1]))
    nominal = [r for r in rows if r.get("t") not in (None, 8.0) and r.get("t_saved") is None]
    allok &= ok("K errors: no nominal-time rows", not nominal, "%d" % len(nominal))
    fl = [r for r in rows if r.get("rung") == "h_vs_h2"]
    allok &= ok("K errors: floor from h and h/2 at the same tau (= 32/31 x 1e-9 / (1 + tau))",
                len(fl) == 4 and all(abs(r["floor"] - 32 / 31 * 1e-9 / (1 + (r["t_saved"] - t0))) < 1e-15 for r in fl),
                "%s" % [(round(r["t_saved"], 6), r["floor"]) for r in fl])
    print("KWERR", "ALL OK" if allok else "FAILED", flush=True)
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
    ke = sp.add_parser("kwerr")
    ke.add_argument("--out", required=True)
    kw = sp.add_parser("kwin")
    kw.add_argument("--case", required=True)
    kw.add_argument("--no-spos", action="store_true")
    kw.add_argument("--via-pa", action="store_true")
    kw.add_argument("--out", required=True)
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
    if a.cmd == "kwin":
        return kwin(a)
    if a.cmd == "kwerr":
        return kwerr(a)
    return build(a) if a.cmd == "build" else cmp(a)


if __name__ == "__main__":
    sys.exit(main())
