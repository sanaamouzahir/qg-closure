"""hm_kh2d_all.py -- the 2-D HERMES all-cases job (18 Dec, PLAN_kh2d_allcases_comparators_20261218 part A).
ADDITIVE driver beside hm_kh2d_run.py (not edited; its C0 behaviour, CID and COEF are untouched in its own processes).
Cases with HERM-locked (paper_anchored_herm campaigns), to t = 4 (saves t 0, 2, 4):
  C1 r0-r3 (campaign_2d_5; r1-r3 = the cut copies there; their HERM costs live in campaign_2d_2, rows past t 4 to drop)
  C2, C3, V1 r0-r2 (campaign_2d_5);  C4, C5 r0-r2 (campaign_2d_6)
Arms run here: HERMES-noexit (HX), HERM-noexit (RX) FIRST, then HERMES-locked (HL); HERM-locked (RL) = the campaign run.
Per task the driver BINDS the case into hm_kh2d_run's module globals in its own process only (CID = case, COEF = the
coefficient read from the reused HERM task's meta.json, HERM_RUN = the case's campaign) and calls hm_kh2d_run.child:
the child refuses (fail.json) unless dt_repr and coef equal that meta.json.  T_END = 4 (HM_T_END, set before import).
At a run's end the 1.15 GB scheme state (ckpt_state.pkl) is dropped (u + q slots and saves stay).
Phases:
  gate    G1 per case (lab pa HERM = repo HERM, 3 steps bitwise, at the case's coefficient); G8 per case (rungs 0-3 =
          PA.build, dt_repr / coef = the HERM meta.json, coef = PA.COEF_MEASURED); G3 network; G5 arms (C1);
          G2 / G6 / G7 / G9 on C5 r0 and C1 r0 (hm_kh2d_run's criteria); G4 fire price; R reference files ref_h /
          ref_h2 state_t2 / state_t4 per case (t 2 missing = recorded "t2 errors unavailable", not a failure).
  gate10  hm_kh2d_run.gate10 (G10 v2, production packing) on C1 r0 / r1 (env HM_ALL_CASE), its children through this driver.
  pool    every task packed with hm_kh2d_run.pack (production packing); footprint check (<= 40 GB).
  post    per case: runs (f + f_fd dedup, fires, walls), pairs at t 0, 2, 4 (L033: same time and, for equal dt, the
          same step asserted before differencing), errors vs ref_h2 (floor from ref_h)."""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

os.environ["HM_T_END"] = "4.0"                                         # before hm_c0_run / hm_kh2d_run are imported
os.environ.pop("HM_CASE", None)    # hm_c0_run keys its own (unused here) CID on HM_CASE and has no C4 / C5 entry; the case
                                   # of a task travels as --case / HM_ALL_CASE and binds hm_kh2d_run only (bind)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np                                                      # noqa: E402
import hm_c0_run as B                                                   # noqa: E402
import hm_kh2d_run as K                                                 # noqa: E402

SC = "/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm"
CASES = {"C1": ("campaign_2d_5", (0, 1, 2, 3)), "C2": ("campaign_2d_5", (0, 1, 2)), "C3": ("campaign_2d_5", (0, 1, 2)),
         "V1": ("campaign_2d_5", (0, 1, 2)), "C4": ("campaign_2d_6", (0, 1, 2)), "C5": ("campaign_2d_6", (0, 1, 2))}
COST_RUN = {("C1", 1): "campaign_2d_2", ("C1", 2): "campaign_2d_2", ("C1", 3): "campaign_2d_2"}
ARMS_HERE = ("HX", "RX", "HL")                                          # run order: noexit first, then locked
ARM_PRIO = {"HX": 0, "RX": 0, "HL": 1}
STEPS_T4 = {0: 10440, 1: 14880, 2: 20840, 3: 28920}
T_END_ALL = 4.0
G_CASES = ("C5", "C1")                                                  # G2 / G6 / G7 / G9 cells (rung 0)
G10_CASE = "C1"
pack = K.pack
NPROC_MAX, CARD_FRAC = K.NPROC_MAX, K.CARD_FRAC                         # lint reads these
gate10 = K.gate10                                                       # lint (test_kh2d_gates) reads this function
wjson, rjson, same_bits, sname = K.wjson, K.rjson, K.same_bits, K.sname


def herm_root(case):
    return os.path.join(os.environ.get("HM_PA_ROOT") or SC, CASES[case][0])


def herm_meta(case, rung):
    return rjson(os.path.join(herm_root(case), "runs", case, "rung%d" % int(rung), "meta.json"), {}) or {}


def bind(case, rung=0):
    """this process's hm_kh2d_run globals = the case (CID, COEF from the HERM task's meta.json, HERM_RUN)"""
    if case not in CASES:
        raise SystemExit("hm_kh2d_all: case %r unknown" % case)
    m = herm_meta(case, rung)
    if "coef" not in m:
        raise SystemExit("hm_kh2d_all: no coef in %s rung %d meta.json" % (case, rung))
    K.CID, K.COEF = case, float(m["coef"])
    os.environ["HERM_RUN"] = herm_root(case)
    assert K.T_END == T_END_ALL or os.environ.get("HM_TEST_TEND"), "T_END %r" % K.T_END
    return K.COEF


def tasks_all():
    out = [(c, arm, r) for c, (_, rs) in CASES.items() for r in rs for arm in ARMS_HERE]
    return sorted(out, key=lambda x: (ARM_PRIO[x[1]], -STEPS_T4[x[2]], list(CASES).index(x[0]), ARMS_HERE.index(x[1])))


def tdir_all(out, case, arm, rung):
    bind_cid = K.CID
    K.CID = case
    try:
        return K.tdir(out, arm, rung)
    finally:
        K.CID = bind_cid


# ------------------------------------------------------------------------------------------------ child
def child(a):
    case = a.case or os.environ.get("HM_ALL_CASE")
    bind(case, a.rung if int(a.rung) < 4 else 0)
    rc = K.child(a)
    d = K.tdir(a.out, a.arm, a.rung)
    if rc == 0 and os.path.isfile(os.path.join(d, "end.json")):
        st = os.path.join(d, "ckpt_state.pkl")
        if os.path.isfile(st):                                          # footprint: the finished run's scheme state
            sz = os.path.getsize(st)
            os.remove(st)
            wjson(os.path.join(d, "state_dropped.json"), dict(bytes=sz, utc=time.strftime("%FT%TZ", time.gmtime())))
    try:                                                                # measured s/step of this segment
        segs = sorted(glob.glob(os.path.join(d, "seg_*")))
        rows = [r for r in B.read_jsonl([os.path.join(segs[-1], "steps.jsonl")]) if r.get("wall") is not None] if segs else []
        if rows:
            with open(os.path.join(a.out, "log", "pace.jsonl"), "a") as fh:
                fh.write(json.dumps(dict(case=case, arm=a.arm, rung=int(a.rung), seg=os.path.basename(segs[-1]),
                                         steps=len(rows), s_per_step=sum(float(r.get("wall") or 0) for r in rows) / len(rows),
                                         rc=rc, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
    except Exception:  # noqa: BLE001  (record-only)
        pass
    return rc


# ------------------------------------------------------------------------------------------------ gate
def g1_case(a, case, g):
    """hm_kh2d_run's G1 (lab pa HERM = repo HERM, 3 steps, every key bitwise) at this case's coefficient"""
    root = os.environ["HH_ROOT"]
    drv = os.path.join(root, "tests", "identity", "jaxfluids_driver.py")
    args = json.dumps(dict(cid=case, coef=K.COEF, n_scale=float(os.environ.get("HM_G1_NSCALE", "1.0")), dye=1))
    env = dict(os.environ, HERM_HERMES_SOURCE_ND=a.lab, PYTHONPATH=os.path.join(root, "src"))
    outs = {}
    for side in ("lab", "repo"):
        outs[side] = os.path.join(g, "g1_%s_%s.npz" % (case, side))
        with open(os.path.join(g, "g1_%s_%s.log" % (case, side)), "w") as fh:
            rc = subprocess.call([sys.executable, "-B", drv, side, "pa", args, "3", outs[side]], env=env, stdout=fh,
                                 stderr=subprocess.STDOUT)
        if rc:
            return dict(ok=False, why="%s side rc %d" % (side, rc), coef=K.COEF)
    L, R = np.load(outs["lab"]), np.load(outs["repo"])
    bad = [k for k in sorted(set(L.files) | set(R.files))
           if k not in L.files or k not in R.files or L[k].shape != R[k].shape or not same_bits(L[k], R[k])]
    return dict(ok=not bad, differ=bad, coef=K.COEF, herm_npass=L["herm_npass"].tolist() if "herm_npass" in L.files else None)


def g8_case(case):
    """rungs: PA.build dt_repr = the HERM task's meta.json dt_repr; coef = meta coef = PA.COEF_MEASURED"""
    from herm_hermes.cases import paper_anchored as PA
    out, ok = {}, True
    for r in CASES[case][1]:
        m = herm_meta(case, r)
        c = PA.build(case, rung=r, coef=float(m.get("coef")), n_scale=K.N_SCALE)
        row = dict(dt_repr=repr(float(c.dt)), herm_dt_repr=m.get("dt_repr"), coef=m.get("coef"),
                   pa_coef=PA.COEF_MEASURED.get(case), cfl=c.meta["cfl"])
        row["ok"] = (row["dt_repr"] == row["herm_dt_repr"] and float(row["coef"]) == float(row["pa_coef"]))
        ok &= row["ok"]
        out["rung%d" % r] = row
    out["ok"] = ok
    return out


def refs_case(case):
    """reference files (ref_h2: errors, ref_h: floor) at t 2 and 4; t 2 absent = recorded, not a failure"""
    rd = os.path.join(herm_root(case), "runs", case)
    row = {}
    for ref in ("ref_h", "ref_h2"):
        for t in (2.0, 4.0):
            row["%s_t%g" % (ref, t)] = os.path.isfile(os.path.join(rd, ref, sname(t)))
    row["t2_errors"] = "available" if row["ref_h2_t2"] and row["ref_h_t2"] else "unavailable (no t 2 reference state)"
    row["ok"] = row["ref_h2_t4"] and row["ref_h_t4"]
    return row


def gate(a):
    """parent: G1 per case (lab / repo subprocesses), G3; everything that BUILDS a case (G8, G5, G2 / G6 / G7 / G9, G4)
    runs in a fresh process per case (phase gatecase): herm_hermes installs the case's transport law process-globally
    and refuses a second case in one process (18 Dec, 33614779: 'transport already installed with C1')"""
    B.hh_paths()
    import jax
    g = os.path.join(a.out, "gate")
    os.makedirs(g, exist_ok=True)
    res = dict(utc=time.strftime("%FT%TZ", time.gmtime()), gpu=str(jax.devices()[0]), hh_commit=os.environ.get("HH_COMMIT"),
               lab_tree=os.environ.get("HM_TREE"), g_steps=K.G_STEPS, t_end=K.T_END, cases={})
    ok = K.T_END == T_END_ALL
    res["t_end_ok"] = ok
    try:
        ni = B.net_info(a.net)
        good = ni["n_params"] == 565 and ni["arch"] == "n2w12" and ni["sha256_file"].startswith(a.sha or "")
        res["G3"] = dict(ni, ok=good)
    except Exception as ex:  # noqa: BLE001
        res["G3"], good = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex)), False
    ok &= good
    for case in CASES:
        bind(case)
        cr = dict(coef_rung0=K.COEF, herm=herm_root(case))
        cr["G1"] = g1_case(a, case, g)
        cj = os.path.join(g, "gate_case_%s.json" % case)
        if os.path.isfile(cj):
            os.replace(cj, cj + ".prev")
        with open(os.path.join(g, "gatecase_%s.log" % case), "a") as fh:
            rc = subprocess.call([sys.executable, "-B", os.path.abspath(__file__), "gatecase", "--out", a.out, "--case", case,
                                  "--net", a.net], stdout=fh, stderr=subprocess.STDOUT)
        sub = rjson(cj, {}) or {}
        if rc or not sub or sub.get("case") != case:
            sub = dict(ok=False, why="gatecase %s rc %d (log gate/gatecase_%s.log)" % (case, rc, case))
        cr.update({k: v for k, v in sub.items() if k not in ("case", "ok")})
        cr["gatecase_ok"] = bool(sub.get("ok"))
        cr["ok"] = cr["G1"]["ok"] and cr["gatecase_ok"]
        ok &= cr["ok"]
        res["cases"][case] = cr
        wjson(os.path.join(g, "gate.json"), dict(res, ok=False, partial=True))
    res["G4"] = res["cases"].get("C1", {}).get("G4", dict(ok=False, why="no C1 gatecase"))
    res["ok"] = bool(ok)
    wjson(os.path.join(g, "gate.json"), res)
    print(json.dumps(dict(ok=ok, cases={k: v["ok"] for k, v in res["cases"].items()})))
    return 0 if ok else 3


def gatecase(a):
    """ONE case per process (its transport law): G8 + reference files; C1: G5 + G4; G_CASES: G2 / G6 / G7 / G9"""
    B.hh_paths()
    import jax
    case = a.case
    g = os.path.join(a.out, "gate")
    bind(case)
    from herm_hermes.cases import paper_anchored as PA
    res = dict(case=case, coef=K.COEF, G8=g8_case(case), R=refs_case(case))
    ok = res["G8"]["ok"] and res["R"]["ok"]
    c1 = PA.build(case, rung=0, coef=K.COEF, n_scale=K.N_SCALE)
    if case == "C1":
        res["G5"] = {}
        for arm in K.ARMS:
            integ = K.make_integ(c1, arm, a.net if K.ARMS[arm]["scheme"] == "hermes" else None, log=True)
            res["G5"][arm] = K.verify_scheme(integ, arm, log=True)
            ok &= res["G5"][arm]["ok"]
            del integ
    if case in G_CASES:
        c0 = c1
        runs = {}
        for name, arm, net, lg, ev in (("RL", "RL", None, True, None), ("RL_nolog", "RL", None, False, False),
                                       ("RX", "RX", None, True, None), ("RX_nolog", "RX", None, False, False),
                                       ("HL", "HL", a.net, True, None), ("HL_nolog", "HL", a.net, False, False),
                                       ("HX", "HX", a.net, True, None), ("HX_noeval", "HX", a.net, True, False),
                                       ("ZL", "HL", "zero", True, None)):
            integ = K.make_integ(c0, arm, net, log=lg, ev=ev)
            w0 = time.time()
            try:
                runs[name] = K._march(c0, integ, K.G_STEPS)
                runs[name]["wall_s"] = time.time() - w0
            except Exception as ex:  # noqa: BLE001
                runs[name] = dict(fail="%s: %s" % (type(ex).__name__, str(ex)[:300]))
            del integ
        cg = dict(case=case, coef=K.COEF)
        fails = {k: v["fail"] for k, v in runs.items() if "fail" in v}
        if fails:
            cg.update(ok=False, why=fails)
        else:
            bad = K._same_runs(runs["RL"], runs["ZL"], K.G_STEPS)
            cg["G2"] = dict(ok=not bad, bad=bad, passes=sum(runs["RL"]["npass"]),
                            fallback_steps=sum(1 for x in runs["RL"]["dec"] if x == "fallback"))
            g6 = {}
            for on, off in (("HL", "HX"), ("RL", "RX")):
                acted = runs[on]["acted"]
                first = next((i for i, x in enumerate(acted) if x > 0), None)
                upto = K.G_STEPS if first is None else first
                bd = K._same_runs(runs[on], runs[off], upto)
                tests_in = runs[on]["tests"][upto - 1] if upto > 0 else 0
                g6[on + "_vs_" + off] = dict(ok=(not bd) and upto >= 1 and tests_in > 0, bad=bd, compared_steps=upto,
                                             exit_tests_in_stretch=tests_in, first_act_step=(None if first is None else first + 1))
            cg["G6"] = dict(g6, ok=all(v["ok"] for v in g6.values()))

            def inert(x, y, rows_key):
                bd = K._same_runs(runs[x], runs[y], K.G_STEPS)
                eq = dict(lock_equal=runs[x]["lock"] == runs[y]["lock"],
                          ledger_equal=runs[x]["ledger_total"] == runs[y]["ledger_total"],
                          v3cnt_equal=runs[x]["v3cnt"] == runs[y]["v3cnt"],
                          r4_log_equal=runs[x]["r4_log_len"] == runs[y]["r4_log_len"])
                rows = runs[x][rows_key]
                return dict(eq, ok=(not bd) and all(eq.values()) and rows > 0 and not runs[x].get("hook_errors"), bad=bd,
                            rows=rows)
            cg["G7"] = dict(HERMES_locked=inert("HL", "HL_nolog", "jl"), HERM_locked=inert("RL", "RL_nolog", "hl"))
            cg["G7"]["ok"] = cg["G7"]["HERMES_locked"]["ok"] and cg["G7"]["HERM_locked"]["ok"]
            cg["G9"] = dict(HERMES_noexit=inert("HX", "HX_noeval", "xe"), HERM_noexit=inert("RX", "RX_nolog", "xe"))
            cg["G9"]["ok"] = cg["G9"]["HERMES_noexit"]["ok"] and cg["G9"]["HERM_noexit"]["ok"]
            cg["walls_s_per_step_alone"] = {k: v["wall_s"] / K.G_STEPS for k, v in runs.items()}
            cg["ok"] = cg["G2"]["ok"] and cg["G6"]["ok"] and cg["G7"]["ok"] and cg["G9"]["ok"]
        ok &= cg["ok"]
        res["G2679_" + case] = cg
        wjson(os.path.join(g, "gate_case_%s.json" % case), dict(res, ok=False, partial=True))
    if case == "C1":
        try:
            from herm_hermes.correctors import n2
            P, _ = n2.load_params(a.net)
            fire = n2.fire_fn(P, "slab")
            f = c1.problem.f
            dk = f(c1.u0, 0.0) * float(c1.dt)
            dp = 0.5 * dk
            jax.block_until_ready(f(c1.u0, 0.0))
            jax.block_until_ready(fire(dk, dp))

            def tmed(fn, n=40):
                ts = []
                for _ in range(n):
                    t0 = time.perf_counter()
                    jax.block_until_ready(fn())
                    ts.append(time.perf_counter() - t0)
                return float(np.median(ts))
            tf, tn = tmed(lambda: f(c1.u0, 0.0)), tmed(lambda: fire(dk, dp))
            res["G4"] = dict(ok=True, f_s=tf, fire_s=tn, fire_in_f=tn / tf)
        except Exception as ex:  # noqa: BLE001
            res["G4"] = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
            ok = False
    res["ok"] = bool(ok)
    wjson(os.path.join(g, "gate_case_%s.json" % case), res)
    print(json.dumps(dict(case=case, ok=ok)))
    return 0



def gate10_case(a):
    """hm_kh2d_run.gate10 on one new case: its children are launched through THIS driver (K.__file__ rebound in this
    process only) with HM_ALL_CASE set; packing = pack(card) inside gate10"""
    os.environ["HM_ALL_CASE"] = G10_CASE
    bind(G10_CASE)
    K.__file__ = os.path.abspath(__file__)
    K.G10_RUNGS = (0, 1)                        # this job's rungs (no CFL 0.65 rung): rung 1 takes rung 4's role
    K.G10_PAST = {0: 0, 1: 5}                   # stop AT the 0.02 checkpoint (rung 0) / 5 steps past it (rung 1)
    K.G10_CORRUPT = ("RL", 1)
    return K.gate10(a)


# ------------------------------------------------------------------------------------------------ pool
def pool(a):
    import signal
    signal.signal(signal.SIGTERM, K._term)
    signal.signal(signal.SIGUSR1, K._term)
    if not (rjson(os.path.join(a.out, "gate", "gate.json"), {}) or {}).get("ok"):
        raise SystemExit("hm_kh2d_all: gate not ok")
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    tasks = tasks_all()
    todo = [x for x in tasks if not os.path.isfile(os.path.join(tdir_all(a.out, *x), "end.json"))
            and not os.path.isfile(os.path.join(tdir_all(a.out, *x), "fail.json"))]
    card = B.card_gb()
    fr, nmax = pack(card)
    # footprint (scratch cap 40 GB): a RUNNING task holds one scheme state (G10-measured) + 2 u + q slots + its saves;
    # a finished task drops its state (child) and keeps 2 slots + saves t 0, 2, 4 + the witness; + one state in flight
    g10 = rjson(os.path.join(a.out, "gate", K.G10_JSON), {}) or {}
    st_mb = max([float(c.get("state_mb") or 0.0) for c in (g10.get("cells") or {}).values()] or [0.0])
    uq_mb = 7 * 256 * 512 * 5 * 8 / 1e6 * K.N_SCALE ** 2
    keep_mb = (2 + 3 + 2) * uq_mb                                       # 2 slots, 3 saves, witness + slack
    proj = (nmax * st_mb + st_mb + len(tasks) * keep_mb) / 1e3
    fp = dict(state_mb=st_mb, uq_mb=uq_mb, keep_per_run_mb=keep_mb, runs=len(tasks), running=nmax, projected_gb=proj,
              cap_gb=40.0, ok=bool(st_mb > 0 and proj <= 40.0), utc=time.strftime("%FT%TZ", time.gmtime()))
    wjson(os.path.join(a.out, "log", "ckpt_footprint.json"), fp)
    if not fp["ok"]:
        print("hm_kh2d_all: checkpoint footprint over the cap or unmeasured: %s" % json.dumps(fp))
        return 3
    wjson(os.path.join(a.out, "log", "plan.json"), dict(tasks=tasks, todo=todo, card_gb=card, frac=fr, nproc=nmax,
                                                       utc=time.strftime("%FT%TZ", time.gmtime())))
    running, relaunch = {}, {}
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 8)
    thr = str(max(1, cpus // nmax))

    def plog(**kw):
        with open(os.path.join(a.out, "log", "pool.jsonl"), "a") as f2:
            f2.write(json.dumps(dict(kw, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
    while todo or running:
        for key, (p, fh, task) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[key]
            d = tdir_all(a.out, *task)
            done, failed = os.path.isfile(os.path.join(d, "end.json")), os.path.isfile(os.path.join(d, "fail.json"))
            plog(task=key, rc=rc, done=done, failed=failed)
            if not done and not failed and rc != 75 and not K.STOP["flag"]:
                n = relaunch.get(key, 0)
                if n < K.RELAUNCH_MAX:
                    relaunch[key] = n + 1
                    todo.insert(0, task)
                    plog(task=key, relaunch=n + 1)
        if K.STOP["flag"]:
            for key, (p, fh, task) in running.items():
                p.send_signal(signal.SIGTERM)
            for key, (p, fh, task) in running.items():
                p.wait()
            return 75
        while todo and len(running) < nmax:
            case, arm, r = todo.pop(0)
            key = "%s_%s%d" % (case, arm, r)
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr,
                       OMP_NUM_THREADS=thr, MKL_NUM_THREADS=thr, OPENBLAS_NUM_THREADS=thr, HM_ALL_CASE=case)
            fh = open(os.path.join(a.out, "log", "task_%s.log" % key), "a")
            p = subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "child", "--out", a.out, "--case", case,
                                  "--arm", arm, "--rung", str(r), "--net", a.net], env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[key] = (p, fh, (case, arm, r))
        time.sleep(10)
    bad = ["%s_%s%d" % x for x in tasks if not os.path.isfile(os.path.join(tdir_all(a.out, *x), "end.json"))]
    wjson(os.path.join(a.out, "done_pool.json"), dict(ok=not bad, not_finished=bad))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ post (CPU)
def same_time(da, db, t, same_dt):
    """L033: both saves are the state at time t (meta t_save holds t; equal dt_repr => the same step); raises"""
    ma, mb = rjson(os.path.join(da, "meta.json"), {}) or {}, rjson(os.path.join(db, "meta.json"), {}) or {}
    for m, d in ((ma, da), (mb, db)):
        ts = m.get("t_save") or m.get("T_SAVE") or []
        if ts and not any(abs(float(x) - t) < 1e-9 for x in ts):
            raise AssertionError("L033: %s has no save at t %g" % (d, t))
    if same_dt and ma.get("dt_repr") != mb.get("dt_repr"):
        raise AssertionError("L033: dt differs (%s vs %s) for a same-step pair at t %g" % (ma.get("dt_repr"),
                                                                                           mb.get("dt_repr"), t))
    return True


def post(a):
    import hm_resumes as HR
    out = a.out
    price = (rjson(os.path.join(out, "gate", "gate.json"), {}) or {}).get("G4", {}).get("fire_in_f")
    runs, pairs = [], []
    for case, (camp, rungs) in CASES.items():
        bind(case)
        refs = os.path.join(herm_root(case), "runs", case)
        for r in rungs:
            dirs = {arm: (tdir_all(out, case, arm, r), "this job") for arm in ARMS_HERE}
            dirs["RL"] = (os.path.join(refs, "rung%d" % r), "%s (reused)" % camp)
            w = None
            for arm, (d, src) in dirs.items():
                m = rjson(os.path.join(d, "meta.json"), {}) or {}
                row = dict(case=case, rung=r, arm=arm, arm_label=K.arm_lbl(arm), source=src, dir=d, dt=m.get("dt"),
                           coef=m.get("coef"), done=os.path.isfile(os.path.join(d, "end.json")),
                           first_inexact_resume_t=K.first_inexact(d, "this job" if src == "this job" else "lab"))
                if w is None and src == "this job" and os.path.isfile(os.path.join(d, "norm_w.npy")):
                    w = np.load(os.path.join(d, "norm_w.npy"))
                cost_d = d
                if arm == "RL" and (case, r) in COST_RUN:
                    cost_d = None
                    row["cost_note"] = ("HERM costs of C1 r%d live in %s rows that run past t 4 (to t 4.4-6); the cut at "
                                        "t 4 is NOT applied by this post: f not reported here (reuse map 4b: f to t 4 "
                                        "from the cut rows)" % (r, COST_RUN[(case, r)]))
                try:
                    if cost_d and os.path.isdir(cost_d):
                        rr = HR.one(cost_d, "%s_%s_rung%d" % (case, arm, r), os.path.join(out, "report", "resumes"), 5)
                        dd = rr["tables"]["dedup"]
                        row.update(n_resumes=rr["n_resumes"], steps=dd["steps"], passes=dd["passes"],
                                   fallback_pct=dd["fallback_pct"], f_plus_f_fd_dedup=dd["f"])
                except Exception as ex:  # noqa: BLE001
                    row["cost_err"] = "%s: %s" % (type(ex).__name__, ex)
                if K.ARMS[arm]["scheme"] == "hermes" and os.path.isdir(d):
                    row["nn_fires_dedup"] = K.dedup_nn(d)
                    row["nn_fires_in_f"] = row["nn_fires_dedup"] * price if price else None
                for t in (2.0, 4.0):
                    ph, pr, pu = (os.path.join(refs, "ref_h", sname(t)), os.path.join(refs, "ref_h2", sname(t)),
                                  os.path.join(d, sname(t)))
                    if not os.path.isfile(pr):
                        row["ref_h2_err_t%g" % t] = "unavailable (no reference state at t %g)" % t
                    elif os.path.isfile(pu):
                        same_time(d, os.path.join(refs, "ref_h2"), t, False)
                        R = np.load(pr)[:5]
                        nr = float(np.linalg.norm(R))
                        row["ref_h2_err_t%g" % t] = float(np.linalg.norm(np.load(pu)[:5] - R)) / nr
                        if os.path.isfile(ph):
                            same_time(os.path.join(refs, "ref_h"), os.path.join(refs, "ref_h2"), t, False)
                            row["ref_floor_t%g" % t] = (8.0 / 7.0) * float(np.linalg.norm(np.load(ph)[:5] - R)) / nr
                runs.append(row)
            for x, y, kind in K.PAIRS:
                pr = dict(case=case, rung=r, hermes=K.arm_lbl(x), herm=K.arm_lbl(y), kind=kind, herm_source=dirs[y][1])
                fx_ = K.first_inexact(dirs[x][0], "this job")
                fy_ = K.first_inexact(dirs[y][0], "this job" if dirs[y][1] == "this job" else "lab")
                for t in (0.0, 2.0, 4.0):
                    pr["t%g_flagged" % t] = K.flagged(t, fx_) or K.flagged(t, fy_)
                    pa_, pb_ = os.path.join(dirs[x][0], sname(t)), os.path.join(dirs[y][0], sname(t))
                    if w is not None and os.path.isfile(pa_) and os.path.isfile(pb_):
                        same_time(dirs[x][0], dirs[y][0], t, True)
                        for kk, v in K.compare(np.load(pa_), np.load(pb_), w).items():
                            pr["t%g_%s" % (t, kk)] = v
                pairs.append(pr)
    os.makedirs(os.path.join(out, "report"), exist_ok=True)
    wjson(os.path.join(out, "report", "kh2d_allcases.json"), dict(price_fire_in_f=price, runs=runs, pairs=pairs,
                                                                  t_end=T_END_ALL))
    print(json.dumps(dict(runs=len(runs), pairs=len(pairs))))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("gate", "gatecase", "gate10", "child", "pool", "post"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--case")
    ap.add_argument("--arm", choices=tuple(K.ARMS))
    ap.add_argument("--rung", type=int)
    ap.add_argument("--net")
    ap.add_argument("--sha", default="")
    ap.add_argument("--lab")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    return dict(gate=gate, gatecase=gatecase, gate10=gate10_case, child=child, pool=pool, post=post)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
