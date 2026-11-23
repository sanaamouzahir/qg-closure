"""alt_job.py -- ONE packed GPU job of the 23 Nov alternatives (Sanaa: "other attractive alternatives that could run in
parallel"), beside arm A's job; nothing of arm A is read or written.  All runs on the locked twin (lock6: quintic
predictor, exit rule B 19, start tol 3e-10) through the sweep's OWN entry (hermlocked/hl_job10.run_cs, unchanged) with
alt_passes' variant installed BEFORE the lock, priced by the case's own V2 table and measured net price
(hl_job8.checks_of, unchanged), exactly as the 22 Nov equal-error job (eq_job.py) did.

Track H (hybrids, no training; SELECT = Taylor-Green kappa0 0.2):
  u0mem:1, u0mem:0.5        net-free starting-guess memory                         on the dense ladder (8 rungs)
  aa_u0mem:1, aa_u0mem:2    the memory on top of Anderson depth 1 / 2              on the dense ladder
  aa:3                      Anderson depth 3 (is depth 1 / 2 the best net-free bar?) on the dense ladder
  aa_u0:m:f                 CEILING of a starting-guess net on top of Anderson, m in {1, 2}, f in {2, 4, 10}, T1d rungs
Track F (arm F, the starting-guess net; approved by Sanaa 23 Nov):
  gen     HERM marches (bit for bit HERM) writing alt_rec records: FIT = Taylor-Green kappa0 0.252 and 0.8,
          Kelvin-Helmholtz kappa0 0.0336 (the FIT cases the sweep entry runs); SELECT = Taylor-Green kappa0 0.2.
          TEST cases are never run.  Byte budget: v2_budget on HL/data_f (ALT_REC_GB, default 45 GB).
  train   alt_train: kinds F (no memory) and Fm (with the measured previous-step error as input), seeds 0 and 1, from
          scratch, in parallel; per kind the kept seed = the lowest SELECT loss; kill rule SELECT median f < 1.5
  eval    every kind alive: nn1:K on the dense ladder; the best kind also on top of Anderson (aa_nn1:1:K, aa_nn1:2:K)
Steps (done markers in HL/done; resumable on requeue):  stage10 -> smoke (every variant kind 3 steps; rec == HERM bit
for bit; records -> a 2-epoch training -> the trained smoke nets run; STOP on any failure) -> runs1 (H + gen, packed
from the measured smoke peak, <= 9 processes) -> train -> runs2 -> price (report/alt_runs.csv).
    python -B alt_job.py all --hl HL [--run1 RUN1 --run7 RUN7 --tracks H,F]
    python -B alt_job.py run --case C --N n --arm herm_lock6 --variant V --out-root O [--max-steps k]
    python -B alt_job.py plan [--tracks H,F]
"""
import argparse
import csv
import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
HLD = os.path.join(S5, "hermlocked")
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                        # integrators.* / ml3d.* from THIS (stamped) tree, first
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (HLD, os.path.join(S5, "v2_trainer_20261122"), os.path.join(S5, "eqerr_20261122"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import hl_job as J  # noqa: E402
import hl_job8 as J8  # noqa: E402
import hl_job10 as J10  # noqa: E402
import eq_job as EJ  # noqa: E402
import alt_passes as AP  # noqa: E402

SELECT = "TGVk0p2_64"
ARM = "herm_lock6"
C_RUNGS = EJ.C_RUNGS                                  # 147 184 220 260 310 368 520 1040 (the dense HERM ladder exists)
T_RUNGS = EJ.T1D_RUNGS + EJ.T1D_EXTRA                 # 184 220 260 520
FIT_RUNGS = {"TGVk0p252_64": (184, 220, 260, 310, 520), "TGVk0p8_64": (184, 220, 260, 310, 520),
             "KHk0p0336_64": (320, 400, 480, 640)}
SEL_RUNGS = (184, 220, 260, 310, 520)
REC_FIT, REC_SEL = 40, 24
H_LADDER = ("u0mem:1", "u0mem:0.5", "aa_u0mem:1", "aa_u0mem:2", "aa:3")
H_ORACLE = tuple("aa_u0:%d:%g" % (m, f) for m in (1, 2) for f in (2, 4, 10))
ALL_TRACKS = ("H", "F")
KINDS = ("F", "Fm")
SEEDS = (0, 1)
SMOKE_STEPS = J.SMOKE_STEPS                           # 3: the step count nof's step-limited record check expects
SMOKE_N = 184
SMOKE_KH = ("KHk0p0336_64", 320)
EPOCHS = int(os.environ.get("ALT_EPOCHS", "30"))
TRAIN_FRACTION = "0.20"                               # of the card per trainer; 4 at once = 0.8 <= 0.9


def rec_variant(N, cap):
    return "rec:%d:%d" % (max(1, (int(N) - 3) // int(cap)), int(cap))


def plan1(tracks=ALL_TRACKS):
    """(track, split, case, variant, N) of the runs before training"""
    P = []
    if "H" in tracks:
        for N in C_RUNGS:
            P += [("H", None, SELECT, v, N) for v in H_LADDER]
        for N in T_RUNGS:
            P += [("H", None, SELECT, v, N) for v in H_ORACLE]
    if "F" in tracks:
        for case, rungs in FIT_RUNGS.items():
            P += [("Fgen", "fit", case, rec_variant(N, REC_FIT), N) for N in rungs]
        P += [("Fgen", "select", SELECT, rec_variant(N, REC_SEL), N) for N in SEL_RUNGS]
    return P


def plan2(choice):
    """the runs after training: choice = {kind: checkpoint dir} of the kinds ALIVE, choice['best'] = the best kind"""
    P = []
    for k in KINDS:
        if choice.get(k):
            P += [("F", None, SELECT, "nn1:" + k, N) for N in C_RUNGS]
    b = choice.get("best")
    if b:
        for m in (1, 2):
            P += [("F", None, SELECT, "aa_nn1:%d:%s" % (m, b), N) for N in C_RUNGS]
    return P


def root_of(hl, sub, variant):
    return os.path.join(hl, sub, AP.tag(variant))


def run_dir(hl, sub, case, variant, N, smoke=False):
    import hl_driver as D
    return D.run_folder(root_of(hl, sub, variant), ARM, case, N) + ("_smoke" if smoke else "")


def rec_dir(hl, data, split, case, N):
    return os.path.join(hl, data, split, case, "N%04d" % int(N))


# ------------------------------------------------------------------------------------------------ one run (child)
def wrap_lock_patch(variant, built):
    """this process only (eq_job.wrap_lock_patch's pattern): the variant first, then the lock (its exit rule wraps the
    variant's pass loop); every built scheme is kept"""
    from integrators.scheme import hermlocked as HL
    hl0 = HL.patch_nof_core

    def patch_nof_core(K, flags=None, allow_net=False):
        AP.patch_nof_core(K, variant)
        b = K.build_scheme_class

        def keep(orig, cls, R3m, *aa, **kw):
            s = b(orig, cls, R3m, *aa, **kw)
            built.append(s)
            return s
        K.build_scheme_class = keep
        return hl0(K, flags, allow_net)
    HL.patch_nof_core = patch_nof_core
    return hl0


def run_one(a):
    built = []
    wrap_lock_patch(a.variant, built)
    rc = J10.run_cs(a)
    import hl_driver as D
    d = D.run_folder(a.out_root, a.arm, a.case, a.N) + ("_smoke" if a.max_steps else "")
    rec = dict(variant=a.variant, rc=rc, n_schemes=len(built))
    if built:
        s = built[-1]
        rec.update(eq_variant=getattr(s, "eq_variant", None), eq_cnt=getattr(s, "eq_cnt", None),
                   alt=AP.summary(s), exit_installed=bool(getattr(s, "r4_exit_installed", 0)),
                   exit_wraps_variant=bool(getattr(s, "r4_exit_installed", 0)) and (
                       getattr(s, "eq_variant", {}) or {}).get("kind") is not None)
    os.makedirs(d, exist_ok=True)
    J.wjson(os.path.join(d, "alt_variant.json"), rec)
    return rc


def child(hl, run1, case, variant, N, sub, max_steps=None, env=None):
    cmd = [J.PY, "-B", os.path.join(CODE, "alt_job.py"), "run", "--case", case, "--N", str(N), "--arm", ARM,
           "--variant", variant, "--out-root", root_of(hl, sub, variant)] + (
        ["--max-steps", str(max_steps)] if max_steps else [])
    tag = "%s_%s_%s_N%04d%s" % (case, ARM, AP.tag(variant), N, "_smoke" if max_steps else "")
    e = J8.case_env8(hl, run1, case, "HERM", tag)
    e.update(env or {})
    return cmd, e


def rec_env(hl, data, split, case, N, budget=True):
    e = dict(ALT_REC_DIR=rec_dir(hl, data, split, case, N))
    if budget:
        e["ALT_REC_RUN"] = hl
    return e


def net_env(choice):
    return {"ALT_NN1_" + k: choice[k] for k in KINDS if choice.get(k)}


# ------------------------------------------------------------------------------------------------ steps
def stage(a):
    return J10.stage10(a)


def _smoke_run(a, case, variant, N, env, res, peaks, need_exit=True):
    cmd, e = child(a.hl, a.run1, case, variant, N, "smoke", SMOKE_STEPS, env)
    e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    d = run_dir(a.hl, "smoke", case, variant, N, True)
    if os.path.exists(os.path.join(d, "hl_records", "runs.csv")):   # a requeued smoke: the finished run is kept (the
        rc = (J.rjson(os.path.join(d, "summary.json"), {}) or {}).get("rc")   # entry refuses to overwrite records)
        J.say("smoke: kept %s" % d)
    else:
        J.say("smoke: %s" % " ".join(cmd))
        rc = subprocess.call(cmd, env=e, cwd=J.SI)
    try:
        r, _ = J8.checks_of(a.hl, case, ARM, N, d, rc, True)
    except Exception as ex:                                         # noqa: BLE001  recorded = failed
        r = dict(ok=False, failed=["checks raised %s: %s" % (type(ex).__name__, ex)], missing=None, C=None,
                 peak_bytes=None)
    na, why = J.nof_accept(d, rc)
    ev = J.rjson(os.path.join(d, "alt_variant.json"), {}) or {}
    gate = bool(na and not r.get("missing") and r.get("C") is not None and r.get("peak_bytes"))
    if need_exit:
        gate = gate and bool(ev.get("exit_wraps_variant"))
    x = dict(case=case, variant=variant, rc=rc, nof=why, C=r.get("C"), missing=r.get("missing"),
             section10_failed=r.get("failed"), peak_bytes=r.get("peak_bytes"), alt=(ev.get("alt") or {}).get("cnt"),
             ok=gate, dir=d)
    res["runs"].append(x)
    peaks.append(r.get("peak_bytes") or 0)
    return x


def train_cmd(data, kind, seed, out, epochs, batch=4, max_fit=0):
    return [J.PY, "-B", os.path.join(CODE, "alt_train.py"), "train", "--data", data, "--kind", kind, "--seed",
            str(seed), "--out", out, "--epochs", str(epochs), "--batch", str(batch)] + (
        ["--max-fit", str(max_fit)] if max_fit else [])


def smoke(a):
    """every variant kind on SMOKE_STEPS steps.  HERM or a hybrid failing STOPS the job.  The arm F chain (records ==
    HERM bit for bit, records written, training at the production batch inside TRAIN_FRACTION of the card, the trained
    nets running) failing drops track F ONLY when track H is also asked for: H still runs, the failure is recorded in
    smoke_alt.json (tracks_run, armF_failed) and the job ends with exit code 7"""
    J.need(a.hl, "stage10")
    res, peaks = dict(tree_commit=J.tree(), runs=[]), []
    ok = _smoke_run(a, SELECT, "herm", SMOKE_N, None, res, peaks, need_exit=False)["ok"]
    if "H" in a.tracks:
        for v in ("u0mem:1", "aa_u0mem:2", "aa_u0:2:4", "aa:3"):
            ok = _smoke_run(a, SELECT, v, SMOKE_N, None, res, peaks)["ok"] and ok
    okf, whyf = True, None
    if "F" in a.tracks and ok:
        okf, whyf = smoke_f(a, res, peaks)
    tracks_run = [t for t in a.tracks if t != "F" or okf]
    ok = bool(ok and tracks_run)
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None, tracks_run=tracks_run, armF_failed=whyf)
    J.wjson(os.path.join(a.hl, "done", "smoke_alt.json"), res)
    J.say("smoke %s: peak %s; tracks %s; arm F %s; failed runs %s" % (
        "OK" if ok else "STOP", res["peak_bytes"], tracks_run, whyf or "ok",
        [(x["case"], x["variant"]) for x in res["runs"] if not x["ok"]]))
    return 0 if ok else 5


def smoke_f(a, res, peaks):
    """(ok, why) of the arm F chain on the smoke records"""
    sd, vs = "data_smoke", "rec:1:3"
    xs = _smoke_run(a, SELECT, vs, SMOKE_N, rec_env(a.hl, sd, "select", SELECT, SMOKE_N, False), res, peaks)
    xk = _smoke_run(a, SMOKE_KH[0], vs, SMOKE_KH[1], rec_env(a.hl, sd, "fit", *SMOKE_KH, budget=False), res, peaks)
    nrec = [(x.get("alt") or {}).get("records", 0) for x in (xs, xk)]
    try:                                                 # the recorder leaves no trace: rec == HERM bit for bit
        da = run_dir(a.hl, "smoke", SELECT, "herm", SMOKE_N, True)
        db = run_dir(a.hl, "smoke", SELECT, vs, SMOKE_N, True)   # step-limited rows hold no error at T: the equal-error
        idr = EJ.smoke_errT_absent(J.identity_compare(da, db), J.rjson(os.path.join(da, "row.json"), {}) or {},
                                   J.rjson(os.path.join(db, "row.json"), {}) or {})   # lane's fix I4 (job 30106806)
    except Exception as ex:                                         # noqa: BLE001
        idr = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
    res.update(rec_identity=idr, smoke_records=nrec)
    if not (xs["ok"] and xk["ok"]):
        return False, "a record run failed"
    if not idr.get("ok"):
        return False, "the record run is not HERM bit for bit: %s" % idr.get("why")
    if not all(n >= 1 for n in nrec):
        return False, "no record written (%s)" % nrec
    data = os.path.join(a.hl, sd)                        # the whole training chain on the smoke records
    e = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=TRAIN_FRACTION)
    if subprocess.call([J.PY, "-B", os.path.join(CODE, "alt_train.py"), "prep", "--data", data], env=e, cwd=J.SI):
        return False, "alt_train prep failed"
    nets = {}
    for k in KINDS:
        out = os.path.join(a.hl, "models_smoke", "%s_smoke" % k)
        bad = subprocess.call(train_cmd(data, k, 0, out, 2), env=e, cwd=J.SI)        # the production batch
        rj = J.rjson(os.path.join(out, "result.json"), {}) or {}
        nets[k] = out if (rj.get("ok") and not bad) else None
        res.setdefault("train", {})[k] = dict(ok=bool(nets[k]), f=rj.get("f"), peak_bytes=rj.get("peak_bytes"),
                                              cap_fraction=float(TRAIN_FRACTION), batch=4)
    if not all(nets.values()):
        return False, "the smoke training failed (%s)" % [k for k in KINDS if not nets[k]]
    for v in ("nn1:F", "nn1:Fm", "aa_nn1:1:Fm"):
        x = _smoke_run(a, SELECT, v, SMOKE_N, net_env(nets), res, peaks)
        if not (x["ok"] and (x.get("alt") or {}).get("nn_calls", 0) >= 1):
            return False, "the trained smoke net did not run (%s)" % v
    return True, None


def _pool(a, rows, label, env_of):
    import cs
    import cs9
    card = cs9.card_mib()
    os.environ.setdefault("HL_NPROC_MAX", "9")
    mf, nproc = J.caps(J.done(a.hl, "smoke_alt").get("peak_bytes"), card)
    nproc = min(nproc, 9)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    cs.say("caps from the smoke peak: mf %.3f x card %.0f MiB, %d processes" % (mf, card, nproc))
    tasks = []
    for track, split, case, v, N in rows:
        d = run_dir(a.hl, "runs", case, v, N)
        cmd, env = child(a.hl, a.run1, case, v, N, "runs", env=env_of(track, split, case, v, N))
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        k = AP.parse(v)[0]
        w = float(N) * (3.0 if k == "aa_u0" else (2.5 if k == "rec" else 1.0))
        tasks.append(cs.Task("alt_%s_%s_N%04d" % (case, AP.tag(v), N), cmd, env, "solver", (), w,
                             done=lambda d=d: os.path.exists(os.path.join(d, "hl_records", "runs.csv")) and
                             J.nof_accept(d, None)[0]))
    return cs.run_dag(a.hl, tasks, nproc, "%s, %d runs" % (label, len(tasks)))


def runs1(a):
    J.need(a.hl, "stage10", "smoke_alt")
    if "F" in a.tracks:
        import v2_budget as VB
        b = VB.set_budget(a.hl, float(os.environ.get("ALT_REC_GB", "45")), 0.0)
        J.say("record byte budget: cap %.1f GB under %s/data*" % (b["cap_bytes"] / 1e9, a.hl))
    return _pool(a, plan1(a.tracks), "alternatives: hybrids + arm F records",
                 lambda track, split, case, v, N: rec_env(a.hl, "data_f", split, case, N) if track == "Fgen" else {})


def choose(models):
    """{kind: dir} of the kinds alive (kept seed = lowest SELECT loss), 'best' = the alive kind with the lowest loss"""
    out, table = {}, []
    for k in KINDS:
        best = None
        for s in SEEDS:
            d = os.path.join(models, "%s_s%d" % (k, s))
            r = J.rjson(os.path.join(d, "result.json"), {}) or {}
            table.append(dict(kind=k, seed=s, ok=r.get("ok"), select_loss=r.get("select_loss"), f=r.get("f"),
                              f_by_rung=r.get("f_by_rung"), f_plain_memory=r.get("f_plain_memory"),
                              killed=r.get("killed"), dir=d))
            if r.get("ok") and r.get("select_loss") is not None and (best is None or r["select_loss"] < best[0]):
                best = (r["select_loss"], d, bool(r.get("killed")))
        out[k] = best[1] if (best and not best[2]) else None
        out[k + "_loss"] = best[0] if best else None
    alive = [(out[k + "_loss"], k) for k in KINDS if out[k]]
    out["best"] = min(alive)[1] if alive else None
    out["table"] = table
    return out


def trainers_at_once(hl):
    """the packing of the trainers is MEASURED by the smoke: there every kind trained at the production batch inside
    TRAIN_FRACTION of the card (the allocator's hard cap).  All of them passed -> 4 at once (4 x 0.20 = 0.8 <= 0.9 of
    the card); otherwise one at a time at 0.80"""
    tr = (J.done(hl, "smoke_alt") or {}).get("train") or {}
    ok = len(tr) == len(KINDS) and all(v.get("ok") and v.get("cap_fraction") is not None and
                                       float(v["cap_fraction"]) <= float(TRAIN_FRACTION) for v in tr.values())
    return len(KINDS) * len(SEEDS) if ok else 1


def train(a):
    J.need(a.hl, "stage10", "smoke_alt")
    data, models = os.path.join(a.hl, "data_f"), os.path.join(a.hl, "models")
    os.makedirs(os.path.join(a.hl, "log"), exist_ok=True)
    e = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=TRAIN_FRACTION)
    if not os.path.exists(os.path.join(data, "norm.json")):
        if subprocess.call([J.PY, "-B", os.path.join(CODE, "alt_train.py"), "prep", "--data", data], env=e, cwd=J.SI):
            J.say("train: prep failed (no records?)")
            return 5
    par = trainers_at_once(a.hl)
    if par == 1:
        e["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.80"
    todo = [(k, s) for k in KINDS for s in SEEDS
            if not (J.rjson(os.path.join(models, "%s_s%d" % (k, s), "result.json"), {}) or {}).get("ok")]
    bad = 0
    for i in range(0, len(todo), par):
        procs = []
        for k, s in todo[i:i + par]:
            lg = open(os.path.join(a.hl, "log", "train_%s_s%d.log" % (k, s)), "a")
            procs.append((subprocess.Popen(train_cmd(data, k, s, os.path.join(models, "%s_s%d" % (k, s)), EPOCHS), env=e,
                                           cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT), lg))
        for p, lg in procs:
            bad += int(bool(p.wait()))
            lg.close()
    ch = choose(models)
    ch["tree_commit"] = J.tree()
    ch["ok"] = any(r["ok"] for r in ch["table"])
    J.wjson(os.path.join(a.hl, "done", "train_alt.json"), ch)
    J.say("train: %d trainers failed; alive %s, best %s" % (bad, [k for k in KINDS if ch[k]], ch["best"]))
    return 0 if ch["ok"] else 5


def runs2(a):
    ch = J.done(a.hl, "train_alt")
    rows = plan2(ch)
    if not rows:
        J.say("runs2: every starting-guess net was killed (SELECT median f < 1.5) or failed: no run")
        return 0
    return _pool(a, rows, "arm F on SELECT", lambda *x: net_env(ch))


COLS = EJ.COLS + ("case", "split", "alt_attempts", "alt_quintic", "alt_used", "alt_guard_fb", "alt_no_mem", "alt_nn_calls",
                  "alt_records", "alt_rec_shadow_fail", "f_used_median", "f_used_p25", "f_used_p75", "f_used_n")


def price(a):
    rows = []
    ch = J.done(a.hl, "train_alt") if "F" in a.tracks else {}
    for track, split, case, v, N in plan1(a.tracks) + plan2(ch or {}):
        d = run_dir(a.hl, "runs", case, v, N)
        sm = J.rjson(os.path.join(d, "summary.json"), {}) or {}
        ev = J.rjson(os.path.join(d, "alt_variant.json"), {}) or {}
        k = AP.parse(v)[0] or EJ.EP.parse(v)[0]
        row = dict(track=track, arm=ARM, variant=v, kind=k or "herm", N=N, run=d, case=case, split=split)
        if not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")):
            row.update(ok=False, nof="no records (not started or not reached)")
            rows.append(row)
            continue
        try:
            r, rr = J8.checks_of(a.hl, case, ARM, N, d, sm.get("rc"), False)
        except Exception as ex:                                     # noqa: BLE001
            r, rr = dict(ok=False, nof="pricing raised %s: %s" % (type(ex).__name__, str(ex)[:200])), None
        row.update(ok=bool(J.nof_accept(d, None)[0] and rr is not None and rr.get("C") is not None),
                   nof=r.get("nof"), section10_failed=json.dumps(r.get("failed")), missing=json.dumps(r.get("missing")))
        if rr:
            for c in COLS:
                if c in rr and c not in row:
                    row[c] = rr[c]
        al = ev.get("alt") or {}
        cnt, fu, ec = al.get("cnt") or {}, al.get("f_used") or {}, ev.get("eq_cnt") or {}
        row.update({"alt_" + c: cnt.get(c) for c in ("attempts", "quintic", "used", "guard_fb", "no_mem", "nn_calls",
                                                     "records", "rec_shadow_fail")})
        row.update(f_used_median=fu.get("median"), f_used_p25=fu.get("p25"), f_used_p75=fu.get("p75"),
                   f_used_n=fu.get("n"), aa_pass=ec.get("aa_pass"), u0_calls=cnt.get("u0_calls"),
                   shadow_ok=cnt.get("shadow_ok"), shadow_fail=cnt.get("shadow_fail"))
        rows.append(row)
    os.makedirs(os.path.join(a.hl, "report"), exist_ok=True)
    with open(os.path.join(a.hl, "report", "alt_runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    if ch:
        J.wjson(os.path.join(a.hl, "report", "armF_training.json"), ch)
    n_ok = sum(1 for r in rows if r.get("ok"))
    J.wjson(os.path.join(a.hl, "done", "price_alt.json"), dict(
        tree_commit=J.tree(), n=len(rows), n_ok=n_ok,
        not_ok=[(r["case"], r["variant"], r["N"], r.get("nof")) for r in rows if not r.get("ok")]))
    J.say("price: %d runs, %d ok" % (len(rows), n_ok))
    return 0


def all_steps(a):
    for name, fn in (("stage10", stage), ("smoke_alt", smoke)):
        dn = J.done(a.hl, name) or {}
        if dn.get("ok") and dn.get("tree_commit") == J.tree():
            J.say("%s: done at this tree (resumed)" % name)
            continue
        rc = fn(a)
        if rc:
            J.say("%s rc %s: STOP (no later step started)" % (name, rc))
            return rc
    sm = J.done(a.hl, "smoke_alt") or {}
    dropped = [t for t in a.tracks if t not in (sm.get("tracks_run") or a.tracks)]
    if dropped:
        J.say("smoke dropped track %s (%s): the job goes on with %s and ends with exit code 7" % (
            dropped, sm.get("armF_failed"), sm.get("tracks_run")))
        a.tracks = tuple(sm["tracks_run"])
    rc1 = runs1(a)
    J.say("runs1 rc %s" % rc1)
    rc2 = rc3 = 0
    if "F" in a.tracks:
        rc2 = train(a)
        J.say("train rc %s" % rc2)
        if not rc2:
            rc3 = runs2(a)
            J.say("runs2 rc %s" % rc3)
    J.say("pricing every run")
    return max(rc1, rc2, rc3, price(a), 7 if dropped else 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("all", "stage", "smoke", "runs1", "train", "runs2", "price", "plan"):
        p = sp.add_parser(n)
        p.add_argument("--hl", required=(n != "plan"))
        p.add_argument("--run1", default=J8.CS16)
        p.add_argument("--run7", default=J8.SCR + "/hermlocked3d/run_1")
        p.add_argument("--tracks", default=",".join(ALL_TRACKS))
    r = sp.add_parser("run")
    r.add_argument("--case", required=True, choices=(SELECT,) + tuple(FIT_RUNGS))
    r.add_argument("--N", type=int, required=True)
    r.add_argument("--arm", required=True, choices=(ARM,))
    r.add_argument("--variant", required=True)
    r.add_argument("--out-root", required=True)
    r.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        import hl_driver as D
        if AP.parse(a.variant)[0] is None:
            EJ.EP.parse(a.variant)
        try:
            return run_one(a)
        except D.Refused as ex:
            print("[alt_job] REFUSED: %s" % ex, flush=True)
            return 2
    a.tracks = tuple(x for x in a.tracks.replace("+", ",").split(",") if x)   # 'H+F': no comma inside sbatch --export
    if not a.tracks or any(x not in ALL_TRACKS for x in a.tracks):
        raise SystemExit("alt_job: --tracks must be a subset of %s" % (ALL_TRACKS,))
    if a.cmd == "plan":
        P = plan1(a.tracks)
        for p in P:
            print(*p)
        print(len(P), "runs before training;", (len(KINDS) + 2) * len(C_RUNGS) if "F" in a.tracks else 0,
              "at most after it")
        return 0
    os.makedirs(os.path.join(a.hl, "done"), exist_ok=True)
    return {"all": all_steps, "stage": stage, "smoke": smoke, "runs1": runs1, "train": train, "runs2": runs2,
            "price": price}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
