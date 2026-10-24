"""gnd.py -- the Krylov initial-guess net RETRAINED ON MORE DATA (3-D lane, 24 Oct 2026; plan: scratchpad
PLAN_3D_TRAINING_20261024.md).  Follows job 26659970 (nk_guess, KILL: underfit on 34 train samples, loss still falling at
the 300-epoch cap).

ONE change vs that job: the training-set size (34 -> ~206 samples), same cases / rungs / net / target / seat.  The learning
curve (old 34 / half / all, every arm the same optimizer-step budget, trained to plateau) separates data from training length.

DEPARTURE (stated in every result, unchanged from the approved NK pilot): Newton-Krylov inside the three-step step.

    python -B gnd.py rk3     --out OUT --case C                         RK3 wall comparator on the in-loop window
    python -B gnd.py data    --out OUT --data DATA --case C --M m [--cend 800] [--record-from 200]
    python -B gnd.py audit   --out OUT --data DATA
    python -B gnd.py train   --out OUT --arm all|half|old34 --data DATA --old-roots R1 R2 [--steps 5000]
    python -B gnd.py inloop  --out OUT --case C --M m --arm no_guess|net
    python -B gnd.py plots   --out OUT [--prev-out P]                   (jax-free, matplotlib)
    python -B gnd.py table   --out OUT [--prev-out P]                   (jax-free)
    python -B gnd.py paths   --out OUT --data DATA                      (every output path; the dry run and the job's last lines)

Output tree (type first, one folder per arm, names in words):
  OUT/json/data_recording/<case>_M<M>.json           OUT/json/audit_of_recorded_steps/audit.json
  OUT/json/rk3_comparator/<case>.json                 OUT/json/<arm>/training.json, a_priori.json, in_loop/<case>_M<M>.json
  OUT/models/<arm>/ (weights, manifest, resume state) OUT/npz/<arm>/field_slices.npz
  OUT/png/<arm>/*.png, OUT/png/learning_curve_across_training_set_sizes/*.png      OUT/md/captions/<png folder>.md
  OUT/md/tables/RESULTS.md, PER_SAMPLE_A_PRIORI.md    OUT/work/ (transient files of delegated stages)
Data: DATA/<case>[__TEST_SPLIT_not_for_training]/M<M>/step_<j>.npz (the pilot recorder's format; shadow-Picard ARRAYS not
stored, their norms kept: meta 'shadow_arrays_stored' false).
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
import traceback

DETFLAG = "--xla_gpu_deterministic_ops=true"
assert "jax" not in sys.modules
if DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

CODE = os.path.dirname(os.path.abspath(__file__))
GND = os.path.dirname(CODE)                                  # experiments/S5_3d/krylov_guess_net_more_data
S5 = os.path.dirname(GND)
ROOT = os.path.dirname(os.path.dirname(S5))
NKG_CODE = os.path.join(S5, "nk_guess", "code")
for _d in (ROOT, os.path.join(S5, "code"), os.path.join(S5, "nk_pilot", "code"), NKG_CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import nk_guess as NG  # noqa: E402  (nk_pilot -> s5_run -> e31ctx before jax)

NP, S5R = NG.NP, NG.S5R
CAMPAIGN = "krylov_guess_net_more_data_20261024"
NG.CAMPAIGN = CAMPAIGN                                       # rows written by the delegated nk_guess stages carry OUR label
DEPARTURE = NG.DEPARTURE
CHANGE = ("ONE change vs job 26659970: training-set size 34 -> ~206 samples (same cases, rungs, net, target, seat); every "
          "arm trained to plateau with the same optimizer-step budget")
ARM = {"old34": "guess_net_old_34_samples_trained_to_plateau",
       "half": "guess_net_half_of_data_trained_to_plateau",
       "all": "guess_net_all_data_trained_to_plateau"}
ARM_WORDS = {"old34": "the 34 samples of 23 Oct", "half": "half of the data", "all": "all the data"}
NOGUESS = "no_initial_guess"
LEARNING = "learning_curve_across_training_set_sizes"
TRAIN_SEL = "KHr_64:20,25,35,40"
VAL_SEL = "KHr_64:30"
TEST_SEL = "TGVL_64:20,30,40"
INLOOP_CELLS = (("KHr_64", 30), ("KHr_64", 40), ("TGVL_64", 30), ("TGVL_64", 40))
PREV_JOB = "26659970"


def say(msg):
    print("[gnd %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def P(out, *parts):
    return os.path.join(out, *parts)


def mk(p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def wjson(path, obj):
    mk(path)
    S5R.write_json_atomic(path, obj)
    say("saved %s" % path)


def num(M):
    return int(M) if float(M).is_integer() else float(M)


# ------------------------------------------------------------------------------------------------ rk3 (delegated)
def rk3(a):
    final = P(a.out, "json", "rk3_comparator", "%s.json" % a.case)
    if os.path.exists(final):
        say("rk3 %s: SKIP (finished %s)" % (a.case, final))
        return 0
    work = P(a.out, "work", "rk3")
    rc = NP.run_rk3(argparse.Namespace(out=work, case=a.case))
    src = P(work, "json", "rk3_%s.json" % a.case)
    if rc == 0 and os.path.exists(src):
        mk(final)
        os.replace(src, final)
        say("saved %s" % final)
    return rc


# ------------------------------------------------------------------------------------------------ data
class SlimRecorder(NP.Recorder):
    """the pilot recorder unchanged, except the shadow-Picard ARRAYS are not kept (their norms are: the audit's shadow
    rates); halves the disk per step.  Every other array and key is the pilot's."""

    def shadow(self, k, u, dup, nd):
        np = self.np
        self.cur["sh_u"].append(np.zeros((0,), np.float64))
        self.cur["sh_dup"].append(np.zeros((0,), np.float64))
        self.cur["sh_n"].append(float(nd))


def data(a):
    final = P(a.out, "json", "data_recording", "%s_M%s.json" % (a.case, a.M))
    if os.path.exists(final):
        say("data %s M=%s: SKIP (finished %s)" % (a.case, a.M, final))
        return 0
    M = num(a.M)
    spec = NP.CASES[a.case]
    row = {"case": a.case, "M": M, "campaign": CAMPAIGN, "departure": DEPARTURE, "change": CHANGE, "split": spec["split"],
           "job": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"), "nk_options": NP.NK_OPTS,
           "cend": float(a.cend), "record_from_h": float(a.record_from)}
    t0w = time.perf_counter()
    try:
        import numpy as np
        from integrators.scheme import rhem3 as R3, rhem3_nk as NK, march3 as M3
        case = S5R.Case(a.case, refs=False)                 # data only: no reference is read
        case.spec = dict(case.spec, cend=float(a.cend))     # the longer data window (the in-loop window stays 200 h)
        import jax
        row["gpu"] = str(jax.devices()[0].device_kind)
        nint, dt, Meff = S5R.rung(case, M, 3)
        t_end = case.t0 + nint * dt
        t_rec = case.t0 + float(a.record_from) * case.h
        acfl = float(case.smax(case.u0)) * dt / min(case.dx)
        row.update(Nt=nint, dt=dt, M_effective=Meff, h_rk3=case.h, t0=case.t0, t_end=t_end, t_record_from=t_rec,
                   dx=case.dx, acoustic_cfl_u0=acfl)
        tag = "__TEST_SPLIT_not_for_training" if spec["split"] == "test" else ""
        fold = P(a.data, "%s%s" % (a.case, tag), "M%s" % M)
        say("DATA %s M=%s | scheme: the three-step scheme, 1-D data-lane rules, chord Newton-Krylov (GCRO(10), tau_in "
            "3e-3, heat-only pc 2 MG cycles, stop E1 + guard 1e-3 + stall2g) | dt = %.4g = %.4g x h_RK3, Nt = %d | dx = %s "
            "| window [t0, t0 + %g h_RK3], steps recorded from t0 + %g h_RK3 (the pilot holds [t0, t0 + 200 h]) | "
            "acoustic CFL %.3f | WHY: 6x more training samples for the guess net (the one change) | -> %s"
            % (a.case, M, dt, Meff, nint, ["%.5g" % x for x in case.dx], float(a.cend), float(a.record_from), acfl, fold))
        meta = {"case": a.case, "M": M, "M_effective": Meff, "dt": dt, "h_rk3": case.h, "dx": case.dx,
                "split": spec["split"], "campaign": CAMPAIGN, "departure": DEPARTURE, "nk_options": NP.NK_OPTS,
                "L_policy": "one heat L per step at the predictor (as the pilot)", "dtype": "float64",
                "record_window_h": [float(a.record_from), float(a.cend)], "shadow_arrays_stored": False}
        rec = SlimRecorder(fold, meta)
        o = dict(R3.RULES_1D)
        o.update(NP.NK_OPTS)
        sch = NK.RHEM3NK(case.prob, nk_recorder=None, **o)
        prob = case.prob
        steps = []

        def arm_rec(S):                                      # record the NEXT step iff it starts at t >= t_rec
            sch.nk_recorder = rec if S["t"] >= t_rec - 1e-9 * case.h else None

        def on_start(S, recs):
            prob.take()
            rec.set_history(S)
            arm_rec(S)

        def on_step(S, r, u_prev):
            prob.take()
            steps.append(r)
            rec.accept(r.get("kind") == "three_step")
            rec.set_history(S)
            arm_rec(S)

        t1 = time.perf_counter()
        res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", on_step=on_step, on_start=on_start,
                       on_fail=lambda ex, info: prob.take())
        S5R._block(res["u"])
        row["wall_s"] = time.perf_counter() - t1
        row["status"] = res["status"]
        row["fail_reason"] = res.get("fail_reason")
        row["finite_end"] = bool(np.all(np.isfinite(np.asarray(res["u"]))))
        import hashlib
        row["end_state_sha256"] = hashlib.sha256(np.ascontiguousarray(np.asarray(res["u"], np.float64)).tobytes()).hexdigest()
        row["t_final"] = float(res["t"])
        row["n_steps"] = len(steps)
        row["nsubfb"] = int(sch.cnt.d.get("n_subfb", 0))
        acc = [L for L in sch.nk_steps if L["status"] == "ok"]
        if acc:
            row["nk_iterations_per_step_mean"] = sum(L["npass"] for L in acc) / len(acc)
            vp = [v for L in acc for v in L["vectors_per_pass"]]
            row["vectors_per_iteration_mean"] = sum(vp) / len(vp) if vp else None
        row["data"] = {"folder": fold, "files": rec.files, "n_files": len(rec.files), "bytes": rec.bytes,
                       "pending_not_accepted": sorted(os.path.basename(p) for p in glob.glob(P(fold, "*.pending.npz"))),
                       "record_counts": getattr(sch, "rec_cnt", {})}
        say("data %s M=%s: %s, %d steps, %d recorded (%.2f GB), wall %.1f s, fallbacks %d" % (
            a.case, M, res["status"], len(steps), len(rec.files), rec.bytes / 1e9, row["wall_s"], row["nsubfb"]))
        if not rec.files:
            row["status"] = "error:no_steps_recorded"
    except Exception as ex:                                  # noqa: BLE001
        row["status"] = "error:%s" % type(ex).__name__
        row["error"] = str(ex)[:2000]
        row["traceback"] = traceback.format_exc()[-6000:]
        say("data %s M=%s: ERROR %s" % (a.case, a.M, row["error"][:400]))
    row["wall_total_s"] = time.perf_counter() - t0w
    bad = str(row.get("status", "")).startswith("error")
    wjson(final.replace(".json", ".error.json") if bad else final, row)
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ audit (delegated)
def audit(a):
    final = P(a.out, "json", "audit_of_recorded_steps", "audit.json")
    if os.path.exists(final):
        say("audit: SKIP (finished %s)" % final)
        return 0
    work = P(a.out, "work", "audit")
    rc = NG.audit(argparse.Namespace(out=work, data_roots=[a.data]))
    src = P(work, "json", "audit.json")
    if rc == 0 and os.path.exists(src):
        mk(final)
        os.replace(src, final)
        say("saved %s (the new data; the pilot's steps were audited by job %s)" % (final, PREV_JOB))
    return rc


# ------------------------------------------------------------------------------------------------ samples
def collect(roots, sel, role, allow_wiring=False):
    """[(x, c, y, info)] for (case, M) in sel from every root that holds it (several roots may hold the same (case, M):
    the pilot window and the later window); info gets 'root' and 'step_index' (the step's position in its folder)"""
    out = []
    for cname, M in NG.parse_sel(sel):
        found = 0
        for r in roots:
            fo = NG.folders([r])
            if (cname, M) not in fo:
                continue
            found += 1
            smp = NG.samples(cname, M, fo[(cname, M)])
            files = sorted({i["file"] for *_, i in smp})
            for s_ in smp:
                s_[3]["root"] = r
                s_[3]["step_index"] = files.index(s_[3]["file"])
            if role != "test" and not allow_wiring:
                if any(i["test"] for *_, i in smp) or NG.SPLIT.get(cname) == "test":
                    raise RuntimeError("REFUSED: %s M=%s is TEST-split data and cannot enter the %s set" % (cname, M, role))
            out.extend(smp)
            say("%s: %s M=%s -> %d samples (%s)" % (role, cname, M, len(smp), fo[(cname, M)]))
        if not found:
            raise RuntimeError("no data folder for %s M=%s in %s" % (cname, M, roots))
    return out


def subset(old, new, arm):
    """old34: the 23 Oct training samples; half: + every other NEW step (even step index, both NK iterates of a step
    together); all: + every new step"""
    if arm == "old34":
        return list(old)
    if arm == "half":
        return list(old) + [s for s in new if s[3]["step_index"] % 2 == 0]
    return list(old) + list(new)


def plateau(hist, frac=0.2, tol=0.02):
    """reached iff the best validation loss improved by < tol (relative) over the last frac of the epochs run"""
    if len(hist) < 5:
        return False, None
    n0 = int(math.floor((1.0 - frac) * len(hist)))
    v_then = min(h[2] for h in hist[:max(n0, 1)])
    v_end = min(h[2] for h in hist)
    gain = (v_then - v_end) / v_then if v_then > 0 else 0.0
    return bool(gain < tol), float(gain)


def summarise(rows):
    """per (case, M): n, median / min / max of e_dup, e_net, target recovered"""
    import numpy as np
    by = {}
    for r in rows:
        by.setdefault((r["case"], r["M"]), []).append(r)
    out = []
    for (c, M), rr in sorted(by.items(), key=lambda kv: (kv[0][0], float(kv[0][1]))):
        d = {"case": c, "M": M, "n": len(rr)}
        for k in ("e_dup", "e_net", "target_recovered"):
            v = np.array([x[k] for x in rr], dtype=float)
            d[k] = {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
        out.append(d)
    return out


def train(a):
    import numpy as np
    from ml3d import models3d as M3D, fit3d as FIT
    arm = ARM[a.arm]
    tj, aj = P(a.out, "json", arm, "training.json"), P(a.out, "json", arm, "a_priori.json")
    if os.path.exists(tj) and os.path.exists(aj):
        say("train %s: SKIP (finished %s)" % (arm, tj))
        return 0
    allow = bool(a.wiring_allow_test)
    trs = a.train_sel or TRAIN_SEL
    vas = a.val_sel or VAL_SEL
    tes = TEST_SEL if a.test_sel is None else a.test_sel
    if allow and not all(c.endswith("16") for c, _ in NG.parse_sel(trs) + NG.parse_sel(vas)):
        raise SystemExit("--wiring-allow-test is for 16^3 wiring cases only")
    old = collect(a.old_roots, trs, "train", allow) if a.old_roots else []
    new = collect([a.data], trs, "train", allow)
    S = {"train": subset(old, new, a.arm),
         "val": (collect(a.old_roots, vas, "val", allow) if a.old_roots else []) + collect([a.data], vas, "val", allow),
         "test": collect([a.old_roots[0]] if a.old_roots else [a.data], tes, "test") if tes else []}
    say("train %s: %d train (%d old + %d new), %d val, %d test" % (arm, len(S["train"]), len(old),
                                                                 len(S["train"]) - len(old), len(S["val"]), len(S["test"])))
    groups = FIT.group_by_shape([s[0] for s in S["train"]], [s[1] for s in S["train"]], [s[2] for s in S["train"]],
                                [1.0] * len(S["train"]))
    vgroups = FIT.group_by_shape([s[0] for s in S["val"]], [s[1] for s in S["val"]], [s[2] for s in S["val"]],
                                 [1.0] * len(S["val"]))
    batch = int(a.batch)
    bpe = sum(int(math.ceil(len(g[0]) / float(batch))) for g in groups)   # optimizer steps per epoch
    epochs = int(math.ceil(float(a.steps) / bpe))
    patience = int(math.ceil(float(a.patience_steps) / bpe))
    mdir = P(a.out, "models", arm)
    os.makedirs(mdir, exist_ok=True)
    st, man = FIT.resume_setup(mdir, resume=True)
    net = M3D.build("N2", arch="dil4", variant="full", seed=0, name=arm)
    say("fit %s: %d params, %d MAC/cell, receptive field %d | %d optimizer steps budget = %d epochs x %d steps/epoch, "
        "patience %d epochs (%d steps), lr %.1e step3, batch %d -> %s" % (
            arm, net.meta["params"], net.meta["macs_per_point"], net.meta["receptive_field"], int(a.steps), epochs, bpe,
            patience, int(a.patience_steps), float(a.lr), batch, mdir))
    if man is not None and man.get("complete"):
        net = M3D.load_net(mdir)
        info = man.get("fit_info") or {}
        say("fit %s: already complete, loaded %s" % (arm, mdir))
    else:
        t0 = time.perf_counter()
        info = FIT.fit(net, groups, vgroups, epochs=epochs, lr=float(a.lr), batch=batch, patience=patience,
                       schedule="step3", seed=0, log=sys.stdout, device="auto", state_path=st, resume=True,
                       config_extra={"arm": arm, "n_train": len(S["train"]), "campaign": CAMPAIGN})
        info["fit_wall_s_this_segment"] = time.perf_counter() - t0
        reached, gain = plateau(info["history"])
        info["plateau_reached"], info["val_gain_last_20pct"] = reached, gain
        info["stopped_by_patience"] = info["epochs_run"] < epochs
        M3D.save_net(mdir, net, {"complete": True, "campaign": CAMPAIGN, "seat": "krylov_initial_guess", "consts": None,
                                 "q": 1.0, "arm": arm, "n_train": len(S["train"]), "best_val": info["best_val"],
                                 "best_epoch": info["best_epoch"],
                                 "fit_info": {k: v for k, v in info.items() if k != "history"}, "history": info["history"]})
        info["history_saved_in"] = P(mdir, "manifest.json")
    hist = info.get("history") or (M3D.load_manifest(mdir).get("history") or [])
    reached, gain = plateau(hist)
    ap = {}
    for role in ("train", "val", "test"):
        ap[role] = []
        by = {}
        for s_ in S[role]:
            by.setdefault(s_[3]["case"], []).append(s_)
        for cname, smp in by.items():
            rows = NG.apriori(net, smp, NG.case_of(cname))
            for r, s_ in zip(rows, smp):
                r["root"], r["step_index"] = s_[3]["root"], s_[3]["step_index"]
            ap[role].extend(rows)
    # field slices for the plots (mid-plane z): the first NEW validation sample at k = 0 and the first test sample
    sl = {}
    for role, pick in (("val", [s for s in S["val"] if s[3]["root"] == a.data and s[3]["k"] == 0]),
                       ("test", [s for s in S["test"] if s[3]["k"] == 0])):
        if not pick:
            continue
        x, c, y, info_ = pick[0]
        yh = np.asarray(net.infer(x, c), dtype=np.float32)
        z = y.shape[-1] // 2
        sl[role + "_target"] = y[:, :, :, z]
        sl[role + "_net"] = yh[:, :, :, z]
        sl[role + "_label"] = np.asarray("%s M=%s step %s k=%s" % (info_["case"], info_["M"], info_["step"], info_["k"]))
    if sl:
        np.savez(mk(P(a.out, "npz", arm, "field_slices.npz")), **sl)
        say("saved %s" % P(a.out, "npz", arm, "field_slices.npz"))
    res = {"campaign": CAMPAIGN, "departure": DEPARTURE, "change": CHANGE, "arm": arm, "arm_words": ARM_WORDS[a.arm],
           "train": trs, "val": vas, "test": tes, "n_train": len(S["train"]), "n_train_old": len(old),
           "n_val": len(S["val"]), "n_test": len(S["test"]), "batch": batch, "steps_budget": int(a.steps),
           "epochs_cap": epochs, "patience_epochs": patience, "lr": float(a.lr), "schedule": "step3", "seed": 0,
           "inputs": "ml3d.features3d.pass_channels (17 channels), rate = 1 (q = 1), consts = fixed 1-D division "
                     "(UNCHANGED from job %s)" % PREV_JOB,
           "target": "n2_target: (u* - u_k - dup_k) / max|dup_k| per field (UNCHANGED)",
           "net": dict(M3D.load_manifest(mdir), history=None), "model_dir": mdir,
           "fit": {k: v for k, v in info.items() if k != "history"}, "history": hist,
           "plateau_reached": reached, "val_gain_last_20pct": gain,
           "summary": {role: summarise(ap[role]) for role in ap}}
    wjson(aj, {"campaign": CAMPAIGN, "arm": arm, "rows": ap})
    wjson(tj, res)
    for role in ("train", "val", "test"):
        for d in res["summary"][role]:
            say("  %s %s %s M=%s (n=%d): e_dup %.3g -> e_net %.3g, target recovered %.3f (median)" % (
                arm, role, d["case"], d["M"], d["n"], d["e_dup"]["median"], d["e_net"]["median"],
                d["target_recovered"]["median"]))
    return 0


# ------------------------------------------------------------------------------------------------ in-loop (delegated)
def inloop(a):
    M = num(a.M)
    folder = NOGUESS if a.arm == "no_guess" else ARM["all"]
    final = P(a.out, "json", folder, "in_loop", "%s_M%s.json" % (a.case, M))
    if os.path.exists(final):
        say("inloop %s M=%s %s: SKIP (finished %s)" % (a.case, M, folder, final))
        return 0
    work = P(a.out, "work", "inloop", folder)
    if a.arm == "net":
        mdir = P(a.out, "models", ARM["all"])
        from ml3d import models3d as M3D
        if not (os.path.exists(P(mdir, "manifest.json")) and M3D.load_manifest(mdir).get("complete")):
            raise SystemExit("inloop net: the all-data net %s is not complete" % mdir)
        NG.selected_net = lambda out: (M3D.load_net(mdir), ARM["all"])   # the pre-registered net: all data, not best-val
    rc = NG.inloop(argparse.Namespace(out=work, case=a.case, M=a.M, arm="base" if a.arm == "no_guess" else "net"))
    base = P(work, "json", "inloop_%s__M%s__%s.json" % (a.case, a.M, "base" if a.arm == "no_guess" else "net"))
    src = base if os.path.exists(base) else base.replace(".json", ".error.json")
    if os.path.exists(src):
        d = json.load(open(src))
        d.update(campaign=CAMPAIGN, change=CHANGE, arm_folder=folder)
        wjson(final if rc == 0 else final.replace(".json", ".error.json"), d)
        os.remove(src)
    return rc


# ------------------------------------------------------------------------------------------------ loading results
def _load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def results(out, prev_out=None):
    R = {"train": {}, "inloop": {}, "prev": {}, "rk3": {}, "data": [], "prev_train": None}
    for k, arm in ARM.items():
        t = _load(P(out, "json", arm, "training.json"))
        if t:
            R["train"][k] = t
    for folder, key in ((NOGUESS, "base"), (ARM["all"], "net")):
        for p in sorted(glob.glob(P(out, "json", folder, "in_loop", "*.json"))):
            if p.endswith(".error.json"):
                continue
            d = _load(p)
            if d:
                R["inloop"][(d["case"], d["M"], key)] = d
    for p in sorted(glob.glob(P(out, "json", "rk3_comparator", "*.json"))):
        d = _load(p)
        if d:
            R["rk3"][d["case"]] = d.get("wall_per_h_unit_s")
    for p in sorted(glob.glob(P(out, "json", "data_recording", "*.json"))):
        d = _load(p)
        if d:
            R["data"].append(d)
    if prev_out:
        for p in glob.glob(P(prev_out, "json", "inloop_*.json")):
            if p.endswith(".error.json"):
                continue
            d = _load(p)
            if d:
                R["prev"][(d["case"], d["M"], d["arm"])] = d
        R["prev_train"] = _load(P(prev_out, "json", "train.json"))
    return R


def prev_recovered(R, role="val"):
    """median target recovered of the 23 Oct full net, per (case, M), from job 26659970's train.json"""
    import numpy as np
    t = R.get("prev_train")
    if not t:
        return {}
    net = (t.get("nets") or {}).get("N2guess_dil4_full") or {}
    by = {}
    for r in (net.get("apriori") or {}).get(role, []):
        by.setdefault((r["case"], r["M"]), []).append(r["target_recovered"])
    return {k: float(np.median(v)) for k, v in by.items()}


def med(summary, case, M, key="target_recovered"):
    for d in summary:
        if d["case"] == case and float(d["M"]) == float(M):
            return d[key]["median"]
    return None


def learning_verdict(R):
    """the pre-registered data-volume rules (plan section 4.2) at the held-out rung KH M30 + train KH (all rungs)"""
    T = R["train"]
    out = []
    if not all(k in T for k in ("old34", "all")):
        return "NO VERDICT: the old-34 and all-data arms are both needed (have %s)" % sorted(T)
    for k in ("old34", "half", "all"):
        if k in T and not T[k]["plateau_reached"]:
            out.append("PLATEAU NOT REACHED for %s (val gain %.1f%% over the last 20%% of epochs): its numbers are not "
                       "an underfitting verdict" % (ARM_WORDS[k], 100 * (T[k]["val_gain_last_20pct"] or 0)))
    v0, v2 = med(T["old34"]["summary"]["val"], "KHr_64", 30), med(T["all"]["summary"]["val"], "KHr_64", 30)

    def tr(k):
        import numpy as np
        v = [d["target_recovered"]["median"] for d in T[k]["summary"]["train"]]
        return float(np.median(v)) if v else None
    t0, t2 = tr("old34"), tr("all")
    if v0 is None or v2 is None:
        return "; ".join(out + ["NO VERDICT: no KH M30 validation rows"])
    gain = v2 - v0
    out.append("val KH M30 target recovered: old 34 %.3f -> all data %.3f (gain %+.3f)" % (v0, v2, gain))
    if gain >= 0.10:
        out.append("DATA HELPS (gain >= 0.10)")
    elif gain <= 0.03 and t2 is not None and t0 is not None and t2 <= t0 + 0.03:
        out.append("DATA EXCLUDED (val gain <= 0.03 and train recovered %.3f <= %.3f + 0.03): next change = inputs (signed "
                   "velocity, density) or receptive field, not data" % (t2, t0))
    else:
        out.append("DATA: partial effect (between the pre-registered bounds)")
    pv = prev_recovered(R).get(("KHr_64", 30))
    if pv is not None:
        out.append("training length: the 23 Oct net (300 epochs) recovered %.3f at KH M30, the same 34 samples to plateau "
                   "%.3f (%+.3f)%s" % (pv, v0, v0 - pv, "  -> TRAINING LENGTH mattered (>= 0.10)" if v0 - pv >= 0.10
                                        else ""))
    return "; ".join(out)


def inloop_verdict(R):
    inl = {}
    for (c, M, arm), d in R["inloop"].items():
        inl[(c, M, arm)] = d
    for (c, M, arm), d in R["prev"].items():
        if arm == "dup":
            inl[(c, M, "dup")] = d
    v = NG.verdict(inl)
    b, pb = inl.get(("KHr_64", 30, "base")), R["prev"].get(("KHr_64", 30, "base"))
    if b and pb:
        same = (round(b.get("vectors_per_iteration_mean") or -1, 6) == round(pb.get("vectors_per_iteration_mean") or -2, 6)
                and b.get("err_T") == pb.get("err_T"))
        v += "; REPRODUCTION GATE %s: no guess KH M30 vectors/iteration %s vs %s (job %s), error at T %s vs %s" % (
            "PASS" if same else "FAIL (the Picard-increment numbers of job %s are not comparable)" % PREV_JOB,
            NG.g(b.get("vectors_per_iteration_mean")), NG.g(pb.get("vectors_per_iteration_mean")), PREV_JOB,
            NG.g(b.get("err_T")), NG.g(pb.get("err_T")))
    else:
        v += "; REPRODUCTION GATE: not evaluated (no-guess KH M30 row of this job or of job %s missing)" % PREV_JOB
    return v


# ------------------------------------------------------------------------------------------------ table
def table(a):
    R = results(a.out, a.prev_out)
    g = NG.g
    L = ["# Krylov initial-guess network retrained on more data (%s)" % CAMPAIGN, "", DEPARTURE, "", CHANGE + ".", "",
         "Scheme everywhere: the three-step scheme, 1-D data-lane rules, chord Newton-Krylov inner iteration (GCRO(10), "
         "inner tolerance 3e-3 relative to |b|, heat-only preconditioner 2 multigrid cycles per pole, stop E1 + guard "
         "1e-3 + stall2g). 64^3, dx = 1/64, upwind-5 linear weights, dt = M h_RK3. Taylor-Green = TEST split (never "
         "trained on, never used for selection or stopping).", ""]
    if R["data"]:
        L += ["## 1. New training data (per case, M)", "",
              "| case | M (eff) | acoustic CFL | window (h_RK3) | recorded from | steps | recorded steps | GB | status | "
              "NK it/step | vectors/it | fallbacks |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for d in sorted(R["data"], key=lambda d: (d["case"], float(d["M"]))):
            dd = d.get("data") or {}
            L.append("| %s | %s (%s) | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                d["case"], d["M"], g(d.get("M_effective"), "%.4g"), g(d.get("acoustic_cfl_u0"), "%.2f"), g(d.get("cend")),
                g(d.get("record_from_h")), d.get("n_steps"), dd.get("n_files"), g((dd.get("bytes") or 0) / 1e9),
                d.get("status"), g(d.get("nk_iterations_per_step_mean")), g(d.get("vectors_per_iteration_mean")),
                d.get("nsubfb")))
        L.append("")
    if R["train"]:
        L += ["## 2. A-priori, per arm x set x (case, M): median [min, max] over samples", "",
              "e_dup = |u* - u_k - dup_k| / |u* - u_k| (Picard increment as the guess, no net); e_net = the same with the "
              "net; target recovered = 1 - |y - y_hat| / |y|.", ""]
        for k in ("old34", "half", "all"):
            t = R["train"].get(k)
            if not t:
                continue
            f = t["fit"]
            L += ["### %s (%s): %d train samples (%d of 23 Oct), %d val, %d test; best val %s at epoch %s of %s (cap %s); "
                  "plateau %s (val gain %s over the last 20%% of epochs)" % (
                      t["arm"], t["arm_words"], t["n_train"], t["n_train_old"], t["n_val"], t["n_test"],
                      g(f.get("best_val")), f.get("best_epoch"), f.get("epochs_run"), t["epochs_cap"],
                      "REACHED" if t["plateau_reached"] else "NOT reached", g(t["val_gain_last_20pct"])), "",
                  "| set | case | M | n | e_dup | e_net | target recovered |", "|---|---|---|---|---|---|---|"]
            for role in ("train", "val", "test"):
                for d in t["summary"][role]:
                    L.append("| %s | %s%s | %s | %s | %s [%s, %s] | %s [%s, %s] | %s [%s, %s] |" % (
                        role, d["case"], " (test)" if role == "test" else "", d["M"], d["n"],
                        g(d["e_dup"]["median"]), g(d["e_dup"]["min"]), g(d["e_dup"]["max"]),
                        g(d["e_net"]["median"]), g(d["e_net"]["min"]), g(d["e_net"]["max"]),
                        g(d["target_recovered"]["median"], "%.3f"), g(d["target_recovered"]["min"], "%.3f"),
                        g(d["target_recovered"]["max"], "%.3f")))
            L.append("")
        L += ["**Pre-registered data-volume verdict:** " + learning_verdict(R), ""]
    if R["inloop"]:
        L += ["## 3. In-loop, per (case, M, arm)", "",
              "No guess and the all-data net from this job; the Picard-increment guess from job %s (counts are "
              "deterministic; checked by the reproduction gate). Steady wall = mean three-step step wall (steps >= 2) / "
              "M_eff, divided by RK3 at h_RK3 on this job's node." % PREV_JOB, "",
              "| case | M (eff) | CFL | arm | status | fallbacks | NK it/step | vectors/it | r0 median (k=0; k=1) | "
              "actions/step | error at T | error / no guess | steady wall/h / RK3 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = dict(R["inloop"])
        for (c, M, arm), d in R["prev"].items():
            if arm == "dup":
                rows[(c, M, "dup")] = d
        order = {"base": 0, "dup": 1, "net": 2}
        words = {"base": "no guess", "dup": "Picard increment (job %s)" % PREV_JOB, "net": "Picard increment + net"}
        for (c, M, arm), r in sorted(rows.items(), key=lambda kv: (kv[0][0], float(kv[0][1]), order[kv[0][2]])):
            if (c, M) not in [(x, y) for x, y in INLOOP_CELLS] and not c.endswith("16"):
                continue
            b = rows.get((c, M, "base"))
            rw = R["rk3"].get(c)
            sw = r.get("steady_wall_per_h_unit_s")
            rb = r.get("r0_by_iteration") or {}
            ratio = (r["err_T"] / b["err_T"]) if (b and b.get("err_T") and r.get("err_T")) else None
            L.append("| %s%s | %s (%s) | %s | %s | %s | %s | %s | %s | %s (%s; %s) | %s | %s | %s | %s |" % (
                c, " (test)" if NG.SPLIT.get(c) == "test" else "", M, g(r.get("M_effective"), "%.4g"),
                g(r.get("acoustic_cfl_u0"), "%.2f"), words[arm], r.get("status"), r.get("nsubfb"),
                g(r.get("nk_iterations_per_step_mean")), g(r.get("vectors_per_iteration_mean")), g(r.get("r0_median")),
                g(rb.get("0")), g(rb.get("1")), g(r.get("full_actions_per_step_mean")), g(r.get("err_T")),
                g(ratio, "%.4f"), g(sw / rw if (sw and rw and arm != "dup") else None)))
        L += ["", "**Pre-registered in-loop verdict:** " + inloop_verdict(R), ""]
    errs = sorted(os.path.relpath(p, a.out) for p in glob.glob(P(a.out, "json", "**", "*.error.json"), recursive=True))
    if errs:
        L += ["Stages that ended in an error: %s" % ", ".join(errs), ""]
    L += ["Footnote (aggregate, after the full tables): see the per-sample appendix PER_SAMPLE_A_PRIORI.md.", ""]
    p = mk(P(a.out, "md", "tables", "RESULTS.md"))
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    say("saved %s" % p)
    A = ["# Per-sample a-priori rows (%s)" % CAMPAIGN, ""]
    for k in ("old34", "half", "all"):
        aj = _load(P(a.out, "json", ARM[k], "a_priori.json"))
        if not aj:
            continue
        A += ["## %s" % ARM[k], "", "| set | case | M | step | k | from | e_dup | e_net | target recovered |",
              "|---|---|---|---|---|---|---|---|---|"]
        for role in ("train", "val", "test"):
            for r in aj["rows"][role]:
                A.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    role, r["case"], r["M"], r["step"], r["k"], "new" if CAMPAIGN in str(r.get("root", "")) or
                    "krylov_guess_net_more_data" in str(r.get("root", "")) else "23 Oct or pilot",
                    g(r["e_dup"]), g(r["e_net"]), g(r["target_recovered"], "%.3f")))
        A.append("")
    p2 = mk(P(a.out, "md", "tables", "PER_SAMPLE_A_PRIORI.md"))
    open(p2, "w", encoding="utf-8", newline="\n").write("\n".join(A) + "\n")
    say("saved %s" % p2)
    print("\n".join(L))
    return 0


# ------------------------------------------------------------------------------------------------ plots
def plots(a):
    import plots_gnd as PG
    n = PG.make_all(a.out, results(a.out, a.prev_out), ARM, ARM_WORDS, LEARNING, prev_recovered, say)
    return 0 if n > 0 else 1


# ------------------------------------------------------------------------------------------------ paths
def paths(a):
    """every output folder / file this job writes (the dry run prints it; the job's log ends with it)"""
    L = ["OUTPUT TREE (campaign %s)" % CAMPAIGN,
         "  code tree (sha-gated, read-only): %s" % ROOT,
         "  data (pool, new steps):           %s/KHr_64/M{20,25,30,35,40}/step_*.npz" % a.data,
         "  data recording rows:              %s" % P(a.out, "json", "data_recording", "KHr_64_M{20,25,30,35,40}.json"),
         "  audit of the new steps:           %s" % P(a.out, "json", "audit_of_recorded_steps", "audit.json"),
         "  RK3 comparator walls:             %s" % P(a.out, "json", "rk3_comparator", "{KHr_64,TGVL_64}.json")]
    for k, arm in ARM.items():
        L += ["  arm '%s' (%s):" % (arm, ARM_WORDS[k]),
              "      model:     %s" % P(a.out, "models", arm),
              "      training:  %s" % P(a.out, "json", arm, "training.json"),
              "      a-priori:  %s" % P(a.out, "json", arm, "a_priori.json"),
              "      slices:    %s" % P(a.out, "npz", arm, "field_slices.npz"),
              "      plots:     %s" % P(a.out, "png", arm, "*.png")]
    L += ["      in-loop:   %s" % P(a.out, "json", ARM["all"], "in_loop", "{KHr_64,TGVL_64}_M{30,40}.json"),
          "  arm '%s': in-loop %s" % (NOGUESS, P(a.out, "json", NOGUESS, "in_loop", "{KHr_64,TGVL_64}_M{30,40}.json")),
          "  learning curve plots:             %s" % P(a.out, "png", LEARNING, "*.png"),
          "  plot captions:                    %s" % P(a.out, "md", "captions", "<png folder>.md"),
          "  tables:                           %s" % P(a.out, "md", "tables", "{RESULTS,PER_SAMPLE_A_PRIORI}.md"),
          "  job log:                          %s" % P(a.out, "log", "<job name>.<job id>.log")]
    if os.path.isdir(a.out):
        found = sorted(os.path.relpath(p, a.out) for p in glob.glob(P(a.out, "**", "*"), recursive=True)
                       if os.path.isfile(p) and os.sep + "work" + os.sep not in p and "state" + os.sep not in p)
        L += ["FILES PRESENT NOW under %s (%d):" % (a.out, len(found))] + ["  " + f for f in found]
    print("\n".join(L), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("rk3")
    r.add_argument("--out", required=True)
    r.add_argument("--case", required=True)
    d = sp.add_parser("data")
    d.add_argument("--out", required=True)
    d.add_argument("--data", required=True)
    d.add_argument("--case", required=True, choices=sorted(NP.CASES))
    d.add_argument("--M", required=True)
    d.add_argument("--cend", default=800, help="data window end in h_RK3 from t0 (default 800)")
    d.add_argument("--record-from", default=200, help="record steps starting at t >= t0 + this x h_RK3 (default 200: "
                   "the pilot holds [t0, t0 + 200 h])")
    au = sp.add_parser("audit")
    au.add_argument("--out", required=True)
    au.add_argument("--data", required=True)
    t = sp.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--arm", required=True, choices=sorted(ARM))
    t.add_argument("--data", required=True, help="the new data root")
    t.add_argument("--old-roots", nargs="*", default=[], help="the 23 Oct data roots (pilot first: it holds the test set)")
    t.add_argument("--steps", default=5000, help="optimizer-step budget, the same for every arm")
    t.add_argument("--patience-steps", default=1500)
    t.add_argument("--lr", default=2e-3)
    t.add_argument("--batch", default=4)
    t.add_argument("--train-sel", default=None, help="(laptop wiring) override of %s" % TRAIN_SEL)
    t.add_argument("--val-sel", default=None, help="(laptop wiring) override of %s" % VAL_SEL)
    t.add_argument("--test-sel", default=None, help="(laptop wiring) override of %s" % TEST_SEL)
    t.add_argument("--wiring-allow-test", action="store_true", help="laptop 16^3 wiring only")
    il = sp.add_parser("inloop")
    il.add_argument("--out", required=True)
    il.add_argument("--case", required=True)
    il.add_argument("--M", required=True)
    il.add_argument("--arm", required=True, choices=("no_guess", "net"))
    for name in ("plots", "table"):
        q = sp.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--prev-out", default=None, help="job %s's output folder (its Picard-increment rows, its net)"
                       % PREV_JOB)
    pa = sp.add_parser("paths")
    pa.add_argument("--out", required=True)
    pa.add_argument("--data", required=True)
    a = ap.parse_args()
    sys.exit({"rk3": rk3, "data": data, "audit": audit, "train": train, "inloop": inloop, "plots": plots,
              "table": table, "paths": paths}[a.cmd](a))


if __name__ == "__main__":
    main()
