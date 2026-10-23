"""nk_guess.py -- the 3-D Newton-Krylov pilot, step 2 (+ step 3 measured): the Krylov INITIAL-GUESS net (design note
ML3D_OPTIONS.md, addendum (g''), seat (ii)).

DEPARTURE (stated in every log and result): Newton-Krylov inside the three-step step (integrators/scheme/rhem3_nk.py,
inner='nk') departs from the 22 Oct "no Newton anywhere" rule; Sanaa approved the NK pilot (this is its step 2-3).

    python -B nk_guess.py audit  --out OUT --data-roots R1 [R2 ...]       numpy: per step / NK iterate, what a guess can win
    python -B nk_guess.py train  --out OUT --data-roots R1 [R2 ...] --train KHr_64:20,25,35,40 --val KHr_64:30
                                 [--test TGVL_64:20,30,40] [--variants full,sep] [--epochs 300]
    python -B nk_guess.py inloop --out OUT --case C --M m --arm base|dup|net
    python -B nk_guess.py table  --out OUT

Data: the pilot recorder's files <root>/<case>[__TEST_SPLIT_not_for_training]/M<M>/step_<j>.npz (float64; per step the
NK iterates u_k, the Picard increment dup_k = -E^-1(X) Ghat(u_k) at each, u* to 1e-12, u_n).
Net (the N_2 recipe unchanged, ml3d/features3d.pass_channels + n2_target, ml3d/models3d dil4, ml3d/fit3d.fit):
  inputs  17 channels (dup_k, dup_{k-1} (zero at k = 0), u_k - u_n, kappa(u_k), speed(u_k)) + 4 FiLM constants
          (log10 h, log10 sigma dt, log10 C, log10 q with q = 1: the NK iterate has no Picard rate; consts = the 1-D
          fixed division); s = max|dup_k| per field
  target  y = (u* - u_k - dup_k) / s, i.e. the guess x0 = dup_k + s y_hat approximates the exact correction u* - u_k
  split   train / val = Kelvin-Helmholtz rungs (train split); Taylor-Green (TEST split) is never trained on and never
          used for selection -- a folder or file marked test is refused by `train` for the fit / val sets.
A-priori metric (per case, M, k, and per field): e = |u* - u_k - x0| / |u* - u_k| (run's norm weights), for x0 = dup
  (no net) and x0 = dup + s y_hat (net).  In-loop metric: r0 = |b - A x0| / |b| of every NK linear solve (rhem3_nk
  GCRO.solve x0), vectors per NK iteration, NK iterations, converged actions, error at T, wall.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

DETFLAG = "--xla_gpu_deterministic_ops=true"
assert "jax" not in sys.modules
if DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

CODE = os.path.dirname(os.path.abspath(__file__))
NKG = os.path.dirname(CODE)                                 # experiments/S5_3d/nk_guess
S5 = os.path.dirname(NKG)
ROOT = os.path.dirname(os.path.dirname(S5))
NKP_CODE = os.path.join(S5, "nk_pilot", "code")
for _d in (ROOT, os.path.join(S5, "code"), NKP_CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import nk_pilot as NP  # noqa: E402  (imports s5_run -> e31ctx before jax)

S5R = NP.S5R
CAMPAIGN = "nk_guess_20261023"
DEPARTURE = NP.DEPARTURE
ARMS = ("base", "dup", "net")
ARM_TEXT = {"base": "x0 = 0 (the pilot)", "dup": "x0 = the Picard increment dup_k (one converged E^-1 action; no net)",
            "net": "x0 = dup_k + s N2-guess(features) (one action + features + net)"}
TEST_TAG = "__TEST_SPLIT"
SPLIT = {"TGVL_64": "test", "KHr_64": "train", "TGV16": "wiring", "KH16": "wiring"}


def say(msg):
    print("[nk_guess %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ------------------------------------------------------------------------------------------------ data
def folders(roots):
    """{(case, M): folder} over every root; case = the folder name without the test tag"""
    out = {}
    for r in roots:
        for d in sorted(glob.glob(os.path.join(r, "*", "M*"))):
            if not os.path.isdir(d):
                continue
            cname = os.path.basename(os.path.dirname(d))
            case = cname.split(TEST_TAG)[0]
            M = os.path.basename(d)[1:]
            M = int(M) if M.isdigit() else float(M)
            if (case, M) in out:
                raise RuntimeError("two folders for %s M=%s: %s and %s" % (case, M, out[(case, M)], d))
            out[(case, M)] = d
    return out


def is_test(folder, meta=None):
    return TEST_TAG in folder or (meta is not None and meta.get("split") == "test")


def steps_of(folder):
    """accepted step files only (a .pending.npz was rejected by the march)"""
    return [p for p in sorted(glob.glob(os.path.join(folder, "step_*.npz"))) if not p.endswith(".pending.npz")]


def load_step(p):
    import numpy as np
    z = np.load(p)
    meta = json.loads(str(z["meta_json"]))
    d = {k: z[k] for k in z.files if k != "meta_json"}
    return d, meta


_CASES = {}


def case_of(name):
    if name not in _CASES:
        _CASES[name] = S5R.Case(name, refs=not name.endswith("16"))
    return _CASES[name]


def fields_of(case):
    from ml3d.fields3d import Fields
    if not hasattr(case, "_fields"):
        case._fields = Fields.from_context(case.cx, case.prob.w)
    return case._fields


def wn(a, w):
    from ml3d.features3d import wnorm
    import numpy as np
    return float(np.asarray(wnorm(a, w, np)))


def fnorms(a):
    """per-field 2-norms (5,)"""
    import numpy as np
    return [float(x) for x in np.sqrt(np.sum(np.asarray(a).reshape(a.shape[0], -1) ** 2, axis=1))]


def _w(case):
    import numpy as np
    w = case.prob.w
    return None if w is None else np.asarray(w)


# ------------------------------------------------------------------------------------------------ audit
def audit(a):
    import numpy as np
    out = os.path.join(a.out, "json", "audit.json")
    if os.path.exists(out):
        say("audit: SKIP (finished %s)" % out)
        return 0
    rows = []
    for (cname, M), fold in sorted(folders(a.data_roots).items(), key=lambda kv: (kv[0][0], float(kv[0][1]))):
        case = case_of(cname)
        w = _w(case)
        for p in steps_of(fold):
            d, meta = load_step(p)
            us = d["ustar_tight_target"]
            nus = 1.0 + wn(us, w)
            K = d["nk_iterate_u_unconverged"].shape[0]
            sh = [float(x) for x in d["picard_shadow_increment_norm"]]
            row = {"case": cname, "M": M, "split": meta.get("split"), "step": meta.get("step"), "file": p,
                   "dt": meta.get("dt"), "ustar_tight_res": meta.get("ustar_tight_res"), "K": K,
                   "acc_dist_rel": wn(d["nk_accepted_u_production_unconverged"] - us, w) / nus,
                   "pass1_dist_rel": (wn(d["nk_iterate_u_unconverged"][1] - us, w) / nus) if K >= 2 else None,
                   "pred_dist_rel": wn(d["u_pred_predictor"] - us, w) / nus,
                   "shadow_picard_rates": [sh[i + 1] / sh[i] if sh[i] > 0 else None for i in range(len(sh) - 1)],
                   "iterates": []}
            for k in range(K):
                uk = d["nk_iterate_u_unconverged"][k]
                dup = d["picard_increment_at_nk_iterate"][k]
                dk = d["nk_correction_delta"][k]
                ex = us - uk
                ne = wn(ex, w)
                row["iterates"].append({
                    "k": k, "exact_corr_norm": ne, "dup_norm": wn(dup, w),
                    "e_dup": wn(ex - dup, w) / ne if ne > 0 else None,
                    "e_nk_corr": wn(ex - dk, w) / ne if ne > 0 else None,
                    "e_dup_per_field": [x / y if y > 0 else None for x, y in zip(fnorms(ex - dup), fnorms(ex))]})
            rows.append(row)
            say("audit %s M=%s step %s: |u_acc-u*| %.2e, after pass 1 %s, e_dup %s, e_nk %s" % (
                cname, M, meta.get("step"), row["acc_dist_rel"],
                "%.2e" % row["pass1_dist_rel"] if row["pass1_dist_rel"] is not None else "-",
                ["%.3g" % it["e_dup"] for it in row["iterates"]], ["%.3g" % it["e_nk_corr"] for it in row["iterates"]]))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    S5R.write_json_atomic(out, {"campaign": CAMPAIGN, "departure": DEPARTURE, "rows": rows})
    say("audit: %d steps -> %s" % (len(rows), out))
    return 0


# ------------------------------------------------------------------------------------------------ samples
def samples(cname, M, fold):
    """[(x (17,N,N,N) f32, c (4,) f32, y (5,N,N,N) f32, info)] for every accepted step and NK iterate of one folder"""
    import numpy as np
    from ml3d import features3d as F3
    case = case_of(cname)
    fl = fields_of(case)
    out = []
    for p in steps_of(fold):
        d, meta = load_step(p)
        h = float(meta["dt"])
        un, us = d["u_n"], d["ustar_tight_target"]
        K = d["nk_iterate_u_unconverged"].shape[0]
        for k in range(K):
            uk = d["nk_iterate_u_unconverged"][k]
            dup = d["picard_increment_at_nk_iterate"][k]
            dprev = None if k == 0 else d["picard_increment_at_nk_iterate"][k - 1]
            kap = np.asarray(fl.kappa(uk), dtype=np.float64)
            spd = np.asarray(fl.speed(uk), dtype=np.float64)
            x, c, s = F3.pass_channels(dup, dprev, uk, un, kap, spd, h, fl.dx, consts=None, rate=1.0, xp=np)
            y = F3.n2_target(us, uk, dup, s, xp=np)
            out.append((np.asarray(x, np.float32), np.asarray(c, np.float32), np.asarray(y, np.float32),
                        {"case": cname, "M": M, "step": meta.get("step"), "k": k, "split": meta.get("split"),
                         "file": p, "s": [float(v) for v in np.ravel(s)], "test": is_test(fold, meta)}))
    return out


def parse_sel(txt):
    """'KHr_64:20,25' -> [('KHr_64', 20), ('KHr_64', 25)];  several groups separated by ';'"""
    out = []
    for part in (txt or "").split(";"):
        part = part.strip()
        if not part:
            continue
        c, ms = part.split(":")
        for m in ms.split(","):
            out.append((c.strip(), int(m) if m.strip().isdigit() else float(m)))
    return out


def apriori(net, smp, case):
    """per sample: e_dup, e_net (run's weighted norm) and per field; from the stored step file (u*, u_k, dup)"""
    import numpy as np
    w = _w(case)
    rows = []
    cache = {}
    for x, c, y, info in smp:
        yh = np.asarray(net.infer(x, c), dtype=np.float64)
        if info["file"] not in cache:
            cache.clear()
            cache[info["file"]] = load_step(info["file"])[0]
        d = cache[info["file"]]
        k = info["k"]
        uk, dup, us = d["nk_iterate_u_unconverged"][k], d["picard_increment_at_nk_iterate"][k], d["ustar_tight_target"]
        s = np.asarray(info["s"]).reshape(-1, 1, 1, 1)
        ex = us - uk
        ne = wn(ex, w)
        r_dup = ex - dup
        r_net = ex - dup - s * yh
        rows.append(dict({k_: v for k_, v in info.items() if k_ not in ("file", "s")},
                         e_dup=wn(r_dup, w) / ne, e_net=wn(r_net, w) / ne,
                         e_dup_per_field=[a_ / b_ if b_ > 0 else None for a_, b_ in zip(fnorms(r_dup), fnorms(ex))],
                         e_net_per_field=[a_ / b_ if b_ > 0 else None for a_, b_ in zip(fnorms(r_net), fnorms(ex))],
                         target_recovered=1.0 - float(np.linalg.norm(y - yh) / max(np.linalg.norm(y), 1e-300))))
    return rows


def train(a):
    import numpy as np
    from ml3d import models3d as M3D, fit3d as FIT
    done = os.path.join(a.out, "json", "train.json")
    if os.path.exists(done):
        say("train: SKIP (finished %s)" % done)
        return 0
    fo = folders(a.data_roots)
    tr, va, te = parse_sel(a.train), parse_sel(a.val), parse_sel(a.test)
    allow = bool(a.wiring_allow_test) and all(c.endswith("16") for c, _ in tr + va)
    S = {}
    for role, sel in (("train", tr), ("val", va), ("test", te)):
        S[role] = []
        for cname, M in sel:
            if (cname, M) not in fo:
                raise RuntimeError("no data folder for %s M=%s (have %s)" % (cname, M, sorted(fo)))
            smp = samples(cname, M, fo[(cname, M)])
            if role != "test" and any(i["test"] for *_, i in smp) and not allow:
                raise RuntimeError("REFUSED: %s M=%s is TEST-split data and cannot enter the %s set" % (cname, M, role))
            if role != "test" and SPLIT.get(cname) == "test" and not allow:
                raise RuntimeError("REFUSED: case %s is in the TEST split" % cname)
            S[role].extend(smp)
            say("%s: %s M=%s -> %d samples (folder %s)" % (role, cname, M, len(smp), fo[(cname, M)]))
    for role in ("train", "val"):
        if not S[role]:
            raise RuntimeError("empty %s set" % role)
    groups = FIT.group_by_shape([s[0] for s in S["train"]], [s[1] for s in S["train"]], [s[2] for s in S["train"]],
                                [1.0] * len(S["train"]))
    vgroups = FIT.group_by_shape([s[0] for s in S["val"]], [s[1] for s in S["val"]], [s[2] for s in S["val"]],
                                 [1.0] * len(S["val"]))
    res = {"campaign": CAMPAIGN, "departure": DEPARTURE, "train": [list(t) for t in tr], "val": [list(t) for t in va],
           "test": [list(t) for t in te], "n_train": len(S["train"]), "n_val": len(S["val"]), "n_test": len(S["test"]),
           "inputs": "ml3d.features3d.pass_channels (17 ch, %s), rate = 1 (q = 1), consts = fixed 1-D division"
                     % "A-N.2-3d",
           "target": "n2_target: (u* - u_k - dup_k) / max|dup_k| per field", "nets": {}}
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    for v in [x for x in a.variants.split(",") if x]:
        name = "N2guess_dil4_%s" % v
        mdir = os.path.join(a.out, "models", name)
        net = M3D.build("N2", arch="dil4", variant=v, seed=0, name=name)
        say("fit %s: %d params, %d MAC/cell, receptive field %d; %d train / %d val samples" % (
            name, net.meta["params"], net.meta["macs_per_point"], net.meta["receptive_field"], len(S["train"]),
            len(S["val"])))
        t0 = time.perf_counter()
        info = FIT.fit(net, groups, vgroups, epochs=int(a.epochs), lr=float(a.lr), batch=int(a.batch),
                       patience=int(a.patience), schedule="step3", seed=0, log=sys.stdout, device="auto",
                       state_path=None)
        info["fit_wall_s"] = time.perf_counter() - t0
        M3D.save_net(mdir, net, {"complete": True, "campaign": CAMPAIGN, "seat": "krylov_initial_guess",
                                 "consts": None, "q": 1.0, "train": res["train"], "val": res["val"],
                                 "best_val": info["best_val"], "best_epoch": info["best_epoch"]})
        ap = {role: [] for role in ("train", "val", "test")}
        for role in ap:
            by = {}
            for s_ in S[role]:
                by.setdefault(s_[3]["case"], []).append(s_)
            for cname, smp in by.items():
                ap[role].extend(apriori(net, smp, case_of(cname)))
        res["nets"][name] = {"dir": mdir, "fit": {k: v_ for k, v_ in info.items() if k != "history"},
                             "history": info["history"], "apriori": ap, "meta": net.meta}
        for role in ap:
            for r in ap[role]:
                say("  %s %s %s M=%s step %s k=%d: e_dup %.3g -> e_net %.3g (target recovered %.3f)" % (
                    name, role, r["case"], r["M"], r["step"], r["k"], r["e_dup"], r["e_net"], r["target_recovered"]))
    best = min(res["nets"], key=lambda n: res["nets"][n]["fit"]["best_val"])
    res["selected"] = best
    res["selected_by"] = "lowest validation loss (Kelvin-Helmholtz held-out rung); Taylor-Green never consulted"
    open(os.path.join(a.out, "models", "SELECTED.txt"), "w").write(best + "\n")
    S5R.write_json_atomic(done, res)
    say("train: selected %s -> %s" % (best, done))
    return 0


# ------------------------------------------------------------------------------------------------ in-loop
def march(case, M, arm, net=None, obs=None):
    from integrators.scheme import rhem3 as R3, rhem3_nk as NK, march3 as M3
    prob = case.prob
    nint, dt, Meff = S5R.rung(case, M, 3)
    t_end = case.t0 + nint * dt
    o = dict(R3.RULES_1D)
    o.update(NP.NK_OPTS)
    kw = {}
    if arm != "base":
        o["nk_guess"] = arm
    if arm == "net":
        kw = dict(guess_net=net, fields=fields_of(case))
    sch = NK.RHEM3NK(prob, **kw, **o)
    steps = []

    def on_start(S, recs):
        prob.take()
        if obs is not None:
            obs(S["t"], S["u"])

    def on_step(S, rec, u_prev):
        prob.take()
        steps.append(rec)
        if obs is not None:
            obs(S["t"], S["u"])

    t1 = time.perf_counter()
    res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", on_step=on_step, on_start=on_start,
                   on_fail=lambda ex, info: prob.take())
    S5R._block(res["u"])
    return res, sch, steps, time.perf_counter() - t1, (nint, dt, Meff)


def selected_net(out):
    from ml3d import models3d as M3D
    name = open(os.path.join(out, "models", "SELECTED.txt")).read().strip()
    return M3D.load_net(os.path.join(out, "models", name)), name


def inloop(a):
    import numpy as np
    os.makedirs(os.path.join(a.out, "json"), exist_ok=True)
    cp = os.path.join(a.out, "json", "inloop_%s__M%s__%s.json" % (a.case, a.M, a.arm))
    if os.path.exists(cp):
        say("%s M=%s %s: SKIP (finished)" % (a.case, a.M, a.arm))
        return 0
    M = int(a.M) if float(a.M).is_integer() else float(a.M)
    row = {"case": a.case, "M": M, "arm": a.arm, "arm_text": ARM_TEXT[a.arm], "campaign": CAMPAIGN,
           "departure": DEPARTURE, "split": SPLIT.get(a.case), "job": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "nk_options": dict(NP.NK_OPTS, nk_guess=a.arm if a.arm != "base"
                                                                         else "off")}
    t0w = time.perf_counter()
    try:
        case = case_of(a.case)
        import jax
        row["gpu"] = str(jax.devices()[0].device_kind)
        net = None
        if a.arm == "net":
            net, row["net"] = selected_net(a.out)
            row["net_macs_per_point"] = net.meta["macs_per_point"]
        nint, dt, Meff = S5R.rung(case, M, 3)
        T = case.t0 + float(case.spec["cend"]) * case.h
        acfl = float(case.smax(case.u0)) * dt / min(case.dx)
        row.update(Nt=nint, dt=dt, M_effective=Meff, h_rk3=case.h, T=T, cend=case.spec["cend"], dx=case.dx,
                   acoustic_cfl_u0=acfl)
        say("RUN %s M=%s arm %s | scheme: the three-step scheme, 1-D data-lane rules, chord Newton-Krylov inner iteration "
            "(GCRO(10), tau_in 3e-3, heat-only pc 2 MG cycles, stop E1 + guard 1e-3 + stall2g) | GMRES initial guess: %s "
            "| M = %s (eff %.4g), dt = %.4g = %.4g x h_RK3, Nt = %d | dx = %s | T = t0 + %g h_RK3 | acoustic CFL %.3f | "
            "WHY: does the guess cut Krylov vectors (the cost of an NK step) without touching accuracy. CHECKS: r0 = "
            "|b - A x0|/|b| per solve, vectors per NK iteration, NK iterations, actions, error at T vs the RK3 h/4 "
            "reference, wall" % (a.case, M, a.arm, ARM_TEXT[a.arm], M, Meff, dt, Meff, nint,
                                 ["%.5g" % x for x in case.dx], case.spec["cend"], acfl))
        errs = {}

        def obs(tt, uu):
            c = (tt - case.t0) / case.h
            if abs(c - round(c)) < 1e-6:
                e = case.err(int(round(c)), uu)
                if e is not None:
                    errs[int(round(c))] = e
        res, sch, steps, wall0, _ = march(case, M, a.arm, net, obs=obs)
        row.update(status=res["status"], fail_reason=res.get("fail_reason"), errors=errs, wall_cold_s=wall0)
        cT = (res["t"] - case.t0) / case.h
        row["err_T"] = errs.get(int(round(cT))) if abs(cT - round(cT)) < 1e-6 else None
        row["finite_end"] = bool(np.all(np.isfinite(np.asarray(res["u"]))))
        res2, sch2, steps2, wall, _ = march(case, M, a.arm, net)
        row["timed_equals_cold_end_state"] = bool(np.array_equal(np.asarray(res2["u"]), np.asarray(res["u"])))
        row["wall_s"] = wall
        row["wall_per_h_unit_s"] = wall / float(case.spec["cend"])
        row["gpu_memory_after_timed"] = NP.gpu_peak()
        row["counters"] = dict(sch2.cnt.d)
        row["ledger_by_role"] = sch2.led.totals_by_comp()
        row["nk_loops"] = sch2.nk_steps
        row["steps"] = NP.step_rows(steps2)
        row["nsubfb"] = int(sch2.cnt.d.get("n_subfb", 0))
        three = [s for s in row["steps"] if s["kind"] == "three_step"]
        acc = [L for L in sch2.nk_steps if L["status"] == "ok"]
        if acc:
            row["nk_iterations_per_step_mean"] = sum(L["npass"] for L in acc) / len(acc)
            vp = [v for L in acc for v in L["vectors_per_pass"]]
            row["vectors_per_iteration_mean"] = sum(vp) / len(vp)
            r0 = [x for L in acc for x in L.get("r0", []) if x is not None]
            row["r0_median"] = float(np.median(r0)) if r0 else None
            row["r0_by_iteration"] = {str(k): float(np.median([L["r0"][k] for L in acc if len(L.get("r0", [])) > k
                                                               and L["r0"][k] is not None]))
                                      for k in range(max(L["npass"] for L in acc))
                                      if any(len(L.get("r0", [])) > k and L["r0"][k] is not None for L in acc)}
        if three:
            row["full_actions_per_step_mean"] = sum(s["full_actions"] for s in three) / len(three)
            row["tangents_per_step_mean"] = sum(s["tangents"] for s in three) / len(three)
            row["pc_applies_per_step_mean"] = sum(s["pc_applies"] for s in three) / len(three)
            ss = [s["wall_s"] for s in three[1:] if s.get("wall_s") is not None] or [three[0]["wall_s"]]
            row["steady_step_wall_s"] = float(np.mean(ss))
            row["steady_wall_per_h_unit_s"] = row["steady_step_wall_s"] / Meff
        say("%s M=%s %s: %s, error at T %s, NK iterations/step %s, vectors/iteration %s, r0 median %s, actions/step %s, "
            "steady step wall %s s, whole wall %.2f s, fallbacks %d" % (
                a.case, M, a.arm, res["status"], row["err_T"], row.get("nk_iterations_per_step_mean"),
                row.get("vectors_per_iteration_mean"), row.get("r0_median"), row.get("full_actions_per_step_mean"),
                row.get("steady_step_wall_s"), wall, row["nsubfb"]))
    except Exception as ex:                                 # noqa: BLE001
        row["status"] = "error:%s" % type(ex).__name__
        row["error"] = str(ex)[:2000]
        row["traceback"] = traceback.format_exc()[-6000:]
        say("%s M=%s %s: ERROR %s" % (a.case, M, a.arm, row["error"][:400]))
    row["wall_total_s"] = time.perf_counter() - t0w
    p = cp if not str(row.get("status", "")).startswith("error") else cp.replace(".json", ".error.json")
    S5R.write_json_atomic(p, row)
    return 0 if not str(row.get("status", "")).startswith("error") else 1


# ------------------------------------------------------------------------------------------------ table
def g(x, f="%.3g"):
    try:
        return f % x
    except TypeError:
        return "-" if x is None else str(x)


def verdict(inl, kill_case="KHr_64", kill_M=30, kill_r0=0.3, confirm_r0=0.03):
    """the pre-registered kill / confirm rule on the net arm at the kill rung, plus attribution and accuracy guards"""
    net = inl.get((kill_case, kill_M, "net"))
    dup = inl.get((kill_case, kill_M, "dup"))
    base = inl.get((kill_case, kill_M, "base"))
    if net is None or base is None:
        return "NO VERDICT: the kill cell %s M=%s (net and base arms) did not finish" % (kill_case, kill_M)
    r0 = net.get("r0_median")
    out = []
    if r0 is None:
        out.append("NO VERDICT: no r0 recorded")
    elif r0 > kill_r0:
        out.append("KILL: median r0 of the net guess %.3g > %.2g at %s M=%s" % (r0, kill_r0, kill_case, kill_M))
    elif r0 <= confirm_r0:
        out.append("CONFIRM (a-priori): median r0 %.3g <= %.2g at %s M=%s" % (r0, confirm_r0, kill_case, kill_M))
    else:
        out.append("ALIVE, NOT CONFIRMED: median r0 %.3g between %.2g and %.2g" % (r0, confirm_r0, kill_r0))
    vb, vn = base.get("vectors_per_iteration_mean"), net.get("vectors_per_iteration_mean")
    vd = dup.get("vectors_per_iteration_mean") if dup else None
    if vb and vn:
        out.append("vectors/iteration base %.3g, dup %s, net %.3g (net vs base %+.0f%%)" % (
            vb, g(vd), vn, 100.0 * (vn / vb - 1.0)))
        if vd is not None and vn >= vd:
            out.append("ATTRIBUTION KILL: the net saves no vectors beyond the no-net dup guess")
    for arm, r in (("dup", dup), ("net", net)):
        if r and base.get("err_T") and r.get("err_T"):
            q = r["err_T"] / base["err_T"]
            if abs(q - 1.0) > 0.10:
                out.append("ACCURACY FLAG: %s arm error at T %.3g = %.3gx base (outside +-10%%): treat as a bug before "
                           "any verdict" % (arm, r["err_T"], q))
    return "; ".join(out)


def table(a):
    J = os.path.join(a.out, "json")
    L = ["# Krylov initial-guess net, NK pilot step 2-3 (%s)" % CAMPAIGN, "", DEPARTURE, "",
         "Scheme: the three-step scheme, 1-D data-lane rules, chord Newton-Krylov inner iteration (full Jacobian at u_n, "
         "one heat L at the predictor, GCRO(10), inner tolerance 3e-3 relative to |b|, heat-only preconditioner with 2 "
         "multigrid cycles per pole, stop E1 + guard 1e-3 + stall2g). 64^3, dx = 1/64, upwind-5 linear weights, dt = M "
         "h_RK3, window T = t0 + 200 h_RK3. Taylor-Green is TEST split (never trained on, never used for selection).", ""]
    au = os.path.join(J, "audit.json")
    if os.path.exists(au):
        A = json.load(open(au))
        L += ["## 1. Audit of the recorded NK steps (per case, M, step; k = NK iterate)", "",
              "e_dup = |u* - u_k - dup_k| / |u* - u_k| (the Picard increment as the guess, no net); e_nk = the same for the "
              "production NK correction (tolerance 3e-3); distances relative to 1 + |u*|.", "",
              "| case | M | step | |u_P - u*| | after NK pass 1 | accepted | e_dup k=0 | e_dup k=1 | e_nk k=0 | e_nk k=1 | "
              "shadow Picard rates |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in A["rows"]:
            it = r["iterates"]
            L.append("| %s%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["case"], " (test)" if r.get("split") == "test" else "", r["M"], r["step"], g(r["pred_dist_rel"]),
                g(r["pass1_dist_rel"]), g(r["acc_dist_rel"]), g(it[0]["e_dup"]) if it else "-",
                g(it[1]["e_dup"]) if len(it) > 1 else "-", g(it[0]["e_nk_corr"]) if it else "-",
                g(it[1]["e_nk_corr"]) if len(it) > 1 else "-",
                ", ".join(g(x, "%.2f") for x in r["shadow_picard_rates"])))
        L.append("")
    tj = os.path.join(J, "train.json")
    if os.path.exists(tj):
        T = json.load(open(tj))
        L += ["## 2. A-priori (per case, M, step, k): guess error e = |u* - u_k - x0| / |u* - u_k|", "",
              "Train %s; validation %s; test %s. Selected: %s (%s)." % (T["train"], T["val"], T["test"], T["selected"],
                                                                         T["selected_by"]), ""]
        for name, N in T["nets"].items():
            f = N["fit"]
            L += ["### %s: %s params, %s MAC/cell; best val %.3e at epoch %s of %s; fit %.0f s" % (
                name, N["meta"].get("params"), N["meta"].get("macs_per_point"), f["best_val"], f["best_epoch"],
                f["epochs_run"], f.get("fit_wall_s", 0)), "",
                "| set | case | M | step | k | e_dup | e_net | target recovered | e_net per field (rho, rho u, rho v, rho w, E) |",
                "|---|---|---|---|---|---|---|---|---|"]
            for role in ("train", "val", "test"):
                for r in N["apriori"][role]:
                    L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                        role, r["case"], r["M"], r["step"], r["k"], g(r["e_dup"]), g(r["e_net"]),
                        g(r["target_recovered"], "%.3f"), ", ".join(g(x) for x in r["e_net_per_field"])))
            L.append("")
    rk = {}
    for p in glob.glob(os.path.join(J, "rk3_*.json")):
        d = json.load(open(p))
        rk[d["case"]] = d.get("wall_per_h_unit_s")
    inl = {}
    for p in sorted(glob.glob(os.path.join(J, "inloop_*.json"))):
        if p.endswith(".error.json"):
            continue
        d = json.load(open(p))
        inl[(d["case"], d["M"], d["arm"])] = d
    errs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(J, "inloop_*.error.json")))
    if inl or errs:
        L += ["## 3. In-loop (per case, M, arm)", "",
              "r0 = |b - A x0| / |b| of each NK linear solve (median; by NK iteration); vectors include the one operator "
              "application the guess costs; steady wall = mean three-step step wall (steps >= 2) / M_eff; whole = the "
              "whole window incl. the ramp start.", "",
              "| case | M (eff) | CFL | arm | status | fallbacks | NK it/step | vectors/it | r0 median (k=0; k=1) | "
              "actions/step | tangents/step | error at T | steady wall/h / RK3 | whole wall/h / RK3 | peak GPU GB |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for (c, M, arm), r in sorted(inl.items(), key=lambda kv: (kv[0][0], float(kv[0][1]), ARMS.index(kv[0][2]))):
            rw = rk.get(c)
            sw, ww = r.get("steady_wall_per_h_unit_s"), r.get("wall_per_h_unit_s")
            rb = r.get("r0_by_iteration") or {}
            pk = (r.get("gpu_memory_after_timed") or {}).get("peak_bytes_in_use")
            L.append("| %s%s | %s (%s) | %s | %s | %s | %s | %s | %s | %s (%s; %s) | %s | %s | %s | %s | %s | %s |" % (
                c, " (test)" if SPLIT.get(c) == "test" else "", M, g(r.get("M_effective"), "%.4g"),
                g(r.get("acoustic_cfl_u0"), "%.2f"), arm, r.get("status"), r.get("nsubfb"),
                g(r.get("nk_iterations_per_step_mean")), g(r.get("vectors_per_iteration_mean")), g(r.get("r0_median")),
                g(rb.get("0")), g(rb.get("1")), g(r.get("full_actions_per_step_mean")),
                g(r.get("tangents_per_step_mean")), g(r.get("err_T")), g(sw / rw if (sw and rw) else None),
                g(ww / rw if (ww and rw) else None), g(pk / 1e9 if pk else None)))
        if errs:
            L += ["", "Cells that ended in an error: %s" % ", ".join(errs)]
        L += ["", "**Pre-registered verdict:** " + verdict(inl), ""]
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    p = os.path.join(a.out, "md", "NK_GUESS_TABLE.md")
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    au = sp.add_parser("audit")
    au.add_argument("--out", required=True)
    au.add_argument("--data-roots", nargs="+", required=True)
    t = sp.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--data-roots", nargs="+", required=True)
    t.add_argument("--train", required=True)
    t.add_argument("--val", required=True)
    t.add_argument("--test", default="")
    t.add_argument("--variants", default="full,sep")
    t.add_argument("--epochs", default=300)
    t.add_argument("--lr", default=2e-3)
    t.add_argument("--batch", default=4)
    t.add_argument("--patience", default=60)
    t.add_argument("--wiring-allow-test", action="store_true",
                   help="laptop 16^3 wiring only: allow wiring-split data in train/val (refused for any non-16^3 case)")
    il = sp.add_parser("inloop")
    il.add_argument("--out", required=True)
    il.add_argument("--case", required=True)
    il.add_argument("--M", required=True)
    il.add_argument("--arm", required=True, choices=ARMS)
    tb = sp.add_parser("table")
    tb.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit({"audit": audit, "train": train, "inloop": inloop, "table": table}[a.cmd](a))


if __name__ == "__main__":
    main()
