"""E27 lane O2 (coordinator 2026-10-10 ~02:40 EDT): what sets the weak-heater Newton floor at 20x step 122 / 10x step 198?
Base solver robustness (independent of the weights).  Cell = O1's failing cell: weak heater 128^3, LINEAR weights,
running weight set (no swap), E26 arm g (items 1+3+5, tau_in 3e-2), E25 guard WITH band, deterministic XLA ops (the gate
configuration; o1_gate imported read-only).
  SAVE|Q1a_128|x<M>|<j>   march from t0 and save the full step history entering step j (u_{n-2..n}, f, slope memory q,
                          e_hist) to /orcd/pool/005/sanaamz/E27/O2/stall/; the march then continues to its end/failure
                          and is recorded (= the base arm's own step j, instrumented)
  REP|Q1a_128|x<M>|<arm>  load the saved history and run step j alone, ONE change per arm:
      base    the step as in the march (instrumented)
      nofloor the floor rule never registers (every stall hidden), pass cap 15: does |G| keep falling (stalled chord vs
              noise floor)?  diagnostic stop only
      eps10 / eps01  every FD epsilon (slope and chord products) x10 / x0.1
      reset   GCRO kept space emptied at every solve
      tin     GCRO inner tolerance tau_in 3e-2 -> 3e-4
Instruments (all arms; path-neutral, diagnostic f calls on their own counters, time excluded from the step wall):
  per pass: true |G|, |delta_k|, contraction |G_k|/|G_{k-1}|, GCRO claimed vs TRUE linear residual (diagnostic chord
  product); at every Newton iterate (each true-residual evaluation): positivity-interpolation-limiter decisions (O1's
  o1_frozen capture mode: limited-face count, faces NEWLY limited and RELEASED vs the previous iterate, per axis and
  density/pressure), and HLLC wave-speed / branch selection codes per face from cell-centred states (min/max argument of
  S_L, S_R, signs of S_L, S_*, S_R) -> faces whose code changed vs the previous iterate (an indicator: the solver uses
  reconstructed face states).
Imports jax only inside --entry -> Slurm GPU jobs only.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
RES = os.environ.get("O2ST_RES") or os.path.join(E27, "results", "O2", "STALL")
ENT = os.path.join(RES, "entries")
POOL = "/orcd/pool/005/sanaamz/E27/O2/stall"
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import o1_gate as GT  # noqa: E402

Z, F, O, GD, GB = GT.Z, GT.F, GT.O, GT.GD, GT.GB
CASE = "Q1a_128"
# tag -> (M, failing step j, pe_run weights?)   x20pe = O1's step-19 limiter-flip failure with pe_run (floor2 went
# non-finite there); x20 / x10 = the running-weight floors at steps 122 / 198
TAGS = {"x20": (20, 122, False), "x10": (10, 198, False), "x20pe": (20, 19, True)}
ARMS = ("base", "nofloor", "eps10", "eps01", "reset", "tin", "stall2g")   # + "s2gfz" (diagnostic, listed last)


def entries():
    E = ["SAVE|%s|x20|%d" % (CASE, TAGS["x20"][1])]
    E += ["REP|%s|x20|%s" % (CASE, a) for a in ARMS]
    E += ["SAVE|%s|x10|%d" % (CASE, TAGS["x10"][1])]
    E += ["REP|%s|x10|%s" % (CASE, a) for a in ("base", "nofloor", "stall2g", "eps01", "reset")]
    E += ["SAVE|%s|x20pe|%d" % (CASE, TAGS["x20pe"][1])]
    E += ["REP|%s|x20pe|%s" % (CASE, a) for a in ("base", "stall2g", "nofloor")]
    E += ["REP|%s|%s|s2gfz" % (CASE, t) for t in ("x20", "x10", "x20pe")]    # after the stall2g cells (coordinator)
    # full marches with the freeze candidate armed in every step (and stall2g alone as its one-change comparator)
    E += ["MARCH|%s|%s|%s" % (CASE, t, a) for t in ("x20", "x10") for a in ("s2gfz", "stall2g")]
    return E


MAX_ATTEMPTS = 3


def attempts_bump(eid, d):
    q = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(q), exist_ok=True)
    n = (int(open(q).read().strip() or 0) if os.path.exists(q) else 0) + d
    with open(q + ".tmp", "w") as fh:
        fh.write("%d\n" % n)
    os.replace(q + ".tmp", q)
    return n


def first_wins(eid):
    """Duplicate runs (the same entry on two partitions): the FIRST record is kept; a later one goes to entries/dups."""
    q = epath(eid)
    if not os.path.exists(q):
        return q
    d = os.path.join(os.path.dirname(q), "dups")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, os.path.basename(q).replace(".json", "__job%s.json" % os.environ.get("SLURM_JOB_ID")))


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def next_entry():
    y = os.path.join(os.path.dirname(RES), "YIELD")
    if os.path.exists(y) and os.environ.get("SLURM_JOB_ID", "") in open(y).read().split():
        return ""
    for e in entries():
        if done(e):
            continue
        p = e.split("|")
        if p[0] == "REP" and not done("SAVE|%s|%s|%d" % (CASE, p[2], TAGS[p[2]][1])):
            continue                                      # replay needs its saved state
        return e
    return ""


def log(msg):
    os.makedirs(os.path.join(E27, "logs"), exist_ok=True)
    with open(os.path.join(E27, "logs", "progress_O2stall.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (GT.A4._now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


def redirect(tag):
    for k, v in (("RES", RES), ("ENT", ENT), ("STEPS", os.path.join(RES, "steps_%s" % tag)),
                 ("SLICES", os.path.join(RES, "slices")), ("POOL", POOL), ("CKPT", os.path.join(POOL, "ckpt_%s" % tag)),
                 ("REFDIR", "/orcd/pool/005/sanaamz/E26/ref")):
        setattr(Z, k, v)
    Z.bind()
    Z.log = log
    GT.A4.log = log


# ------------------------------------------------------------------------------------------------ instruments
INS = {"iter": [], "pass": [], "prev": None, "last_change": None}
FZ2 = {"masks": None, "fns": None, "f_true": None, "cx": None, "n_frozen": 0, "armed_at_pass": None}


def hllc_codes(u, gas):
    """Per face (3 axes), int code of the HLLC wave-speed / branch selection from cell-centred left/right states:
    bit0 argmin of S_L (left), bit1 argmax of S_R (left), bit2 S_L > 0, bit3 S_R < 0, bit4 S_* > 0."""
    import jax.numpy as jnp
    g = gas[0]
    rho = u[0]
    v = u[1:4] / rho
    p = (g - 1.0) * (u[4] - 0.5 * rho * jnp.sum(v * v, axis=0))
    c = jnp.sqrt(jnp.maximum(g * p / rho, 0.0))
    out = []
    for a in range(3):
        sh = lambda x: jnp.roll(x, -1, axis=a)
        uL, uR, cL, cR, rL, rR, pL, pR = v[a], sh(v[a]), c, sh(c), rho, sh(rho), p, sh(p)
        lmin_l, lmin_r = uL - cL, uR - cR
        lmax_l, lmax_r = uL + cL, uR + cR
        SL = jnp.minimum(lmin_l, lmin_r)
        SR = jnp.maximum(lmax_l, lmax_r)
        Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))
        code = ((lmin_l <= lmin_r).astype(jnp.int8) + 2 * (lmax_l >= lmax_r).astype(jnp.int8)
                + 4 * (SL > 0).astype(jnp.int8) + 8 * (SR < 0).astype(jnp.int8) + 16 * (Ss > 0).astype(jnp.int8))
        out.append(code)
    return jnp.stack(out)


def install_instruments(cx, fr_fns):
    """Wrap StepR.geval_cat (every true residual = every Newton iterate incl. u^P) and GCRO.solve (claimed vs true)."""
    import jax
    import jax.numpy as jnp
    R = F.R
    gas = cx.gas
    hj = jax.jit(lambda u: hllc_codes(u, gas))
    base_geval = R.StepR.geval_cat

    def geval_cat(self, u, Fv):
        out = base_geval(self, u, Fv)
        t1 = time.perf_counter()
        _, cnt, masks = fr_fns["cap"](u)
        codes = hj(u)
        rec = {"k": len(INS["iter"]), "lim_count": [float(x) for x in jnp.asarray(cnt)]}
        prev = INS["prev"]
        if prev is not None:
            pm, pc = prev
            new = rel = 0
            per = {}
            for key, m in masks.items():
                a = jnp.asarray(m).astype(jnp.int8)
                b = jnp.asarray(pm[key]).astype(jnp.int8)
                nn = int(jnp.sum((a == 1) & (b == 0)))
                rr = int(jnp.sum((a == 0) & (b == 1)))
                new += nn
                rel += rr
                if nn or rr:
                    per["%s" % (key,)] = [nn, rr]
            rec["lim_new"], rec["lim_released"], rec["lim_changes_by_key"] = new, rel, per
            INS["last_change"] = (pm, masks) if (new or rel) else None
            ch = jnp.sum(codes != pc, axis=(1, 2, 3))
            rec["hllc_code_changes_per_axis"] = [int(x) for x in ch]
        INS["prev"] = (masks, codes)
        INS["iter"].append(rec)
        self.t_diag += time.perf_counter() - t1
        return out
    R.StepR.geval_cat = geval_cat
    G0cls = R.GCRO

    class GCROi(G0cls):
        def solve(self, b, kept):
            out = G0cls.solve(self, b, kept)
            st = F.CUR["st"]
            t1 = time.perf_counter()
            dS = out[0]
            w = st.norm.w
            Ad = st.Aparts(dS / w, diag=True)[0] * w
            bn = float(jnp.sqrt(jnp.sum(b * b)))
            INS["pass"].append({"claimed_rel": out[4].get("final_rel"), "true_rel": float(jnp.sqrt(jnp.sum((b - Ad) ** 2))) / bn
                                if bn > 0 else None, "new": out[4].get("new"), "kept_in": out[4].get("kept_at_start"),
                                "status": out[4].get("status")})
            st.t_diag += time.perf_counter() - t1
            return out
    R.GCRO = GCROi


# ------------------------------------------------------------------------------------------------ arms
def install_arm(arm):
    R = F.R
    if arm == "nofloor":
        Base = F.E1Rule

        class NoFloor(Base):
            def update(self, g):
                if self.floor is None:
                    self.hist.append(math.inf)
                    try:
                        out = super().update(g)
                    finally:
                        del self.hist[-2]
                    return out
                return super().update(g)
        F.E1Rule = NoFloor
        F.P.NEW = dict(F.P.NEW, outer_cap=15)
    elif arm in ("eps10", "eps01"):
        import e8_step
        e = {"eps10": 1e-6, "eps01": 1e-8}[arm]
        e8_step.EPS_C = e
        R.S8.EPS_C = e
        assert F.S8.EPS_C == e and R.S8.EPS_C == e
    elif arm == "reset":
        G0cls = R.GCRO

        class GCROr(G0cls):
            def solve(self, b, kept):
                for fn in ("U", "C", "H1", "H2"):
                    getattr(kept, fn).clear()
                return G0cls.solve(self, b, kept)
        R.GCRO = GCROr
    elif arm == "stall2g":
        import o2_cg
        F.E1Rule = o2_cg.make_stall2(F.E1Rule, guard=True)
    elif arm == "s2gfz":
        # DIAGNOSTIC (flag off unless this arm): stall2g + limiter freeze after detection.  When a pass stalls
        # (|G_k| >= 0.9 |G_{k-1}|) AND its iterate changed the positivity-limiter mask, ONE mask = the union of the
        # previous and the current decisions is applied to EVERY later f call of the step (o1_frozen 'app' mode),
        # so the residual is smooth from then on.  The final accepted state is re-evaluated with the TRUE f
        # ('unfrozen check', logged).
        import o2_cg
        Base = o2_cg.make_stall2(F.E1Rule, guard=True)
        import jax

        class Freeze(Base):
            def update(self, g):
                prev = self.hist[-1]
                if (FZ2["masks"] is None and math.isfinite(g) and math.isfinite(prev) and g >= 0.9 * prev
                        and INS.get("last_change") is not None):
                    pm, cm = INS["last_change"]
                    import jax.numpy as jnp
                    FZ2["masks"] = {k: jnp.maximum(jnp.asarray(cm[k]), jnp.asarray(pm[k])) for k in cm}
                    FZ2["armed_at_pass"] = len(self.hist) - 1
                    fns, f_true = FZ2["fns"], FZ2["f_true"]

                    def f_frozen(u):
                        if isinstance(u, jax.core.Tracer):
                            return f_true(u)
                        FZ2["n_frozen"] += 1
                        return fns["app"](u, FZ2["masks"])[0]
                    FZ2["cx"].ops._f = f_frozen
                return super().update(g)
        F.E1Rule = Freeze
    elif arm == "tin":
        oc = F.arm_conf
        F.arm_conf = lambda c_, a_: dict(oc(c_, a_), tau_in=3e-4)
    else:
        assert arm == "base", arm


def save_path(tag):
    return os.path.join(POOL, "hist_%s_%s_j%d.npz" % (CASE, tag, TAGS[tag][1]))


def step_summary(rec):
    keys = ("j", "stop_fired", "passes", "G0", "G_final_over_G0", "G_norms_true", "floor_over_G0", "d_per_pass",
            "contraction_per_pass", "inner_its_per_pass", "n_f", "n_f_diag", "wall_s", "failed", "fail_reason", "err",
            "e_raw_final")
    s = {k: rec.get(k) for k in keys}
    g = rec.get("G_norms_true") or []
    s["contraction_true"] = [g[i + 1] / g[i] if g[i] else None for i in range(len(g) - 1)]
    return s


def run_save(cx, tag):
    import numpy as np
    M, jt, _pe = TAGS[tag]
    saved = {}
    base_run_step = F.run_step

    def run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_):
        if j == jt and not saved:
            os.makedirs(POOL, exist_ok=True)
            arr = {k: np.asarray(v) for k, v in hist.items() if k in ("un2", "fn2", "un1", "fn1", "un", "fn")}
            q = mem.get("q") or []
            for i, x in enumerate(q):
                arr["q%d" % i] = np.asarray(x)
            tmp = save_path(tag) + ".tmp.npz"
            np.savez(tmp, **arr)
            os.replace(tmp, save_path(tag))
            json.dump({"j": j, "e_hist": list(e_hist), "nq": len(q), "dt": dt, "M": M_}, open(save_path(tag) + ".json", "w"))
            saved["ok"] = True
            INS["iter"].clear()
            INS["pass"].clear()
            INS["prev"] = None
        out = base_run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_)
        if j == jt:
            saved["rec"] = step_summary(out[5])
            saved["iters"] = list(INS["iter"])
            saved["passes"] = list(INS["pass"])
        return out
    F.run_step = run_step
    row = Z.run_new(cx, CASE, M, "g", "SAVE|%s|%s" % (CASE, tag))
    F.run_step = base_run_step
    if row is None:
        return None
    ss = row.get("steps") or []
    return {"status": row.get("status"), "saved": bool(saved.get("ok")), "save_path": save_path(tag), "j_target": jt,
            "failed_at": next((s.get("j") for s in ss if s.get("failed")), None), "n_steps": len(ss),
            "step_target": saved.get("rec"), "iters_target": saved.get("iters"), "gcro_target": saved.get("passes"),
            "clauses": {k: sum(1 for s in ss if s.get("stop_fired") == k) for k in set(s.get("stop_fired") for s in ss)}}


def run_march(cx, tag, arm):
    """Full march of the cell with the arm installed for EVERY step (s2gfz: the freeze state is reset and the true f
    restored at each step start; per step: armed pass, frozen calls, unfrozen check of the accepted state)."""
    M, jt, _pe = TAGS[tag]
    FZ2.update(fns=REPCTX["fns"], f_true=cx.ops._f, cx=cx)
    install_arm(arm)
    per = []
    base_run_step = F.run_step

    def run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_):
        import jax.numpy as jnp
        FZ2.update(masks=None, n_frozen=0, armed_at_pass=None)
        INS["prev"], INS["last_change"] = None, None
        cx.ops._f = FZ2["f_true"]
        out = base_run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_)
        if FZ2["masks"] is not None:
            u_acc = out[0]
            ft = FZ2["f_true"](u_acc)
            ff = REPCTX["fns"]["app"](u_acc, FZ2["masks"])[0]
            per.append({"j": j, "armed_at_pass": FZ2["armed_at_pass"], "n_frozen": FZ2["n_frozen"],
                        "stop": out[5].get("stop_fired"),
                        "unfrozen_check_rel": float(jnp.sqrt(jnp.sum((ft - ff) ** 2)) / jnp.sqrt(jnp.sum(ft ** 2)))})
        cx.ops._f = FZ2["f_true"]
        return out
    F.run_step = run_step
    row = Z.run_new(cx, CASE, M, "g", "MARCH|%s|%s|%s" % (CASE, tag, arm))
    F.run_step = base_run_step
    if row is None:
        return None
    ss = row.get("steps") or []
    t = row.get("totals") or {}
    return {"status": row.get("status"), "arm": arm, "n_steps": len(ss), "planned": row.get("n_scheme_steps_planned"),
            "failed_at": next((x.get("j") for x in ss if x.get("failed")), None), "errs": row.get("errs"),
            "clauses": {k: sum(1 for x in ss if x.get("stop_fired") == k) for k in set(x.get("stop_fired") for x in ss)},
            "freeze_steps": per, "totals": t,
            "f_steps": sum(int(x.get("n_f") or 0) for x in ss), "wall_steps_s": sum(float(x.get("wall_s") or 0) for x in ss)}


def run_rep(cx, tag, arm):
    import numpy as np
    import jax.numpy as jnp
    M, jt, _pe = TAGS[tag]
    z = np.load(save_path(tag))
    meta = json.load(open(save_path(tag) + ".json"))
    hist = {k: jnp.asarray(z[k]) for k in ("un2", "fn2", "un1", "fn1", "un", "fn") if k in z.files}
    mem = {"q": [jnp.asarray(z["q%d" % i]) for i in range(meta["nq"])]} if meta["nq"] else {}
    FZ2.update(fns=REPCTX["fns"], f_true=cx.ops._f, cx=cx)
    install_arm(arm)
    conf = F.arm_conf(CASE, "g")
    cls, cap = F.make_e15_class(CASE, F.class_arm("g"))
    cfg = F.P.cfg(F.P.NEW, tau_in=conf["tau_in"])
    vcfg = {"items": conf["items"], "rec": None}
    dt = M * cx.S.h_rk3
    INS["iter"].clear()
    INS["pass"].clear()
    INS["prev"] = None
    t1 = time.perf_counter()
    out = F.run_step(cls, cap, cx, hist, dt, cfg, vcfg, dict(mem), list(meta["e_hist"]), jt, M, "g")
    rec = out[5]
    fz = None
    if arm == "s2gfz":
        u_acc = out[0]
        ft = FZ2["f_true"](u_acc)
        ff = REPCTX["fns"]["app"](u_acc, FZ2["masks"])[0] if FZ2["masks"] is not None else ft
        fz = {"armed_at_pass": FZ2["armed_at_pass"], "n_frozen_calls": FZ2["n_frozen"],
              "unfrozen_check_rel": float(jnp.sqrt(jnp.sum((ft - ff) ** 2)) / jnp.sqrt(jnp.sum(ft ** 2)))}
        cx.ops._f = FZ2["f_true"]
    return {"status": "ok", "arm": arm, "freeze": fz, "j": jt, "tau_in": conf["tau_in"], "eps_c": float(F.S8.EPS_C),
            "outer_cap": F.P.NEW.get("outer_cap"), "step": step_summary(rec), "iters": list(INS["iter"]),
            "gcro": list(INS["pass"]), "e1_log": rec.get("e1_log"), "wall_incl_compile_s": time.perf_counter() - t1}


REPCTX = {}


def run_entry(eid):
    if not done(eid):
        if attempts_bump(eid, +1) > MAX_ATTEMPTS:            # restartable on mit_preemptable: preempted runs retry,
            Z.atomic_json(first_wins(eid), {"entry_id": eid, "row": {"status": "not_run:attempts_exhausted"},
                                       "job_id": os.environ.get("SLURM_JOB_ID")})   # crash loops stop at 3
            return
    if done(eid):
        return
    kind, case, tag, arg = eid.split("|")
    M = TAGS[tag][0]
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + GT.DETFLAG).strip()
    redirect("%s_%s_%s" % (kind, arg, tag))
    Z._imports(False)
    redirect("%s_%s_%s" % (kind, arg, tag))
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, Z.CASES[case]["fam"], band=True)
    assert GB.GUARD["c"] == 1e-3 and GB.BAND["on"] and GB.BAND["gcro_patched"], (GB.GUARD, GB.BAND)
    log("start %s (job %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME")))
    cx = Z.make_ctx(case)
    import jax
    assert jax.devices()[0].platform != "cpu", ("JAX sees no GPU", jax.devices())
    import o1_frozen as FR
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = Z.jnp
    fr_fns = FR.install(cx.ops.RC, Z.L.make_counted)
    REPCTX["fns"] = fr_fns
    st = FR.selftest(fr_fns, cx.ops._f, cx.S.u)
    install_instruments(cx, fr_fns)
    O._capture()
    set_info = O.install_set("pe_run") if TAGS[tag][2] else None   # x20pe: the gate weights (pe_run)
    if kind == "SAVE":
        row = Z.guarded(run_save, cx, tag)
    elif kind == "MARCH":
        row = Z.guarded(run_march, cx, tag, arg)
    else:
        row = Z.guarded(run_rep, cx, tag, arg)
    if row is None:
        return
    row["frozen_selftest"] = st
    row["weights"] = "pe_run" if TAGS[tag][2] else "running (no swap)"
    row["set_info"] = set_info
    prov = {p: O.sha_file(os.path.join(HERE, p)) for p in ("o2_stall.py", "o1_gate.py", "o1_frozen.py")}
    Z.atomic_json(first_wins(eid), {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
                               "node": os.environ.get("SLURMD_NODENAME"), "partition": os.environ.get("SLURM_JOB_PARTITION"),
                               "finished_utc": GT.A4._now(), "code_sha256": prov})
    log("recorded %s status=%s" % (eid, row.get("status")))


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(0 if done(e) else 1 for e in entries()))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
