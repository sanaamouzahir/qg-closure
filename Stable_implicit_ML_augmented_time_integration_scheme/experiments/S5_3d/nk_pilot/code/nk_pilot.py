"""nk_pilot.py -- the 3-D Newton-Krylov pilot, steps 0-1 of the design note (ML3D_OPTIONS.md, addendum (g'')).

DEPARTURE (stated in every log and result): the three-step scheme's inner iteration runs as Newton-Krylov
(integrators/scheme/rhem3_nk.py, inner='nk').  This departs from the 22 Oct "no Newton anywhere" rule of the S5 arms and
the data lane; Sanaa approved it for this pilot only.

    python -B nk_pilot.py preflight                         (no jax; the E31 reference files sha-checked)
    python -B nk_pilot.py run --case C --M m --out OUT --data DATA     (one cell = one process; resumable)
    python -B nk_pilot.py rk3 --case C --out OUT            (RK3 at h_RK3 on the same window: the wall comparator)
    python -B nk_pilot.py table --out OUT                   (OUT/json/*.json -> OUT/md/NK_PILOT_TABLE.md)

One cell (case, M): dt = T / Nt, Nt = round(c_end / M) (s5_run.rung: lands exactly on T = t0 + c_end h_RK3), the 1-D
data-lane rules (rhem3.RULES_1D, ramp start, sub-step fallback) with inner='nk' (chord: full Jacobian at u_n, ONE L at
the predictor; GCRO(10), tau_in 3e-3, caps 100 / 10, E1 + guard 1e-3 + stall2g; heat-only preconditioner = E^-1 with 2
fixed multigrid cycles per pole).  Three marches, each from the same start:
  1. cold (compiles; errors against the RK3 h/4 reference at every reference point passed, the error at T);
  2. timed (no recording, no host-side error checks): the wall, the peak GPU memory of production;
  3. data (recording ON, step 1): per NK iterate u_k, the NK correction delta_k, |Ghat_k|, the Picard increment
     dup_k = Phi(u_k) - u_k at the same state; the production-accepted state; u* by a tight NK continuation
     (|delta| <= 1e-12 (1 + |u|)); a shadow Picard loop from the same predictor (<= 6 passes) -- one .npz per step.
     Its end state must equal the timed run's (recording never touches the march: checked).
Data: DATA/<case>[__TEST_SPLIT]/M<M>/step_<j>.npz, float64.  Taylor-Green is in the TEST split of the 22 Oct design:
its folder and every file's meta say split='test', not for training unless Sanaa lifts it.
Counts by role (ledger components of rhem3_nk): nk_resid, nk_krylov, nk_pc, nk_gcro, nk_setup, nk_chord, pred, est,
pass/einv (start and sub-steps), start, record (data only, never in the scheme's cost).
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
NKP = os.path.dirname(CODE)                                 # experiments/S5_3d/nk_pilot
S5 = os.path.dirname(NKP)
ROOT = os.path.dirname(os.path.dirname(S5))
S5CODE = os.path.join(S5, "code")
for _d in (ROOT, S5CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import s5_run as S5R  # noqa: E402  (imports e31ctx first: the E31 runner is loaded before jax)

CAMPAIGN = "nk_pilot_20261022"
CASES = {"TGVL_64": {"Ms": [20, 30, 40], "split": "test", "name": "Taylor-Green 64^3"},
         "KHr_64": {"Ms": [20, 30, 40], "split": "train", "name": "Kelvin-Helmholtz 64^3 (lowest stiffness)"},
         "TGV16": {"Ms": [4, 8], "split": "test", "name": "Taylor-Green 16^3 (laptop wiring)"}}
NK_OPTS = {"inner": "nk", "nk_L": "pred", "nk_J": "un", "nk_pc": "cycles", "nk_pc_cycles": 2, "nk_restart": 10,
           "nk_tau_in": 3e-3, "nk_inner_cap": 100, "nk_outer_cap": 10, "nk_guard_c": 1e-3}
DEPARTURE = ("DEPARTURE: Newton-Krylov inside the three-step step departs from the 22 Oct 'no Newton anywhere' rule; "
             "Sanaa approved it for this pilot only.")
ROLES = ("nk_resid", "nk_krylov", "nk_pc", "nk_gcro", "nk_setup", "nk_chord", "pred", "est", "pass", "einv", "start",
         "main", "refresh", "refresh_rejected", "newton", "gmres")


def say(msg):
    print("[nk_pilot %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def gpu_peak():
    try:
        import jax
        st = jax.devices()[0].memory_stats() or {}
        return {"peak_bytes_in_use": st.get("peak_bytes_in_use"), "bytes_in_use": st.get("bytes_in_use"),
                "bytes_limit": st.get("bytes_limit")}
    except Exception as ex:                                 # noqa: BLE001
        return {"error": str(ex)[:200]}


# ------------------------------------------------------------------------------------------------ recorder (step 1)
class Recorder:
    """writes one .npz per NK step: DATA/<case>[__TEST_SPLIT]/M<M>/step_<j>.pending.npz, renamed to step_<j>.npz when
    the march accepts the step (a step the scheme later rejects keeps the .pending name and is listed as such).
    Key names say what each array is; unconverged arrays carry 'unconverged' in their key."""

    def __init__(self, folder, meta):
        import numpy as np
        self.np = np
        self.dir = folder
        os.makedirs(folder, exist_ok=True)
        self.meta = meta
        self.j = 0
        self.cur = None
        self.pending = None
        self.files, self.bytes = [], 0
        self.hist = None

    def set_history(self, S):
        self.hist = S

    def step_begin(self, info):
        np = self.np
        self.cur = {"it_u": [], "it_d": [], "it_g": [], "it_dup": [], "sh_u": [], "sh_dup": [], "sh_n": [],
                    "info": {k: v for k, v in info.items() if not hasattr(v, "shape")}}
        self.cur["u_pred"] = np.asarray(info["uP"])
        self.cur["u_n"] = np.asarray(info["un"])
        if self.hist is not None:
            self.cur["u_nm1"] = np.asarray(self.hist["um"])
            self.cur["u_nm2"] = np.asarray(self.hist["uq"])

    def nk_iterate(self, k, u, d, g, dup):
        np = self.np
        self.cur["it_u"].append(np.asarray(u))
        self.cur["it_d"].append(np.asarray(d))
        self.cur["it_g"].append(float(g))
        self.cur["it_dup"].append(np.asarray(dup))

    def nk_accepted(self, u, g, dup):
        self.cur["acc_u"] = self.np.asarray(u)
        self.cur["acc_g"] = float(g)
        self.cur["acc_dup"] = self.np.asarray(dup)

    def nk_tight(self, u, res, hist):
        self.cur["ustar"] = self.np.asarray(u)
        self.cur["ustar_res"] = float(res)
        self.cur["tight_hist"] = hist

    def shadow(self, k, u, dup, nd):
        np = self.np
        self.cur["sh_u"].append(np.asarray(u))
        self.cur["sh_dup"].append(np.asarray(dup))
        self.cur["sh_n"].append(float(nd))

    def step_end(self, info):
        np = self.np
        c = self.cur
        meta = dict(self.meta, step=self.j, t_n=c["info"].get("t"), t_next=c["info"].get("t_next"),
                    G0_at_predictor=c["info"].get("G0"), ustar_tight_res=c["ustar_res"],
                    ustar_tight_history=c["tight_hist"], n_nk_iterates=len(c["it_u"]), n_shadow=len(c["sh_u"]),
                    nk_accepted_residual=c["acc_g"],
                    note=("unconverged arrays have 'unconverged' in the key; the target is ustar_tight_target "
                          "(same step equation, same L at the predictor)"))
        arrs = {"u_n": c["u_n"], "u_pred_predictor": c["u_pred"],
                "nk_iterate_u_unconverged": np.stack(c["it_u"]), "nk_correction_delta": np.stack(c["it_d"]),
                "nk_ehat_residual_norm_at_iterate": np.asarray(c["it_g"]),
                "picard_increment_at_nk_iterate": np.stack(c["it_dup"]),
                "nk_accepted_u_production_unconverged": c["acc_u"], "picard_increment_at_nk_accepted": c["acc_dup"],
                "ustar_tight_target": c["ustar"],
                "picard_shadow_iterate_u_unconverged": np.stack(c["sh_u"]),
                "picard_shadow_increment": np.stack(c["sh_dup"]),
                "picard_shadow_increment_norm": np.asarray(c["sh_n"]),
                "meta_json": np.asarray(json.dumps(S5R.jsonable(meta)))}
        for k in ("u_nm1", "u_nm2"):
            if k in c:
                arrs[k] = c[k]
        for k, a in arrs.items():
            if k != "meta_json":
                assert a.dtype == np.float64, (k, a.dtype)
        p = os.path.join(self.dir, "step_%04d.pending.npz" % self.j)
        tmp = p + ".tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, p)
        self.pending = p
        self.bytes += os.path.getsize(p)
        self.j += 1
        self.cur = None

    def accept(self, ok):
        if self.pending is None:
            return
        if ok:
            q = self.pending.replace(".pending.npz", ".npz")
            os.replace(self.pending, q)
            self.files.append(os.path.basename(q))
        self.pending = None


# ------------------------------------------------------------------------------------------------ one march
def march_nk(case, M, record=None, obs=None):
    from integrators.scheme import rhem3 as R3, rhem3_nk as NK, march3 as M3
    prob = case.prob
    nint, dt, Meff = S5R.rung(case, M, 3)
    t_end = case.t0 + nint * dt
    o = dict(R3.RULES_1D)
    o.update(NK_OPTS)
    sch = NK.RHEM3NK(prob, nk_recorder=record, **o)
    steps = []

    def on_start(S, recs):
        prob.take()
        if record is not None:
            record.set_history(S)
        if obs is not None:
            obs(S["t"], S["u"])

    def on_step(S, rec, u_prev):
        prob.take()
        steps.append(rec)
        if record is not None:
            record.accept(rec.get("kind") == "three_step")
            record.set_history(S)
        if obs is not None:
            obs(S["t"], S["u"])

    t1 = time.perf_counter()
    res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", on_step=on_step, on_start=on_start,
                   on_fail=lambda ex, info: prob.take())
    S5R._block(res["u"])
    wall = time.perf_counter() - t1
    return res, sch, steps, wall, (nint, dt, Meff)


def role_counts(ledger):
    """{role: {key: n}} from a ledger diff {'comp|key': n} (or the full by-comp totals)"""
    out = {}
    for ck, n in ledger.items():
        comp, key = ck.split("|", 1)
        out.setdefault(comp, {})[key] = out.setdefault(comp, {}).get(key, 0) + n
    return out


def step_rows(steps):
    rows = []
    for j, r in enumerate(steps):
        rc = role_counts(r.get("ledger") or {})
        sc = {"step": j, "t": r.get("t"), "kind": r.get("kind")}
        sc["full_actions"] = sum(d.get("solve_r", 0) for c, d in rc.items() if c not in ("nk_pc", "record"))
        sc["pc_applies"] = (rc.get("nk_pc") or {}).get("solve_r", 0)
        sc["tangents"] = sum(d.get("jv", 0) for c, d in rc.items() if c != "record")
        sc["tangents_krylov"] = (rc.get("nk_krylov") or {}).get("jv", 0)
        sc["f"] = sum(d.get("f", 0) for c, d in rc.items() if c != "record")
        sc["L_apply"] = sum(d.get("L_apply", 0) for c, d in rc.items() if c != "record")
        sc["L_form"] = sum(d.get("L_form[3d]", 0) for c, d in rc.items() if c != "record")
        sc["vcycles_pc"] = sum((rc.get("nk_pc") or {}).get(k, 0) for k in ("vcycle_r", "vcycle_c"))
        sc["vcycles_full"] = sum(d.get(k, 0) for c, d in rc.items() if c not in ("nk_pc", "record")
                                 for k in ("vcycle_r", "vcycle_c"))
        sc["by_role"] = rc
        if r.get("kind") == "three_step":
            sc["nk_passes"] = r.get("npass")
            sc["vectors_per_pass"] = r.get("krylov_per_corr")
            sc["stop"] = r.get("stop")
        else:
            sc["fallback_reason"] = r.get("fallback_reason")
        sc["wall_s"] = r.get("wall_s")
        rows.append(sc)
    return rows


def run_cell(a):
    out = a.out
    for sub in ("json", "md", "logs"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    cp = os.path.join(out, "json", "cell_%s__M%s.json" % (a.case, a.M))
    if os.path.exists(cp):
        say("%s M=%s: SKIP (finished cell %s)" % (a.case, a.M, cp))
        return 0
    spec = CASES[a.case]
    M = int(a.M) if float(a.M).is_integer() else float(a.M)
    say(DEPARTURE)
    camp = getattr(a, "campaign", None) or CAMPAIGN
    row = {"case": a.case, "M": M, "campaign": camp, "departure": DEPARTURE, "split": spec["split"],
           "job": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"), "nk_options": NK_OPTS}
    t0w = time.perf_counter()
    try:
        import numpy as np
        case = S5R.Case(a.case)
        import jax
        row["gpu"] = str(jax.devices()[0].device_kind)
        row["x64"] = bool(jax.config.read("jax_enable_x64"))
        nint, dt, Meff = S5R.rung(case, M, 3)
        T = case.t0 + float(case.spec["cend"]) * case.h
        acfl = float(case.smax(case.u0)) * dt / min(case.dx)
        row.update(info=case.info, Nt=nint, dt=dt, M_effective=Meff, h_rk3=case.h, T=T, cend=case.spec["cend"],
                   dx=case.dx, acoustic_cfl_u0=acfl, beyond_acoustic_envelope=bool(acfl > S5R.ACFL_MAX))
        say("RUN %s (%s) | scheme: the three-step scheme, 1-D data-lane rules, inner iteration Newton-Krylov (chord: "
            "full Jacobian at u_n, one heat L at the predictor; GCRO(10) tau_in 3e-3; heat-only preconditioner, 2 "
            "multigrid cycles per pole; stop E1 + guard 1e-3 + stall2g) | M = %s (effective %.4g), dt = %.4g = %.4g x "
            "h_RK3 (h_RK3 = %.4g), Nt = %d | dx = %s | window T = t0 + %g h_RK3 = %.6g | acoustic CFL at t0 %.3f%s"
            % (a.case, spec["name"], M, Meff, dt, Meff, case.h, nint, ["%.5g" % x for x in case.dx], case.spec["cend"],
               T, acfl, " (beyond the 1.6 envelope: recorded, allowed)" if acfl > S5R.ACFL_MAX else ""))
        say("WHY: how much room the nets have (Krylov vectors per NK iteration) and whether the NK three-step step "
            "converges where Picard stops contracting (acoustic CFL ~1). WHAT: NK alone, no net; then the same march "
            "again recording every NK iterate, its correction, the Picard increment at the same state, u* (tight), "
            "and a shadow Picard loop. CHECKS: error at T vs the RK3 h/4 reference, NK iterations/step, vectors/"
            "iteration, E^-1 actions/step, tangents, wall per h_RK3 unit, peak GPU memory, recording inert.")
        errs = {}

        def obs(tt, uu):
            c = (tt - case.t0) / case.h
            if abs(c - round(c)) < 1e-6:
                e = case.err(int(round(c)), uu)
                if e is not None:
                    errs[int(round(c))] = e
        # 1. cold
        say("%s M=%s: run 1/3 cold (compile + errors at every reference point)" % (a.case, M))
        res, sch, steps, wall0, _ = march_nk(case, M, obs=obs)
        row["wall_cold_s"] = wall0
        row["status"] = res["status"]
        row["fail_reason"] = res.get("fail_reason")
        row["errors"] = errs
        cT = (res["t"] - case.t0) / case.h
        row["t_end"] = res["t"]
        row["lands_on_T"] = abs(res["t"] - T) <= 1e-12 * max(1.0, abs(T))
        row["err_T"] = errs.get(int(round(cT))) if abs(cT - round(cT)) < 1e-6 else None
        row["finite_end"] = bool(np.all(np.isfinite(np.asarray(res["u"]))))
        say("%s M=%s: cold run %s, error at T %s, wall %.1f s" % (a.case, M, res["status"], row["err_T"], wall0))
        # 2. timed
        say("%s M=%s: run 2/3 timed (production, no recording)" % (a.case, M))
        res2, sch2, steps2, wall, _ = march_nk(case, M)
        row["wall_s"] = wall
        row["wall_per_h_unit_s"] = wall / float(case.spec["cend"])
        row["gpu_memory_after_timed"] = gpu_peak()
        uT = np.asarray(res2["u"])
        row["timed_equals_cold_end_state"] = bool(np.array_equal(uT, np.asarray(res["u"])))
        row["counters"] = dict(sch2.cnt.d)
        row["ledger_by_role"] = sch2.led.totals_by_comp()
        row["nk_loops"] = sch2.nk_steps
        row["steps"] = step_rows(steps2)
        three = [s for s in row["steps"] if s["kind"] == "three_step"]
        row["n_steps"] = len(steps2)
        row["n_three_step_nk"] = len(three)
        row["nsubfb"] = int(sch2.cnt.d.get("n_subfb", 0))
        row["rejected_regime"] = S5R.rejected_regime(row["nsubfb"], len(steps2))
        acc = [L for L in sch2.nk_steps if L["status"] == "ok"]
        if acc:
            row["nk_iterations_per_step_mean"] = sum(L["npass"] for L in acc) / len(acc)
            vp = [v for L in acc for v in L["vectors_per_pass"]]
            row["vectors_per_iteration_mean"] = sum(vp) / len(vp) if vp else None
            row["vectors_per_iteration_max"] = max(vp) if vp else None
            ctr = [c for L in acc for c in L["contraction"][1:] if c is not None]
            row["nk_contraction_median"] = float(np.median(ctr)) if ctr else None
        main = [s for s in row["steps"]]
        row["full_actions_per_step_mean"] = (sum(s["full_actions"] for s in main) / len(main)) if main else None
        row["tangents_per_step_mean"] = (sum(s["tangents"] for s in main) / len(main)) if main else None
        row["pc_applies_per_step_mean"] = (sum(s["pc_applies"] for s in main) / len(main)) if main else None
        say("%s M=%s: timed wall %.2f s = %.4f s per h_RK3 unit; NK iterations/step %s, vectors/iteration %s (max %s), "
            "E^-1 actions/step %s, tangents/step %s, sub-step fallbacks %d; peak GPU memory %s"
            % (a.case, M, wall, row["wall_per_h_unit_s"], row.get("nk_iterations_per_step_mean"),
               row.get("vectors_per_iteration_mean"), row.get("vectors_per_iteration_max"),
               row["full_actions_per_step_mean"], row["tangents_per_step_mean"], row["nsubfb"],
               row["gpu_memory_after_timed"].get("peak_bytes_in_use")))
        # 3. data
        split_tag = "__TEST_SPLIT_not_for_training" if spec["split"] == "test" else ""
        dfold = os.path.join(a.data, "%s%s" % (a.case, split_tag), "M%s" % M)
        say("%s M=%s: run 3/3 data recording -> %s%s" % (a.case, M, dfold, "  (TEST SPLIT: Taylor-Green is in the test "
                                                       "split; not for training unless Sanaa lifts it)"
                                                       if spec["split"] == "test" else ""))
        meta = {"case": a.case, "M": M, "M_effective": Meff, "dt": dt, "h_rk3": case.h, "dx": case.dx,
                "split": spec["split"], "campaign": camp, "departure": DEPARTURE, "nk_options": NK_OPTS,
                "L_policy": "one heat L per step at the predictor (residual, chord, preconditioner, Picard increments, "
                            "shadow Picard, u*)", "dtype": "float64"}
        rec = Recorder(dfold, meta)
        res3, sch3, steps3, wall3, _ = march_nk(case, M, record=rec)
        row["data"] = {"folder": dfold, "files": rec.files, "n_files": len(rec.files),
                       "pending_not_accepted": sorted(os.path.basename(p) for p in
                                                      glob.glob(os.path.join(dfold, "*.pending.npz"))),
                       "bytes": rec.bytes, "wall_s": wall3, "split": spec["split"],
                       "record_counts": getattr(sch3, "rec_cnt", {}),
                       "record_ledger": (sch3.led.totals_by_comp() or {}).get("record", {})}
        row["gpu_memory_after_data"] = gpu_peak()
        row["recording_inert_end_state_equal"] = bool(np.array_equal(np.asarray(res3["u"]), uT))
        row["recording_inert_counters_equal"] = dict(sch3.cnt.d) == dict(sch2.cnt.d)
        say("%s M=%s: data %d files, %.2f GB, wall %.1f s; recording inert: end state equal %s, counters equal %s"
            % (a.case, M, len(rec.files), rec.bytes / 1e9, wall3, row["recording_inert_end_state_equal"],
               row["recording_inert_counters_equal"]))
    except Exception as ex:                                 # noqa: BLE001
        row["status"] = "error:%s" % type(ex).__name__
        row["error"] = str(ex)[:2000]
        row["traceback"] = traceback.format_exc()[-6000:]
        say("%s M=%s: ERROR %s" % (a.case, M, row["error"][:400]))
    row["wall_total_s"] = time.perf_counter() - t0w
    p = cp if not str(row.get("status", "")).startswith("error") else cp.replace(".json", ".error.json")
    S5R.write_json_atomic(p, row)
    say("%s M=%s: written %s" % (a.case, M, p))
    return 0 if not str(row.get("status", "")).startswith("error") else 1


def run_rk3(a):
    os.makedirs(os.path.join(a.out, "json"), exist_ok=True)
    cp = os.path.join(a.out, "json", "rk3_%s.json" % a.case)
    if os.path.exists(cp):
        say("%s RK3: SKIP (finished)" % a.case)
        return 0
    row = {"case": a.case, "scheme": "rk3", "M": 1}
    try:
        case = S5R.Case(a.case)
        errs = {}

        def obs(tt, uu):
            c = (tt - case.t0) / case.h
            if abs(c - round(c)) < 1e-6 and int(round(c)) == int(case.spec["cend"]):
                errs[int(round(c))] = case.err(int(round(c)), uu)
        say("%s RK3 at h_RK3 (M = 1) over the same window: cold + 3 timed runs (the wall comparator)" % a.case)
        _, _, w0, _ = S5R.run_rk3(case, 1, obs=obs)
        walls = []
        for _ in range(3):
            _, _, w, info = S5R.run_rk3(case, 1)
            walls.append(w)
        wall = sorted(walls)[1]
        row.update(wall_cold_s=w0, walls_s=walls, wall_s=wall, wall_per_h_unit_s=wall / float(case.spec["cend"]),
                   err_T=errs, ledger=info.get("ledger"), status=info.get("status"))
        say("%s RK3: wall %.2f s = %.4f s per h_RK3 unit, error at T %s" % (a.case, wall, row["wall_per_h_unit_s"],
                                                                          errs))
    except Exception as ex:                                 # noqa: BLE001
        row["status"] = "error:%s" % type(ex).__name__
        row["error"] = str(ex)[:2000]
        row["traceback"] = traceback.format_exc()[-4000:]
        say("%s RK3: ERROR %s" % (a.case, row["error"][:300]))
        S5R.write_json_atomic(cp.replace(".json", ".error.json"), row)
        return 1
    S5R.write_json_atomic(cp, row)
    return 0


def table(a):
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, "json", "cell_*.json")))
            if not p.endswith(".error.json")]
    rk = {}
    for p in glob.glob(os.path.join(a.out, "json", "rk3_*.json")):
        d = json.load(open(p))
        rk[d["case"]] = d
    L = ["# Newton-Krylov pilot, steps 0-1 (%s)" % CAMPAIGN, "", DEPARTURE, "",
         "The three-step scheme under the 1-D data-lane rules with its inner iteration as chord Newton-Krylov (full "
         "Jacobian frozen at u_n, one heat L at the predictor, GCRO(10) with the kept space, inner tolerance 3e-3, "
         "heat-only preconditioner = E^-1 with 2 multigrid cycles per pole, stop E1 + guard 1e-3 + stall2g). dt = "
         "M h_RK3, error = scheme norm against the RK3 h/4 reference at T. Wall per h unit = timed wall / (T / "
         "h_RK3); RK3 = RK3 at h_RK3 on the same window. Actions = converged E^-1 actions (predictor, estimate, start "
         "and sub-steps); preconditioner applies are counted apart. Taylor-Green is in the TEST split.", "",
         "| case | M (eff) | acoustic CFL | status | sub-step fallbacks | NK iterations/step | vectors/iteration "
         "(mean, max) | median NK contraction | E^-1 actions/step | pc applies/step | tangents/step | error at T | "
         "wall/h (s) | RK3 wall/h (s) | ratio | peak GPU GB | data files, GB |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def g(x, f="%.3g"):
        try:
            return f % x
        except TypeError:
            return "-" if x is None else str(x)
    for r in rows:
        rkw = (rk.get(r["case"]) or {}).get("wall_per_h_unit_s")
        w = r.get("wall_per_h_unit_s")
        pk = (r.get("gpu_memory_after_timed") or {}).get("peak_bytes_in_use")
        d = r.get("data") or {}
        L.append("| %s | %s (%s) | %s | %s | %s | %s | %s, %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s, %s |" % (
            r["case"], r["M"], g(r.get("M_effective"), "%.4g"), g(r.get("acoustic_cfl_u0"), "%.2f"), r.get("status"),
            r.get("nsubfb"), g(r.get("nk_iterations_per_step_mean")), g(r.get("vectors_per_iteration_mean")),
            g(r.get("vectors_per_iteration_max")), g(r.get("nk_contraction_median")),
            g(r.get("full_actions_per_step_mean")), g(r.get("pc_applies_per_step_mean")),
            g(r.get("tangents_per_step_mean")), g(r.get("err_T")), g(w), g(rkw),
            g(w / rkw if (w and rkw) else None), g(pk / 1e9 if pk else None), d.get("n_files"),
            g((d.get("bytes") or 0) / 1e9)))
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    p = os.path.join(a.out, "md", "NK_PILOT_TABLE.md")
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def preflight():
    import e31ctx as ID
    if os.environ.get("NK_NO_REFS") != "1":
        ID.check_ref_files()
    from integrators.scheme import rhem3_nk, march3  # noqa: F401
    assert "jax" not in sys.modules, "a module imported jax at import time"
    say("preflight ok: E31 reference files sha-checked; rhem3_nk / march3 import jax-free; %s" % DEPARTURE)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("preflight")
    r = sp.add_parser("run")
    r.add_argument("--case", required=True, choices=sorted(CASES))
    r.add_argument("--M", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--campaign", default=None, help="campaign label in the row and every data file's meta (default %s)"
                   % CAMPAIGN)
    k = sp.add_parser("rk3")
    k.add_argument("--case", required=True, choices=sorted(CASES))
    k.add_argument("--out", required=True)
    t = sp.add_parser("table")
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "preflight":
        sys.exit(preflight())
    if a.cmd == "run":
        sys.exit(run_cell(a))
    if a.cmd == "rk3":
        sys.exit(run_rk3(a))
    sys.exit(table(a))


if __name__ == "__main__":
    main()
