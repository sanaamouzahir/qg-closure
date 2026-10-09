"""E14 (spec/SPEC.md): the solve, not the scheme, limits the step.  Track A (frozen-weight arms a-e) and Track B (is the
1e-6 target right?) on lockstep cells.  Imports jax only inside an entry -> Slurm GPU jobs only, NEVER the ORCD login
node (the laptop smoke harness e14_smoke_toy.py imports it on the laptop CPU).
    python e14_gpu.py --cells               cell ids in run order (no jax)
    python e14_gpu.py --remaining           unrecorded cells of E14_CELLS (or all) (no jax)
    python e14_gpu.py --entry CELL          run one cell (fresh process per cell; skipped if recorded; resumable)
Env: E14_SUB=smoke (2 steps, small tight cap, results/smoke); E14_CELLS=colon list (ids with __); E14_JOB_T0, E14_GUARD_S (default
18000 s): no step starts after the guard (the history is checkpointed after every step); E14_POOL (checkpoint root).

Base configuration of every arm (SPEC section 1) = E10 "step C" for the flow cases, as E12 arm a: e10_reuse.StepR with
reuse item 1 (GCRO(10), kept space within a step), e10_prec.install('l6c') (kappa' in the preconditioner, always on),
cfg = e8_paths.cfg(NEW, tau_in=3e-3) (caps 10 passes / 100 inner vectors, restart 10, tau_P 1e-3, tau_CG 1e-3), FD
slope and FD chord (e = 1e-7(1+|u|)/|v|), option-B weights, the user's ruled stop rule (S0Ruling, copied verbatim from
E12).  E8/E10/E9 code is imported READ-ONLY; their module output paths are redirected in memory (nothing written there).

This file writes its OWN pass loop (StepE14.phase) with the same pieces StepR.run uses for items = {1} (GCRO solve with
the kept space, Aparts = e8_formulas.A8 algebra, Step8.Geval = the true residual, ruled stop), because the arms need
(i) to switch the residual / chord product between phases, (ii) per-pass callbacks (Track B), (iii) passes past the
stop (Track B arm P).  Equality with StepR on the production arm is checked in the smoke (arm P's first ruled stop vs
StepR.run on the same history).
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
import types
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E14 = os.path.dirname(HERE)
EXP = os.path.dirname(E14)
E10_CODE = os.path.join(EXP, "E10_step_reuse", "code")
E8_CODE = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
E9H_CODE = os.path.join(EXP, "E9_sound_in_L", "code", "partH")
SUB = os.environ.get("E14_SUB", "")
RES = os.path.join(E14, "results", SUB) if SUB else os.path.join(E14, "results")
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
LOGS = os.path.join(E14, "logs")
POOL = os.environ.get("E14_POOL", "/orcd/pool/005/sanaamz/E14") + ("/" + SUB if SUB else "")
CKPT = os.path.join(POOL, "ckpt")

COST_L, COST_LK = 0.055, 0.012
TAU_IN = 3e-3                               # E10 step C, flow cases
PREC = "l6c"
CELLS = {"TGVr_64|x5": ("TGVr", 64, 5.0), "TGVr_64|x10": ("TGVr", 64, 10.0),
         "B2_64|x2": ("B2", 64, 2.0), "B2_64|x5": ("B2", 64, 5.0),
         "TGVr_128|x10": ("TGVr", 128, 10.0), "TGVr_128|x20": ("TGVr", 128, 20.0),
         # heaters (coordinator relay of the user's Track-B decision, 2026-10-07 ~18:30 EDT): Track B only
         "Q1a_128|x20": ("Q1a", 128, 20.0), "Q1a_128|x100": ("Q1a", 128, 100.0), "H1_128|x90": ("H1", 128, 90.0)}
HEATER_STATES = ("Q1a", "H1")
ORDER = ["TGVr_64|x5", "TGVr_64|x10", "B2_64|x2", "B2_64|x5", "Q1a_128|x20", "Q1a_128|x100", "TGVr_128|x10",
         "TGVr_128|x20", "H1_128|x90"]
SMOKE_CELLS = ["TGVr_64|x5", "Q1a_128|x20"]
# per kind: E10 step C (flow: items {1}, tau_in 3e-3; heaters: V1235 = items {1,2,3,5}, tau_in 3e-2).  The E14 pass
# loop evaluates the TRUE G every pass (Track B needs it), so on the heaters it runs items {1,3} (one FD product per
# vector, item 3) with item 2 (linear residual between true residuals) and item 5 (extrapolated pass-0 slope) OFF;
# the real V1235 StepR.run is run alongside on every heater step and its answer is compared (declared).
KIND_CONF = {"flow": {"items": (1,), "tau_in": 3e-3}, "heater": {"items": (1, 3), "tau_in": 3e-2,
                                                                  "stepR_items": (1, 2, 3, 5)}}
IS_SMOKE = SUB.startswith("smoke")
NSTEPS = 2 if IS_SMOKE else 10
TIGHT_REL, TIGHT_CAP, TIGHT_STALL = 1e-9, (15 if IS_SMOKE else 50), 8
SPREAD_STEPS = (1,) if IS_SMOKE else (1, 2)
RECAP_MAX, W_TOL = 3, 1e-8
ARMS = ("a", "b", "c", "d", "e")
ARM_DESC = {
    "P": "production step C (true G, FD chord at u_n, ruled stop), run past its stop to the 10-pass cap or 1e-9",
    "T": "tight true-G solve: same code, target 1e-9 |G0|, 50-pass cap, ends after 8 passes without a 10% gain",
    "a": "frozen-weight G, weights captured at u_n, chord = exact JVP of the frozen flux at u_n, ruled stop",
    "b": "as a, weights captured at the predictor u^P",
    "c": "a to its stop, then true-G chord passes (production FD chord) from there, ruled stop on the true |G|",
    "d": "a to its stop, then re-capture the weights at the iterate and solve again; until max|dW| <= 1e-8 or 3 re-captures",
    "e": "true N, slope with the weights frozen at the CURRENT iterate (captured at every residual), production FD chord",
}


def cells():
    if IS_SMOKE:
        return list(SMOKE_CELLS)
    sel = os.environ.get("E14_CELLS")                      # colon-separated, '|' written as '__' (sbatch --export safe)
    want = [x.replace("__", "|") for x in sel.split(":")] if sel else None
    return [c for c in ORDER if want is None or c in want]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress%s.log" % ("_" + SUB if SUB else "")), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


def epath(cid):
    return os.path.join(ENT, cid.replace("|", "__") + ".json")


def remaining():
    return sum(0 if os.path.exists(epath(c)) else 1 for c in cells())


def provenance():
    out = {}
    for d in (HERE, E10_CODE, E8_CODE, E9H_CODE):
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".json", ".slurm", ".sh")) and not f.startswith("."):
                out[os.path.relpath(os.path.join(d, f), EXP)] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


def guard_hit():
    t0 = float(os.environ.get("E14_JOB_T0", time.time()))
    return time.time() - t0 > float(os.environ.get("E14_GUARD_S", "18000"))


# ------------------------------------------------------------------------------------------------ stop rules
class S0Ruling:
    """VERBATIM copy of E12 e12_gpu.S0Ruling (user ruling 2026-10-07): floor = min |G_k| over the passes only (never
    |G0|), registered at the first stall (|G_k| >= 0.9 |G_{k-1}|).  Accept at |G| <= 1e-6 |G0|, or at |G| <= 10 floor
    when floor <= 1e-3 |G0|.  A floor > 1e-3 |G0| FAILS the step at that pass (kind 'FAIL_floor_gt_1e-3'); the pass cap
    without acceptance also fails.  E14 note: for a phase that starts from an earlier phase's iterate, hist is reset to
    [|G(start)|] so the floor is taken over THIS phase's passes only (g0 stays the step's |G0|)."""
    FLOOR_MAX = 1e-3

    def __init__(self, g0, rel=1e-6, fac=10.0):
        self.g0, self.rel, self.fac = float(g0), rel, fac
        self.hist = [float(g0)]
        self.floor = None
        self.stall_pass = None

    def update(self, g):
        prev = self.hist[-1]
        self.hist.append(float(g))
        if self.floor is None and math.isfinite(g) and math.isfinite(prev) and g >= 0.9 * prev:
            fin = [x for x in self.hist[1:] if math.isfinite(x)]
            self.floor = float(min(fin))
            self.stall_pass = len(self.hist) - 1
        ok_floor = self.floor is not None and self.floor <= self.FLOOR_MAX * self.g0
        thr = max(self.rel * self.g0, self.fac * self.floor if ok_floor else 0.0)
        if not math.isfinite(g):
            return False, None, thr
        if g <= self.rel * self.g0:
            return True, "S0_rel1e-6", thr
        if self.floor is not None:
            if ok_floor:
                if g <= self.fac * self.floor:
                    return True, "S0_floor_passes", thr
            else:
                return True, "FAIL_floor_gt_1e-3", thr
        return False, None, thr


ACCEPT_KINDS = ("S0_rel1e-6", "S0_floor_passes")


class TightRule:
    """Tight reference solve (SPEC 3): stop at |G| <= 1e-9 |G0|; 'unreachable' after TIGHT_STALL consecutive passes
    without the minimum |G| improving by 10 %.  Not a production rule."""

    def __init__(self, g0, rel=TIGHT_REL, stall=TIGHT_STALL):
        self.g0, self.rel, self.stall = float(g0), rel, int(stall)
        self.hist = [float(g0)]
        self.best = float(g0)
        self.since = 0
        self.floor, self.stall_pass = None, None

    def update(self, g):
        self.hist.append(float(g))
        thr = self.rel * self.g0
        if not math.isfinite(g):
            return False, None, thr
        if g <= thr:
            return True, "tight_1e-9", thr
        if g < 0.9 * self.best:
            self.best, self.since = g, 0
        else:
            self.since += 1
        if self.since >= self.stall:
            return True, "tight_unreachable_stall", thr
        return False, None, thr


# ================================================================================================ jax part
def _imports():
    global np, G, P, C, S6, S8, WK, FM, R, jax, jnp, f_, _n2, E, FP, EPS
    if E10_CODE not in sys.path:
        sys.path.insert(0, E10_CODE)
    if E9H_CODE not in sys.path:
        sys.path.append(E9H_CODE)                     # appended: E8/E10 modules keep precedence
    import e10_gpu as G
    G._jax_imports(redirect=False)                    # helper imports; E10 files never written (no G.write/log calls)
    P, C, S6, S8, WK, FM, R = G.P, G.C, G.S6, G.S8, G.WK, G.FM, G.R
    jax, jnp, f_, _n2, E = G.jax, G.jnp, G.f_, G._n2, G.E
    import numpy as np
    from e8_scheme import EPS
    for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES, "e8_redirect_histories")),
                 ("STEPS_DIR", os.path.join(RES, "e8_redirect_steps")), ("ATTEMPTS_DIR", os.path.join(RES, "attempts")),
                 ("CLAIMS_DIR", os.path.join(RES, "claims")), ("LOGS_DIR", LOGS),
                 ("PROGRESS_LOG", os.path.join(LOGS, "e8_redirect.log")), ("REPORT_DIR", os.path.join(E14, "report")),
                 ("STOP_FILE", os.path.join(RES, "STOP"))):
        setattr(P, k, v)                              # in-memory redirect: no E8 file is written
    assert jax.config.read("jax_enable_x64"), "float64 mandatory"
    import e10_prec
    arm = e10_prec.install(PREC)
    assert tuple(arm) == ("6c", "richardson", None), arm
    import e9_frozen_primal_v2 as FP_
    FP = FP_


def py(x):
    return WK._py(x)


def now():
    return time.perf_counter()


def wstats(Wa, Wb):
    """Weight change between two captures: max |dW|, RMS dW, fraction of entries with |dW| > 1e-3."""
    mx, ss, n, nbig = 0.0, 0.0, 0, 0
    for a, b in zip(Wa, Wb):
        d = jnp.abs(a - b)
        mx = max(mx, float(jnp.max(d)))
        ss += float(jnp.sum(d * d))
        n += int(d.size)
        nbig += int(jnp.sum(d > 1e-3))
    return {"max_abs": mx, "rms": math.sqrt(ss / max(n, 1)), "frac_gt_1e-3": nbig / max(n, 1)}


def make_step_class():
    class StepE14(R.StepR):
        """One step of one arm.  mode: 'true' (production f, FD chord at u_n), 'frozen' (f_W with weights self.W, chord
        = exact JVP of f_W at u_n), 'slopeW' (true N; slope with weights captured at the current iterate; production FD
        chord).  Counted evaluations: n_f (true f), n_fW, n_jvp, n_cap; diagnostics use ops._f / Ld (never counted)."""

        def __init__(self, cx, hist, dt, c, fp):
            super().__init__(cx, hist, dt, c, {"items": ITEMS["cur"], "rec": None, "diag_true": False})
            self.fp = fp
            self.mode = "true"
            self.W = None
            self.n_fW = self.n_jvp = self.n_cap = 0
            self.t_diag = 0.0
            self.t0 = None

        # ---------------- counted evaluations
        def f(self, u):
            if self.mode == "frozen":
                self.n_fW += 1
                return self.fp["fwn"](u, self.W)
            self.nf += 1
            return self.ops._f(u)

        def capture(self, u):
            self.n_cap += 1
            return self.fp["capture"](u)

        def jfd(self, v, cat, diag=False):
            if self.mode == "frozen" and not diag:
                self.n_jvp += 1
                return self.fp["jvp"](self.un, v, self.W)
            return R.StepR.jfd(self, v, cat, diag)

        def res(self, u, F):
            if self.mode == "slopeW":
                fu, Wu = self.capture(u)
                nfu = f_(_n2(fu))
                e = S8.EPS_C * (1.0 + f_(_n2(u))) / nfu if nfu > 0 else 0.0
                if e > 0:
                    self.n_fW += 1
                    Jfu = (self.fp["fwn"](u + e * fu, Wu) - fu) / e
                else:
                    Jfu = jnp.zeros_like(fu)
                N, Nd = FM.NNd(self.L, u, fu, Jfu)
                lhs = FM.Lhs8(self.L, self.dt, u, N, Nd)
                return F - lhs, {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e, "mode": "slopeW"}
            G_, Gd = self.Geval(u, F)
            Gd["mode"] = self.mode
            return G_, Gd

        # ---------------- bookkeeping
        def counts(self):
            mh = getattr(self, "mh", None)
            nLx = int(getattr(mh, "n_Lx", 0)) if mh is not None else 0
            return {"n_f": self.nf, "n_fW": self.n_fW, "n_jvp": self.n_jvp, "n_cap": self.n_cap,
                    "n_L": int(self.L.n) + nLx, "n_L_exact_prec": nLx,
                    "n_Lk": S8.lk_count(mh, self.pinfo) if mh is not None else 0, "n_A": self.nA, "n_Minv": self.nM}

        def wall(self):
            return now() - self.t0 - self.t_diag

        def diag(self, fn):
            t1 = now()
            out = fn()
            S8._sync_tree(out)
            self.t_diag += now() - t1
            return out

        # ---------------- setup (counted): history N, predictor, F, preconditioner
        def setup(self):
            self.t0 = now()
            c, h, dt, ops, L = self.c, self.h, self.dt, self.ops, self.L
            un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
            self.Nn, self.Nn1 = S8._sync_tree((fn - L(un), fn1 - L(un1)))
            self.uP, self.pinfo, _ = S8.pred_exactL_pc(ops, un, un1, self.Nn, self.Nn1, dt, float(c.get("tau_P", 1e-3)),
                                                       float(c.get("tau_cg_pred", 1e-3)))
            self.F = S8._sync_tree(FM.F8(L, dt, un, self.Nn, self.Nn1))
            self.mh = R.MHeat(ops, un, dt, float(c.get("tau_cg", 1e-3)))
            S6.sync((self.mh.dS, self.mh.er.D, self.mh.er.kf))
            self.nrmF = self.norm(self.F)

        # ---------------- chord passes
        def phase(self, u, G_, Gd, rule, cap, name, cb=None, stop_on_rule=True, extra_stop=None, keep_best=False):
            nrm, mh = self.norm, self.mh
            w = nrm.w
            c = self.c
            vec_bytes = int(np.prod(self.un.shape)) * 8
            cap_pairs = max(10, min(200, int(self.cap_bytes // (2 * vec_bytes))))
            kept = R.Kept(track=False)

            def As(zs):
                self.nA += 1
                Av, _h1, _h2 = self.Aparts(zs / w)
                return Av * w, None, None

            def Ms(vs):
                self.nM += 1
                return mh.apply(vs / w) * w
            solver = R.GCRO(As, Ms, int(c.get("restart", 10)), float(c.get("tau_in", TAU_IN)),
                            int(c.get("inner_cap", 100)), cap_pairs)
            passes, first, status = [], None, "cap_hit"
            u_first = None
            best = (nrm(G_), u, Gd, 0) if keep_best else None
            for k in range(int(cap)):
                t1 = now()
                dS, _rS, _a, _b, srec = solver.solve(G_ * w, kept)
                d = S6.sync(dS / w)
                u1 = u + d
                G1, Gd1 = self.res(u1, self.F)
                g1 = nrm(G1)
                st, kind, thr = rule.update(g1)
                fin = bool(S6._isfin(u1)) and math.isfinite(g1) and srec["status"] != "nonfinite"
                p = {"k": k + 1, "new_vectors": srec["new"], "inner_status": srec["status"],
                     "inner_cap_hit": bool(srec["status"] == "inner_cap"), "inner_final_rel": srec["final_rel"],
                     "G": g1, "G_over_G0": g1 / rule.g0 if rule.g0 > 0 else None, "d": nrm(d) if fin else None,
                     "thr": thr, "fired": kind if st else None, "pass_wall_s": now() - t1}
                p["cum"] = dict(self.counts(), wall_s=self.wall())
                if st and first is None:
                    first = {"pass": k + 1, "kind": kind}
                    u_first = u1
                if keep_best and fin and g1 < best[0]:
                    best = (g1, u1, Gd1, k + 1)
                if cb is not None and fin:
                    t2 = now()
                    p.update(cb(k + 1, u1, Gd1, d))
                    self.t_diag += now() - t2
                passes.append(p)
                u, G_, Gd = u1, G1, Gd1
                if not fin:
                    status = "nonfinite"
                    break
                if stop_on_rule and st:
                    status = "accepted" if kind in ACCEPT_KINDS else ("tight_done" if kind.startswith("tight") else
                                                                      "failed")
                    break
                if extra_stop is not None and extra_stop(rule, g1):
                    status = "extra_stop"
                    break
            del kept, solver
            rec = {"name": name, "status": status, "n_passes": len(passes), "passes": passes, "first_fire": first,
                   "floor_over_G0": (rule.floor / rule.g0) if rule.floor is not None and rule.g0 > 0 else None,
                   "stall_pass": rule.stall_pass, "kind": first["kind"] if first else None}
            if keep_best:
                rec["best_pass"], rec["best_G_over_G0"] = best[3], best[0] / rule.g0
            return u, G_, Gd, rec, u_first, best

        # ---------------- arms
        def run_arm(self, arm, cap=None, cb=None, u_tight=None):
            """Returns dict(u=answer or None, fu=f(answer) true or None, rec=...).  Timed: setup + phases + captures;
            diagnostics (callbacks, true-G at the answer) are excluded from the wall."""
            capn = int(cap or self.c.get("outer_cap", 10))
            self.setup()
            nrm, F, uP = self.norm, self.F, self.uP
            out = {"arm": arm, "phases": []}
            if arm in ("P", "T"):
                self.mode = "true"
                G0, Gd0 = self.res(uP, F)
                g0 = nrm(G0)
                out["G0"] = g0
                if arm == "P":
                    rule = S0Ruling(g0)
                    u, G_, Gd, rec, u_first, _ = self.phase(uP, G0, Gd0, rule, capn, "P", cb=cb, stop_on_rule=False,
                                                            extra_stop=lambda r, g: g <= TIGHT_REL * r.g0)
                    out["phases"].append(rec)
                    ff = rec["first_fire"]
                    acc = ff is not None and ff["kind"] in ACCEPT_KINDS
                    out["stop"] = ff["kind"] if ff else "cap_hit"
                    out["accepted"] = acc
                    out["stop_pass"] = ff["pass"] if ff else None
                    out["u"] = u_first if acc else None
                    out["u_last"] = u
                    out["cost_at_stop"] = rec["passes"][ff["pass"] - 1]["cum"] if ff else (
                        rec["passes"][-1]["cum"] if rec["passes"] else None)
                    out["cost_all_passes"] = rec["passes"][-1]["cum"] if rec["passes"] else None
                else:
                    rule = TightRule(g0)
                    u, G_, Gd, rec, _, best = self.phase(uP, G0, Gd0, rule, int(cap or TIGHT_CAP), "T", cb=cb,
                                                         stop_on_rule=True, keep_best=True)
                    out["phases"].append(rec)
                    out["stop"] = rec["kind"] or "cap_hit"
                    out["reached_1e-9"] = rec["kind"] == "tight_1e-9"
                    out["u"], out["Gd"], out["best_pass"] = best[1], best[2], best[3]
                    out["fu"] = best[2]["fu"]
                    out["G_final_true_over_G0"] = best[0] / g0
                out["cost"] = dict(self.counts(), wall_s=self.wall())
                return out
            # ---- frozen-weight arms
            if arm in ("a", "b", "c", "d"):
                cap_pt = uP if arm == "b" else self.un
                _fcap, self.W = self.capture(cap_pt)
                self.mode = "frozen"
                G0, Gd0 = self.res(uP, F)
                g0 = nrm(G0)
                out["G0_phase1"] = g0
                rule = S0Ruling(g0)
                u, G_, Gd, rec, _, _ = self.phase(uP, G0, Gd0, rule, capn, "frozen W(%s)" % ("u^P" if arm == "b"
                                                                                               else "u_n"))
                out["phases"].append(rec)
                if arm == "c" and bool(S6._isfin(u)):
                    self.mode = "true"
                    Gt0, _ = self.res(uP, F)                          # counted: the true |G0| defines the target
                    gt0 = nrm(Gt0)
                    Gt, Gdt = self.res(u, F)
                    gt = nrm(Gt)
                    rule2 = S0Ruling(gt0)
                    rule2.hist = [gt]
                    if gt <= rule2.rel * gt0:
                        rec2 = {"name": "true-G chord", "status": "accepted", "n_passes": 0, "passes": [],
                                "kind": "S0_rel1e-6_at_start", "first_fire": None, "floor_over_G0": None,
                                "stall_pass": None}
                    else:
                        u, G_, Gd, rec2, _, _ = self.phase(u, Gt, Gdt, rule2, capn, "true-G chord")
                    rec2["G_true_start_over_G0"] = gt / gt0
                    out["phases"].append(rec2)
                    G_, Gd = (Gt, Gdt) if rec2["n_passes"] == 0 else (G_, Gd)
                if arm == "d" and bool(S6._isfin(u)):
                    Wold = self.W
                    out["recaptures"] = []
                    for r in range(RECAP_MAX):
                        _fc, Wnew = self.capture(u)
                        ws = wstats(Wold, Wnew)
                        self.W = Wnew
                        if ws["max_abs"] <= W_TOL:
                            out["recaptures"].append({"r": r + 1, "dW": ws, "solved": False, "why": "weights settled"})
                            break
                        Gr, Gdr = self.res(u, F)
                        gr = nrm(Gr)
                        rule_r = S0Ruling(g0)
                        rule_r.hist = [gr]
                        if gr <= rule_r.rel * g0:
                            rr = {"name": "recapture %d" % (r + 1), "status": "accepted", "n_passes": 0, "passes": [],
                                  "kind": "S0_rel1e-6_at_start", "first_fire": None, "floor_over_G0": None,
                                  "stall_pass": None}
                            G_, Gd = Gr, Gdr
                        else:
                            u_new, G_, Gd, rr, _, _ = self.phase(u, Gr, Gdr, rule_r, capn, "recapture %d" % (r + 1))
                            out["recaptures"].append({"r": r + 1, "dW": ws, "solved": True,
                                                      "du": nrm(u_new - u) if bool(S6._isfin(u_new)) else None})
                            u = u_new
                        rr["G_start_over_G0"] = gr / g0
                        out["phases"].append(rr)
                        Wold = Wnew
                        if not bool(S6._isfin(u)):
                            break
            elif arm == "e":
                self.mode = "slopeW"
                G0, Gd0 = self.res(uP, F)
                g0 = nrm(G0)
                out["G0_phase1"] = g0
                rule = S0Ruling(g0)
                u, G_, Gd, rec, _, _ = self.phase(uP, G0, Gd0, rule, capn, "slope weights at the iterate")
                out["phases"].append(rec)
            else:
                raise ValueError(arm)
            fin = bool(S6._isfin(u))
            # f(u_{n+1}) TRUE for the next step's history (counted, timed) unless the last residual already gave it
            if fin and not (Gd.get("mode") in ("true", "slopeW") and Gd.get("fu") is not None and G_ is not None):
                self.mode = "true"
                S6.sync(self.f(u))
                out["extra_f_for_history"] = 1
            last = out["phases"][-1]
            first = out["phases"][0]
            out["stop"] = last.get("kind") or last["status"]
            out["accepted"] = bool(fin and all(ph["status"] == "accepted" for ph in out["phases"]))
            if arm == "c":
                out["accepted"] = bool(fin and last["status"] == "accepted")
                out["phase1_status"] = first["status"]
            if arm == "d":
                out["accepted"] = bool(fin and last["status"] == "accepted")
            out["cost"] = dict(self.counts(), wall_s=self.wall())
            out["u"] = u if fin else None
            return out

        def true_G_over_G0(self, u):
            """Diagnostic (uncounted): true |G(u)| / true |G(u^P)| with this step's F and L."""
            def fn():
                Ga, _ = self.geval_diag(u, self.F)
                Gp, _ = self.geval_diag(self.uP, self.F)
                return self.norm(Ga) / self.norm(Gp)
            t1 = now()
            v = fn()
            self.t_diag += now() - t1
            return v
    return StepE14


# ------------------------------------------------------------------------------------------------ cell driver
def timings(cx, fp, un, W):
    v = E.random_unit(un.shape, 991)
    out = {}
    for nm, fn in (("fwn", lambda: fp["fwn"](un, W)), ("jvp_frozen", lambda: fp["jvp"](un, v, W)),
                   ("capture", lambda: fp["capture"](un)), ("f_production", lambda: cx.ops._f(un))):
        r, _ = E.time_callable(fn, ntimed=10)
        out["t_%s_over_tf" % nm] = (r["mean_ms"] / cx.t_f) if r.get("mean_ms") else None
    out["t_f_ms"] = cx.t_f
    return out


def fcount(cn, rat):
    return (cn["n_f"] + rat["fwn"] * cn["n_fW"] + rat["jvp"] * cn["n_jvp"] + rat["cap"] * cn["n_cap"]
            + COST_L * cn["n_L"] + COST_LK * cn["n_Lk"])


def ck_paths(cid):
    d = os.path.join(CKPT, cid.replace("|", "__"))
    return d, os.path.join(d, "hist.npz"), os.path.join(d, "meta.json")


def ck_save(cid, hist, k_next):
    d, pa, pm = ck_paths(cid)
    os.makedirs(d, exist_ok=True)
    arr = {k: np.asarray(v) for k, v in hist.items()}
    for k, a in arr.items():
        assert a.dtype == np.float64, (k, a.dtype)
    np.savez(os.path.join(d, "hist.tmp.npz"), **arr)
    os.replace(os.path.join(d, "hist.tmp.npz"), pa)
    tmp = pm + ".tmp"
    json.dump({"k_next": k_next, "saved_utc": _now(), "job": os.environ.get("SLURM_JOB_ID")}, open(tmp, "w"))
    os.replace(tmp, pm)


def ck_load(cid):
    d, pa, pm = ck_paths(cid)
    if not os.path.exists(pm):
        return None, None
    z = np.load(pa)
    hist = {k: jnp.asarray(z[k]) for k in z.files}
    for v in hist.values():
        assert v.dtype == jnp.float64
    return hist, json.load(open(pm))


def write_step(cid, k, rec):
    d = os.path.join(STEPS, cid.replace("|", "__"))
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "step_%03d.json" % k)
    with open(p + ".tmp", "w") as fh:
        json.dump(py(rec), fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def strip(o):
    """Arm output without device arrays."""
    return {k: v for k, v in o.items() if k not in ("u", "fu", "Gd", "u_last")}


ITEMS = {"cur": (1,)}


def lockstep(cx, fp, cid, M, nsteps, StepE14, rat, tag_extra=None, kind="flow"):
    kc = KIND_CONF[kind]
    ITEMS["cur"] = kc["items"]
    heater = kind == "heater"
    q_hist = None
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    cfg = P.cfg(P.NEW, tau_in=kc["tau_in"])
    hist, meta = ck_load(cid)
    k0 = 1
    if hist is None:
        hist = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
    else:
        k0 = int(meta["k_next"])
        log("%s resumed at step %d" % (cid, k0))
    # warm-up (compilation), discarded: production P (1 pass), frozen a (1 pass), slope e (1 pass), refs
    t1 = now()
    for arm in (("P",) if heater else ("P", "a", "e")):
        StepE14(cx, hist, dt, cfg, fp).run_arm(arm, cap=1)
        gc.collect()
    S6.sync(cx.march_rk3(hist["un"], 1, hs / 2))
    warm = now() - t1
    for k in range(k0, nsteps + 1):
        if guard_hit():
            log("%s guard hit before step %d (history checkpointed)" % (cid, k))
            return None
        ts = now()
        un = hist["un"]
        nrm = S6.Norm(un)
        uref1 = cx.march_rk3(un, ns, hs)
        uref2 = cx.march_rk3(un, 2 * ns, hs / 2)
        rk3_self = nrm(uref1 - uref2) * 8.0 / 7.0
        rec = {"step": k, "M": M, "dt": dt, "rk3_self_err_est": rk3_self, "arms": {}}
        # ---- tight solve(s)
        stT = StepE14(cx, hist, dt, cfg, fp)
        T = stT.run_arm("T")
        u_t = T["u"]
        if not bool(S6._isfin(u_t)):
            rec["arms"]["T"] = strip(T)
            rec["status"] = "tight_nonfinite"
            write_step(cid, k, rec)
            log("%s step %d: tight solve non-finite, cell ends" % (cid, k))
            return {"status": "tight_nonfinite", "last_step": k, "warmup_s": warm}
        err_t = nrm(u_t - uref2)
        T["one_step_err"] = err_t
        T["cost_fcount"] = fcount(T["cost"], rat)
        Gd_t = T["Gd"]
        rec["arms"]["T"] = strip(T)
        if k in SPREAD_STEPS:
            T2 = StepE14(cx, hist, dt, cfg, fp).run_arm("T")
            sp = nrm(T2["u"] - u_t) if bool(S6._isfin(T2["u"])) else None
            rec["tight_repeat"] = {"stop": T2["stop"], "best_pass": T2["best_pass"],
                                   "G_final_true_over_G0": T2["G_final_true_over_G0"], "diff": sp,
                                   "diff_over_one_step_err": sp / err_t if (sp is not None and err_t > 0) else None}
            del T2
            gc.collect()
        # ---- e_est ingredients (diagnostic L, never counted)
        Ld = stT.Ld
        if hist.get("un2") is not None:
            Nn2, Ndn = hist["fn2"] - Ld(hist["un2"]), None
        else:
            Nn2, Ndn = None, hist["Jfn"] - Ld(hist["fn"])
        Nn_d, Nn1_d = hist["fn"] - Ld(un), hist["fn1"] - Ld(hist["un1"])

        def eest(Gd):
            vec, kind = FM.eest2_vec(dt, Gd["N"], Gd["Nd"], Nn_d, Nn1_d, Nn2=Nn2, Ndn=Ndn)
            return nrm(vec), kind
        e_t, ekind = eest(Gd_t)
        rec["e_est_tight"], rec["e_est_kind"] = e_t, ekind
        # ---- Track B: production arm P past its stop
        stP = StepE14(cx, hist, dt, cfg, fp)

        def cbP(kk, u, Gd, d):
            ee, _ = eest(Gd)
            fl = 10.0 * EPS * (stP.nrmF + nrm(Gd["lhs"]))
            if Gd.get("e"):
                fl += (dt ** 2 / 8.0) * 2.0 * EPS * nrm(Gd["fu"]) / Gd["e"]
            return {"s": nrm(u - u_t), "e_est": ee, "S2_floor": fl, "S2_thr_as_coded": max(0.1 * ee, fl)}
        Pp = stP.run_arm("P", cb=cbP)
        Pp["G0_true"] = Pp["G0"]
        if Pp["u"] is not None:
            Pp["one_step_err"] = nrm(Pp["u"] - uref2)
            Pp["diff_tight"] = nrm(Pp["u"] - u_t)
            Pp["answer_ratio"] = Pp["diff_tight"] / err_t
            Pp["answer_pass"] = bool(Pp["answer_ratio"] <= 0.1)
        Pp["one_step_err_last"] = nrm(Pp["u_last"] - uref2) if bool(S6._isfin(Pp["u_last"])) else None
        Pp["cost_fcount_at_stop"] = fcount(Pp["cost_at_stop"], rat) if Pp["cost_at_stop"] else None
        for p in Pp["phases"][0]["passes"]:
            p["fcount_cum"] = fcount(p["cum"], rat)
        u_prod = Pp["u"]
        rec["arms"]["P"] = strip(Pp)
        del stP
        gc.collect()
        if IS_SMOKE and k == 1:
            # equality check: StepR.run (items {1}, 6c, ruled rule swapped in as E12 does) vs this file's arm P
            shim = types.SimpleNamespace(**{n: getattr(S8, n) for n in dir(S8) if not n.startswith("__")})
            shim.S0Rule = S0Ruling
            saved = R.S8
            R.S8 = shim
            try:
                uR, _fR, _qR, iR, _mR = R.StepR(cx, hist, dt, cfg, {"items": (1,), "diag_true": False}).run({})
            finally:
                R.S8 = saved
            rec["stepR_check"] = {"stepR_stop": iR["stop_fired"], "stepR_passes": iR["m_outer"],
                                  "stepR_new_vectors": iR["new_vectors_per_pass"], "P_stop": Pp["stop"],
                                  "P_stop_pass": Pp["stop_pass"],
                                  "P_new_vectors": [p["new_vectors"] for p in Pp["phases"][0]["passes"]],
                                  "diff_over_err": (nrm(uR - u_prod) / err_t) if (u_prod is not None and
                                                                                   bool(S6._isfin(uR))) else None}
            log("%s stepR check %s" % (cid, json.dumps(py(rec["stepR_check"]))))
            del uR
        # ---- Track A arms
        if heater:
            # the real heater step C (V1235: items 1+2+3+5, 6c, tau_in 3e-2) with the ruled rule swapped in (as E12)
            if q_hist is None:
                q_hist = [hist["Jfn"]] if "Jfn" in hist else []
            shim = types.SimpleNamespace(**{n: getattr(S8, n) for n in dir(S8) if not n.startswith("__")})
            shim.S0Rule = S0Ruling
            saved = R.S8
            R.S8 = shim
            try:
                t1 = now()
                stR = R.StepR(cx, hist, dt, cfg, {"items": kc["stepR_items"], "diag_true": False})
                uR, _fR, _qR, iR, _mR = stR.run({"q": [np.asarray(x) for x in q_hist[-2:]]} if q_hist else {})
                S6.sync(uR)
                wR = now() - t1
            finally:
                R.S8 = saved
            finR = bool(S6._isfin(uR))
            nLR = int(iR["n_L"])
            rec["arms"]["stepC_V1235"] = {
                "stop": iR["stop_fired"], "passes": iR["m_outer"], "accepted": iR["stop_fired"] in ACCEPT_KINDS,
                "new_vectors_per_pass": iR["new_vectors_per_pass"], "G_final_over_G0": iR.get("G_final_over_G0"),
                "n_true_G": iR.get("n_true_G"), "item5_applied": iR.get("item5_applied"),
                "cost": {"n_f": iR["n_f"], "n_L": nLR, "n_Lk": int(iR["n_Lk"]), "wall_s": wR},
                "cost_fcount_without_6c_L": iR["n_f"] + COST_L * nLR + COST_LK * int(iR["n_Lk"]),
                "one_step_err": nrm(uR - uref2) if finR else None,
                "answer_ratio": (nrm(uR - u_t) / err_t) if finR and err_t > 0 else None}
            rec["arms"]["stepC_V1235"]["answer_pass"] = bool(
                rec["arms"]["stepC_V1235"]["answer_ratio"] is not None and rec["arms"]["stepC_V1235"]["answer_ratio"] <= 0.1)
            del uR, stR
            q_hist.append(T["Gd"]["Jfu"])
            q_hist = q_hist[-2:]
        reps = ("a", "a2") if (k == 1 and not heater) else ()
        for arm in (() if heater else ARMS) + reps:
            st = StepE14(cx, hist, dt, cfg, fp)
            o = st.run_arm(arm[0])
            u = o["u"]
            if u is not None:
                o["G_true_final_over_G0"] = st.true_G_over_G0(u)
                o["one_step_err"] = nrm(u - uref2)
                o["diff_tight"] = nrm(u - u_t)
                o["answer_ratio"] = o["diff_tight"] / err_t if err_t > 0 else None
                o["answer_pass"] = bool(o["answer_ratio"] is not None and o["answer_ratio"] <= 0.1)
                o["diff_prod"] = nrm(u - u_prod) if u_prod is not None else None
                o["diff_uP"] = nrm(u - st.uP)
            o["cost_fcount"] = fcount(o["cost"], rat)
            o["t_diag_s"] = st.t_diag
            if arm == "a2":
                ua = rec["arms"]["a"].get("_u")
                o["repeat_diff_over_err"] = (nrm(u - ua) / err_t) if (u is not None and ua is not None) else None
            o["_u"] = u
            rec["arms"][arm] = o
            del st
            gc.collect()
        for a_ in rec["arms"].values():
            a_.pop("_u", None)
            a_.pop("u", None)
        rec["arms"] = {k_: strip(v) for k_, v in rec["arms"].items()}
        rec["step_wall_s"] = now() - ts
        write_step(cid, k, rec)
        A = rec["arms"]
        log("%s step %d: T %s best %d G %.1e err %.2e | P %s pass %s ratio %s | %s" % (
            cid, k, T["stop"], T["best_pass"], T["G_final_true_over_G0"], err_t, A["P"]["stop"], A["P"]["stop_pass"],
            A["P"].get("answer_ratio"), " ".join("%s:%s/%s" % (a, A[a]["stop"], ("%.2g" % A[a]["answer_ratio"])
                                                              if A[a].get("answer_ratio") is not None else "-")
                                                for a in ARMS if a in A)))
        fu_t = T["fu"]
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u_t, "fn": fu_t}
        if not IS_SMOKE or os.environ.get("E14_POOL"):
            ck_save(cid, hist, k + 1)
        del T, Pp, uref1, uref2, u_t, Gd_t
        gc.collect()
    return {"status": "ok", "warmup_s": warm}


def run_cell(cid):
    if os.path.exists(epath(cid)):
        return
    _imports()
    st_, grid, M = CELLS[cid]
    kind = "heater" if st_ in HEATER_STATES else "flow"
    log("start %s" % cid)
    t0 = time.perf_counter()

    def body():
        cx = WK.Ctx(st_, grid)
        fp = FP.make_frozen_primal(cx)
        sc0 = fp["self_check"]
        log("%s frozen-primal self-check %s" % (cid, json.dumps(sc0)))
        if not (sc0["capture_equals_production_f_rel"] <= 1e-10 and sc0["fwn_at_capture_point_rel"] <= 1e-10):
            return {"status": "error:self_check", "self_check": sc0}
        _, Wn = fp["capture"](cx.S.u)
        tm = timings(cx, fp, cx.S.u, Wn)
        rat = {"fwn": tm["t_fwn_over_tf"], "jvp": tm["t_jvp_frozen_over_tf"], "cap": tm["t_capture_over_tf"]}
        StepE14 = make_step_class()
        out = lockstep(cx, fp, cid, M, NSTEPS, StepE14, rat, kind=kind)
        if out is None:
            return None
        out.update({"cell": cid, "M": M, "dt": M * cx.S.h_rk3, "h_rk3": cx.S.h_rk3, "nsteps": NSTEPS,
                    "self_check": sc0, "timings": tm, "ratios": rat, "unit": cx.unit, "t_f_ms": cx.t_f,
                    "arm_desc": ARM_DESC, "tight": {"rel": TIGHT_REL, "cap": TIGHT_CAP, "stall": TIGHT_STALL},
                    "kind": kind, "kind_conf": KIND_CONF[kind], "prec": PREC, "wall_s": time.perf_counter() - t0})
        return out
    try:
        row = body()
    except Exception as ex:
        row = {"status": "error", "error": repr(ex), "trace": traceback.format_exc()}
    if row is None:
        log("%s checkpointed at the guard (no entry written)" % cid)
        return
    os.makedirs(ENT, exist_ok=True)
    rec = {"entry_id": cid, "row": py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": _now(),
           "code_sha256": provenance()}
    p = epath(cid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (cid, row.get("status")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--remaining", action="store_true")
    a = ap.parse_args()
    if a.cells:
        print(" ".join(c.replace("|", "__") for c in cells()))
        return
    if a.remaining:
        print(remaining())
        return
    run_cell(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
