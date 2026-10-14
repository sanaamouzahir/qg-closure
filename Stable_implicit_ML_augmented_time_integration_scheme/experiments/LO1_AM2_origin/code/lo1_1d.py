"""L-O1 1D driver: converged solve, oracle start, pe_pfloor base, M = 2, 5, 10, 20, on the 1D heated-wave library.

States (the E28 1D library as L-A5 uses it, la_lib1d.build, imported read-only): wave_rest_h30 (heated wave at rest,
heat ratio 30), wave_m03_h30 (heated Mach-0.3 wave, ratio 30), wave_rest_r5 and wave_m03_r5 (the same waves with
|x_k|/|B_k| = 5 at CFL 2, the 128^3 stiffness ratio).  1D periodic N = 128, kappa = kap0 T^3, linear-weight f
(euler1dh.f_full with linear5_left = e28_precond.f_lin).

Base step (E31 lane P / E35 M9 harness, imported read-only): p_hermite_1d.StepSet = E27 Step27 (E18 StepA: exact heat L
at u_n, kappa' 6c heat preconditioner, frozen FD chord, FD slope eps 1e-7, exact-L predictor, FGMRES(10)) with the
pe_pfloor weights in the unmultiplied dense form  u - dt W1 N(u) - dt^2 Wd Ndot(u) = R u_n + dt Wn N_n + dt Wm N_{n-1},
R = E^-1 P, W = E^-1 (E W) (dense solves), right preconditioner M^-1 E(X); tau_in = the library state's production
value (3e-2 at rest, 3e-3 flowing).
Converged-solve rule (E31 ruling 8): accept when the pass update |d_k| <= 1e-12 (scheme norm) or it stalled
(|d_k| <= 1e-9 and |d_k| >= 0.5 |d_{k-1}|); every other clause is logged only (clause_base); pass cap 50.  The decision is
e31_run.make_dconv_rule's own code (lo1_common.dconv_class), fed with StepA's pass update norms.
Oracle start: u_{-1} = u(t_dev), u_0 = u(t_dev + dt) from the reference (zero start error) -> n - 1 scheme steps.
Developed start (E27 O2-10 convention): the reference integrator marches U0 for T_DEV = 100 h_RK3 with the BASE kappa and
the base f; every arm and every kappa factor starts from this same state (one change per arm).
Window T_W = 160 h_RK3 (common end time; h_RK3 of the base kappa for every kappa factor: same M = same dt).
Reference: classical RK4 (a2_ladder.rk4_to, the same f as the arm) at h_RK3/32; self-error vs h_RK3/16 at the end.
Error: |(u - u_ref) w|, w = production norm weights of u(t_dev) (c4_step.Norm): population = all 128 cells x 3 fields.
One-step error from exact history: u(ts - dt), u(ts) (reference) -> one step (step-1 form, Ndot_n by one FD product)
to ts + dt, ts = t_dev + 20 h_RK3, error vs u_ref(ts + dt).

Arms (one change each; everything else identical):
  base    pe_pfloor (above)                                    kappa factor 0.3 / 1 / 3 = arm (b)
  phi     exact phi weights, dense: R = e^X, W = int_0^1 e^{X(1-s)} l(s) ds (e27_step1d.exact_weight_mats: augmented
          expm, block form), same form / preconditioner / rule                      [arm (a)]
  smooth  base with the smooth-dissipation HLLC (lo1_kink: |lambda| -> sqrt(lambda^2 + delta^2), delta = 1e-3 c), in
          the step, the reference and the one-step cell                              [arm (c) control]
Kink instrument (arm (c), on every cell, free): per step, faces with HLLC-branch / S*-sign change and with an upwind
eigenvalue sign change between u_n and u_{n+1} (lo1_kink).
Usage: python lo1_1d.py <state> <arm> <kfac> [--Ms 2,5,10,20]  -> results/1d/<state>__<arm>__k<kfac>.json (resumable per M)
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lo1_common as C  # noqa: E402

sys.path.insert(0, os.path.join(C.EXP, "E31_lock_scheme", "code"))
sys.path.insert(0, os.path.join(C.EXP, "LA_acoustic_diagnostics", "code"))
import p_hermite_1d as H1  # noqa: E402  (read-only: StepSet, a2_ladder, StepA, euler1dh)
import la_lib1d as LL  # noqa: E402  (read-only: the 1D heated-wave library)
import lo1_kink as KK  # noqa: E402

A2, S27, SA, SE, EH = H1.A2, H1.S27, H1.SA, H1.SE, H1.EH
STATES = ("wave_rest_h30", "wave_m03_h30", "wave_rest_r5", "wave_m03_r5")
ARMS = ("base", "phi", "smooth")
T_DEV, T_W, TS_ONE = 100.0, 160.0, 20.0
CAP = 50
OUT = os.path.join(C.RES, "1d")
DEV = os.path.join(C.RES, "dev1d")
REF = os.path.join(C.RES, "ref1d")
RULE = {"log": []}


# ------------------------------------------------------------------------------------------------ converged-solve rule
DC, DTOL, STALL = C.dconv_class()


class Dconv1D(S27.E1Guard1D):
    """E31 ruling-8 converged-solve rule on the 1D step: the base guarded E1 rule runs and is logged (clause_base);
    the decision is e31_run.make_dconv_rule's (fed with the pass update norms d_k); a base FAIL never decides."""

    def __init__(self, g0, e0):
        super().__init__(g0, e0)
        self._dc = DC()

    def update(self, g, d, e):
        _, kind0 = super().update(g, d, e)
        self.failed = False
        self._dc.st._e1_d.append(float(d))
        ok, kind, _ = self._dc.update(g)
        self.log[-1]["clause_base"] = kind0
        self.log[-1]["clause"] = kind
        return ok, kind


def install_rule():
    SA.E1Rule1D = Dconv1D                     # StepA.run reads E1Rule1D from its module at call time


# ------------------------------------------------------------------------------------------------ step classes
def set_classes():
    S = C.set_json()
    H1.StepSet.SET = S
    SE.set_weights("B")                       # as E31 lane P / E35 M9 (StepA's own module weights; not used by _u)
    return S


class StepPhi(H1.StepSet):
    """Arm (a): StepSet with the exact phi weights (dense) in place of the rational ones; nothing else changes
    (same E for the preconditioner M^-1 E(X), same unmultiplied form, same rule)."""

    def build_dense(self):
        super().build_dense()
        eX, Wx = S27.exact_weight_mats(self.X, ntop=2 * self.shape[1])
        self.Pm = eX
        self.M1, self.Mn, self.Mm, self.Md = (Wx[k] for k in ("Wnp1", "Wn", "Wnm1", "Wd"))


def step_class(arm):
    return StepPhi if arm == "phi" else H1.StepSet


# ------------------------------------------------------------------------------------------------ states / references
def state(name):
    st = LL.build(name)
    return st


def fP(st, kap):
    return {"dx": st["dx"], "kap0": kap}


def f_of(st, kap):
    return lambda V: EH.f_full(V, st["dx"], kap, EH.linear5_left)


def developed(name, st):
    os.makedirs(DEV, exist_ok=True)
    fn = os.path.join(DEV, "%s.npz" % name)
    assert not KK.SMOOTH["on"], "the developed start is always built with the base f"
    if os.path.exists(fn):
        return np.load(fn)["u"]
    h = st["h_rk3"]
    u, _ = A2.rk4_to(st["U0"].copy(), T_DEV * h, h / 32, fP(st, st["kap0"]))
    tmp = fn + ".tmp%d.npz" % os.getpid()
    np.savez(tmp, u=u, T_dev_over_h=T_DEV, h=h, kap0=st["kap0"])
    os.replace(tmp, fn)
    return u


def ref_marks(Ms):
    """Reference times (units of h after t_dev): oracle u_1 = dt, one-step ts - dt, ts, ts + dt, window end."""
    s = {T_W}
    for M in Ms:
        s |= {float(M), TS_ONE - M, TS_ONE, TS_ONE + M}
    return sorted(x for x in s if x > 0)


def reference(name, st, udev, kap, ftag):
    os.makedirs(REF, exist_ok=True)
    fn = os.path.join(REF, "%s__%s__k%s.npz" % (name, ftag, C.kfac_tag(kap / st["kap0"])))
    marks = ref_marks(C.MS)
    if os.path.exists(fn):
        d = np.load(fn)
        if list(d["marks"]) == marks:
            out = {float(m): d["u_%d" % i] for i, m in enumerate(marks)}
            out[0.0] = udev
            return out, {"selferr_end": float(d["selferr"]), "cached": True,
                         "selferr_what": "RK4 h/16 vs h/32 at the window end (~16x the h/32 error)"}
    h = st["h_rk3"]
    P = fP(st, kap)
    out, u, t = {0.0: udev}, udev.copy(), 0.0
    t0 = time.perf_counter()
    for m in marks:
        u, _ = A2.rk4_to(u.copy(), (m - t) * h, h / 32, P)
        t = m
        out[m] = u
    u16, _ = A2.rk4_to(udev.copy(), T_W * h, h / 16, P)
    w = SE.CS.Norm(udev).w
    self_err = float(np.linalg.norm((out[T_W] - u16) * w))
    tmp = fn + ".tmp%d.npz" % os.getpid()
    np.savez(tmp, marks=np.array(marks), selferr=self_err, **{"u_%d" % i: out[m] for i, m in enumerate(marks)})
    os.replace(tmp, fn)
    return out, {"selferr_end": self_err, "selferr_what": "RK4 h/16 vs h/32 at the window end (~16x the h/32 error)",
                 "cached": False, "wall_s": time.perf_counter() - t0}


# ------------------------------------------------------------------------------------------------ marching
def cfg_of(st):
    return dict(SA.ADOPTED, tau_in=st["tau_in"], recon="linear", tight=False, outer_cap=CAP)


def one_step_run(cls, un, un1, fn, fn1, dt, st, kap, cfg, un2=None, fn2=None):
    s = cls(un, un1, fn, fn1, dt, st["dx"], kap, cfg, un2=un2, fn2=fn2)
    u, fu, info = s.run(wall_limit=1800.0)
    return u, fu, info


def step_rec(info):
    return {"status": info["status"], "stop": info["stop"], "passes": info["passes"], "inner": info["inner_its"],
            "n_f": info["cnt"].get("f"), "dhist": info["dhist"], "Ghist": info["Ghist"], "wall_s": info["wall_s"]}


def march(cls, st, kap, udev, ref, M, w, f):
    h = st["h_rk3"]
    dt = M * h
    n = int(round(T_W / M))
    cfg = cfg_of(st)
    u1 = ref[float(M)]
    hist = (None, udev, u1, None, f(udev), f(u1))
    steps, status, kinks = [], "ok", []
    cprev = KK.faces1d(EH, u1)
    t0 = time.perf_counter()
    for k in range(n - 1):
        un2, un1, un, fn2, fn1, fnn = hist
        u, fu, info = one_step_run(cls, un, un1, fnn, fn1, dt, st, kap, cfg, un2=un2, fn2=fn2)
        r = step_rec(info)
        r["j"] = k + 2
        fin = bool(np.all(np.isfinite(u)))
        if fin:
            cnew = KK.faces1d(EH, u)
            r["kinks"] = KK.counts(cprev, cnew)
            kinks.append(r["kinks"])
            cprev = cnew
        steps.append(r)
        if info["status"] != "ok" or not fin:
            status = "failed_step %d (%s)" % (k + 2, info["stop"])
            break
        hist = (un1, un, u, fn1, fnn, fu)
    e = float(np.linalg.norm((hist[2] - ref[T_W]) * w)) if status == "ok" else None
    return {"M": M, "dt": dt, "n_intervals": n, "steps_after_oracle": n - 1, "status": status, "err": e,
            "x_max": dt * st["lambda_heat_max"] * (kap / st["kap0"]), "acoustic_cfl": dt * st["smax"] / st["dx"],
            "passes_total": sum(s["passes"] for s in steps), "f_total": sum(int(s["n_f"] or 0) for s in steps),
            "stops": {s: sum(1 for x in steps if x["stop"] == s) for s in set(x["stop"] for x in steps)},
            "kinks": kink_summary(kinks, M), "steps": steps, "wall_s": time.perf_counter() - t0}


def kink_summary(ks, M):
    if not ks:
        return None
    out = {}
    for key in ("hllc_or_sstar", "hllc_branch", "sstar_sign", "eig_sign"):
        v = [k[key] for k in ks]
        out[key] = {"per_step": v, "mean_per_step": float(np.mean(v)), "total": int(np.sum(v)),
                    "per_unit_h": float(np.sum(v)) / (len(v) * M)}
    out["faces"] = ks[0]["faces"]
    return out


def one_step_cell(cls, st, kap, ref, M, w, f):
    h = st["h_rk3"]
    dt = M * h
    un1, un, uend = ref[TS_ONE - M], ref[TS_ONE], ref[TS_ONE + M]
    c0 = KK.faces1d(EH, un)
    u, fu, info = one_step_run(cls, un, un1, f(un), f(un1), dt, st, kap, cfg_of(st))
    r = step_rec(info)
    fin = bool(np.all(np.isfinite(u)))
    r["err_one_step"] = float(np.linalg.norm((u - uend) * w)) if (fin and info["status"] == "ok") else None
    if fin:
        r["kinks"] = KK.counts(c0, KK.faces1d(EH, u))
    r["ts_over_h"] = TS_ONE
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("state", choices=STATES)
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("kfac", type=float)
    ap.add_argument("--Ms", default="2,5,10,20")
    ap.add_argument("--lo1tag", default=None)
    a = ap.parse_args(argv)
    assert a.kfac in C.KFACS, a.kfac
    assert a.arm == "base" or a.kfac == 1.0, "arms (a) and (c) run at kappa x 1 (one change each)"
    pol = C.set_cpu_policy()
    set_classes()
    install_rule()
    st = state(a.state)
    udev = developed(a.state, st)
    KK.install_smooth(EH, a.arm == "smooth")
    kap = st["kap0"] * a.kfac
    ftag = "smooth" if a.arm == "smooth" else "base"
    fn = os.path.join(OUT, "%s__%s__k%s.json" % (a.state, a.arm, C.kfac_tag(a.kfac)))
    res = C.load_json(fn, {"doc": __doc__, "cells": {}, "one_step": {}})
    ref, rinfo = reference(a.state, st, udev, kap, ftag)
    w = SE.CS.Norm(udev).w
    f = f_of(st, kap)
    res.update(state=a.state, desc=st["desc"], arm=a.arm, kfac=a.kfac, kap0_base=st["kap0"], kap0=kap,
               h_rk3=st["h_rk3"], dx=st["dx"], N=st["N"], tau_in=st["tau_in"], T_dev_over_h=T_DEV,
               T_w_over_h=T_W, ts_one_over_h=TS_ONE, ref=rinfo, set=C.SETNAME, rule={"DTOL": DTOL, "STALL": STALL,
                                                                                    "cap": CAP},
               smooth=dict(KK.SMOOTH, orig=None), cpu=pol, code_shas=C.code_shas())
    cls = step_class(a.arm)
    Ms = [int(x) for x in a.Ms.split(",")]
    for M in Ms:
        key = str(M)
        if key not in res["cells"]:
            res["cells"][key] = march(cls, st, kap, udev, ref, M, w, f)
            C.atomic_json(fn, res)
            c = res["cells"][key]
            print(a.state, a.arm, a.kfac, "M", M, "err", c["err"], c["status"], c["stops"],
                  "kinks/step", c["kinks"] and c["kinks"]["hllc_or_sstar"]["mean_per_step"], "%.0fs" % c["wall_s"],
                  flush=True)
        if key not in res["one_step"]:
            res["one_step"][key] = one_step_cell(cls, st, kap, ref, M, w, f)
            C.atomic_json(fn, res)
            print(a.state, a.arm, a.kfac, "M", M, "one-step", res["one_step"][key]["err_one_step"], flush=True)
    errs = {int(k): v["err"] for k, v in res["cells"].items()}
    res["errs"] = errs
    res["orders"] = C.pair_orders(errs)
    res["fit"] = C.fit_AB(errs)
    res["one_step_errs"] = {int(k): v["err_one_step"] for k, v in res["one_step"].items()}
    res["one_step_orders"] = C.pair_orders(res["one_step_errs"])
    res["ref_limited"] = {int(k): (v is not None and v < 10 * rinfo["selferr_end"] / 16.0) for k, v in errs.items()}
    res["peak_rss_gb"] = C.peak_rss_gb()
    C.atomic_json(fn, res)
    print("ORDERS", a.state, a.arm, a.kfac, res["orders"], "fit", res["fit"] and res["fit"]["rel"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
