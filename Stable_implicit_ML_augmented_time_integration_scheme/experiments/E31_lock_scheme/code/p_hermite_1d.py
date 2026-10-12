"""E31 lane P, item 1(d) (spec §5.2 machine check): 1D order of the Hermite step-1 start vs the oracle start.

Setting = E27 O2-10 "nl" (o2_1d_dev.py, reused read-only through a2_ladder): entropy wave with conduction, 1D periodic
N = 128, kappa = kap0 T^3 (production), linear-weight f, DEVELOPED start (classical RK4 at h_RK3/32 marches the analytic
state for 100 h_RK3), FIXED window 160 h_RK3 after t_dev, tight solve (a2 definition), M in {2, 4, 8, 16}, error
|(u - u_ref) w| at the common end time (w = production norm weights of the developed state).
One declared change against O2-10: the weights are the SET's rational ones (pe_pfloor or pe_run, E27 results/O1/sets),
in the unmultiplied dense form u - dt W1 N - dt^2 Wd Ndot = R u_n + dt Wn N_n + dt Wm N_{n-1}, W = E(X)^-1 (EW)(X)
(dense solve, like e27_step1d 'rational_u' but with the set's polynomials), instead of the exact phi-weights; reason:
the Hermite numerators are built on the set's (E, P), so the start and the march must share them.
Two starts per (set, M), everything else identical:
  oracle : history u(t_dev), u(t_dev + dt) from the reference (exact; zero start error) -> n - 1 scheme steps;
  hermite: u_1 by the Hermite one-step form from u(t_dev) alone,
           E u1 - dt EW1 N(u1) - dt^2 EWd Ndot(u1) = P u0 + dt EW0 N0 + dt^2 EWd0 Ndot0,
           Ndot0 = [f(u0 + eps f0) - f0]/eps - L f0 (one FD product, eps = 1e-7 (1 + |u0|)/|f0|), numerators from
           ../results/P/hermite/hermite_<set>.json, predictor = implicit Euler with exact L, (I - dt L) u^P = u0 + dt N0
           (dense solve), same tight solve; then the same n - 1 scheme steps.
Check: |e_hermite / e_oracle - 1| <= 1 % at every M (and the pair orders beside each other).
Usage: python p_hermite_1d.py <set>   ->  ../results/P/hermite/1d_<set>.json (resumable per cell)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
EXP = os.path.dirname(E31)
sys.path.insert(0, os.path.join(EXP, "E27_order4_recovery", "code"))
import a2_ladder as A2  # noqa: E402  (read-only)

S27, SA, SE, EH, PB = A2.S27, A2.SA, A2.SE, A2.EH, A2.PB
SETS = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets")
OUT = os.path.join(E31, "results", "P", "hermite")
T_DEV, T_W = 100.0, 160.0
MS = (16, 8, 4, 2)


class StepSet(S27.Step27):
    """Step27 with a given weight set in the unmultiplied dense form (wmode 'set_u')."""
    SET = None

    def __init__(self, *a, **k):
        cfg = dict(a[7]); cfg["wmode"] = "rational_u"
        a = a[:7] + (cfg,) + a[8:]
        super().__init__(*a, **k)

    def build_dense(self):
        n = self.shape[0] * self.shape[1]
        Lm = np.zeros((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = 1.0
            Lm[:, j] = self.hj.apply(e.reshape(self.shape)).ravel()
        self.Lmat = Lm
        X = self.dt * Lm
        self.X = X
        S = self.SET
        self.Em = S27.polymat(S["E"], X)
        self.Pm = np.linalg.solve(self.Em, S27.polymat(S["P"], X))
        self.M1, self.Mn, self.Mm, self.Md = (np.linalg.solve(self.Em, S27.polymat(S[k], X))
                                              for k in ("Wnp1", "Wn", "Wnm1", "Wd"))
        self.Em_lhs = np.eye(n)
        self.xmax = float(np.max(np.abs(np.linalg.eigvals(X))))


class StepHermite(StepSet):
    """Step 1 by the Hermite one-step form.  Pass un1 = un, fn1 = fn (unused by the form); un2 = None so StepA.run forms
    Ndot0 = self.Ndn by one FD product at u0."""
    HSET = None

    def build_dense(self):
        super().build_dense()
        H = self.HSET
        self.Pm = np.linalg.solve(self.Em, S27.polymat(H["P"], self.X))
        self.M1, self.Md, self.H0, self.Hd0 = (np.linalg.solve(self.Em, S27.polymat(H[k], self.X))
                                               for k in ("W1", "Wd", "W0", "Wd0"))

    def _F8(self, L, dt, un, Nn, Nn1):
        return self._mv(self.Pm, un) + dt * self._mv(self.H0, Nn) + dt ** 2 * self._mv(self.Hd0, self.Ndn)

    def predictor(self, Nn, Nn1):
        n = self.Lmat.shape[0]
        b = (self.un + self.dt * Nn).ravel()
        uP = np.linalg.solve(np.eye(n) - self.X, b).reshape(self.shape)
        return uP, {"fgmres_its": 0, "status": "dense_implicit_euler", "pc_cg_its": []}


def main():
    name = sys.argv[1]
    S = json.load(open(os.path.join(SETS, name + ".json")))
    H = json.load(open(os.path.join(OUT, "hermite_%s.json" % name)))
    assert max(abs(a - b) for a, b in zip(S["E"], H["E"])) == 0.0 and max(abs(a - b) for a, b in zip(S["P"], H["P"])) == 0.0
    StepSet.SET = S
    StepHermite.SET = S
    StepHermite.HSET = H
    SE.set_weights("B")
    P = A2.build_case("ewave")
    h, dx, k0 = P["h_rk3"], P["dx"], P["kap0"]
    f = lambda V: EH.f_full(V, dx, k0, EH.linear5_left)
    fn = os.path.join(OUT, "1d_%s.json" % name)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
    res.update(set=name, case="ewave", variant="nl", tight=True, h_rk3=h, lambda_max=P["lambda_max"], kap0=k0,
               T_dev_over_h=T_DEV, T_w_over_h=T_W)
    t0 = time.perf_counter()
    udev, _ = A2.rk4_to(P["U0"].copy(), T_DEV * h, h / 32, P)
    uend, _ = A2.rk4_to(udev.copy(), T_W * h, h / 32, P)
    uend16, _ = A2.rk4_to(udev.copy(), T_W * h, h / 16, P)
    w = SE.CS.Norm(udev).w
    res["ref_selferr"] = float(np.linalg.norm((uend - uend16) * w))
    res["ref_wall_s"] = time.perf_counter() - t0
    cfg = dict(SA.ADOPTED, tau_in=3e-2, recon="linear", tight=True)
    for M in MS:
        for start in ("oracle", "hermite"):
            key = "%s_%d" % (start, M)
            if key in res["cells"]:
                continue
            dt = M * h
            n = int(round(T_W / M))
            tw = time.perf_counter()
            fc, passes, stops, status = 0, 0, {}, "ok"
            if start == "oracle":
                u1, _ = A2.rk4_to(udev.copy(), dt, h / 32, P)
                f1 = f(udev); fu1 = f(u1)
                s1 = None
            else:
                f0 = f(udev)
                fc += 1
                st = StepHermite(udev, udev, f0, f0, dt, dx, k0, cfg)
                u1, fu1, info = st.run(wall_limit=600.0)
                fc += info["cnt"]["f"]
                passes += info["passes"]
                stops[info["stop"]] = stops.get(info["stop"], 0) + 1
                if info["status"] != "ok":
                    status = "step 1 %s" % info["stop"]
                u1ref, _ = A2.rk4_to(udev.copy(), dt, h / 32, P)
                s1 = {"passes": info["passes"], "stop": info["stop"], "status": info["status"],
                      "f": info["cnt"]["f"] + 1, "err_u1_vs_ref": float(np.linalg.norm((u1 - u1ref) * w)),
                      "Ghist": info["Ghist"]}
                f1 = f0
            hist = (None, udev, u1, None, f1, fu1)
            for k in range(n - 1):
                un2, un1, un, fn2, fn1, fnn = hist
                st = StepSet(un, un1, fnn, fn1, dt, dx, k0, cfg, un2=un2, fn2=fn2)
                u, fu, info = st.run(wall_limit=600.0)
                fc += info["cnt"]["f"]
                passes += info["passes"]
                stops[info["stop"]] = stops.get(info["stop"], 0) + 1
                if info["status"] != "ok":
                    status = "step %d %s" % (k + 2, info["stop"])
                hist = (un1, un, u, fn1, fnn, fu)
            e = float(np.linalg.norm((hist[2] - uend) * w))
            res["cells"][key] = {"start": start, "M": M, "dt": dt, "x_max": dt * P["lambda_max"], "steps_after_start": n - 1,
                                 "err": e, "status": status, "f_calls": fc, "passes": passes, "stops": stops,
                                 "step1": s1, "wall_s": time.perf_counter() - tw}
            json.dump(res, open(fn, "w", newline="\n"), indent=1, default=str)
            print(name, start, "M", M, "err %.6e" % e, status, stops, s1 and {k: s1[k] for k in ("passes", "stop", "err_u1_vs_ref")},
                  "%.0fs" % (time.perf_counter() - tw), flush=True)
    C = res["cells"]
    res["ratio_hermite_over_oracle"] = {str(M): C["hermite_%d" % M]["err"] / C["oracle_%d" % M]["err"] for M in MS}
    for start in ("oracle", "hermite"):
        res["orders_" + start] = {"%d->%d" % (M, 2 * M): float(np.log2(C["%s_%d" % (start, 2 * M)]["err"] /
                                                                        C["%s_%d" % (start, M)]["err"])) for M in (2, 4, 8)}
    res["PASS_within_1pct"] = bool(all(abs(r - 1) <= 0.01 for r in res["ratio_hermite_over_oracle"].values()))
    json.dump(res, open(fn, "w", newline="\n"), indent=1, default=str)
    print("ratio", res["ratio_hermite_over_oracle"], "orders oracle", res["orders_oracle"], "hermite", res["orders_hermite"],
          "PASS", res["PASS_within_1pct"], "ref_selferr %.1e" % res["ref_selferr"])


if __name__ == "__main__":
    main()
