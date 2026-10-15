"""X3 item 3, deliverable (D) of spec v1.2 section 8.3 -- DIAGNOSTIC ONLY (never written as a runner set, never queued):
what the fifth Taylor condition costs.  Four Taylor conditions at 0 (P/E = e^x + O(x^4), order 3):
  P = trunc_4(E e^x) + d x^4   (d free),   E(0) = 1, deg E = 5   ->  6 free parameters (e_1..e_5, d).
(D0) no C2: Remez, 7 alternation points (Newton on err(x_i) = s (-1)^i h, exchange on the dense grid).
(D1) with C2 (|P/E(iy)| <= 1, poles in Re > 0): |P(iy)|^2 - |E(iy)|^2 = w^2 r(w) (w = y^2; Q_0 = Q_1 = 0 by the four
     conditions), r cubic; C2 <=> r(w) <= 0 on w >= 0.  Solved by scaled epigraph SLSQP with r sampled on a w grid plus its
     exact stationary points (grid result, NOT KKT-polished: a diagnostic number), then the dense |R(iy)| scan.
Usage: python x3_remez_d.py -> results/remez_D.json
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x3_remez as XR  # noqa: E402

FAC = XR.FAC


def P_of(z):
    e = np.r_[1.0, z[:5]]
    P = XR.T4(e).astype(np.result_type(z[0], 1.0))
    P[4] = P[4] + z[5]
    return e, P


def errz(z, x):
    e, P = P_of(z)
    return XR.pv(P, x) / XR.pv(e, x) - np.exp(x)


def derrz(z, x):
    e, P = P_of(z)
    J = XR.derr(e, x)
    return np.hstack([J, (x ** 4 / XR.pv(e, x))[:, None]])


def Qz(z):
    e, P = P_of(z)
    qp = XR._even_odd_sq(P)
    qe = XR._even_odd_sq(e)
    Q = np.zeros(max(len(qp), len(qe)), dtype=np.result_type(qp, qe))
    Q[:len(qp)] += qp
    Q[:len(qe)] -= qe
    assert np.max(np.abs(Q[6:])) == 0.0 if len(Q) > 6 else True
    return Q[:6]


def remez7(z, xs, its=60):
    xs = np.asarray(xs, float)
    s = float(np.sign(errz(z, xs[:1])[0])) or 1.0
    for k in range(its):
        sg = s * (-1.0) ** np.arange(7)
        h = float(np.mean(errz(z, xs) * sg))
        for it in range(60):
            r = errz(z, xs) - sg * h
            J = np.hstack([derrz(z, xs), -sg[:, None]])
            dd = np.linalg.solve(J, -r)
            z = z + dd[:6]
            h += dd[6]
            if np.max(np.abs(dd)) < 1e-15:
                break
        e, P = P_of(z)
        assert np.all(XR.pv(e, XR.XW) > 0), "E zero on x <= 0"
        ed = errz(z, XR.XW)
        sup = float(np.nanmax(np.abs(ed)))
        xe, re_ = ext(z)
        if sup - abs(h) <= XR.REMEZ_RTOL * abs(h):
            return z, abs(h), xe
        xs, rs = XR.pick(xe, re_, 7)
        s = float(np.sign(rs[0]))
    raise RuntimeError("D0 Remez did not converge")


def ext(z):
    r = errz(z, XR.XW)
    a = np.abs(r)
    i = np.where((a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1
    i = i[np.isfinite(r[i]) & (a[i] > XR.EXT_REL * np.nanmax(a))]
    pts = []
    for j in i:
        if pts and np.sign(r[j]) == np.sign(r[pts[-1]]):
            if a[j] > a[pts[-1]]:
                pts[-1] = j
        else:
            pts.append(j)
    return XR.XW[pts], r[pts]


def sq_c2(z0, passes=10):
    sc = np.abs(z0) + 1e-6
    z = np.array(z0, float)
    xg = np.unique(np.concatenate([-np.linspace(0, 40, 801)[1:], -np.logspace(np.log10(40), 6, 401)]))
    wg = np.unique(np.r_[np.linspace(0, 60, 301), np.logspace(np.log10(60), 5, 100)])
    ES, QS = 1e-4, 1e-5
    for p in range(passes):
        def rpoly(zz):
            Q = Qz(zz)
            return Q[2:6]                                   # r(w) = Q2 + Q3 w + Q4 w^2 + Q5 w^3
        wst = wg

        def cq(u):
            zz = u[:6] * sc
            rr = rpoly(zz)
            return -(rr[0] + rr[1] * wst + rr[2] * wst ** 2 + rr[3] * wst ** 3) / QS

        def cerr(u):
            r = errz(u[:6] * sc, xg) / ES
            return np.r_[u[6] - r, u[6] + r]
        u0 = np.r_[z / sc, float(np.max(np.abs(errz(z, xg)))) / ES]
        res = minimize(lambda u: u[6], u0, jac=lambda u: np.r_[np.zeros(6), 1.0], method="SLSQP",
                       constraints=[{"type": "ineq", "fun": cerr}, {"type": "ineq", "fun": cq}],
                       options={"maxiter": 3000, "ftol": 1e-15})
        zn = res.x[:6] * sc
        e, _ = P_of(zn)
        if not np.all(np.isfinite(zn)) or np.any(XR.pv(e, XR.XW) <= 0):
            break
        z = zn
        rr = rpoly(z)                                       # add the exact stationary points of r on w > 0
        st = np.roots([3 * rr[3], 2 * rr[2], rr[1]]) if rr[3] != 0 else np.array([])
        st = np.real(st[np.isreal(st)])
        wg = np.unique(np.r_[wg, st[st > 0]])
        ed = errz(z, XR.XW)
        xg = np.unique(np.r_[xg, XR.XW[np.argsort(-np.abs(ed))[:40]]])
    return z


def report(z, name):
    e, P = P_of(z)
    sup = float(np.nanmax(np.abs(errz(z, XR.XC))))
    xe, re_ = ext(z)
    y = XR.YC
    R = np.abs(XR.pv(P, 1j * y) / XR.pv(e, 1j * y))
    pl = XR.poles(e)
    # A(alpha) via the generic routine on (E, P)
    rr = np.logspace(-4, 5, 20001)

    def wmax(al):
        m = 0.0
        for t in np.linspace(0, al, 181):
            zz = rr * np.exp(1j * (np.pi - np.deg2rad(t)))
            m = max(m, float(np.max(np.abs(XR.pv(P, zz) / XR.pv(e, zz)))))
        return m
    lo, hi = 0.0, 90.0
    if wmax(90.0) <= 1 + 1e-12:
        lo = 90.0
    else:
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if wmax(mid) <= 1 + 1e-12 else (lo, mid)
    return {"name": name, "E": [float(v) for v in e], "P": [float(v) for v in P], "sup": sup,
            "alternation_x": [float(v) for v in xe], "alternation_err": [float(v) for v in re_],
            "max_R_iy": float(np.max(R)), "argmax_y": float(y[int(np.argmax(R))]), "A_alpha_deg": lo,
            "poles": [[float(p.real), float(p.imag)] for p in pl], "taylor_order_P_over_E": 3}


def main():
    rep = json.load(open(os.path.join(HERE, "results", "remez_report.json")))
    eB = np.array(rep["B_unconstrained"]["E"])
    eC = np.array(rep["C_constrained"]["E"])
    out = {}
    z0 = np.r_[eB[1:], 0.0]
    xe, re_ = ext(z0)
    xs = np.sort(np.r_[xe, 0.5 * xe[0]])[::-1] if len(xe) == 6 else XR.pick(xe, re_, 7)[0]
    zD0, hD0, xD0 = remez7(z0, xs)
    out["D0_4taylor_noC2"] = report(zD0, "D0")
    out["D0_4taylor_noC2"]["note"] = "unconstrained: a pole pair lies in the LEFT half plane (E > 0 on x <= 0 only)"
    print("D0 (4 Taylor, no C2): sup %.5e n_alt %d max|R(iy)| %.4f A(alpha) %.2f poles %s" % (
        out["D0_4taylor_noC2"]["sup"], len(out["D0_4taylor_noC2"]["alternation_x"]),
        out["D0_4taylor_noC2"]["max_R_iy"], out["D0_4taylor_noC2"]["A_alpha_deg"],
        np.round(XR.poles(np.r_[1.0, zD0[:5]]), 3)))
    best = None
    for nm, zs in (("from C", np.r_[eC[1:], 0.0]), ("from D0", zD0), ("from B", np.r_[eB[1:], 0.0])):
        try:
            z = sq_c2(zs)
            r = report(z, "D1")
            feas = r["max_R_iy"] <= 1 + 1e-9 and min(p[0] for p in r["poles"]) > 0
            r["Q0_Q1"] = [float(v) for v in Qz(z)[:2]]
            print("D1 start %s: sup %.5e max|R(iy)| %.10f feasible %s" % (nm, r["sup"], r["max_R_iy"], feas))
            if feas and (best is None or r["sup"] < best["sup"]):
                best = dict(r, start=nm)
        except Exception as ex:
            print("D1 start %s failed: %s" % (nm, ex))
    out["D1_4taylor_C2"] = best
    with open(os.path.join(HERE, "results", "remez_D.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    main()
