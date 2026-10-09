"""PART_E pulse anomaly, part 2: WENO5-Z smoothness indicators at the failing step's cells (RK3-history state
t = 134 dt, M = 4) vs EPS_W; and the change of the left-face weights between RK3 u(134 dt) and u(135 dt)."""
import numpy as np
import problems as PB
import stepE as SE
import stepF as SF
import euler1d as E1

EH = SE.EH
P = PB.build("pulse", 128); T = 0.25; M = float(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 4.0
nst = int(round(T / (M * P["h_rk3"]))); dt = T / nst
k = int(round(0.10276 / dt))


def rk(u, t0, t1):
    ns = max(1, int(np.ceil((t1 - t0) / (0.5 * P["h_rk3"]))))
    for _ in range(ns):
        u = EH.rk3_full(u, (t1 - t0) / ns, P["dx"], P["kap0"])
    return u


un = rk(P["U0"].copy(), 0, k * dt); un1p = rk(un, k * dt, (k + 1) * dt)
ch, _ = SF._char_stencils(un)
v0, v1, v2, v3, v4 = ch[-2], ch[-1], ch[0], ch[1], ch[2]
b0 = 13 / 12 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
b1 = 13 / 12 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
b2 = 13 / 12 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
print("M", M, "k", k, "t", k * dt, "EPS_W", E1.EPS_W)
wa = SF.weights_at(un); wb = SF.weights_at(un1p)
dl = np.abs(wa[0] - wb[0]).max(axis=0); dr = np.abs(wa[1] - wb[1]).max(axis=0)
for c in range(58, 72):
    print(c, "b0/b1/b2 per char field:", ["%.1e/%.1e/%.1e" % (b0[f, c], b1[f, c], b2[f, c]) for f in range(3)],
          "dw_left", ["%.3f" % x for x in dl[:, c]], "dw_right", ["%.3f" % x for x in dr[:, c]])
rho, uu, p = E1.prim(un)
print("u 58..71", ["%.1e" % x for x in uu[58:72]])
print("T 58..71", ["%.6f" % x for x in (p / rho / 0.6)[58:72]])
print("rho 58..71", ["%.6f" % x for x in rho[58:72]])
print("max over all faces of dw in one RK3 step:", float(max(dl.max(), dr.max())), "at", int(np.argmax(np.maximum(dl, dr).max(axis=0))))
