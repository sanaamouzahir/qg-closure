import sys, numpy as np
import stepE as SE, problems as PB
EH, FM, CS = SE.EH, SE.FM, SE.CS
name, M = sys.argv[1], float(sys.argv[2]); arm = sys.argv[3]
P = PB.build(name, 128); dt = M * P["h_rk3"]; U0, dx, k0 = P["U0"], P["dx"], P["kap0"]
ns = int(np.ceil(dt / (0.5 * P["h_rk3"]))); u1 = U0.copy()
for _ in range(ns): u1 = EH.rk3_full(u1, dt / ns, dx, k0)
cfg = dict(SE.SIL if arm.startswith("sil") else SE.HEATONLY)
for mod in arm.split("+")[1:]:
    k, v = mod.split("="); cfg[k] = v
SE.set_weights(cfg["weights"])
s = SE.StepE(u1, U0, EH.f_full(u1, dx, k0), EH.f_full(U0, dx, k0), dt, dx, k0, cfg)
L = s.L; Nn, Nn1 = s.fn - L(s.un), s.fn1 - L(s.un1)
uP, _ = s.predictor(Nn, Nn1); F = FM.F8(L, dt, s.un, Nn, Nn1)
G0, _ = s.Geval(uP, F); w = s.norm.w
rng = np.random.default_rng(0)
for lab, d in (("smooth-random", None), ("G0-direction", G0)):
    if d is None:
        d = np.stack([np.convolve(np.tile(rng.standard_normal(128), 3), np.ones(9) / 9, "same")[128:256] for _ in range(3)])
    for sc in (1e-2, 1e-4, 1e-6):
        dd = sc * d / s.norm(d) * s.norm(uP - s.un + 1e-30)
        G1, _ = s.Geval(uP + dd, F)
        Ad = s.A(dd)
        # Gc(u + d) ~ Gc(u) - A d
        print(lab, "scale %.0e" % sc, "|G(u+d)-G(u)+Ad|/|Ad| = %.3e" % (s.norm(G1 - G0 + Ad) / s.norm(Ad)))
xs, rec = CS.fgmres(lambda x: s.A(x / w) * w, lambda y: s.Minv(y / w) * w, G0 * w, 10, 1e-6, 1000)
d = xs / w
print("fgmres", rec)
Ad = s.A(d); G1, _ = s.Geval(uP + d, F)
print("|G0| %.3e |d| %.3e |Ad-G0|/|G0| %.2e |G(u+d)|/|G0| %.3e" % (s.norm(G0), s.norm(d), s.norm(Ad - G0) / s.norm(G0), s.norm(G1) / s.norm(G0)))
for sc in (1e-3, 1e-6):
    Gs, _ = s.Geval(uP + sc * d, F)
    print("lin along d, scale", sc, "|(G(u+sd)-G0)/s + Ad|/|G0| = %.3e" % (s.norm((Gs - G0) / sc + Ad) / s.norm(G0)))
