"""Verification of the relaxed E-b weight set (degree-4 numerators, gamma unchanged; partE_b4_4_0.json):
(1) dense box check |z_N| <= 2 (40 x_h x 2000 y x 40 r x 73 phi), also |z_N| <= 2.5, 3;
(2) Doppler line z_N = -i Ma y: smallest |z_N| with rho > 1 per x_h (vs option B);
(3) costs: residual orders/coefficients, deviation from exact weights on x <= 0, real-axis / left-sector stability,
    |R(iy)| (unchanged: same E, P), poles;
(4) the sound-wave locus with WENO5 dissipation in N (z_N = -Re G C): first acoustic CFL with Re mu <= 0;
(5) inner-operator Re mu over the |z_N| <= 2 box.  Writes partE_b_verify.json."""
import json, os
import numpy as np
import ewlib as L
RES = os.path.join(L.B.E9, "results", "partE")
g0 = L.B.GAMMA_W
r4 = json.load(open(os.path.join(RES, "partE_b4_4_0.json")))
cN = np.concatenate([np.array(r4["coeffs"][k]) for k in ("n1", "nn", "nm", "nd")])
cB = L.optionB(4)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "partE_b.py")).read().split("out = {\"doc\"")[0])   # brings costs(), grid helpers
out = {"doc": __doc__}
for name, c in (("new (relaxed fit)", cN), ("option B", cB)):
    ent = {}
    for rmax in (2.0, 2.5, 3.0):
        worst, wat, minmu = 0.0, None, np.inf
        xhs = np.concatenate([[0], -np.geomspace(0.01, 100, 39)])
        ys = np.concatenate([[0], np.geomspace(1e-3, 100, 1999)])
        zN = (np.linspace(0.02, rmax, 40)[:, None] * np.exp(1j * np.linspace(np.pi / 2, 1.5 * np.pi, 73))[None, :]).ravel()
        for xh in xhs:
            r, a = L.rho(c, g0, 4, (xh + 1j * ys)[:, None], zN[None, :])
            i = np.unravel_index(np.argmax(r), r.shape)
            if r[i] > worst:
                worst, wat = float(r[i]), {"x_h": float(xh), "y": float(ys[i[0]]), "zN": [float(zN[i[1]].real), float(zN[i[1]].imag)]}
            if rmax == 2.0:
                minmu = min(minmu, float(a.real.min()))
        ent["box |zN|<=%g" % rmax] = {"max_rho": worst, "at": wat}
        if rmax == 2.0:
            ent["min_Re_mu |zN|<=2"] = minmu
    # Doppler line
    dop = {}
    for xh in (0.0, -0.5, -1.0, -2.0, -5.0):
        ys = np.geomspace(1e-2, 100, 3000)
        first = None
        for Ma in np.linspace(0.005, 0.9, 180):
            r, _ = L.rho(c, g0, 4, xh + 1j * ys, -1j * Ma * ys)
            bad = r > 1 + 1e-12
            if bad.any():
                zmin = float((Ma * ys[bad]).min())
                first = zmin if first is None else min(first, zmin)
        dop[str(xh)] = first
    ent["Doppler line: smallest |zN| with rho>1"] = dop
    ent["costs"] = costs(c, g0, 4)
    # WENO dissipation locus
    th = np.linspace(1e-4, np.pi, 20001)
    s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
    cst = {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60}
    ReG = (sum(v * np.exp(1j * k * th) for k, v in cst.items()) * (1 - np.exp(-1j * th))).real
    first = None; maxr = 0
    for C in np.linspace(0.1, 50, 500):
        r, a = L.rho(c, g0, 4, -1j * s6 * C, -ReG * C)
        maxr = max(maxr, float(r.max()))
        if first is None and a.real.min() <= 0:
            first = float(C)
    ent["WENO locus: first acoustic CFL with Re mu <= 0"] = first
    ent["WENO locus: max rho"] = maxr
    out[name] = ent
    print(name, {k: v for k, v in ent.items() if k != "costs"}, flush=True)
    print("   costs", ent["costs"]["residual_orders_m0..3"], ent["costs"]["pole"], ent["costs"]["max_abs_dev_from_exact_on_x<=0 (sampled)"],
          ent["costs"]["max_rho_real_axis_and_left_sector"], ent["costs"]["absR_iy_at_2_5_20"], flush=True)
json.dump(out, open(os.path.join(RES, "partE_b_verify.json"), "w"), indent=1, default=str)
