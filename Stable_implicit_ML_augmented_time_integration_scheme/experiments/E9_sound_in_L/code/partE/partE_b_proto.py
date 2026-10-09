"""E-b 1D check: the part-C prototype step (L_ac at rest, production formulas) with the relaxed-fit weight numerators
substituted AT RUN TIME into the imported production weights module (e8_weights.WNP1/WN/WNM1/WD; E, P, gamma unchanged;
no file is edited).  Tests: sound wave against a Mach-0.3 flow (linear weights + momentum floor; this grew 1.035/step
at y = 2 with option B) and the wave at rest (linear weights + floor; capped from acoustic CFL 8.9 with option B).
Also local-error constants |xi - e^{zL+zN}| at small z for option B vs the new set.
Usage: python partE_b_proto.py <0 against | 1 rest | 2 errors>."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PBC = os.path.join(HERE, "..", "partBC")
sys.path.insert(0, PBC)
import bc_common as B
import ewlib as L
RES = os.path.join(B.E9, "results", "partE")
r4 = json.load(open(os.path.join(RES, "partE_b4_4_0.json")))
new = {k: tuple(r4["coeffs"][k]) for k in ("n1", "nn", "nm", "nd")}
mode = int(sys.argv[1])
if mode == 2:
    g0 = B.GAMMA_W
    cN = np.concatenate([np.array(new[k]) for k in ("n1", "nn", "nm", "nd")]); cB = L.optionB(4)
    rows = []
    for zl, zn in ((-1.0, -0.5), (-0.1, -0.1), (0.1j, -0.03j), (0.3j, -0.1j), (1j, -0.3j), (-1 + 1j, -0.3j), (0j, 0.2j)):
        for s in (1.0, 0.5, 0.25):
            ent = {"zL": str(zl * s), "zN": str(zn * s)}
            for nm_, c in (("optionB", cB), ("new", cN)):
                w = L.weights(c, g0, 4, np.array([zl * s]))
                a = 1 - w["n1"] * zn * s - w["nd"] * zn * s * (zl * s + zn * s); b = w["R"] + w["nn"] * zn * s; cc = w["nm"] * zn * s
                d = np.sqrt(b * b + 4 * a * cc); xs = np.array([(b + d) / (2 * a), (b - d) / (2 * a)]).ravel()
                ex = np.exp(zl * s + zn * s); xi = xs[np.argmin(np.abs(xs - ex))]
                ent[nm_ + "_local_error"] = float(abs(xi - ex))
            rows.append(ent)
    for r in rows: print(r)
    json.dump({"doc": __doc__, "local_error": rows}, open(os.path.join(RES, "partE_b_local_error.json"), "w"), indent=1)
    sys.exit()
B.W.WNP1, B.W.WN, B.W.WNM1, B.W.WD = new["n1"], new["nn"], new["nm"], new["nd"]
src = open(os.path.join(PBC, "partC4.py")).read().split("YS = [")[0]
ns = {"__file__": os.path.join(PBC, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
EU, march_wave = ns["EU"], ns["march_wave"]
assert ns["B"].W.WD == new["nd"]
kw = dict(recon=EU.linear5_left, amp=1e-4, mfloor=1.0)
if mode == 0:
    kw.update(Uflow=0.3, direction=-1); ys = [1.0, 2.0, 3.5, 7.0]
else:
    ys = [2.0, 3.5, 5.0, 7.0, 10.0]
out = {"doc": __doc__, "mode": mode, "rows": []}
T0 = time.time()
for y in ys:
    try:
        r = march_wave(y, **kw)
    except ValueError as ex:
        r = {"y": y, "status": "nonfinite at step 1: %s" % ex}
    out["rows"].append(r)
    print(mode, y, r["status"], r.get("ratio_mean_steps6-20"), r.get("pred_companion_ratio_mean_steps6-20"), r.get("absR_iy"),
          r.get("inner_its_per_pass_mean"), r.get("passes_mean"), r.get("capped_steps"), round(time.time() - T0), flush=True)
    json.dump(out, open(os.path.join(RES, "partE_b_proto_%d.json" % mode), "w"), indent=1, default=str)
print("done")
