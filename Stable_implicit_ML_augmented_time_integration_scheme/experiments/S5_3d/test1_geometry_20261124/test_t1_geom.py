"""test_t1_geom.py -- light checks of Test 1's geometry (one process, 18^3 synthetic fields).  Run: python test_t1_geom.py
(1) Q7 scalar map: d_k = lam d_(k-1) -> gamma = lam / (lam - 1), c_AA = lam / (1 - lam) d_k = e exactly (r_AA = 0),
    also on a linear contraction G(u) = u* + lam (u - u*) iterated plainly from u0 (the spec's secant pair)
(2) gains: e = alpha d -> r_1 = r_5 = 0, a = |alpha|, cos = sign; e = per-field (alpha_f d + beta_f dprev) -> r_10 = 0
(3) Q8: feats_at (sampled gather) == apply_full (roll) at the sampled points; an exact stencil target is recovered
(4) derived columns; band edges
(5) end to end: t1_run.main serially on synthetic records (record_index / selection / census / plan files)
(6) step rates: written whenever the census joins (partly too); t1_step_rates.py == t1_run.main's rows"""
import csv
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import t1_geom as TG  # noqa: E402

FAIL = []
N = 18                                  # +-8 distinct from -+8 (16 would alias them)


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


rng = np.random.default_rng(0)
w = rng.uniform(0.5, 2.0, (5, 1, 1, 1))


def fld():
    return rng.standard_normal((5, N, N, N))


# (1) Q7 scalar map
for lam in (0.3, 0.7, 0.95, -0.6, 1.4):
    dp = fld()
    d = lam * dp
    e = lam / (1.0 - lam) * d
    o = TG.quantities(e, d, dp, w)
    check("Q7 scalar map lam %.2f: gamma = lam/(lam-1)" % lam, abs(o["gamma"] - lam / (lam - 1.0)) < 1e-12 * abs(o["gamma"]))
    check("Q7 scalar map lam %.2f: r_AA = r_AA5 = 0" % lam, o["r_AA"] < 1e-12 and o["r_AA5"] < 1e-12)
for lam in (0.5, 0.9):
    us, u = fld(), fld()
    Gm = lambda v: us + lam * (v - us)               # noqa: E731
    dp = Gm(u) - u
    u1 = u + dp                                      # plain pass
    d = Gm(u1) - u1
    e = us - u1 - d
    o = TG.quantities(e, d, dp, w)
    check("Q7 linear contraction lam %.1f: r_AA = 0, qhat = lam" % lam,
          o["r_AA"] < 1e-11 and abs(o["qhat"] - lam) < 1e-12 and abs(o["a"] - lam / (1 - lam)) < 1e-12)

# (2) gains
d, dp = fld(), fld()
o = TG.quantities(-2.5 * d, d, dp, w)
check("e = -2.5 d: r_1 = r_5 = r_2 = 0, a = 2.5, cos = -1, qhat = 2.5/1.5",
      o["r_1"] < 1e-12 and o["r_5"] < 1e-12 and o["r_2"] < 1e-12 and abs(o["a"] - 2.5) < 1e-12
      and abs(o["cos_e_d"] + 1) < 1e-12 and abs(o["qhat"] - 2.5 / 1.5) < 1e-12)
al, be = rng.standard_normal(5), rng.standard_normal(5)
e = al[:, None, None, None] * d + be[:, None, None, None] * dp
o = TG.quantities(e, d, dp, w)
check("per-field pair target: r_10 = 0, r_2 > 0", o["r_10"] < 1e-12 and o["r_2"] > 1e-3)
o2 = TG.quantities(0.4 * d + 0.1 * dp, d, dp, w)
check("global pair target: r_2 = 0, coefficients (0.4, 0.1)",
      o2["r_2"] < 1e-12 and abs(o2["g2_d"] - 0.4) < 1e-12 and abs(o2["g2_dprev"] - 0.1) < 1e-12)
ee = fld()
o3 = TG.quantities(ee, d, dp, w)
h = TG.ip(ee, d, w) / TG.ip(d, d, w)
check("r_1 = sqrt(1 - cos^2) (projection identity)", abs(o3["r_1"] - math.sqrt(1 - o3["cos_e_d"] ** 2)) < 1e-12
      and abs(o3["h"] - h) < 1e-15)
check("ordering r_10 <= r_5 <= r_1 and r_10 <= r_2 <= r_1",
      o3["r_10"] <= o3["r_5"] + 1e-15 <= o3["r_1"] + 2e-15 and o3["r_10"] <= o3["r_2"] + 1e-15 <= o3["r_1"] + 2e-15)

# (3) Q8
sd = np.max(np.abs(d), axis=(1, 2, 3))
x10 = TG.feat_fields(d, dp, sd)
W = rng.standard_normal((5, TG.N_FEAT))
s = rng.uniform(0.1, 1.0, 5)
P = rng.choice(N ** 3, 300, replace=False)
cf = TG.apply_full(x10, W, s).reshape(5, -1)[:, P]
cs = s[:, None] * (TG.feats_at(x10, P) @ W.T).T
check("Q8 sampled gather == full-field roll (190 features, offsets +-1 +-4 +-8)", np.max(np.abs(cf - cs)) < 1e-12)
check("Q8 feature count 190", TG.N_FEAT == 190 and len(TG.offsets()) == 19)
A = np.zeros((5, 190, 190))
b = np.zeros((5, 190))
for r in range(3):
    dd, pp = fld(), fld()
    sdd = np.max(np.abs(dd), axis=(1, 2, 3))
    ss = 0.07 * sdd
    xx = TG.feat_fields(dd, pp, sdd)
    et = TG.apply_full(xx, W, ss)
    Ar, br = TG.normal_eq_terms(xx, et, ss, w, rng.choice(N ** 3, 2000, replace=False))
    A += Ar
    b += br
Wf = TG.solve_W(A, b)
check("Q8 exact stencil target recovered", np.max(np.abs(Wf - W)) < 1e-8)

# (4) derived, bands
o = dict(qhat=0.8, r_1=0.5, r_5=0.25, r_2=1.0, r_10=0.1, r_AA=0.2, r_AA5=0.3, r_lin=math.nan, r_lin_band=0.4)
TG.derived(o)
check("rho = r qhat, sav = ln(1/r)/ln(1/qhat)", abs(o["rho_1"] - 0.4) < 1e-15
      and abs(o["sav_1"] - math.log(2) / math.log(1.25)) < 1e-12 and abs(o["sav_2"]) < 1e-15 and math.isnan(o["sav_lin"]))
check("band edges", TG.band_of(0.6) == "0.6-0.8" and TG.band_of(0.95) == "0.95-1" and TG.band_of(1.0) == ">=1"
      and TG.band_of(0.1) is None and TG.band_of(0.3999) == "0.2-0.4")

# (5) end to end, serial
tmp = tempfile.mkdtemp(prefix="t1test_")
try:
    data = os.path.join(tmp, "data")
    os.makedirs(os.path.join(data, "steps"))
    os.makedirs(os.path.join(data, "recs"))
    idx, sel, cen = [], [], []
    cases = ("CA", "CB")
    for c in cases:
        for n in range(0, 12):
            us = fld()
            np.savez(os.path.join(data, "steps", "%s_s%d.npz" % (c, n)), ustar=us, w=w, S_u=fld(), h=np.array(0.01),
                     dt=np.array(0.01))
            q = [0.5, 0.7, 0.9, 0.97][n % 4]
            rates = [None, 0.45, q, q + 0.01, 0.99]
            for k, pk in ((2, "first"), (3 + n % 2, "random")):
                dpv = fld()
                dv = q * dpv
                u = us - dv / (1 - q)                        # exact scalar-map geometry: r_AA = 0
                np.savez(os.path.join(data, "recs", "%s_s%d_k%d.npz" % (c, n, k)), u=u, d_tight=dv, d_prev=dpv)
                idx.append(dict(rid="%s|%d|%d" % (c, n, k), case=c, rung=10, n=n, k=k, q_phi=q, twin_class="S",
                                d_over_floor=100.0, step_file="steps/%s_s%d.npz" % (c, n),
                                rec_file="recs/%s_s%d_k%d.npz" % (c, n, k)))
                sel.append(dict(case=c, rung=10, n=n, k=k, pick=pk))
            cen.append(dict(case=c, rung=10, n=n, rates=json.dumps(rates), max_rate_from2=0.99, passes=7, reason="theta",
                            reject_pass="", **{"class": "S"}))

    def wcsv(p, rows):
        with open(p, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    wcsv(os.path.join(data, "record_index.csv"), idx)
    wcsv(os.path.join(tmp, "sel.csv"), sel)
    wcsv(os.path.join(tmp, "census.csv"), cen)
    with open(os.path.join(tmp, "plan.json"), "w") as fh:
        json.dump(dict(meta=dict(target_norm=dict(sigma=[0.07] * 5))), fh)
    import argparse
    import t1_run as R
    out = os.path.join(tmp, "out")
    os.makedirs(out)
    a = argparse.Namespace(data=data, plan=os.path.join(tmp, "plan.json"), out=out, sel=os.path.join(tmp, "sel.csv"),
                           census=os.path.join(tmp, "census.csv"), workers=0, seed=7, commit="test")
    rc = R.main(a)
    recs = list(csv.DictReader(open(os.path.join(out, "test1_records.csv"))))
    check("e2e: rc 0, 48 records, 24 first", rc == 0 and len(recs) == 48
          and sum(r["first_gate_open"] == "True" for r in recs) == 24)
    check("e2e: r_AA = 0 on scalar-map records", max(float(r["r_AA"]) for r in recs) < 1e-10)
    held = [r for r in recs if int(r["step"]) % 5 == 0]
    check("e2e: r_lin only on held-out steps", all((r["r_lin"] not in ("", "nan")) == (int(r["step"]) % 5 == 0)
                                                    for r in recs) and len(held) == 12)
    bb = list(csv.DictReader(open(os.path.join(out, "test1_by_band.csv"))))
    check("e2e: by_band has 0.6-1 / first / all row", any(r["band"] == "0.6-1" and r["iteration"] == "first"
                                                           and r["case"] == "all" for r in bb))
    sr = list(csv.DictReader(open(os.path.join(out, "test1_step_rates.csv"))))
    check("e2e: step rates 24 steps, q_max = 0.99", len(sr) == 24 and all(float(r["q_max_step"]) == 0.99 for r in sr))
    rep = open(os.path.join(out, "TEST1_REPORT.md")).read()
    check("e2e: report names r_AA <= 0.3 as holding", "| r_AA <= 0.3 | yes |" in rep)
    # (6) the step-rates file is written whenever the census joins, even partly (job 30398998 wrote none: 244 missing)
    import t1_step_rates as TS
    wcsv(os.path.join(tmp, "census_part.csv"), cen[1:])           # one step missing from the census
    out2 = os.path.join(tmp, "out2")
    rc2 = TS.main(["--records", os.path.join(out, "test1_records.csv"), "--census", os.path.join(tmp, "census_part.csv"),
                   "--out", out2])
    sr2 = list(csv.DictReader(open(os.path.join(out2, "test1_step_rates.csv"))))
    ms2 = list(csv.DictReader(open(os.path.join(out2, "test1_step_rates_missing.csv"))))
    check("partial census join: file written (23 rows), the missing step listed",
          rc2 == 0 and len(sr2) == 23 and len(ms2) == 1 and (ms2[0]["case"], ms2[0]["step"]) == (cen[0]["case"], str(cen[0]["n"])))
    full = {(r["case"], r["step"]): r for r in sr}
    check("standalone rows == t1_run.main rows", all(full[(r["case"], r["step"])] == r for r in sr2))
    out3 = os.path.join(tmp, "out3")
    TS.main(["--records", os.path.join(out, "test1_records.csv"), "--census", os.path.join(tmp, "census.csv"), "--out", out3])
    check("full census join: no missing file", os.path.exists(os.path.join(out3, "test1_step_rates.csv"))
          and not os.path.exists(os.path.join(out3, "test1_step_rates_missing.csv")))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not FAIL else "FAILED: %s" % FAIL)
sys.exit(1 if FAIL else 0)
