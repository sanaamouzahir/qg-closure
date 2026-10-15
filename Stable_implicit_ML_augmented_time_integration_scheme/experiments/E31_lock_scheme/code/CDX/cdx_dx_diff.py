"""E31 CDX dx-difference diagnostic (pure numpy, CPU job; no jax).

Question: how large is the 64^3 -> 128^3 grid difference of the cloud, next to the temporal error bars of the 64^3
references (stage-0 e_ref: WENO5-Z 9.84e-9, linear 2.91e-10, scheme norm)?
For each reconstruction arm (linear upwind-5, WENO5-Z) and each comparison time:
    d = R(u_128(t)) - u_64(t),   R = conservative 2x2x2 average (cdx_state.restrict2)
  u_128 = the CDX RK3 h/4 reference (lane DS driver, DS/ref/BLOBcm_128[_wz]/h4_<c>.npy, c in units of H_128 from T0_128);
  u_64  = the lane K RK3 h/4 reference (K/ref/BLOBcm_64[_lin]/h4_<c>.npy, saved at EVERY unit H_64 from T0_64),
          linearly interpolated in time to the 128^3 time (the two runs' times differ: t0 by -2.0e-5, h by 4.40x);
          the nearest saved 64^3 state (no interpolation) is reported beside it, with its time offset, as a check that
          the interpolation does not decide the number.
Reported per time: relative L2 per conserved variable |d_i| / |u_64,i| and the scheme norm (e8_scheme.Norm with the
64^3 state's scales = e31_rescore.norm_err, the norm of every E31 error), plus the identity sum R(u) (2dx)^3 = sum u dx^3.
At c_128 = 0 (t = 0.1500170 < T0_64) no 64^3 reference state precedes it: the nearest (c_64 = 0, offset -2.0e-5) only.
    python cdx_dx_diff.py [--points 0,200,...]    -> results/R/cdx/dx_diff.json, report/cdx_dx_diff.md
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
import cdx_state as CS  # noqa: E402
from e31_rescore import norm_err  # noqa: E402

P31 = "/orcd/pool/005/sanaamz/E31"
ARMS = {   # arm: (128^3 ref dir, 64^3 ref dir, stage-0 temporal error bar of the 64^3 reference, scheme norm)
    "linear upwind-5": (P31 + "/DS/ref/BLOBcm_128", P31 + "/K/ref/BLOBcm_64_lin", 2.91e-10),
    "WENO5-Z": (P31 + "/DS/ref/BLOBcm_128_wz", P31 + "/K/ref/BLOBcm_64", 9.84e-9),
}
OUT = os.path.join(E31, "results", "R", "cdx", "dx_diff.json")
REP = os.path.join(E31, "report", "cdx_dx_diff.md")
DEFAULT_POINTS = [0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1762]


def load(d, c):
    p = os.path.join(d, "h4_%06d.npy" % c)
    if not os.path.exists(p):
        return None, p
    a = np.load(p)
    assert a.dtype == np.float64 and a.ndim == 4 and a.shape[0] == 5, (p, a.dtype, a.shape)
    return a, p


def compare(ur, u64):
    return {"rel_l2_per_var": CS.rel_l2_per_var(ur, u64), "scheme_norm": norm_err(ur, u64)}


def one_point(d128, d64, c128):
    t = CS.T0_128 + c128 * CS.H_128
    x = (t - CS.T0_64) / CS.H_64                       # position in 64^3 units
    u128, p128 = load(d128, c128)
    if u128 is None:
        return {"c128": c128, "t": t, "status": "missing_128_ref", "file": p128}
    ur = CS.restrict2(u128)
    tr, tu = CS.totals(ur, 2.0 / u128.shape[1]), CS.totals(u128, 1.0 / u128.shape[1])
    rec = {"c128": c128, "t": t, "x64": x, "file128": p128,
           "identity_restriction_totals_rel": max(abs(tr[k] - tu[k]) / abs(tu[k]) for k in ("mass", "E_total"))}
    cn = int(min(max(round(x), 0), CS.K64))
    un, pn = load(d64, cn)
    if un is None:
        rec.update(status="missing_64_ref", file64=pn)
        return rec
    rec["nearest"] = dict(compare(ur, un), c64=cn, t_offset=t - (CS.T0_64 + cn * CS.H_64))
    if 0.0 <= x <= CS.K64:
        a = int(math.floor(x))
        b = min(a + 1, CS.K64)
        w = x - a
        ua, _ = load(d64, a)
        ub, _ = load(d64, b) if b != a else (ua, None)
        if ua is not None and ub is not None:
            ui = (1.0 - w) * ua + w * ub
            rec["interp"] = dict(compare(ur, ui), c64=[a, b], w=w)
            rec["d64_one_unit_rel_scheme"] = norm_err(ub, ua) if b != a else None   # time-change scale of 1 unit
    else:
        rec["interp"] = None
        rec["interp_note"] = "t outside the 64^3 reference window: nearest only"
    rec["status"] = "ok"
    return rec


def main():
    pts = DEFAULT_POINTS
    if "--points" in sys.argv:
        pts = [int(x) for x in sys.argv[sys.argv.index("--points") + 1].split(",")]
    out = {"what": "E31 CDX dx difference: R(u_128) vs u_64, RK3 h/4 references, per arm",
           "T0_128": CS.T0_128, "H_128": CS.H_128, "T0_64": CS.T0_64, "H_64": CS.H_64, "K128": CS.K128,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "job": os.environ.get("SLURM_JOB_ID"), "arms": {}}
    lines = ["# E31 CDX: grid difference of the shocked cloud, 128^3 restricted to 64^3 vs 64^3",
             "",
             "Both RK3 h/4 references, same reconstruction; the 128^3 state conservatively averaged (2x2x2) to 64^3; "
             "64^3 reference interpolated linearly in time to the 128^3 time (nearest saved state beside it). "
             "Relative L2 per conserved variable; scheme norm = the norm of every E31 error (64^3 scales). "
             "e_ref = the 64^3 reference's temporal error bar (stage-0 table).", ""]
    for arm, (d128, d64, eref) in ARMS.items():
        rows = [one_point(d128, d64, c) for c in pts]
        out["arms"][arm] = {"dir128": d128, "dir64": d64, "e_ref_temporal_64": eref, "rows": rows}
        lines += ["## %s (e_ref temporal, 64^3: %.3g)" % (arm, eref), "",
                  "| c_128 | t | scheme norm (interp) | scheme norm (nearest, offset) | rho | rho u | rho v | rho w | E | "
                  "ratio to e_ref |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r.get("status") != "ok":
                lines.append("| %d | %.7f | %s | | | | | | | |" % (r["c128"], r["t"], r.get("status")))
                continue
            src = r.get("interp") or r["nearest"]
            v = src["rel_l2_per_var"]
            f = lambda z: "%.3g" % z if z is not None else "-"
            lines.append("| %d | %.7f | %s | %.3g (%.2g) | %s | %s | %s | %s | %s | %.3g |" % (
                r["c128"], r["t"], f(r["interp"]["scheme_norm"]) if r.get("interp") else "-",
                r["nearest"]["scheme_norm"], r["nearest"]["t_offset"], f(v["rho"]), f(v["rho_u"]), f(v["rho_v"]),
                f(v["rho_w"]), f(v["E"]), src["scheme_norm"] / eref))
        lines.append("")
    ok = [r for a in out["arms"].values() for r in a["rows"] if r.get("status") == "ok"]
    idv = [r["identity_restriction_totals_rel"] for r in ok]
    bad = [v for v in idv if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(v)]
    if bad:                                           # L016: a NaN identity is never hidden behind a finite max
        print("L016 NON-FINITE identity_restriction_totals_rel in %d of %d states" % (len(bad), len(idv)),
              file=sys.stderr)
    out["identity_max"] = float("nan") if bad else max(idv, default=None)  # lesson-ok: L016 non-finite -> NaN above
    out["n_ok"] = len(ok)
    out["n_rows"] = sum(len(a["rows"]) for a in out["arms"].values())
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    lines.append("Identity (restriction preserves mass and E_total): max relative %s over %d states." % (
        out["identity_max"], len(ok)))
    for p, txt in ((OUT, json.dumps(out, indent=1, default=str) + "\n"), (REP, "\n".join(lines) + "\n")):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w", newline="\n") as fh:
            fh.write(txt)
        os.replace(p + ".tmp", p)
    print("\n".join(lines))
    return 0 if out["n_ok"] == out["n_rows"] else 3


if __name__ == "__main__":
    sys.exit(main())
