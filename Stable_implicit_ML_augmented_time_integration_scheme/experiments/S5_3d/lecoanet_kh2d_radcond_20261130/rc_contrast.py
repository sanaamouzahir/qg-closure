"""rc_contrast.py -- item 6 of the 30 Nov change order (REPORT ONLY, no tuning): how the density contrast evolves on the
64^2 slab (64 x 128 x 5) from the paper's u(0) through the spin-up and the window (t 0 -> 3), radiative conduction
K = lambda T^3 / rho at lambda 0.01, against the present sweep's law K = chi rho (lk_patch) at chi 0.01.  One law per
process (the patches are per process); the job runs both.
Stepping: the sweep's own spin-up integrator, SSP RK3 (integrators/baseline/rk3) on the production f (HLLC flux, the KH
numerical setup, positivity limiters) at the spin-up step h = 0.9 sqrt3 / |lambda_max(J(u))| (40 power iterations,
lk_ctx.make_ctx), re-measured every T_REMEASURE; when |lambda_max| changed by > 2 % the context is rebuilt at the new h.
Recorded every DT_REC (and at t0 = 2, T = 3): rho min / max / mean, contrast (rho_max - rho_min) / rho_mean and
rho_max / rho_min, T = p / rho min / max, p min / max, max |u|, max Mach, max (c + |u|), kinetic energy, total energy and
mass (conservation, relative to t 0), the z-uniformity max |u - u[..., :1]|; the step h in use.
    <jax py> -B rc_chain.py entry rc_contrast.py --law radiative --lam 0.01 --N 64 --out DIR [--t-end 3]
    <jax py> -B lk_chain.py entry ../lecoanet_kh2d_radcond_20261130/rc_contrast.py --law present --lam 0.01 ...
Writes DIR/contrast_<law>.csv + .json and the states at t = 2 and t_end (state_<law>_t<t>.npy).  Exit 0 ok, 3 non-finite."""
import argparse
import csv
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

DT_REC = 0.02
T_REMEASURE = 0.1
COLS = ("t", "h", "steps", "rho_min", "rho_max", "rho_mean", "contrast", "rho_ratio", "T_min", "T_max", "p_min", "p_max",
        "umax", "mach_max", "smax", "ke", "mass_rel", "energy_rel", "z_dev")


def stats(np, u, g, m0=None, e0=None):
    a = np.asarray(u, dtype=np.float64)
    rho = a[0]
    v = a[1:4] / rho
    v2 = (v * v).sum(axis=0)
    p = (g - 1.0) * (a[4] - 0.5 * rho * v2)
    c = np.sqrt(np.maximum(g * p / rho, 0.0))
    T = p / rho
    m, e = float(rho.sum()), float(a[4].sum())
    return dict(rho_min=float(rho.min()), rho_max=float(rho.max()), rho_mean=float(rho.mean()),
                contrast=float((rho.max() - rho.min()) / rho.mean()), rho_ratio=float(rho.max() / rho.min()),
                T_min=float(T.min()), T_max=float(T.max()), p_min=float(p.min()), p_max=float(p.max()),
                umax=float(np.sqrt(v2).max()), mach_max=float((np.sqrt(v2) / c).max()),
                smax=float((c + np.sqrt(v2)).max()), ke=float((0.5 * rho * v2).sum()),
                mass_rel=(None if m0 is None else (m - m0) / m0), energy_rel=(None if e0 is None else (e - e0) / e0),
                z_dev=float(np.max(np.abs(a - a[..., :1]))), _m=m, _e=e)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--law", choices=("radiative", "present"), required=True)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-end", type=float, default=3.0)
    a = ap.parse_args(argv)
    import lk_patch as LP
    if a.law == "radiative" and LP.install_all.__module__ != "rc_patch":
        raise SystemExit("rc_contrast: law radiative needs `rc_chain.py entry` (rc_patch installed)")
    if a.law == "present" and LP.install_all.__module__ != "lk_patch":
        raise SystemExit("rc_contrast: law present needs `lk_chain.py entry` (the stock lk_patch)")
    import numpy as np
    import lk_ctx as LC
    from integrators.baseline import rk3 as RK
    jax = LC.enable_x64()
    g = LC.PH.PAPER["gamma"]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    t, n = 0.0, 0
    t1 = time.perf_counter()

    def rebuild(uu, tt):
        c2 = LC.make_ctx(a.N, a.lam, u=uu, t=tt, flux="hllc")      # h = 0.9 sqrt3 / |lambda_max| (the spin-up's step)
        return c2, float(c2.S.h_rk3), float(c2.lambda_max)

    cx, h, lam0 = rebuild(None, 0.0)
    u = cx.S.u
    s0 = stats(np, u, g)
    m0, e0 = s0["_m"], s0["_e"]
    step = RK.make_rk3(cx.ops._f, jit=jax.jit)
    rec_at = [k * DT_REC for k in range(int(round(a.t_end / DT_REC)) + 1)] + [2.0, a.t_end]
    rec_at = sorted(set(round(x, 12) for x in rec_at if x <= a.t_end + 1e-12))
    nxt, remeasure = 0, T_REMEASURE
    meta = dict(law=a.law, lam=a.lam, N=a.N, h0=h, lambda_max0=lam0,
                K=("lambda T^3 / rho" if a.law == "radiative" else "chi rho (lk_patch, the present sweep's law)"),
                integrator="SSP RK3 at the spin-up step h = 0.9 sqrt3 / |lambda_max| (cs_case.spinup_adaptive rule), re-measured every %g" % T_REMEASURE,
                flux="HLLC (production f, as the spin-up)", rebuilds=[])
    while nxt < len(rec_at):
        tgt = rec_at[nxt]
        while t < tgt - 1e-14:
            dt = min(h, tgt - t)
            u = step(u, dt)
            t += dt
            n += 1
            if t >= remeasure:
                lam = LC.lambda_max(cx.ops, u)
                if abs(lam - lam0) > 0.02 * lam0:
                    cx, h, lam0 = rebuild(u, t)
                    step = RK.make_rk3(cx.ops._f, jit=jax.jit)
                    meta["rebuilds"].append(dict(t=t, lam=lam0, h=h))
                remeasure += T_REMEASURE
        s = stats(np, u, g, m0, e0)
        if not all(math.isfinite(v) for k, v in s.items() if isinstance(v, float)):
            meta.update(status="nonfinite", t=t)
            break
        rows.append(dict({k: v for k, v in s.items() if not k.startswith("_")}, t=t, h=h, steps=n))
        if abs(t - 2.0) < 1e-9 or abs(t - a.t_end) < 1e-9:      # ruling 1b (TO_LANE_2D_001): the RK3 state at t0 / T
            fn = os.path.join(a.out, "state_%s_t%.3f.npy" % (a.law, t))
            np.save(fn + ".tmp.npy", np.asarray(u))
            os.replace(fn + ".tmp.npy", fn)
        print("[rc_contrast %s] t %.3f steps %d h %.3e contrast %.3e T %.4f..%.4f" % (
            a.law, t, n, h, s["contrast"], s["T_min"], s["T_max"]), flush=True)
        nxt += 1
    meta.update(steps=n, wall_s=time.perf_counter() - t1, status=meta.get("status", "ok"))
    with open(os.path.join(a.out, "contrast_%s.csv" % a.law), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "contrast_%s.json" % a.law), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    return 0 if meta["status"] == "ok" else 3


if __name__ == "__main__":
    sys.exit(main())
