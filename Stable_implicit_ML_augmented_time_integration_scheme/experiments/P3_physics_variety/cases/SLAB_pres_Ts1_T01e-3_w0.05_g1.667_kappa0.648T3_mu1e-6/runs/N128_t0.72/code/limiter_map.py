"""P3: WHERE the interpolation limiter fires, reconstructed offline on the saved snapshots (CPU, JAX).

JAX-Fluids 819edcd exposes only COUNTS (PositivityStateInformation).  Method: rebuild the managers of this run
(E1 Residual, term set C == the run's numerical setup, limiters on), and for each saved conservative snapshot call the
residual f(u) once (eager) = the first RK stage of the step that starts from that output.  The instance method
positivity_limiter_interpolation.limit_interpolation_xi of OUR object is wrapped (JAX-Fluids itself is untouched):
before calling the original, the wrapper evaluates JAX-Fluids' own activation criterion on the reconstructed face
values it receives (SINGLE-PHASE branch of limiter_interpolation.py: rho_face < eps.density OR p_face + pb <
eps.pressure, eps = precision.get_interpolation_limiter_eps(), double precision 1e-12 / 1e-10) and records the mask
(per axis, per side j = L/R).  Independent check (L008): the sum of our masks must equal the count JAX-Fluids' own
compute_rhs returns for the same call (captured as in preflight.py).
Output: tables/limiter_map.json -- per snapshot: count (ours, theirs), per axis the x-positions (cell-centre or face
coordinate along x, from the mask array shape) where the mask is set with the number of set faces, the x-range, and
the plane-averaged rho, p, T and u of the cells at those x; plus min reconstructed face rho and p.
Usage (cwd = <run>/code): python limiter_map.py [--every 1] [--run-dir OTHER_RUN_ROOT --out FILE]
  --run-dir reads another run's setup/ and snapshots/ READ-ONLY (e.g. the N32 scan of the same case); --out is the
  output json (default <run-dir>/tables/limiter_map.json).  The JAX-Fluids save_path is set to a scratch folder
  under THIS run (never under --run-dir).
"""
import argparse, glob, json, os, re, sys
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ROOT = os.path.dirname(HERE)
EXPERIMENTS = HERE
while os.path.basename(EXPERIMENTS) != "experiments":
    if os.path.dirname(EXPERIMENTS) == EXPERIMENTS:
        raise RuntimeError(f"no 'experiments' folder above {HERE}")
    EXPERIMENTS = os.path.dirname(EXPERIMENTS)
sys.path.insert(0, os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code"))   # read-only import
from e1_wrapper import Residual, make_numerical_setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=1, help="use every k-th snapshot")
    ap.add_argument("--run-dir", default=RUN_ROOT, help="run root to read (read-only); default this run")
    ap.add_argument("--out", default=None, help="output json; default <run-dir>/tables/limiter_map.json")
    ap.add_argument("--t-min", type=float, default=-1.0, help="only snapshots with t >= t-min")
    a = ap.parse_args()
    RD = os.path.abspath(a.run_dir)
    meta = json.load(open(os.path.join(RD, "setup", "run_meta.json")))
    N = int(meta["N"])
    case = json.load(open(os.path.join(RD, "setup", f"case_{meta['lane']}_{N}.json")))
    case["general"]["save_path"] = os.path.join(RUN_ROOT, "limiter_map_scratch")
    num = json.load(open(os.path.join(RD, "setup", "numerical_setup.json")))
    assert make_numerical_setup(num, "C") == num
    R = Residual(case, num)
    lim = R.ss.positivity_handler.positivity_limiter_interpolation
    eps = lim.eps
    ei = R.sm.equation_information
    idm, ide = ei.ids_mass, ei.ids_energy
    pb = float(R.mm.get_background_pressure())
    gamma, Rg = float(meta["gamma"]), float(meta["R"])
    rec = []
    orig = lim.limit_interpolation_xi

    def wrapped(primitives, primitives_xi_j, j, cell_sizes, axis, apertures=None):
        rho_f = np.asarray(primitives_xi_j[idm]); p_f = np.asarray(primitives_xi_j[ide])
        mask = (rho_f < eps.density) | (p_f + pb < eps.pressure)
        rec.append({"axis": int(axis), "j": int(j), "mask": mask, "min_rho_face": float(rho_f.min()),
                    "min_p_face": float(p_f.min())})
        return orig(primitives, primitives_xi_j, j, cell_sizes, axis, apertures=apertures)

    captured = {}
    orig_rhs = R.ss.compute_rhs

    def cap_rhs(*args, **kw):
        res = orig_rhs(*args, **kw)
        captured["c"] = res[1]
        return res

    lim.limit_interpolation_xi = wrapped          # instance attributes on OUR objects only
    R.ss.compute_rhs = cap_rhs
    snaps = sorted(glob.glob(os.path.join(RD, "snapshots", "cons_t*.npy")))[::a.every]
    snaps = [q for q in snaps if float(json.load(open(q[:-4] + ".json"))["t"]) >= a.t_min]
    out = {"method": __doc__, "eps_density": float(eps.density), "eps_pressure": float(eps.pressure), "N": N,
           "lane": meta["lane"], "run_dir_read": RD, "snapshots": []}
    xc = (np.arange(N) + 0.5) / N
    for pth in snaps:
        t = float(json.load(open(pth[:-4] + ".json"))["t"])
        u = np.load(pth)
        rho = u[0]; v = u[1:4] / rho; p = (gamma - 1) * (u[4] - 0.5 * rho * (v ** 2).sum(0)); T = p / (rho * Rg)
        rec.clear(); captured.clear()
        R.t = t
        f = np.asarray(R.f(jnp.asarray(u)))
        theirs = captured["c"].interpolation_limiter
        ours = int(sum(int(r["mask"].sum()) for r in rec))
        snap = {"t": t, "count_ours": ours, "count_jaxfluids": None if theirs is None else int(np.asarray(theirs)),
                "f_finite": bool(np.isfinite(f).all()), "axes": []}
        for r in rec:
            m = r["mask"]
            sh = m.shape
            if m.sum() == 0:
                snap["axes"].append({"axis": r["axis"], "j": r["j"], "n": 0, "shape": list(sh),
                                     "min_rho_face": r["min_rho_face"], "min_p_face": r["min_p_face"]})
                continue
            nx = sh[0]
            xs = (np.arange(nx) / N) if nx == N + 1 else ((np.arange(nx) + 0.5) / N if nx == N else None)
            per_x = m.reshape(nx, -1).sum(axis=1)
            idx = np.nonzero(per_x)[0]
            ent = {"axis": r["axis"], "j": r["j"], "n": int(m.sum()), "shape": list(sh),
                   "x_kind": "faces k/N" if nx == N + 1 else ("cell centres" if nx == N else f"unknown ({nx})"),
                   "min_rho_face": r["min_rho_face"], "min_p_face": r["min_p_face"]}
            if xs is not None:
                ent["x_positions"] = [float(xs[i]) for i in idx]
                ent["n_per_x"] = [int(per_x[i]) for i in idx]
                ent["x_range"] = [float(xs[idx].min()), float(xs[idx].max())]
                ci = np.clip(np.round(xs[idx] * N - 0.5).astype(int), 0, N - 1)   # nearest cell plane
                ent["plane_mean_rho_p_T_u"] = [[float(rho[c].mean()), float(p[c].mean()), float(T[c].mean()),
                                                float(v[0][c].mean())] for c in ci]
            snap["axes"].append(ent)
        mr = rho.mean(axis=(1, 2)); mp = p.mean(axis=(1, 2))
        snap["x_min_rho_plane"] = float(xc[int(np.argmin(mr))]); snap["min_rho_plane"] = float(mr.min())
        snap["x_min_p_plane"] = float(xc[int(np.argmin(mp))]); snap["min_p_plane"] = float(mp.min())
        out["snapshots"].append(snap)
        print(f"t={t:.4f} ours={ours} jaxfluids={snap['count_jaxfluids']} "
              + " ".join(f"ax{e['axis']}j{e['j']}:{e['n']}{e.get('x_range', '')}" for e in snap["axes"]), flush=True)
    out["check_ours_eq_jaxfluids_all"] = all(s["count_ours"] == s["count_jaxfluids"] for s in out["snapshots"])
    outp = a.out or os.path.join(RD, "tables", "limiter_map.json")
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    json.dump(out, open(outp, "w"), indent=1)
    print("wrote", outp, flush=True)
    print("CHECK ours == jaxfluids at every snapshot:", out["check_ours_eq_jaxfluids_all"], flush=True)


if __name__ == "__main__":
    main()
