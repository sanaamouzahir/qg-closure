"""LOCAL checks of the P3 tree (no jax): build_case --check for every run, numerical setup == P2, byte copies of the
shared sources, numpy IC sanity (ranges, periodic continuity at the faces, Rankine-Hugoniot state for BLOBS,
blob/slab non-overlap), lambda strings vs numpy (eval with numpy as jnp; an extra, local-only cross-check).
Usage: python check_p3_local.py --tgv <local copy of 01_tgv/numerical_setup.json>
"""
import argparse, filecmp, json, math, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3_cases as P  # noqa: E402

P3 = os.path.dirname(HERE)
EXP = os.path.dirname(P3)
P2_NUM = os.path.join(EXP, "P2_point_explosion", "cases", "blast_g1.667_kappa0.216T1_mu1e-6_T01e-3", "runs",
                      "N64_t1.2", "setup", "numerical_setup.json")
SHARED = ["p3_cases.py", "kappa_law.py", "build_case.py", "preflight.py", "run_pilot.py", "diagnostics.py",
          "compare_grid.py"]
fails = []


def ok(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
    if not cond:
        fails.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgv", required=True)
    a = ap.parse_args()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for fam, i in P.all_cases():
        sp = P.spec(fam, i)
        code = os.path.join(P3, "cases", sp["case"], "runs", P.run_name(fam, 32), "code")
        r = subprocess.run([sys.executable, "build_case.py", "--tgv", a.tgv, "--check"], cwd=code, env=env,
                           capture_output=True, text=True)
        ok(f"build_case --check {sp['lane']}", r.returncode == 0 and "IDENTICAL" in r.stdout, r.stdout.strip())
        ok(f"numerical_setup == P2 {sp['lane']}",
           filecmp.cmp(os.path.join(code, "..", "setup", "numerical_setup.json"), P2_NUM, shallow=False))
        ok(f"byte copies {sp['lane']}", all(filecmp.cmp(os.path.join(code, f), os.path.join(HERE, f), shallow=False)
                                           for f in SHARED))
        c32 = json.load(open(os.path.join(code, "..", "setup", f"case_{sp['lane']}_32.json")))
        ok(f"case json kappa/t_end/save_dt {sp['lane']}",
           c32["material_properties"]["transport"]["thermal_conductivity"]["value"] == sp["kappa"]
           and c32["general"]["end_time"] == sp["t_end"] and c32["general"]["save_dt"] == sp["save_dt"]
           and all(c32["boundary_conditions"][s]["type"] == "PERIODIC" for s in c32["boundary_conditions"]))
        for k in ("rho", "u", "v", "w", "p"):
            v = c32["initial_condition"][k]
            ok(f"IC {k} is float or lambda string {sp['lane']}", isinstance(v, float) or
               (isinstance(v, str) and eval(v, {"jnp": np}).__code__.co_varnames == ("x", "y", "z")))

    # ---- numpy IC sanity per family (N = 128 cell centres; faces sampled on a 65^2 grid)
    s = np.linspace(0.0, 1.0, 65)
    A, B = np.meshgrid(s, s, indexing="ij")
    for fam in P.FAMILIES:
        f = P.ic_on_grid(fam, 128)
        ok(f"{fam} positive rho,p,T", f["rho"].min() > 0 and f["p"].min() > 0 and f["T"].min() > 0,
           f"rho [{f['rho'].min():.4g},{f['rho'].max():.4g}] p [{f['p'].min():.4g},{f['p'].max():.4g}] "
           f"T [{f['T'].min():.4g},{f['T'].max():.4g}] |v|max {np.sqrt(f['u']**2+f['v']**2+f['w']**2).max():.4g}")
        ok(f"{fam} T == p/(rho R)", np.max(np.abs(f["T"] - f["p"] / (f["rho"] * P.R_GAS)) / f["T"]) < 1e-14)
        worst = {}
        for ax in range(3):
            lo = [A, B]; lo.insert(ax, np.zeros_like(A))
            hi = [A, B]; hi.insert(ax, np.ones_like(A))
            F0, F1 = P.ic_numpy(fam, *lo), P.ic_numpy(fam, *hi)
            for k in ("rho", "u", "v", "w", "p", "T"):
                sc = max(np.max(np.abs(f[k])), 1e-300)     # field scale (a face value can be exactly 0, e.g. sin(0))
                worst[f"{k}{'xyz'[ax]}"] = float(np.max(np.abs(F0[k] - F1[k])) / sc)
        wk = max(worst, key=worst.get)
        ok(f"{fam} periodic continuity at faces (max rel jump <= 1e-6)", worst[wk] <= 1e-6,
           f"worst {wk} {worst[wk]:.2e}")
        # strings vs numpy on the 32^3 grid (local only)
        x = P.cell_centres(32); X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        fn = P.ic_numpy(fam, X, Y, Z)
        sp = P.spec(fam, 1)
        d = 0.0
        for k in ("rho", "u", "v", "w", "p"):
            v = sp["ic_strings"][k]
            g = eval(v, {"jnp": np})(X, Y, Z) if isinstance(v, str) else v + 0 * X
            d = max(d, float(np.max(np.abs(g - fn[k])) / max(np.max(np.abs(fn[k])), 1e-300)))
        ok(f"{fam} lambda strings (numpy eval) == ic_numpy", d <= 1e-14, f"{d:.1e}")
    # ---- BLOBS: Rankine-Hugoniot state (shock frame, W = Ms c1)
    q = P.BLOBS
    g = P.GAMMA
    W = q["Ms"] * math.sqrt(g * q["p1"] / q["rho1"])
    w1, w2 = W, W - q["u2"]
    mflux = (q["rho1"] * w1, q["rho2"] * w2)
    mom = (q["p1"] + q["rho1"] * w1**2, q["p2"] + q["rho2"] * w2**2)
    h = (g / (g - 1) * q["p1"] / q["rho1"] + 0.5 * w1**2, g / (g - 1) * q["p2"] / q["rho2"] + 0.5 * w2**2)
    ok("BLOBS RH mass flux", abs(mflux[0] - mflux[1]) / mflux[0] < 1e-14, f"{mflux}")
    ok("BLOBS RH momentum flux", abs(mom[0] - mom[1]) / mom[0] < 1e-14, f"{mom}")
    ok("BLOBS RH total enthalpy", abs(h[0] - h[1]) / h[0] < 1e-14, f"{h}")
    ok("BLOBS design values", abs(q["p2"] - 2.85) < 1e-14 and abs(q["rho2"] - 16 / 7) < 1e-14 and
       abs(q["u2"] - 1.125) < 1e-14 and abs(q["p2"] / (q["rho2"] * P.R_GAS) - 2.078125) < 1e-13)
    # ---- BLOBS: non-overlap (surfaces apart by >= 5 edge widths db) with each other, the slab and the faces
    c = np.array(q["centres"])
    gaps = [np.linalg.norm(c[i] - c[j]) - 2 * q["rb"] for i in range(3) for j in range(i + 1, 3)]
    slab_gap = float(min(c[:, 0]) - q["rb"] - q["x_slab"][1])
    face_gap = float(min(np.min(c - q["rb"]), np.min(1 - c - q["rb"])))
    ok("BLOBS blob-blob gaps >= 5 db", min(gaps) >= 5 * q["db"], f"min gap {min(gaps):.4f} (db {q['db']})")
    ok("BLOBS blob-slab gap >= 5 db (+ slab edge)", slab_gap >= 5 * q["db"], f"{slab_gap:.4f}")
    ok("BLOBS blob-face gap >= 5 db", face_gap >= 5 * q["db"], f"{face_gap:.4f}")
    f = P.ic_on_grid("BLOBS", 128)
    x = P.cell_centres(128)
    ok("BLOBS H(x) slab bounds (rho = rho2, u = u2 at x = 0.2 plane, ambient T = 1 at x = 0.02)",
       abs(f["u"][np.argmin(abs(x - 0.2))].mean() - q["u2"]) < 1e-12 and abs(f["T"][np.argmin(abs(x - 0.02))] - 1).max() < 1e-12)
    # ---- BLOBS_cold: cloud state (Tb = 0.2 isobaric -> rho_b = 5) at the centre of cloud 1
    f = P.ic_on_grid("BLOBS_cold", 128)
    x = P.cell_centres(128)
    ic_ = np.argmin(abs(x - 0.45)); jc = np.argmin(abs(x - 0.5))
    ok("BLOBS_cold cloud-1 centre rho ~ 5, T ~ 0.2, p = p1", abs(f["rho"][ic_, jc, jc] - 5) < 1e-6
       and abs(f["T"][ic_, jc, jc] - 0.2) < 1e-6 and abs(f["p"][ic_, jc, jc] - 0.6) < 1e-12,
       f"rho {f['rho'][ic_, jc, jc]:.8f} T {f['T'][ic_, jc, jc]:.8f}")
    # ---- SLAB: slab width, ambient and core states
    for fam in ("SLAB_iso", "SLAB_pres"):
        f = P.ic_on_grid(fam, 128)
        ok(f"{fam} core T ~ Ts, ambient T = T0", abs(f["T"][64].max() - 1) < 1e-3 and abs(f["T"][0].max() - 1e-3) < 1e-15,
           f"T(core) {f['T'][64].max():.6f} T(x=0) {f['T'][0].max():.3e}")
    # ---- KH: stream states
    f = P.ic_on_grid("KH", 128)
    ok("KH streams (u = +-0.5, T = 4 / 1)", abs(f["u"][:, 64].mean() - 0.5) < 1e-6 and abs(f["u"][:, 0].mean() + 0.5) < 1e-6
       and abs(f["T"][:, 64].mean() - 4) < 1e-5, f"u mid {f['u'][:, 64].mean():.7f} u out {f['u'][:, 0].mean():.7f}")
    print("\nALL LOCAL CHECKS PASS" if not fails else f"\nFAILURES: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
