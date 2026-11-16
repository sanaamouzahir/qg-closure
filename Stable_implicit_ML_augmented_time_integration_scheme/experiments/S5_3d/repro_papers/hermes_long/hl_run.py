"""hl_run.py -- ONE HERMES-long run: the truth campaign's own operator (grid_study.build: ctx16 / JAX-Fluids residual
of the P3 setup, linear upwind-5, smooth Rusanov flux with the frozen d, ARK3 with the heat part implicit via GMRES,
S5_SOLVE_TOL 1e-12), imported READ ONLY from the deployed truth code (HL_GS_CODE) and tree (GS_TREE), stepped with a
constant dt that divides the output spacing (Sanaa's ruling 16 Nov), every spec-4 diagnostic on the device.

    <py> -B hl_run.py run   --run HT1 --out ROOT [--t-stop T] [--ckpt-s 1800] [--retry]
    <py> -B hl_run.py probe --run HT1 --out ROOT [--warm 3] [--steps 10]

The import order is the truth's: sfc FIRST (it sets XLA flags / S5_SOLVE_TOL and asserts jax is not imported), then
jax (x64), then grid_study.  Restart: ONE rolling scratch-only state work/ckpt_u.npy (+ host json), every --ckpt-s s,
on SIGUSR1/SIGTERM (exit 99) and at the end (kept).  Guard at every output: prob._adm (finite, rho > 0, p > 0) +
finite scalars; on a hit FAILED.json + the clean rows so far (_scalars_partial.csv, spec 2 KH stability rule), exit 3.
Rule 2 (information only, ruling): our Ek, enstrophy_c2, eps_visc_c2 interpolated to the stored truth sample times in
the overlap; max relative difference written to <prefix>_truth_compare.csv and DONE.json.
"""
import argparse
import json
import math
import os
import signal
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for _p in (HERE, PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hl_cases as HC             # noqa: E402
import repro_run as RR            # noqa: E402  (jdump, write_csv, save_part, assemble_npz, sha_file; no jax at import)

_SIG = {"flag": None}
say = RR.say


def _on_signal(signum, frame):
    _SIG["flag"] = signum
    say("signal %d: checkpoint after this step" % signum)


def run_dir(root, rid):
    return os.path.join(root, HC.RUNS[rid]["case"], rid)


def prefix(rid):
    return ("HTGV_%s" if HC.RUNS[rid]["case"] == "TGV" else "HKH_%s") % rid


def truth_imports():
    gs = os.environ.get("HL_GS_CODE")
    if not gs:
        raise SystemExit("HL_GS_CODE (deployed truth grid_study code dir) not set")
    if gs not in sys.path:
        sys.path.insert(0, gs)
    import sfc  # noqa: F401  FIRST (truth import order)
    import jax
    jax.config.update("jax_enable_x64", True)
    import grid_study as GS
    from integrators.baseline import ark3 as A3
    return jax, GS, A3


def build(rid, rdir, jax, GS, A3):
    r = HC.RUNS[rid]
    work = os.path.join(rdir, "work")
    os.makedirs(work, exist_ok=True)
    cx, prob, info = GS.build(r["case"], int(r["N"]), work)        # writes work/setup_<case>/case.json + numerical
    sc = A3.ARK3(prob)
    g, R = float(cx.gas[0]), float(cx.gas[1])
    mu = float(cx.S.case["material_properties"]["transport"]["dynamic_viscosity"]["value"])
    dt_win = GS.schedule(r["case"], int(r["N"]), 1.0)["dt_win"]
    plan = HC.step_plan(rid, dt_win)
    sd = os.path.join(work, "setup_%s" % r["case"])
    for f in ("case.json", "numerical_setup.json"):                # spec 4.3: as run (byte copies)
        with open(os.path.join(sd, f), "rb") as a, open(os.path.join(rdir, f), "wb") as b:
            b.write(a.read())
    return cx, prob, sc, info, dict(g=g, R=R, mu=mu, plan=plan)


def make_diag(rid, P, jax):
    import jax.numpy as jnp
    import hl_diag as H
    r = HC.RUNS[rid]
    N, case = int(r["N"]), r["case"]
    h, g, R, mu = 1.0 / N, P["g"], P["R"], P["mu"]
    m = min(64, N)

    def scal(u):
        out, _ = H.common(jnp, u, h, g, R, mu)
        if case == "KH":
            out.update(H.kh_extra(jnp, u, h, g, R))
        return out
    D = dict(N=N, h=h, msnap=m, case=case, scalars=jax.jit(scal),
             spectra=jax.jit(lambda u: H.spectra(jnp, u, case, g, R)),
             snap=jax.jit(lambda u: H.snap(jnp, u, g, R, m)))
    if case == "TGV":
        D["planes"] = jax.jit(lambda u: H.tgv_planes(jnp, u, h, g, R))
        D["line"] = jax.jit(lambda u: H.tgv_line_x(jnp, u, g, R))
    else:
        D["fields"] = jax.jit(lambda u: H.kh_fields(jnp, u, h, g, R))
        D["transverse"] = jax.jit(lambda u: H.transverse(jnp, u, g, R))
        D["sf_m"] = jax.jit(lambda u, mm: H.sf_m(jnp, u, mm))
    return D


# ------------------------------------------------------------------------------------------------ units (spec 3)
V0, L, RHO0 = HC.TGV_V0, HC.TGV_L, HC.TGV_RHO0
TGV_SCALE = {"Ek": 1.0 / (RHO0 * V0 ** 2), "pwork": L / (RHO0 * V0 ** 3), "eps_s": L / (RHO0 * V0 ** 3),
             "eps_c": L / (RHO0 * V0 ** 3), "eps": L / (RHO0 * V0 ** 3), "enstrophy": (L / V0) ** 2,
             "omega2": (L / V0) ** 2, "theta2": (L / V0) ** 2, "u_rms": 1.0 / V0, "omega_rms_mag": L / V0,
             "theta_rms": L / V0, "omega_max": L / V0}
TGV_COLS = (["t_star", "t", "step", "dt", "Ek", "K_norm", "dKdt", "eps_num", "pwork", "eps_s", "eps_c", "eps",
             "enstrophy", "omega2", "theta2", "u_rms", "omega_rms_mag", "rho_rms", "theta_rms", "omega_max", "mach_max",
             "mach_mean", "T_min", "T_max", "rho_min", "rho_max", "p_min", "p_max", "mass", "momx", "momy", "momz",
             "Etot"] + [k + "_dim" for k in ("Ek", "dKdt", "eps_num", "pwork", "eps_s", "eps_c", "eps", "enstrophy",
                                             "omega2", "theta2", "u_rms", "omega_rms_mag", "theta_rms", "omega_max")]
            + ["enstrophy_c2_dim", "eps_visc_c2_dim", "gmres_iters_cum", "wall_s"])
KH_COLS = ["t", "step", "dt", "urms_ratio", "urms", "urms_rhow", "mach_mean", "mach_max", "M", "KEy_max", "KEy_mean",
           "Ek", "enstrophy", "omega_max", "theta_rms", "T_min", "T_max", "rho_min", "rho_max", "p_min", "p_max",
           "mixing_width_T_10_90", "mass", "momx", "momy", "momz", "Etot", "dKdt", "eps_num", "enstrophy_c2",
           "eps_visc_c2", "gmres_iters_cum", "wall_s"]
SPEC_COLS = {"TGV": ("E_u", "E_sqrtrho_u", "E_uc", "E_us", "E_rho", "E_p", "E_T"),
             "KH": ("E_u", "E_sqrtrho_u", "E_uc", "E_us", "E_wc", "E_ws", "Gamma_rho", "Pi_p", "E_T")}
VEL_SPEC = ("E_u", "E_sqrtrho_u", "E_uc", "E_us")


def row_of(case, raw, t, step, dt, extra):
    if case == "TGV":
        r = dict(t_star=t / HC.TGV_TC, t=t, step=step, dt=dt)
        src = dict(raw, enstrophy=raw["enstrophy_half"])
        for k, s in TGV_SCALE.items():
            r[k] = src[k] * s
            r[k + "_dim"] = src[k]
        for k in ("rho_rms", "mach_max", "mach_mean", "T_min", "T_max", "rho_min", "rho_max", "p_min", "p_max", "mass",
                  "momx", "momy", "momz", "Etot"):
            r[k] = raw[k]
        r["enstrophy_c2_dim"], r["eps_visc_c2_dim"] = raw["enstrophy_c2"], raw["eps_visc_c2"]
    else:
        r = dict(t=t, step=step, dt=dt, enstrophy=raw["omega2"])
        for k in ("urms", "urms_rhow", "mach_mean", "mach_max", "M", "KEy_max", "KEy_mean", "Ek", "omega_max",
                  "theta_rms", "T_min", "T_max", "rho_min", "rho_max", "p_min", "p_max", "mixing_width_T_10_90",
                  "mass", "momx", "momy", "momz", "Etot", "enstrophy_c2", "eps_visc_c2"):
            r[k] = raw[k]
    r.update(extra)
    return r


def do_events(rid, rdir, D, u, k, t, names, host):
    import numpy as np
    import jax
    case = D["case"]
    xk = k / 100.0                                    # t* (TGV) or t (KH) of this output (exact label)
    tk = HC.tkey(xk)
    pre = prefix(rid)
    if "spectra" in names:
        s = jax.device_get(D["spectra"](u))
        nk = D["N"] // 2 + 1
        tcol = "t_star" if case == "TGV" else "t"
        for kk in range(nk):
            row = {tcol: xk, "k": kk}
            for c in SPEC_COLS[case]:
                v = float(s[c][kk])
                if case == "TGV" and c in VEL_SPEC:
                    row[c], row[c + "_dim"] = v / V0 ** 2, v
                else:
                    row[c] = v
            host["spec_rows"].append(row)
        host["parseval"].append(dict(x=xk, sum_all=float(np.sum(s["E_u"])), sum_kept=float(np.sum(s["E_u"][:nk])),
                                     vol=float(s["parseval_u"])))
    if "snap64" in names:
        sn = jax.device_get(D["snap"](u))
        for i, nm in enumerate(("rho", "u", "v", "w", "p", "T")):
            RR.save_part(rdir, "%s_snap64.npz" % pre, "%s_%s" % (nm, tk), sn[i])
    if case == "TGV":
        if names & {"plane_y_fig12", "plane_y_theta", "plane_x"}:
            pl = jax.device_get(D["planes"](u))
            fn = "%s_planes.npz" % pre
            if "plane_y_fig12" in names:
                RR.save_part(rdir, fn, "omega_y_%s" % tk, pl["y_omega_y"] * L / V0)
                RR.save_part(rdir, fn, "u_%s" % tk, pl["y_u"] / V0)
                RR.save_part(rdir, fn, "w_%s" % tk, pl["y_w"] / V0)
            if "plane_y_theta" in names:
                RR.save_part(rdir, fn, "theta_%s" % tk, pl["y_theta"] * L / V0)
                RR.save_part(rdir, fn, "thetap_%s" % tk, np.asarray(pl["thetap"] * L / V0))
            if "plane_x" in names:
                RR.save_part(rdir, fn, "x_umag_%s" % tk, pl["x_umag"] / V0)
                RR.save_part(rdir, fn, "x_omag_%s" % tk, pl["x_omag"] * L / V0)
        if "line_x" in names:
            ln = jax.device_get(D["line"](u))
            for kk in ("u", "uc", "us"):
                RR.save_part(rdir, "%s_planes.npz" % pre, "line_%s_%s" % (kk, tk), ln[kk] / V0)
    else:
        if "fields" in names:
            fl = jax.device_get(D["fields"](u))
            for kk, v in fl.items():
                RR.save_part(rdir, "%s_fields.npz" % pre, "%s_%s" % (kk, tk), v)
        if "spectra_transverse" in names:
            eu, ew = jax.device_get(D["transverse"](u))
            for kk in range(D["N"] // 2 + 1):
                host["trans_rows"].append(dict(t=xk, k=kk, E_u=float(eu[kk]), E_sqrtrho_u=float(ew[kk])))
        if "sf" in names:
            import jax.numpy as jnp
            for mm in range(1, D["N"] // 2 + 1):
                sl, st = jax.device_get(D["sf_m"](u, jnp.asarray(mm)))
                host["sf_rows"].append(dict(r=mm / float(D["N"]), S2_L=float(sl), S2_T=float(st)))


def finalize_rows(case, rows):
    import numpy as np
    rows = sorted({r["step"]: r for r in rows}.values(), key=lambda r: r["step"])
    if not rows:
        return rows
    x = np.array([r["t_star" if case == "TGV" else "t"] for r in rows])
    E = np.array([r["Ek"] for r in rows])
    d = np.gradient(E, x) if len(rows) > 1 else np.zeros(1)
    for r, v in zip(rows, d):
        r["dKdt"], r["eps_num"] = float(v), -float(v)
        if case == "TGV":
            r["K_norm"] = r["Ek"] / rows[0]["Ek"]
            r["dKdt_dim"] = float(v) * (RHO0 * V0 ** 3) / L
            r["eps_num_dim"] = -r["dKdt_dim"]
        else:
            r["urms_ratio"] = r["urms"] / rows[0]["urms"]
    return rows


def write_outputs(rid, rdir, D, host, partial=False):
    import numpy as np
    case = D["case"]
    pre = prefix(rid)
    rows = finalize_rows(case, host["rows"])
    hdr = ["HERMES-long %s (%s, N=%d): the truth campaign's operator (grid_study: upwind-5, smooth Rusanov d frozen, "
           "ARK3 heat-implicit GMRES), constant dt %.10g dividing the output spacing" % (rid, case, D["N"], host["dt"]),
           "averages <.> unweighted over all N^3 cells; gradients " + RR.__dict__.get("C4", "CENTRAL4 periodic") +
           "; *_c2 = 2nd-order central (the truth post's convention)",
           ("TGV paper units (spec 3): t* = t V0/L, Ek/(rho0 V0^2), dissipation and pwork * L/(rho0 V0^3), vorticity "
            "* L/V0, velocity / V0; *_dim = raw dimensional; L = 1/(2 pi), V0 = 0.35, rho0 = 1; enstrophy = "
            "<|w|^2>/2" if case == "TGV" else
            "KH in the case's own units; enstrophy = <|w|^2> (spec 4.2); M with the layers at y = 1/4, 3/4"),
           "dKdt by numpy.gradient on the output grid; eps_num = -dKdt; times hit exactly (constant dt divides the "
           "output spacing)"]
    name = "%s_scalars%s.csv" % (pre, "_partial" if partial else "")
    RR.write_csv(os.path.join(rdir, name), hdr, TGV_COLS if case == "TGV" else KH_COLS, rows)
    if partial:
        return rows
    tcol = "t_star" if case == "TGV" else "t"
    cols = [tcol, "k"]
    for c in SPEC_COLS[case]:
        cols.append(c)
        if case == "TGV" and c in VEL_SPEC:
            cols.append(c + "_dim")
    sp = sorted({(round(r[tcol], 6), r["k"]): r for r in host["spec_rows"]}.values(), key=lambda r: (r[tcol], r["k"]))
    ph = ["shell spectra f^(k) = N^-3 sum f e^{-ik.x}, integer k (waves per box), shells k-1/2 <= |k| < k+1/2, k = "
          "0..N/2; Helmholtz u^_c = k(k.u^)/|k|^2; no mean subtraction",
          ("velocity spectra / V0^2 (spec 3), *_dim raw; E_rho, E_p, E_T raw" if case == "TGV" else "raw units"),
          "Parseval per time (E_u over all shells incl. corners vs <|u|^2>/2, raw):"]
    for p in sorted({round(q["x"], 6): q for q in host["parseval"]}.values(), key=lambda q: q["x"]):
        ph.append("%s=%.2f sum_all=%.12e sum_k<=N/2=%.12e vol=%.12e rel=%.2e" % (
            tcol, p["x"], p["sum_all"], p["sum_kept"], p["vol"], (p["sum_all"] - p["vol"]) / p["vol"]))
    RR.write_csv(os.path.join(rdir, "%s_spectra.csv" % pre), ph, cols, sp)
    xs = (np.arange(D["N"]) + 0.5) / D["N"]
    if case == "TGV":
        if rid in HC.PLANE_RUNS:
            RR.assemble_npz(rdir, "%s_planes.npz" % pre, dict(
                x_star=xs * 2 * math.pi, attrs=np.array([
                    "y* = pi (y = 1/2) and x* = pi (x = 1/2) are cell faces: mean of the two neighbouring layers; "
                    "line y* = z* = pi along x: mean of the 4 cells", "omega_y, theta, |omega| * L/V0; u, w, |u| / V0; "
                    "y-plane arrays [x, z], x-plane [y, z], line [x]; keys t2p2 = t* 2.2"])))
    else:
        RR.assemble_npz(rdir, "%s_fields.npz" % pre, dict(x=xs, y=xs, z=xs, attrs=np.array([
            "faces: first/last cell layer (rho_xm = x layer 0 [y,z]); mid-planes x, y, z = 0.5: mean of layers N/2-1, "
            "N/2 (*_x05 [y,z], *_y05 [x,z], *_z05 [x,y]); omag = |omega| CENTRAL4; keys t1p0 = t 1.0"])))
        tr = sorted({(round(r["t"], 6), r["k"]): r for r in host["trans_rows"]}.values(), key=lambda r: (r["t"], r["k"]))
        RR.write_csv(os.path.join(rdir, "%s_spectra_transverse.csv" % pre),
                     ["per z-plane 2-D FFT (N^-2) of u and sqrt(rho) u, shells over |(kx,ky)|, z-averaged; t = 2.37, 5"],
                     ["t", "k", "E_u", "E_sqrtrho_u"], tr)
        if host["sf_rows"]:
            RR.write_csv(os.path.join(rdir, "%s_sf.csv" % pre),
                         ["S2_L, S2_T at t = 5 over the three axes (15 Nov spec 6.7 definition)"], ["r", "S2_L", "S2_T"],
                         sorted({r["r"]: r for r in host["sf_rows"]}.values(), key=lambda r: r["r"]))
    RR.assemble_npz(rdir, "%s_snap64.npz" % pre, dict(attrs=np.array([
        "rho, u, v, w, p, T block-averaged to %d^3 (blocks of %d^3), RAW dimensional units%s" % (
            D["msnap"], D["N"] // D["msnap"], " (TGV: divide u, v, w by V0 = 0.35 for paper units)" if case == "TGV"
            else ""), "keys t2p0 = t* 2.0 (TGV) / t 2.0 (KH)"])))
    return rows


def truth_compare(rid, rdir, rows):
    """rule 2, information only: our Ek, enstrophy_c2, eps_visc_c2 interpolated to the stored truth sample times"""
    import numpy as np
    r = HC.RUNS[rid]
    td = os.environ.get("HL_TRUTH_SCALARS")
    if not td or r["dt_div"] != 1:
        return None
    p = os.path.join(td, "%s_N%d_scalars.json" % (r["case"], r["N"]))
    if not os.path.exists(p):
        return dict(note="no stored truth scalars at %s" % p)
    tr = json.load(open(p))
    ours_t = np.array([q["t"] for q in rows])
    keys = (("E_kin", "Ek_dim" if r["case"] == "TGV" else "Ek"),
            ("enstrophy", "enstrophy_c2_dim" if r["case"] == "TGV" else "enstrophy_c2"),
            ("eps_visc", "eps_visc_c2_dim" if r["case"] == "TGV" else "eps_visc_c2"))
    out_rows, worst = [], {}
    for q in tr:
        t = float(q["t"])
        if t > ours_t[-1] + 1e-12:
            continue
        row = dict(t=t)
        for tk, ok in keys:
            ours = float(np.interp(t, ours_t, [x[ok] for x in rows]))
            ref = float(q[tk])
            rel = abs(ours - ref) / max(abs(ref), 1e-300)
            row.update({"truth_" + tk: ref, "ours_" + tk: ours, "rel_" + tk: rel})
            worst[tk] = max(worst.get(tk, 0.0), rel)
        out_rows.append(row)
    cols = ["t"] + [p + k for k, _ in keys for p in ("truth_", "ours_", "rel_")]
    RR.write_csv(os.path.join(rdir, "%s_truth_compare.csv" % prefix(rid)),
                 ["rule 2 (INFORMATION ONLY, Sanaa 16 Nov): stored truth scalars (fixed nested ARK3 schedule) vs this "
                  "run (constant dt dividing the output spacing), ours linearly interpolated to the truth times",
                  "differences = time-step difference + interpolation, not round-off"], cols, out_rows)
    tw = HC.TRUTH_WINDOW_END[r["case"]]
    end = min(out_rows, key=lambda x: abs(x["t"] - tw)) if out_rows else None
    return dict(max_rel_over_overlap=worst, at_window_end=end, n_truth_times=len(out_rows), truth_file=p,
                truth_sha256=RR.sha_file(p))


# ------------------------------------------------------------------------------------------------ truth recorders
class TruthRecorders:
    """the truth campaign's own recorders, imported unchanged from the deployed truth code (as truth_run wires them):
    rec_steps Tier 1 / Tier 2 every step (truth_run.Hook, f(u_n) captured from ARK3 as truth_run.RecARK3 does) ->
    steps/chunk_*.npz -> steps.npz; at the truth samples: grid_study.make_diag scalars -> truth_scalars.json, grid_study
    spectra + rec_fields Tier 3 -> work/samples/s_<k>.npz -> truth_spectra.npz; tier3_static.npz; solves.json.
    No Tier 4 full states (spec 1.5); the 64^3 snapshots replace them."""

    def __init__(self, rid, rdir, cx, prob, GS, A3, jax, P, dt, n_steps_total, n_done):
        import numpy as np
        import jax.numpy as jnp
        import truth_run as TRN
        import truth_cases as TCS
        import rec_steps as RS
        import rec_fields as RF
        r = HC.RUNS[rid]
        case, N = r["case"], int(r["N"])
        fam = "TG" if case == "TGV" else "KH"
        g, R, mu = P["g"], P["R"], P["mu"]
        k0 = float(cx.S.case["material_properties"]["transport"]["thermal_conductivity"]["value"].split(":")[1]
                   .split("*")[0])
        prm = TCS.params(case)
        p_s, p_f = dict(prm), dict(prm)
        rho_ic = np.asarray(cx.S.u[0])
        if fam == "KH":
            p_s["rho0"] = 0.5 * (float(rho_ic.max()) + float(rho_ic.min()))
            p_f["rho0"] = float(rho_ic.max())
        p_s["ref"] = RS.totals_ref(jnp, cx.S.u, (g, R))
        f, sm = RS.make_step_recorder(jnp, N, (g, R), mu, k0, fam, TRN.PROBES, **p_s)
        self.smeta = TRN.rename_meta(sm)
        SR = TRN.S_RENAME

        def fr(u, fu, h, t2):
            return {SR.get(k, k): v for k, v in f(u, fu, h, tier2=t2).items()}
        sch = dict(n_total=n_steps_total, n_spin=n_steps_total, dt_spin=dt, dt_win=dt)   # time_of(k) = k dt
        self.hook = TRN.Hook(jax, np, rdir, (jax.jit(lambda u, fu, h: fr(u, fu, h, False)),
                                             jax.jit(lambda u, fu, h: fr(u, fu, h, True))), sch, n_done)
        self.hook.tier = dict(self.smeta.get("tier") or {})
        self.ff, self.fmeta = RF.make_field_recorder(jnp, N, (g, R), mu, k0, fam, **p_f)
        np.savez(os.path.join(rdir, "tier3_static.npz"),
                 **{k: np.asarray(v) for k, v in (self.fmeta.get("static") or {}).items()})
        self.gs_scal, self.gs_spec, self.gs_meta = GS.make_diag(cx, case, N)
        self.prob, self.jax, self.np, self.rdir, self.dt = prob, jax, np, rdir, dt
        self.params = dict(rec_steps_rho0=p_s.get("rho0"), rec_fields_rho0=p_f.get("rho0"), prm=prm, kappa0=k0)
        hook = self.hook

        class RecARK3(A3.ARK3):
            def __init__(self, prob_, *aa, **kk):
                super().__init__(prob_, *aa, **kk)
                self._cap, self._nstep = None, 0

            def _f(self, u, t):
                rr = super()._f(u, t)
                if self._cap is None:
                    self._cap = rr
                return rr

            def step(self, un, t, h):
                self._cap = None
                t1 = time.perf_counter()
                u1 = super().step(un, t, h)
                self._nstep += 1
                if 2 <= self._nstep <= 3 and not hook.decided:
                    jax.block_until_ready(u1)
                    if self._nstep == 3:
                        hook.measure(un, self._cap, h, time.perf_counter() - t1)
                hook.on_step(un, self._cap, t, h)
                return u1
        self.sc = RecARK3(prob)
        self.sdir = os.path.join(rdir, "work", "samples")
        os.makedirs(self.sdir, exist_ok=True)

    def sample(self, u, k, t, step, host):
        np, jax = self.np, self.jax
        fu = self.prob._f(u)
        s = {kk: float(v) for kk, v in jax.device_get(self.gs_scal(u, self.dt, fu)).items()}
        self.hook.on_sample(u, fu, self.dt)
        sp = dict(self.gs_spec(u))
        for kk, v in self.ff(u, fu).items():
            if kk not in sp:
                sp[kk] = v
        sp = jax.device_get(sp)
        for n in getattr(__import__("grid_study"), "SHELL_SCALARS", ()):
            if n in sp:
                s[n] = float(np.asarray(sp.pop(n)))
        s.update(step=step, t=t)
        host["truth_rows"] = [x for x in host.get("truth_rows", []) if x["step"] != step] + [s]
        p = os.path.join(self.sdir, "s_%06d.npz" % k)
        np.savez(p + ".tmp.npz", **{kk: np.asarray(v) for kk, v in sp.items()})
        os.replace(p + ".tmp.npz", p)

    def flush(self):
        self.hook.flush("ck")

    def finalize(self, host, info):
        import glob
        import truth_run as TRN
        np = self.np
        self.hook.flush("end")
        TRN.assemble_steps(np, self.rdir, (self.smeta or {}).get("tier", {}))
        rows = sorted(host.get("truth_rows", []), key=lambda x: x["step"])
        json.dump(rows, open(os.path.join(self.rdir, "truth_scalars.json"), "w"))
        files = sorted(glob.glob(os.path.join(self.sdir, "s_*.npz")))
        arrs = {}
        if files:
            zs = [np.load(f) for f in files]
            keys = set.intersection(*[set(z.files) for z in zs])
            for kk in sorted(keys):
                arrs[kk] = np.stack([z[kk] for z in zs])
            arrs["sample_k"] = np.array([int(os.path.basename(f)[2:8]) for f in files])
            for z in zs:
                z.close()
        arrs.update({"meta_" + n: np.asarray(v) for n, v in self.gs_meta.items()})
        np.savez(os.path.join(self.rdir, "truth_spectra.npz"), **arrs)
        json.dump(dict(columns=["step", "stage", "iterations"], rows=host.get("solves", [])),
                  open(os.path.join(self.rdir, "solves.json"), "w"))
        try:
            import truth_manifest as TM
            TM.write(self.rdir, self.smeta, self.fmeta, info)
        except Exception as ex:                       # noqa: BLE001  never hides the run result
            say("truth manifest not written: %s: %s" % (type(ex).__name__, ex))


def run(a):
    import numpy as np
    rid = a.run
    r = HC.RUNS[rid]
    rdir = run_dir(a.out, rid)
    os.makedirs(rdir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "DONE.json")):
        say("SKIP %s: DONE.json exists" % rid)
        return 0
    if os.path.exists(os.path.join(rdir, "FAILED.json")) and not a.retry:
        say("SKIP %s: FAILED.json exists; --retry to run again" % rid)
        return 3
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    t_wall0 = time.perf_counter()
    jax, GS, A3 = truth_imports()
    import jax.numpy as jnp
    cx, prob, sc, info, P = build(rid, rdir, jax, GS, A3)
    plan = P["plan"]
    dt, spo, K = plan["dt"], plan["steps_per_output"], plan["K"]
    D = make_diag(rid, P, jax)
    sched = HC.schedule(rid)
    assert max(sched) == K, (max(sched), K)
    cku, ckj = os.path.join(rdir, "work", "ckpt_u.npy"), os.path.join(rdir, "work", "ckpt.json")
    seg = dict(slurm_job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT"),
               host=socket.gethostname(), device=str(jax.devices()[0]), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    u = cx.S.u
    if os.path.exists(ckj) and os.path.exists(cku):
        host = json.load(open(ckj))
        assert host["u_sha256"] == RR.sha_file(cku) and host["dt"] == dt, "checkpoint mismatch"
        u = jnp.asarray(np.load(cku))
        say("%s RESUME at k=%d (step %d)" % (rid, host["k_done"], host["steps"]))
    else:
        host = dict(k_done=-1, steps=0, dt=dt, rows=[], spec_rows=[], parseval=[], trans_rows=[], sf_rows=[],
                    gmres=0, n_solves=0, wall_cum=0.0, segments=[], t0=None)
        RR.jdump(dict(run=rid, spec=r, plan=plan, gas=[P["g"], P["R"]], mu=P["mu"], truth_build_info=info,
                      end_time=HC.end_time(r["case"]), commit=os.environ.get("REPRO_COMMIT"),
                      truth_code=os.environ.get("HL_GS_CODE"), gs_tree=os.environ.get("GS_TREE"),
                      grid_study_sha256=RR.sha_file(os.path.join(os.environ["HL_GS_CODE"], "grid_study.py")),
                      driver_sha256={f: RR.sha_file(os.path.join(HERE, f)) for f in ("hl_run.py", "hl_diag.py",
                                                                                      "hl_cases.py")},
                      case_json_sha256=RR.sha_file(os.path.join(rdir, "case.json")),
                      numerical_setup_sha256=RR.sha_file(os.path.join(rdir, "numerical_setup.json")),
                      env={k: os.environ.get(k) for k in ("XLA_FLAGS", "S5_SOLVE_TOL", "XLA_PYTHON_CLIENT_MEM_FRACTION",
                                                            "XLA_PYTHON_CLIENT_PREALLOCATE", "CUDA_VISIBLE_DEVICES",
                                                            "SLURM_JOB_ID", "HL_TGV_TSTAR_END", "HL_KH_T_END")}),
                 os.path.join(rdir, "run_info.json"))
    TRX = TruthRecorders(rid, rdir, cx, prob, GS, A3, jax, P, dt, plan["n_steps"], host["steps"])
    sc = TRX.sc                                        # ARK3 with the f(u_n) capture for rec_steps (truth_run's way)
    seg_t0 = time.perf_counter()
    last_ck = seg_t0
    do = plan["dt_out"]

    def checkpoint():
        TRX.flush()
        np.save(cku + ".tmp.npy", np.asarray(jax.device_get(u)))
        os.replace(cku + ".tmp.npy", cku)
        h2 = dict(host, u_sha256=RR.sha_file(cku), wall_cum=host["wall_cum"] + (time.perf_counter() - seg_t0),
                  segments=host["segments"] + [dict(seg, end_k=host["k_done"], wall_s=time.perf_counter() - t_wall0)])
        RR.jdump(h2, ckj)

    def emit(k, uu):
        ok_adm = bool(prob._adm(uu))
        raw = {kk: float(v) for kk, v in jax.device_get(D["scalars"](uu)).items()}
        if not ok_adm or not all(np.isfinite(v) for v in raw.values()):
            return False, raw
        t = (k / 100.0) if r["case"] == "KH" else k * do     # KH: exact label; TGV: raw t = k dt_out
        host["rows"].append(row_of(r["case"], raw, t, host["steps"], dt if k else 0.0,
                                   dict(gmres_iters_cum=host["gmres"],
                                        wall_s=host["wall_cum"] + (time.perf_counter() - seg_t0))))
        if r["case"] == "TGV":
            host["rows"][-1]["t_star"] = k / 100.0          # exact output label (closest double to k * 0.01)
        if k == 0 and host["t0"] is None:
            host["t0"] = {kk: raw[kk] for kk in ("Ek", "mach_max", "rho_min", "rho_max", "T_min", "T_max", "mass",
                                                 "Etot")}
            say("%s t=0: %s" % (rid, json.dumps(host["t0"])))
        do_events(rid, rdir, D, uu, k, t, sched[k], host)
        if "truth_sample" in sched[k]:
            TRX.sample(uu, k, t, host["steps"], host)
        return True, raw

    def fail(msg):
        RR.jdump(dict(run=rid, status=msg, k_done=host["k_done"], t_last_clean=host["k_done"] * do,
                      steps=host["steps"], slurm_job=os.environ.get("SLURM_JOB_ID")), os.path.join(rdir, "FAILED.json"))
        try:
            TRX.flush()
            write_outputs(rid, rdir, D, host, partial=True)
        except Exception as ex:                       # noqa: BLE001
            say("partial CSV not written: %r" % ex)
        say("GUARD %s: %s" % (rid, msg))
        return 3

    if host["k_done"] < 0:
        ok, raw = emit(0, u)
        if not ok:
            return fail("inadmissible at t = 0")
        host["k_done"] = 0
    rate = None
    while host["k_done"] < K:
        k = host["k_done"] + 1
        t_seg = time.perf_counter()
        for s in range(spo):
            t_now = ((k - 1) * spo + s) * dt
            u = sc.step(u, t_now, dt)
            for i_, rec in enumerate(prob.take()):
                if isinstance(rec, dict) and "vcycles" in rec:
                    host["gmres"] += int(rec["vcycles"])
                    host["n_solves"] += 1
                    host.setdefault("solves", []).append([host["steps"] + 1, i_ + 1, int(rec["vcycles"])])
            host["steps"] += 1
        ok, raw = emit(k, u)
        if not ok:
            return fail("non-finite or rho/p <= 0 at output k = %d (t = %.6f); last clean t = %.6f" % (
                k, k * do, (k - 1) * do))
        host["k_done"] = k
        el = time.perf_counter() - t_seg
        rate = el / spo if rate is None else 0.9 * rate + 0.1 * el / spo
        if k % 100 == 0:
            say("%s k=%d/%d t=%.5f step %d  %.4f s/step (incl. diag)  gmres/solve %.1f" % (
                rid, k, K, k * do, host["steps"], rate, host["gmres"] / max(1, host["n_solves"])))
        if a.t_stop is not None and k * do >= a.t_stop - 1e-12 and k < K:
            checkpoint()
            say("%s stopped at --t-stop (checkpointed)" % rid)
            return 98
        if _SIG["flag"] is not None:
            checkpoint()
            say("%s checkpointed on signal at k=%d; exit 99" % (rid, k))
            return 99
        if time.perf_counter() - last_ck > a.ckpt_s:
            checkpoint()
            last_ck = time.perf_counter()
    checkpoint()                                      # final state kept (scratch only)
    pk, lim = RR.peak_bytes()
    seg.update(end_k=host["k_done"], wall_s=time.perf_counter() - t_wall0, peak_bytes_in_use=pk, bytes_limit=lim,
               steady_s_per_step=rate)
    rows = write_outputs(rid, rdir, D, host)
    tc = truth_compare(rid, rdir, rows)
    TRX.finalize(host, dict(run=rid, case=r["case"], N=r["N"], family="TG" if r["case"] == "TGV" else "KH",
                            dt=dt, params=TRX.params, probes=__import__("truth_run").PROBES,
                            tier2_cost=TRX.hook.cost, note="HERMES-long: truth recorders on a constant-dt schedule; "
                            "no Tier 4 full states (64^3 snapshots instead)"))
    segs = host["segments"] + [seg]
    peaks = [s_.get("peak_bytes_in_use") for s_ in segs if s_.get("peak_bytes_in_use")]
    done = dict(run=rid, status="ok", case=r["case"], N=r["N"], wall_s=host["wall_cum"] + (time.perf_counter() - seg_t0),
                peak_GB=(max(peaks) / 1e9) if peaks else None, steps=host["steps"], dt_min=dt, dt_max=dt, plan=plan,
                final_t=K * do, final_t_star=(K * do / HC.TGV_TC) if r["case"] == "TGV" else None,
                gmres_iters_total=host["gmres"], n_solves=host["n_solves"], t0=host["t0"], rule2_info=tc,
                segments=segs, restart_state="work/ckpt_u.npy at the final time (scratch only, kept)",
                commit=os.environ.get("REPRO_COMMIT"), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    RR.jdump(done, os.path.join(rdir, "DONE.json"))
    say("DONE %s: %d steps, wall %.0f s, peak %s GB, rule2 %s" % (rid, host["steps"], done["wall_s"], done["peak_GB"],
                                                                 json.dumps(tc and tc.get("max_rel_over_overlap"))))
    return 0


def probe(a):
    import numpy as np
    rid = a.run
    pdir = os.path.join(a.out, "probes", rid)
    os.makedirs(pdir, exist_ok=True)
    jax, GS, A3 = truth_imports()
    cx, prob, sc, info, P = build(rid, pdir, jax, GS, A3)
    D = make_diag(rid, P, jax)
    dt = P["plan"]["dt"]
    u = cx.S.u
    host = dict(spec_rows=[], parseval=[], trans_rows=[], sf_rows=[])
    names = {"spectra", "snap64"} | ({"plane_y_fig12", "plane_y_theta", "plane_x", "line_x"} if D["case"] == "TGV"
                                     else {"fields", "spectra_transverse"})
    tw = time.perf_counter()
    for i in range(int(a.warm)):
        u = sc.step(u, i * dt, dt)
        prob.take()
    jax.block_until_ready(u)
    warm_s = time.perf_counter() - tw
    ts = time.perf_counter()
    for i in range(int(a.steps)):
        u = sc.step(u, (a.warm + i) * dt, dt)
        prob.take()
    jax.block_until_ready(u)
    step_s = (time.perf_counter() - ts) / int(a.steps)
    td = time.perf_counter()
    jax.device_get(D["scalars"](u))
    do_events(rid, pdir, D, u, 0, 0.0, names, host)
    diag_first_s = time.perf_counter() - td
    pk, lim = RR.peak_bytes()
    out = dict(run=rid, N=HC.RUNS[rid]["N"], device=str(jax.devices()[0]), plan=P["plan"], warm_steps=int(a.warm),
               warm_s=warm_s, steady_step_s=step_s, steps_timed=int(a.steps), diag_incl_compile_s=diag_first_s,
               peak_bytes_in_use=pk, peak_GB=(pk / 1e9) if pk else None, bytes_limit=lim,
               admissible=bool(prob._adm(u)), env={k: os.environ.get(k) for k in (
                   "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE")})
    RR.jdump(out, os.path.join(pdir, "PROBE.json"))
    say("PROBE %s" % json.dumps(out, default=float))
    _ = np
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", required=True, choices=sorted(HC.RUNS))
    r.add_argument("--out", required=True)
    r.add_argument("--t-stop", type=float, default=None)
    r.add_argument("--ckpt-s", type=float, default=1800.0)
    r.add_argument("--retry", action="store_true")
    p = sub.add_parser("probe")
    p.add_argument("--run", required=True, choices=sorted(HC.RUNS))
    p.add_argument("--out", required=True)
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--steps", type=int, default=10)
    a = ap.parse_args(argv)
    say("START %s %s host %s pid %d" % (a.cmd, a.run, socket.gethostname(), os.getpid()))
    return run(a) if a.cmd == "run" else probe(a)


if __name__ == "__main__":
    sys.exit(main())
